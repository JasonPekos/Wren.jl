using FillArrays: AbstractFill, Fill

# Keep each indexed parameter in its original array. Construct scalar measures
# inside the reduction so an observation batch needs no array of measures.
struct ParameterBatch{F,A,S} <: MB.AbstractProductMeasure
    parameters::A
    dims::S
end
ParameterBatch(f, p, dims) = ParameterBatch{f,typeof(p),typeof(dims)}(p, dims)
Base.size(m::ParameterBatch) = m.dims
MB.mspace_flatsize(m::ParameterBatch) = m.dims
MB.mspace_ndims(::Type{ParameterBatch{F,A,S}}) where {F,A,S} = fieldcount(S)
MB.mspace_elsize(m::ParameterBatch) = m.dims
MB.getdof(m::ParameterBatch) = prod(m.dims)
MB.massof(::ParameterBatch) = 1
MB.marginals(m::ParameterBatch{F}) where {F} = F.(m.parameters...)
function MB.logdensityof_impl(m::ParameterBatch{F}, x::AbstractArray) where {F}
    size(x) == size(m) || throw(DimensionMismatch("batch and observation sizes differ"))
    return _broadcast_score(Val(F), x, m.parameters...)
end
@inline function _broadcast_score(::Val{F}, x, p...) where {F}
    score(y, θ...) = _batch_score(F, y, θ...)
    return sum(score.(x, p...))
end
function _broadcast_score(::Val{Dists.Categorical}, x, columns::Base.ColumnSlices)
    return _category_logmass(parent(columns), x)
end
function _broadcast_score(::Val{Dists.Categorical}, x, rows::Base.RowSlices)
    return _category_logmass(permutedims(parent(rows)), x)
end
function _category_logmass(p, x)
    categories = reshape(axes(p, 1), :, 1)
    selected = categories .== reshape(x, 1, :)
    return sum(log, sum(ifelse.(selected, p, zero(eltype(p))); dims=1))
end
function MB.logdensityof_impl(
    m::ParameterBatch{F},
    x::Union{StridedArray,BitArray},
) where {F}
    size(x) == size(m) || throw(DimensionMismatch("batch and observation sizes differ"))
    all(_host_column, m.parameters) || return _broadcast_score(Val(F), x, m.parameters...)
    T = float(promote_type(eltype(x), map(p -> eltype(eltype(p)), m.parameters)...))
    lp = zero(T)
    for i in eachindex(x, m.parameters...)
        lp += _batch_score(F, x[i], map(p -> p[i], m.parameters)...)
    end
    return lp
end
_host_column(::Array{T}) where {T} = eltype(T) <: Real
_host_column(::BitArray) = true
_host_column(x::Union{SubArray,Base.Slices}) = _host_column(parent(x))
_host_column(::AbstractFill{T}) where {T} = T <: Real
_host_column(x) = false
@inline _batch_score(f, x, p...) = MB.logdensityof_impl(f(p...), x)

# Parameter arrays may contain traced numbers that Distributions' constructors
# cannot store. Score the corresponding standard measure before scaling.
@inline function _batch_score(::typeof(Dists.Normal), x, μ, σ=one(μ))
    return MB.logdensityof(MB.StdNormal(), (x - μ) / σ) - log(σ)
end
@inline function _batch_score(::typeof(Dists.LogNormal), x, μ, σ=one(μ))
    lx = log(ifelse(x > 0, x, one(x)))
    lp = _batch_score(Dists.Normal, lx, μ, σ) - lx
    return ifelse(x > 0, lp, oftype(lp, -Inf))
end
@inline _batch_score(::typeof(Dists.Exponential), x, θ) =
    MB.logdensityof(MB.StdExponential(), x / θ) - log(θ)
@inline function _batch_score(::typeof(Dists.Bernoulli), x, p)
    success = isone(x)
    a = log(ifelse(success, p, one(p)))
    b = log1p(-ifelse(success, zero(p), p))
    lp = ifelse(success, a, b)
    return ifelse(isone(x) | iszero(x), lp, oftype(lp, -Inf))
end
@inline function _batch_score(::typeof(Dists.Binomial), x, n, p=0.5)
    valid = (x == floor(x)) & (x >= 0) & (x <= n)
    k = float(ifelse(valid, x, zero(x)))
    m = n - k
    lp =
        loggamma(n + one(k)) - loggamma(k + 1) - loggamma(m + 1) +
        k * log(ifelse(iszero(k) & iszero(p), one(p), p)) +
        m * log1p(-ifelse(iszero(m) & isone(p), zero(p), p))
    return ifelse(valid, lp, oftype(lp, -Inf))
end
@inline function _batch_score(::typeof(Dists.TDist), x, ν, μ=zero(ν), σ=one(μ))
    z = (x - μ) / σ
    h = (ν + 1) / 2
    norm = loggamma(h) - loggamma(ν / 2) - (log(ν) + log(oftype(ν / 2, π))) / 2
    scale = sqrt(ν)
    lo, hi = _tdist_scales(abs(z), scale)
    tail = log1p(abs2(lo / hi)) + 2 * (log(hi) - log(scale))
    return norm - log(σ) - h * tail
end
# Native min/max replay both sides of the comparison on a ReverseDiff tape.
_tdist_scales(a::Real, s::Real) = (min(a, s), max(a, s))
# Array tracers need complementary slopes at the tie.
function _tdist_scales(a, s)
    above = a > s
    return ifelse(above, s, a), ifelse(above, a, s)
end
# The public Poisson constructors accept an optional draw type. Store a
# concrete callable in the product so tracing the product can preserve it.
struct PoissonBatchFamily{F,R} end
function (::PoissonBatchFamily{F,R})(p) where {F,R}
    family = getproperty(Dists, F)
    return R === Nothing ? family(p) : family{R}(p)
end
@inline _batch_score(::PoissonBatchFamily{:PoissonLog}, x, η) = _poisson_logdensity(η, x)
@inline function _batch_score(::PoissonBatchFamily{:Poisson}, x, λ)
    valid = _poisson_support(x)
    k = _poisson_count(λ, ifelse(valid, x, zero(x)))
    positive = λ > 0
    lp = _poisson_lograte(log(ifelse(positive, λ, one(λ))), k)
    lp = ifelse(iszero(k), -λ, ifelse(positive, lp, oftype(lp, -Inf)))
    return ifelse(valid & (λ >= 0), lp, oftype(lp, -Inf))
end
@inline function _batch_score(::typeof(Dists.Categorical), x::Real, p)
    valid = (x == floor(x)) & (x >= 1) & (x <= length(p))
    lp = log(p[Int(ifelse(valid, x, one(x)))])
    return ifelse(valid, lp, oftype(lp, -Inf))
end
@inline function _batch_score(::typeof(Dists.Categorical), x, p)
    return log(sum(ifelse.(eachindex(p) .== x, p, zero(eltype(p)))))
end
MB.logdensity_def(m::ParameterBatch, x) = MB.logdensityof_impl(m, x)
_batch_reference(f) = MB.StdNormal()
_batch_reference(::typeof(Dists.Beta)) = MB.StdUniform()
_batch_reference(::PositiveFamily) = MB.StdExponential()
for f in (
    :from_vec,
    :to_vec,
    :vec_length,
    :optic_vec,
    :from_unconstrained_vec,
    :to_unconstrained_vec,
    :unconstrained_vec_length,
    :unconstrained_optic_vec,
)
    @eval Plaice.$f(m::ParameterBatch{F}) where {F} =
        Plaice.$f(MB.powermeasure(_batch_reference(F), size(m)))
end
_column(x::WrenCore.Indexed, dims) = x.data
_column(x::Number, dims) = Fill(x, dims)
function _parameter_batch(
    f::Union{typeof(Dists.Normal),typeof(Dists.LogNormal)},
    iters,
    args::Tuple{Any},
)
    μ = only(args)
    σ = one(eltype(_column(μ, size(iters))))
    return _parameter_batch(f, iters, (μ, σ))
end
function _parameter_batch(f, iters, args)
    dims = size(iters)
    columns = map(x -> _column(x, dims), args)
    all(x -> size(x) == dims, columns) ||
        throw(DimensionMismatch("batch parameter sizes differ"))
    return ParameterBatch(f, columns, dims)
end
const BatchArg = Union{Number,WrenCore.Indexed}
for f in (
    Dists.Normal,
    Dists.LogNormal,
    Dists.Exponential,
    Dists.Gamma,
    Dists.InverseGamma,
    Dists.Beta,
    Dists.Weibull,
    Dists.TDist,
    Dists.Bernoulli,
    Dists.BernoulliLogit,
    Dists.Binomial,
    Dists.BinomialLogit,
    Dists.NegativeBinomial,
)
    @eval function WrenCore.batched(
        iters,
        ::Val{$f},
        args::Vararg{BatchArg,N};
        _kwargs...,
    ) where {N}
        return _parameter_batch($f, iters, args)
    end
end
for (f, default) in ((:Poisson, 1.0), (:PoissonLog, 0.0))
    @eval function WrenCore.batched(
        iters,
        ::Val{Dists.$f},
        a::BatchArg=$default;
        _kwargs...,
    )
        return _parameter_batch(PoissonBatchFamily{$(QuoteNode(f)),Nothing}(), iters, (a,))
    end
    @eval function WrenCore.batched(
        iters,
        ::Val{Dists.$f{T}},
        a::BatchArg=$default;
        _kwargs...,
    ) where {T}
        return _parameter_batch(PoissonBatchFamily{$(QuoteNode(f)),T}(), iters, (a,))
    end
end
_category_columns(x::WrenCore.Indexed{1,1,<:AbstractVector{<:AbstractVector}}) = x.data
_category_columns(x::WrenCore.Indexed{1,2,<:AbstractMatrix}) = eachrow(x.data)
_category_columns(x::WrenCore.Indexed{2,2,<:AbstractMatrix}) = eachcol(x.data)
function WrenCore.batched(iters, ::Val{Dists.Categorical}, x::WrenCore.Indexed; _kwargs...)
    return ParameterBatch(Dists.Categorical, (_category_columns(x),), size(iters))
end
