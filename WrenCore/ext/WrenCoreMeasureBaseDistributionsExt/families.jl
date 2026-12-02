import Distributions as Dist
import MeasureBase as MB
import Plaice
using LinearAlgebra: Diagonal, LowerTriangular, UniformScaling, diag
using Random: AbstractRNG, randn
using WrenCore: Dists

Dists.Dirichlet(α) = _wren_measure(Dist.Dirichlet(α; check_args=false))
include("location_scale.jl")

# With nonzero location the positive half is a conditional law.
_positive_part(m, z) = MB.normalize(truncate(m, MB.Interval(z, oftype(float(z), Inf))))
Dists.HalfNormal(μ, σ) = _halfnormal(μ, σ)
Dists.HalfCauchy(μ, σ) = _positive_part(Dists.Cauchy(μ, σ), zero(μ))
Dists.HalfNormal() = MB.half(Dists.Normal())
Dists.HalfCauchy() = MB.half(Dists.Cauchy())
Dists.HalfTDist(ν) = MB.half(Dists.TDist(ν))
Dists.HalfTDist(ν, μ, σ=one(μ)) = _positive_part(Dists.TDist(ν, μ, σ), zero(μ))

# Wren represents count-valued latent variables in the model's floating precision.
struct CountDraw{T,M} <: MB.AbstractMeasure
    measure::M
end
_counts(::Type{T}, d) where {T} = (m=MB.asmeasure(d); CountDraw{T,typeof(m)}(m))
MB.proxy(d::CountDraw) = d.measure
MB.@useproxy CountDraw
@inline MB.logdensityof_impl(d::CountDraw, x) = MB.logdensityof_impl(d.measure, x)
MB.mspace_ndims(::Type{CountDraw{T,M}}) where {T,M} = MB.mspace_ndims(M)
MB.mspace_flatsize(::Type{CountDraw{T,M}}) where {T,M} = MB.mspace_flatsize(M)
MB.mspace_flatsize(d::CountDraw) = MB.mspace_flatsize(d.measure)
MB.mspace_elsize(d::CountDraw) = MB.mspace_elsize(d.measure)
MB.rand_impl(ctx::MB.GenContext, d::CountDraw{T}) where {T} = T.(rand(ctx, d.measure))
for f in (
    :from_vec,
    :to_vec,
    :vec_length,
    :optic_vec,
    :from_unconstrained_vec,
    :to_unconstrained_vec,
    :unconstrained_vec_length,
    :unconstrained_optic_vec,
    :scalar_to_scalar_bijector,
)
    @eval Plaice.$f(m::CountDraw) = Plaice.$f(m.measure)
end
Dists.Bernoulli(p::Real=0.5) =
    _counts(float(typeof(p)), Dist.Bernoulli(p; check_args=false))
Dists.Binomial(n::Integer=1, p::Real=0.5) =
    _counts(float(typeof(p)), Dist.Binomial(n, p; check_args=false))
function _binomial_draw(ctx, n, p)
    k = 0
    for _ in 1:n
        k += rand(ctx, MB.StdUniform()) < p
    end
    return k
end
function MB.rand_impl(
    ctx::MB.GenContext,
    m::CountDraw{T,<:MB.AsMeasure{<:Dist.Binomial}},
) where {T}
    n, p = Dist.params(Dist.Distribution(m.measure))
    return T(_binomial_draw(ctx, n, p))
end
Dists.Geometric(p::Real=0.5) =
    _counts(float(typeof(p)), Dist.Geometric(p; check_args=false))
Dists.NegativeBinomial(r::Real=1.0, p::Real=one(r)/2) = _counts(
    float(promote_type(typeof(r), typeof(p))),
    Dist.NegativeBinomial(r, p; check_args=false),
)
Dists.Bernoulli(p::Number) = ParameterMeasure(Dists.Bernoulli, (p,))
Dists.Geometric(p::Number) = ParameterMeasure(Dists.Geometric, (p,))
Dists.Binomial(n::Number, p::Number) = ParameterMeasure(Dists.Binomial, (n, p))
Dists.NegativeBinomial(r::Number, p::Number=one(r)/2) =
    ParameterMeasure(Dists.NegativeBinomial, (r, p))
Dists.Categorical(p) = _counts(float(eltype(p)), Dist.Categorical(p; check_args=false))
@inline function MB.logdensityof_impl(
    d::CountDraw{T,<:MB.AsMeasure{<:Dist.Categorical}},
    x::Real,
) where {T}
    p = Dist.probs(Dist.Distribution(d.measure))
    mass = zero(float(promote_type(eltype(p), typeof(x))))
    for (i, prob) in enumerate(p)
        mass += ifelse(i == x, prob, zero(prob))
    end
    return log(mass)
end
Dists.Multinomial(n, p) =
    _counts(float(eltype(p)), Dist.Multinomial(n, p; check_args=false))
Dists.Poisson{T}(λ=1.0) where {T} = _counts(T, Dist.Poisson(λ; check_args=false))
Dists.Poisson(λ=1.0) = Dists.Poisson{float(typeof(λ))}(λ)
_invalid_count(::Type{T}) where {T<:Integer} = T(clamp(-10_000, typemin(T), typemax(T)))
_invalid_count(::Type{T}) where {T} = T(NaN)
_convert_count(::Type{T}, k) where {T} = T(k)
_convert_count(::Type{T}, k) where {T<:Integer} = T(min(k, typemax(T)))
function MB.rand_impl(
    ctx::MB.GenContext,
    d::CountDraw{T,<:MB.AsMeasure{<:Dist.Poisson}},
) where {T}
    λ = Dist.rate(Dist.Distribution(d.measure))
    # The sampler's count must fit in Int before conversion to Wren's sample type.
    if !(0 <= λ && λ + 20sqrt(λ) + 60 < typemax(Int))
        return _invalid_count(T)
    end
    return _convert_count(T, rand(ctx, d.measure))
end

include("canonical_counts.jl")

# The density of an improper prior and Wren's finite starting-point law are distinct.
struct FlatPrior{T,Positive,M} <: MB.AbstractMeasure
    measure::M
end
function _flat(::Type{T}, ::Val{P}) where {T,P}
    m = P ? MB.Lebesgue(MB.Interval(zero(T), T(Inf))) : MB.Lebesgue()
    return FlatPrior{T,P,typeof(m)}(m)
end
Dists.Flat{T}() where {T} = _flat(T, Val(false))
Dists.Flat() = Dists.Flat{Float64}()
Dists.PositiveFlat{T}() where {T} = _flat(T, Val(true))
Dists.PositiveFlat() = Dists.PositiveFlat{Float64}()
function Dists.TruncatedFlat(a, b)
    lo, hi = promote(float(a), float(b))
    valid = lo < hi
    bounds = MB.Interval(ifelse(valid, lo, one(lo)), ifelse(valid, hi, zero(hi)))
    return _with_sample_type(MB.Lebesgue(bounds), typeof(lo))
end
MB.proxy(m::FlatPrior) = m.measure
MB.@useproxy FlatPrior
MB.logdensityof_impl(m::FlatPrior, x) = MB.logdensityof(m.measure, x)
MB.mspace_elsize(::FlatPrior) = ()
MB.mspace_flatsize(::FlatPrior) = ()
MB.mspace_flatsize(::Type{<:FlatPrior}) = ()
Plaice.scalar_to_scalar_bijector(::FlatPrior{T,false}) where {T} = Plaice.TypedIdentity()
Plaice.scalar_to_scalar_bijector(::FlatPrior{T,true}) where {T} = Plaice.Log(zero(T), 1)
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
    @eval Plaice.$f(m::FlatPrior) = Plaice.$f(m.measure)
end
function _initial_flat(rng, ::FlatPrior{T,P}, dims...) where {T,P}
    u = 4 .* rand(rng, T, dims...) .- 2
    return P ? exp.(u) : u
end
function WrenCore.get_latent(
    source::WrenCore.FromPrior,
    ::WrenCore.VarName,
    m::FlatPrior,
    ::Val,
)
    return WrenCore.TransformedValue(_initial_flat(source.rng, m), WrenCore.AsOriginal())
end
function WrenCore.get_latent(
    source::WrenCore.FromPrior,
    ::WrenCore.VarName,
    m::MB.PowerMeasure{<:FlatPrior},
    ::Val,
)
    x = _initial_flat(source.rng, MB.pwr_base(m), map(length, MB.pwr_axes(m)))
    return WrenCore.TransformedValue(x, WrenCore.AsOriginal())
end

# Accept a supplied scale factor without constructing and factoring its covariance.
struct FactorNormal{V,L} <: MB.AbstractMeasure
    μ::V
    scale::L
end
Dists.MvNormalScale(μ::AbstractVector, L::UniformScaling) = FactorNormal(μ, L)
function Dists.MvNormalScale(μ::AbstractVector, L::Diagonal)
    length(L.diag) == length(μ) || throw(
        DimensionMismatch(
            "scale factor must have $(length(μ)) diagonal entries, got $(length(L.diag))",
        ),
    )
    return FactorNormal(μ, L)
end
function Dists.MvNormalScale(μ::AbstractVector, L::AbstractMatrix)
    size(L) == (length(μ), length(μ)) || throw(
        DimensionMismatch(
            "scale factor must have size ($(length(μ)), $(length(μ))), got $(size(L))",
        ),
    )
    return FactorNormal(μ, LowerTriangular(L))
end
Base.size(d::FactorNormal) = size(d.μ)
MB.mspace_flatsize(d::FactorNormal) = size(d.μ)
MB.mspace_ndims(::Type{<:FactorNormal}) = 1
MB.mspace_elsize(d::FactorNormal) = size(d.μ)
MB.getdof(d::FactorNormal) = length(d.μ)
MB.massof(::FactorNormal) = 1
MB.basemeasure(d::FactorNormal) = MB.Lebesgue()^length(d.μ)
MB.insupportof(d::FactorNormal, x) = size(x) == size(d.μ)
_logdetscale(L, n) = sum(log, diag(L); init=zero(float(eltype(L))))
_logdetscale(L::UniformScaling, n) = n * log(L.λ)
_standardize(L, x, μ) = L \ (x - μ)
_standardize(L::UniformScaling, x, μ) = (x .- μ) ./ L.λ
_standardize(L::Diagonal, x, μ) = (x .- μ) ./ L.diag
@inline MB.logdensityof(d::FactorNormal, x::AbstractVector) = MB.logdensityof_impl(d, x)
function MB.logdensityof_impl(d::FactorNormal, x::AbstractVector)
    size(x) == size(d) ||
        throw(DimensionMismatch("expected size $(size(d)), got $(size(x))"))
    z = _standardize(d.scale, x, d.μ)
    return MB.logdensityof(MB.StdNormal()^length(z), z) - _logdetscale(d.scale, length(z))
end
MB.logdensity_def(d::FactorNormal, x) = MB.logdensityof_impl(d, x)
MB.rand_impl(ctx::MB.GenContext, d::FactorNormal) =
    d.μ + d.scale * rand(ctx, MB.StdNormal()^length(d.μ))
for f in (:from_vec, :to_vec, :from_unconstrained_vec, :to_unconstrained_vec)
    @eval Plaice.$f(::FactorNormal) = Plaice.TypedIdentity()
end
Plaice.vec_length(d::FactorNormal) = length(d.μ)
Plaice.unconstrained_vec_length(d::FactorNormal) = length(d.μ)
Plaice.optic_vec(d::FactorNormal) = Plaice.optic_vec(MB.StdNormal()^length(d.μ))
Plaice.unconstrained_optic_vec(d::FactorNormal) = Plaice.optic_vec(d)
