using Random: AbstractRNG, default_rng
using SpecialFunctions: erfcx

# Wren's default sampling precision comes from the parameters. An explicitly
# supplied MeasureBase generative context keeps its own precision and device.
struct SampleMeasure{T,M} <: MB.AbstractMeasure
    measure::M
end
_with_sample_type(m, ::Type{T}) where {T} = SampleMeasure{T,typeof(m)}(m)
_with_sample_type(m::SampleMeasure{T}, ::Type{T}) where {T} = m
_wren_measure(d::Dist.Distribution) =
    _with_sample_type(MB.asmeasure(d), float(Dist.partype(d)))
WrenCore._dealias(m::SampleMeasure{T}) where {T} =
    _with_sample_type(WrenCore._dealias(m.measure), T)

Base.eltype(::Type{<:SampleMeasure{T}}) where {T} = T
Base.eltype(::Type{<:SampleMeasure{T,<:MB.AsMeasure{<:Dist.Dirichlet}}}) where {T} =
    Vector{T}
Base.eltype(::Type{<:CountDraw{T}}) where {T} = T
Base.eltype(::Type{<:CountDraw{T,<:MB.AsMeasure{<:Dist.Multinomial}}}) where {T} = Vector{T}
Base.eltype(::Type{<:FlatPrior{T}}) where {T} = T
Base.size(m::Union{SampleMeasure,CountDraw,CanonicalCount,FlatPrior}) = MB.mspace_elsize(m)

MB.proxy(m::SampleMeasure) = m.measure
MB.@useproxy SampleMeasure
MB.logdensityof_impl(m::SampleMeasure, x) = MB.logdensityof(m.measure, x)
@inline function MB.logdensityof_impl(
    m::SampleMeasure{T,<:MB.AsMeasure{<:Dist.TDist}},
    x::Number,
) where {T}
    return _batch_score(Dists.TDist, x, Dist.dof(Dist.Distribution(m.measure)))
end
@inline function MB.logdensityof_impl(
    m::SampleMeasure{T,<:MB.AsMeasure{<:Dist.AffineDistribution{<:Any,<:Any,<:Dist.TDist}}},
    x::Number,
) where {T}
    μ, σ, d = Dist.params(Dist.Distribution(m.measure))
    return _batch_score(Dists.TDist, x, Dist.dof(d), μ, σ)
end
MB.batched_logdensityof_impl(m::SampleMeasure, x) =
    MB.batched_logdensityof_impl(m.measure, x)
MB.mspace_elsize(m::SampleMeasure) = MB.mspace_elsize(m.measure)
MB.mspace_flatsize(m::SampleMeasure) = MB.mspace_flatsize(m.measure)
MB.mspace_ndims(::Type{SampleMeasure{T,M}}) where {T,M} = MB.mspace_ndims(M)
MB.mspace_flatsize(::Type{SampleMeasure{T,M}}) where {T,M} = MB.mspace_flatsize(M)
MB.preferred_stdmeasure(::Type{SampleMeasure{T,M}}) where {T,M} = MB.preferred_stdmeasure(M)
MB.transport_to_std(::Type{S}, m::SampleMeasure, x) where {S<:MB.StdMeasure} =
    MB.transport_to_std(S, m.measure, x)
MB.transport_from_std(::Type{S}, m::SampleMeasure, x) where {S<:MB.StdMeasure} =
    MB.transport_from_std(S, m.measure, x)
MB.rand_impl(ctx::MB.GenContext, m::SampleMeasure) = rand(ctx, m.measure)
MB.batched_rand_impl(ctx::MB.GenContext, m::SampleMeasure, dims::MB.SizeLike) =
    MB.batched_rand_impl(ctx, m.measure, dims)
MB.normalize(m::SampleMeasure{T}) where {T} = _with_sample_type(MB.normalize(m.measure), T)
MB.half(m::SampleMeasure{T}) where {T} = _with_sample_type(MB.half(m.measure), T)
Base.truncate(m::SampleMeasure{T}, interval::MB.AbstractInterval) where {T} =
    _with_sample_type(truncate(m.measure, interval), T)
Dist.Distribution(m::SampleMeasure) = Dist.Distribution(m.measure)

for f in (
    :from_vec,
    :to_vec,
    :from_unconstrained_vec,
    :to_unconstrained_vec,
    :vec_length,
    :unconstrained_vec_length,
    :optic_vec,
    :unconstrained_optic_vec,
    :scalar_to_scalar_bijector,
)
    @eval Plaice.$f(m::SampleMeasure) = Plaice.$f(m.measure)
end
Plaice.has_constant_vec_bijector(::Type{SampleMeasure{T,M}}) where {T,M} =
    Plaice.has_constant_vec_bijector(M)

WrenCore.iid(m::SampleMeasure, ::Tuple{}) = m
WrenCore.iid(m::SampleMeasure{T}, dims::Dims) where {T} =
    _with_sample_type(WrenCore.iid(m.measure, dims), T)
const StudentMeasure = Union{
    MB.AsMeasure{<:Dist.TDist},
    MB.AsMeasure{<:Dist.AffineDistribution{<:Any,<:Any,<:Dist.TDist}},
}
MB.batched_logdensityof_impl(m::SampleMeasure{T,<:StudentMeasure}, xs) where {T} =
    Base.broadcasted(x -> MB.logdensityof_impl(m, x), xs)
WrenCore.iid(m::SampleMeasure{T,<:StudentMeasure}, ::Tuple{}) where {T} = m
function WrenCore.iid(m::SampleMeasure{T,<:StudentMeasure}, dims::Dims) where {T}
    return _with_sample_type(MB.powermeasure(m, dims), T)
end
function WrenCore.independent(ms::AbstractArray{<:SampleMeasure{T}}) where {T}
    return _with_sample_type(MB.productmeasure(map(MB.proxy, ms)), T)
end

# An AD parameter carries a tangent. Draw independent noise from the
# underlying floating-point type, then transform it with the parameters.
_noise_type(::Type{T}) where {T<:AbstractFloat} = T
_noise_type(::Type{T}) where {T} = typeof(eps(T))
Base.rand(rng::AbstractRNG, m::SampleMeasure{T}) where {T} =
    _draw(rng, _noise_type(T), m.measure)
_draw(rng, T, m) = rand(rng, T, m)
_draw(rng, T, m::MB.AsMeasure{<:Dist.Normal}) =
    MB.transport_from_std(MB.StdNormal, m, randn(rng, T))
_draw(rng, T, m::MB.AsMeasure{<:Dist.LogNormal}) =
    MB.transport_from_std(MB.StdNormal, m, randn(rng, T))
Dists._unit_gamma_quantile(α, p) =
    MB.invsmf(MB.asmeasure(Dist.Gamma(α, one(α); check_args=false)), p)
function _draw(rng, T, m::MB.AsMeasure{<:Dist.Gamma})
    α, θ = Dist.params(Dist.Distribution(m))
    return θ * Dists._unit_gamma_quantile(α, rand(rng, T))
end
function _draw(rng, T, m::MB.PowerMeasure{<:SampleMeasure{<:Any,<:StudentMeasure}})
    d = MB.pwr_base(m)
    return map(_ -> rand(rng, d), CartesianIndices(map(Int, MB.pwr_size(m))))
end
function _normal_power_draw(rng, ::Type{T}, m) where {T}
    μ, σ = Dist.params(Dist.Distribution(MB.pwr_base(m)))
    return μ .+ σ .* randn(rng, T, map(Int, MB.pwr_size(m)))
end
_draw(rng, ::Type{T}, m::MB.PowerMeasure{<:MB.AsMeasure{<:Dist.Normal}}) where {T} =
    _normal_power_draw(rng, T, m)
_draw(rng, ::Type{T}, m::MB.PowerMeasure{<:MB.AsMeasure{<:Dist.LogNormal}}) where {T} =
    exp.(_normal_power_draw(rng, T, m))
function _standard_t_draw(rng, ::Type{T}, ν) where {T}
    z = randn(rng, T)
    h = ν / 2
    chi = Dists._unit_gamma_quantile(h, rand(rng, T))
    return z / sqrt(chi / h)
end
_draw(rng, ::Type{T}, m::MB.AsMeasure{<:Dist.TDist}) where {T} =
    _standard_t_draw(rng, T, Dist.dof(Dist.Distribution(m)))
function _draw(
    rng,
    ::Type{T},
    m::MB.AsMeasure{<:Dist.AffineDistribution{<:Any,<:Any,<:Dist.TDist}},
) where {T}
    μ, σ, d = Dist.params(Dist.Distribution(m))
    return muladd(σ, _standard_t_draw(rng, T, Dist.dof(d)), μ)
end
function _draw(rng, ::Type{T}, m::MB.AsMeasure{<:Dist.Laplace}) where {T}
    u, v = rand(rng, T), rand(rng, T)
    μ, b = Dist.params(Dist.Distribution(m))
    return muladd(b, log1p(-v) - log1p(-u), μ)
end
function _draw(rng, T, m::MB.AsMeasure{<:Dist.Logistic})
    u = rand(rng, T)
    return MB.transport_from_std(MB.StdUniform, m, ifelse(iszero(u), eps(T) / 2, u))
end

const LowerTruncatedNormal =
    MB.NormalizedMeasure{<:MB.TruncatedMeasure{<:MB.AsMeasure{<:Dist.Normal}}}
function _halfnormal(μ, σ)
    normal = Dists.Normal(μ, σ)
    parent = normal isa SampleMeasure ? normal.measure : normal
    # This one-sided probability depends only on the finite endpoint.
    # Differentiating a location/scale transform at +Inf gives 0 * Inf.
    logmass = MB.logsmf(MB.StdNormal(), μ / σ)
    lower = zero(logmass)
    truncated = MB.TruncatedMeasure(parent, lower, oftype(lower, Inf), exp(logmass))
    return _with_sample_type(MB.NormalizedMeasure(truncated, logmass), typeof(logmass))
end
function _draw(rng, ::Type{T}, m::LowerTruncatedNormal) where {T}
    truncation = MB.basemeasure(m)
    μ, σ = Dist.params(Dist.Distribution(truncation.parent))
    a = (truncation.lo - μ) / σ
    (a >= 8 && truncation.hi == Inf) || return rand(rng, T, m)

    # Solve for the distance above the cutoff. Subtracting the large location
    # from a tail quantile would erase the conditional draw. The scaled
    # complementary error function gives its log survival without cancellation.
    logu = log1p(-rand(rng, T))
    δ = -logu / (a/2 + hypot(a/2, sqrt(-logu/2)))
    invroot2 = inv(sqrt(oftype(a, 2)))
    ex = erfcx(a * invroot2)
    for _ in 1:4
        ey = erfcx((a + δ) * invroot2)
        residual = -δ * (a + δ / 2) + log(ey / ex) - logu
        δ += residual * ey * sqrt(oftype(a, π / 2))
    end
    return muladd(σ, δ, truncation.lo)
end

Base.rand(rng::AbstractRNG, m::FlatPrior) = _initial_flat(rng, m)
Base.rand(rng::AbstractRNG, m::FlatPrior, dims::Dims) = _initial_flat(rng, m, dims)
Base.rand(rng::AbstractRNG, m::MB.PowerMeasure{<:FlatPrior}) =
    _initial_flat(rng, MB.pwr_base(m), map(Int, MB.pwr_size(m)))
Base.rand(m::MB.PowerMeasure{<:FlatPrior}) = rand(default_rng(), m)
function Base.rand(rng::AbstractRNG, m::FactorNormal)
    T = _noise_type(float(promote_type(eltype(m.μ), eltype(m.scale))))
    return m.μ + m.scale * randn(rng, T, length(m.μ))
end

function Base.rand(rng::AbstractRNG, m::ParameterBatch{F}) where {F}
    return map((p...) -> rand(rng, F(p...)), m.parameters...)
end
function Base.rand(rng::AbstractRNG, m::ParameterBatch{Dists.Normal})
    μ, σ = m.parameters
    T = _noise_type(float(promote_type(eltype(μ), eltype(σ))))
    z = T.(randn(rng, size(m)))
    return z .* σ .+ μ
end
function Base.rand(rng::AbstractRNG, m::ParameterBatch{Dists.LogNormal})
    μ, σ = m.parameters
    T = _noise_type(float(promote_type(eltype(μ), eltype(σ))))
    z = randn(rng, T, size(m))
    return exp.(z .* σ .+ μ)
end
function Base.rand(rng::AbstractRNG, m::ParameterBatch{Dists.Exponential})
    θ = only(m.parameters)
    T = _noise_type(float(eltype(θ)))
    return .-log.(rand(rng, T, size(m))) .* θ
end

const NamedSample =
    Union{SampleMeasure,FlatPrior,FactorNormal,CountDraw,CanonicalCount,ParameterBatch}
Base.rand(m::NamedSample) = rand(default_rng(), m)
Base.rand(rng::AbstractRNG, m::NamedSample, dims::Dims) =
    map(_ -> rand(rng, m), CartesianIndices(dims))
Base.rand(rng::AbstractRNG, m::NamedSample, n::Integer, ns::Integer...) =
    rand(rng, m, map(Int, (n, ns...)))
Base.rand(m::NamedSample, dims::Dims) = rand(default_rng(), m, dims)
Base.rand(m::NamedSample, n::Integer, ns::Integer...) = rand(default_rng(), m, n, ns...)
