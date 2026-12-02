"""
    Cauchy(μ, σ)
    Cauchy(μ)
    Cauchy()

Cauchy distribution with location `μ` (default 0.0) and scale `σ` (default 1.0).

**Customised batched implementations**: Not yet (will fall back to a product of scalar
distributions)
"""
struct Cauchy{M<:Number,S<:Number} <: UnconstrainedUnivariateDist
    μ::M
    σ::S
end

Cauchy(μ) = Cauchy(μ, one(μ))
Cauchy() = Cauchy(0.0, 1.0)

_distribution_measure(d::Cauchy) = MB.asmeasure(Dist.Cauchy(d.μ, d.σ; check_args=false))

@inline DensityInterface.logdensityof(d::Cauchy, x::Number) =
    _location_scale_logdensity(_unit_measure(Dist.Cauchy, rngtype(d)), d.μ, d.σ, x)

@inline function _draw_family(rng, ::Type{F}, d::Cauchy) where {F}
    return muladd(d.σ, rand(rng, F, _unit_measure(Dist.Cauchy, F)), d.μ)
end
