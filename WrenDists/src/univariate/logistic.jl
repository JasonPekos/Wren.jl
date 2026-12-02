"""
    Logistic(μ, θ)
    Logistic(μ)
    Logistic()

Logistic distribution with location `μ` (default 0.0) and scale `θ` (default 1.0).

**Customised batched implementations**: Not yet (will fall back to a product of scalar
distributions)
"""
struct Logistic{M<:Number,T<:Number} <: UnconstrainedUnivariateDist
    μ::M
    θ::T
end

Logistic(μ) = Logistic(μ, one(μ))
Logistic() = Logistic(0.0, 1.0)

_distribution_measure(d::Logistic) = MB.asmeasure(Dist.Logistic(d.μ, d.θ; check_args=false))

@inline DensityInterface.logdensityof(d::Logistic, x::Number) =
    _location_scale_logdensity(MB.StdLogistic(), d.μ, d.θ, x)

# Inverse CDF: the logit of a uniform draw follows Logistic(0, 1).
@inline function _draw_family(rng, ::Type{F}, d::Logistic) where {F}
    u = rand(rng, F)
    z = MB.invsmf(MB.StdLogistic(), ifelse(iszero(u), eps(F) / 2, u))
    return muladd(d.θ, z, d.μ)
end
