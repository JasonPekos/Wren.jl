"""
    Laplace(μ, b)
    Laplace(μ)
    Laplace()

Laplace distribution with location `μ` (default 0.0) and scale `b` (default 1.0).

**Customised batched implementations**: Not yet (will fall back to a product of scalar
distributions)
"""
struct Laplace{M<:Number,B<:Number} <: UnconstrainedUnivariateDist
    μ::M
    b::B
end

Laplace(μ) = Laplace(μ, one(μ))
Laplace() = Laplace(0.0, 1.0)

_distribution_measure(d::Laplace) = MB.asmeasure(Dist.Laplace(d.μ, d.b; check_args=false))

@inline DensityInterface.logdensityof(d::Laplace, x::Number) =
    _location_scale_logdensity(_unit_measure(Dist.Laplace, rngtype(d)), d.μ, d.b, x)

@inline function _draw_family(rng, ::Type{F}, d::Laplace) where {F}
    u, v = rand(rng, F), rand(rng, F)
    z = MB.invsmf(MB.StdExponential(), u) - MB.invsmf(MB.StdExponential(), v)
    return muladd(d.b, z, d.μ)
end
