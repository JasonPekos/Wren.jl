"""
    HalfCauchy(μ, σ)
    HalfCauchy()

Cauchy distribution with location `μ` (default 0.0) and scale `σ` (default 1.0),
truncated to `[0, ∞)`.

The log normalising constant, including the log probability that the untruncated Cauchy
assigns to `[0, ∞)`, is computed on construction and stored in the struct.

**Customised batched implementations**: Not yet (will fall back to a product of scalar
distributions)
"""
struct HalfCauchy{M<:Number,S<:Number,L<:Number} <: PositiveUnivariateDist
    μ::M
    σ::S
    lognorm::L
    function HalfCauchy(μ::Number, σ::Number)
        lognorm = log(σ) + log(halfcauchy_angle(μ, σ))
        return new{typeof(μ),typeof(σ),typeof(lognorm)}(μ, σ, lognorm)
    end
end

HalfCauchy() = HalfCauchy(0.0, 1.0)
_distribution_measure(d::HalfCauchy) = _positive_conditional(
    MB.asmeasure(Cauchy(d.μ, d.σ)),
    log(halfcauchy_angle(d.μ, d.σ)) - logπ,
)

#=
  The untruncated Cauchy puts mass `(π/2 + atan(μ/σ)) / π` on `[0, ∞)`. The numerator is
  the angle of `(-μ/σ, 1)`, which `atan(y, x)` returns without the cancellation
  `π/2 + atan(μ/σ)` suffers when `μ/σ` is large and negative. The `π` cancels against
  the one in the Cauchy density.
=#
@inline halfcauchy_angle(μ, σ) = atan(one(μ / σ), -(μ / σ))

@inline zval(d::HalfCauchy, x::Number) = (x - d.μ) / d.σ

# The angle between the truncation point and π/2 is uniform.
@inline function _draw_family(rng, ::Type{F}, d::HalfCauchy) where {F}
    u = rand(rng, F, MB.StdUniform())
    t = (1 - u) * halfcauchy_angle(d.μ, d.σ)
    x = muladd(d.σ, cos(t) / sin(t), d.μ)
    return max(x, zero(x))
end

@inline function DensityInterface.logdensityof(d::HalfCauchy, x::Number)
    z = zval(d, x)
    value =
        MB.logdensityof(_unit_measure(Dist.Cauchy, rngtype(d)), z) -
        (d.lognorm - oftype(z, logπ))
    return select(x >= zero(x), () -> value, () -> oftype(value, -Inf))
end
