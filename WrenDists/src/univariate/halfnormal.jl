"""
    HalfNormal(μ, σ)
    HalfNormal()

Normal distribution with mean `μ` (default 0.0) and standard deviation `σ` (default 1.0),
truncated to `[0, ∞)`.

The log normalising constant, including the log probability `log Φ(μ/σ)` that the
untruncated normal assigns to `[0, ∞)`, is computed on construction and stored in the
struct.

**Customised batched implementations**: Not yet (will fall back to a product of scalar
distributions)
"""
struct HalfNormal{M<:Number,S<:Number,L<:Number} <: PositiveUnivariateDist
    μ::M
    σ::S
    lognorm::L
    function HalfNormal(μ::Number, σ::Number)
        T = float(promote_type(typeof(μ), typeof(σ)))
        logmass = MB.logsmf(MB.StdNormal(), μ / σ)
        lognorm = log(σ) + convert(T, log2π) / 2 + logmass
        return new{typeof(μ),typeof(σ),typeof(lognorm)}(μ, σ, lognorm)
    end
end

HalfNormal() = HalfNormal(0.0, 1.0)

function _positive_conditional(parent, logmass)
    lo = zero(logmass)
    return MB.NormalizedMeasure(
        MB.TruncatedMeasure(parent, lo, oftype(lo, Inf), exp(logmass)),
        logmass,
    )
end
_distribution_measure(d::HalfNormal) = _positive_conditional(
    MB.asmeasure(Normal(d.μ, d.σ)),
    MB.logsmf(MB.StdNormal(), d.μ/d.σ),
)

@inline zval(d::HalfNormal, x::Number) = (x - d.μ) / d.σ

@inline function DensityInterface.logdensityof(d::HalfNormal, x::Number)
    value = MB.logdensity_def(MB.StdNormal(), zval(d, x)) - d.lognorm
    return select(x >= zero(x), () -> value, () -> oftype(value, -Inf))
end

#=
  Inverse-CDF draw through the upper tail: `P(X > x) = erfc((x - μ) / (σ√2)) / 2`, and
  the mass above zero is `erfc(-μ / (σ√2)) / 2`. Rounding can land the draw a hair below
  zero, so it is clamped there.

  Far into the tail the retained mass underflows and the draw is small next to `μ`.
  In that case solve directly for `s = x / (σ√2)`.
=#
@inline function _draw_family(rng, ::Type{F}, d::HalfNormal) where {F}
    a = -(d.μ / d.σ) * invsqrt2
    u = rand(rng, F, MB.StdUniform())
    tail = a > 0
    return select(
        tail,
        () -> d.σ * sqrt2 * _halfnormal_tail_offset(ifelse(tail, a, one(a)), log1p(-u)),
        () -> begin
            cutoff = sqrt2 * ifelse(tail, zero(a), a)
            q = MB.csmf(MB.StdNormal(), cutoff) * (1 - u)
            x = muladd(d.σ, MB.invcsmf(MB.StdNormal(), q), d.μ)
            max(x, zero(x))
        end,
    )
end

#=
  Solve `log(erfc(a + s) / erfc(a)) = logu` for `s ≥ 0`. Writing `erfc(t)` as
  `erfcx(t) * exp(-t²)` turns the left side into
  `-s * (2a + s) + log(erfcx(a + s) / erfcx(a))`, which has no cancellation however large
  `a` is. Dropping the `erfcx` ratio gives the starting point. The left side is concave in
  `s`, so Newton's method converges monotonically after its first step.
=#
function _halfnormal_tail_offset(a::Number, logu::Number)
    s = -logu / (a + sqrt(muladd(a, a, -logu)))
    erfcx_a = erfcx(a)
    for _ in 1:(within_compile() ? 6 : 50)
        t = a + s
        g = -s * (a + t) + log(erfcx(t) / erfcx_a) - logu
        step = g * erfcx(t) * sqrtπ / 2
        s = max(s + step, zero(s))
        !within_compile() && abs(step) <= eps(one(s)) * s && break
    end
    return s
end
