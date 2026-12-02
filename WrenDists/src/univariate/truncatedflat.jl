"""
    TruncatedFlat(lower, upper)

Flat distribution on the finite interval `[lower, upper]`, i.e. a log-density of zero inside
the bounds and `-Inf` outside. If `lower >= upper`, the log-density is `-Inf` everywhere
(rather than an error).

No normalising constant is added, so unlike `Uniform(lower, upper)`, the log-density does
not depend on the bounds.

This is like a Stan `real<lower=lower, upper=upper>` parameter without a prior.

Both bounds must be finite. For a flat distribution on `[0, ∞)`, use
[`PositiveFlat`](@ref).

**Customised batched implementations**: Not yet (will fall back to a product of scalar
distributions)
"""
struct TruncatedFlat{L<:Number,U<:Number} <: UnivariateDist
    lower::L
    upper::U
end

function MB.asmeasure(d::TruncatedFlat)
    lo, hi = promote(d.lower, d.upper)
    valid = lo < hi
    return MB.Lebesgue(MB.Interval(ifelse(valid, lo, one(lo)), ifelse(valid, hi, zero(hi))))
end

@inline Base.rand(rng::AbstractRNG, d::TruncatedFlat) = rand(rng, Uniform(d.lower, d.upper))
