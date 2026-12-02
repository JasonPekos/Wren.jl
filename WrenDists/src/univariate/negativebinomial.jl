"""
    NegativeBinomial(r, p)
    NegativeBinomial(r)
    NegativeBinomial()

Negative binomial distribution counting failures before `r` successes, with success
probability `p` (default 0.5). The shape `r` (default 1.0) may be any positive number.

**Customised batched implementations**: Yes
"""
struct NegativeBinomial{R<:Number,P<:Number} <: DiscreteUnivariateDist
    r::R
    p::P
end

NegativeBinomial(r::Number) = NegativeBinomial(r, one(r) / 2)
NegativeBinomial() = NegativeBinomial(1.0, 0.5)

_distribution_measure(d::NegativeBinomial) =
    MB.asmeasure(Dist.NegativeBinomial(d.r, d.p; check_args=false))
@inline insupport(::NegativeBinomial, x::Number) = isinteger(x) & (x >= zero(x))

@inline function _negative_binomial_score(x, r, p)
    if x isa Real && r isa Real && p isa Real
        return MB.logdensityof(_distribution_measure(NegativeBinomial(r, p)), x)
    end
    T = float(promote_type(typeof(x), typeof(r), typeof(p)))
    r, p = convert(T, r), convert(T, p)
    valid = isinteger(x) & (x >= 0)
    k = convert(T, ifelse(valid, x, zero(x)))
    tail = k * log1p(-ifelse(iszero(k), zero(p), p))
    lognorm = log(k + r) + _logbeta(r, k + one(k))
    lp = r * log(p) + tail - ifelse(iszero(k), zero(lognorm), lognorm)
    return ifelse(valid, lp, oftype(lp, -Inf))
end
DensityInterface.logdensityof(d::NegativeBinomial, x::Number) =
    _negative_binomial_score(x, d.r, d.p)
function _draw_family(rng, ::Type{F}, d::NegativeBinomial) where {F}
    if within_compile()
        # A unit-scale Gamma also gives the degenerate rate zero at p = 1.
        λ = _draw_family(rng, F, Gamma(d.r, one(d.p))) * ((one(d.p) - d.p) / d.p)
        return _draw_family(rng, F, Poisson{eltype(d)}(λ))
    end
    return convert(eltype(d), rand(rng, F, _distribution_measure(d)))
end

# --- Batched NegativeBinomial ---

struct BatchedNegativeBinomial{R<:AbstractArray,P<:AbstractArray} <:
       DiscreteBatchedUnivariate
    r::R
    p::P
end
Base.size(d::BatchedNegativeBinomial) = size(d.r)
Base.rand(rng::AbstractRNG, d::BatchedNegativeBinomial) =
    rand.(Ref(rng), NegativeBinomial.(d.r, d.p))
MB.asmeasure(d::BatchedNegativeBinomial) = _count_product(NegativeBinomial, d.r, d.p)
function DensityInterface.logdensityof(d::BatchedNegativeBinomial, x)
    r, p = d.r, d.p
    within_compile() && return sum(_negative_binomial_score.(x, r, p))
    T = float(promote_type(eltype(x), eltype(r), eltype(p)))
    s = zero(T)
    for i in eachindex(x, r, p)
        s += _negative_binomial_score(x[i], r[i], p[i])
    end
    return s
end
