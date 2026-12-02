"""
    BernoulliLogit(logitp)
    BernoulliLogit()

Bernoulli distribution with success probability `logistic(logitp)` (default `logitp = 0.0`,
i.e. probability 0.5).

**Customised batched implementations**: Yes
"""
struct BernoulliLogit{P<:Number} <: DiscreteUnivariateDist
    logitp::P
end

BernoulliLogit() = BernoulliLogit(0.0)

Base.eltype(::Type{BernoulliLogit{P}}) where {P} = float(P)

_distribution_measure(d::BernoulliLogit) = MB.asmeasure(Dist.BernoulliLogit(d.logitp))

@inline function _bernoulli_logit_score(x, η)
    η = convert(float(promote_type(typeof(x), typeof(η))), η)
    if x isa Real && η isa Real
        return MB.logdensityof(MB.asmeasure(BernoulliLogit(η)), x)
    end
    lp = -log1pexp(ifelse(isone(x), -η, η))
    return ifelse(isone(x) | iszero(x), lp, oftype(lp, -Inf))
end
DensityInterface.logdensityof(d::BernoulliLogit, x::Number) =
    _bernoulli_logit_score(x, d.logitp)
_draw_family(rng, ::Type{F}, d::BernoulliLogit) where {F} =
    _draw_family(rng, F, Bernoulli(logistic(d.logitp)))

# --- Batched BernoulliLogit ---

struct BatchedBernoulliLogit{P<:AbstractArray} <: DiscreteBatchedUnivariate
    logitp::P
end
Base.size(d::BatchedBernoulliLogit) = size(d.logitp)
function Base.rand(rng::AbstractRNG, d::BatchedBernoulliLogit)
    return rand(rng, BatchedBernoulli(logistic.(d.logitp)))
end
MB.asmeasure(d::BatchedBernoulliLogit) = _count_product(BernoulliLogit, d.logitp)
function DensityInterface.logdensityof(d::BatchedBernoulliLogit, x)
    η = d.logitp
    within_compile() && return sum(_bernoulli_logit_score.(x, η))
    T = float(promote_type(eltype(x), eltype(η)))
    s = zero(T)
    valid = true
    for i in eachindex(x, η)
        ηi = convert(T, η[i])
        xi = x[i]
        valid &= iszero(xi) | isone(xi)
        s -= isone(xi) ? log1pexp(-ηi) : log1pexp(ηi)
    end
    return valid ? s : convert(T, -Inf)
end
