"""
    BinomialLogit(n, logitp)
    BinomialLogit(n)
    BinomialLogit()

Binomial distribution for `n` (default 1) trials with success probability
`logistic(logitp)` (default `logitp = 0.0`, i.e. probability 0.5).

**Customised batched implementations**: Yes
"""
struct BinomialLogit{N<:Integer,P<:Number} <: DiscreteUnivariateDist
    n::N
    logitp::P
end

BinomialLogit(n::Integer) = BinomialLogit(n, 0.0)
BinomialLogit() = BinomialLogit(1, 0.0)

Base.eltype(::Type{BinomialLogit{N,P}}) where {N,P} = float(P)

MB.asmeasure(d::BinomialLogit) = _family_logmeasure(d)
@inline insupport(d::BinomialLogit, x::Number) = _binomial_support(d.n, x)

# Evaluate the two Bernoulli log probabilities on the logit scale. Converting
# a large logit to a Binomial probability can round a finite tail to zero.
@inline function _binomial_logit_mass(n, k, η)
    m = n - k
    a = ifelse(iszero(k) & isinf(η), zero(η), -η)
    b = ifelse(iszero(m) & isinf(η), zero(η), η)
    return _count_logchoose(n, k) - k * log1pexp(a) - m * log1pexp(b)
end
@inline function _binomial_logit_mass(n, k, η::AbstractFloat)
    positive = η >= 0
    a = ifelse(positive, -η, η)
    c = ifelse(positive, n - k, k)
    return _count_logchoose(n, k) + c * ifelse(iszero(c) & isinf(a), zero(a), a) -
           n * log1pexp(a)
end
@inline function _binomial_logit_score(x, n, η)
    T = float(promote_type(typeof(x), typeof(n), typeof(η)))
    valid = _binomial_support(n, x)
    k = convert(T, ifelse(valid, x, zero(x)))
    lp = _binomial_logit_mass(convert(T, n), k, convert(T, ifelse(valid, η, zero(η))))
    return ifelse(valid, lp, oftype(lp, -Inf))
end
DensityInterface.logdensityof(d::BinomialLogit, x::Number) =
    _binomial_logit_score(x, d.n, d.logitp)
_draw_family(rng, ::Type{F}, d::BinomialLogit) where {F} =
    _draw_family(rng, F, Binomial(d.n, logistic(d.logitp)))

# --- Batched BinomialLogit ---

struct BatchedBinomialLogit{N<:AbstractArray,P<:AbstractArray} <: DiscreteBatchedUnivariate
    n::N
    logitp::P
end
Base.size(d::BatchedBinomialLogit) = size(d.logitp)
function Base.rand(rng::AbstractRNG, d::BatchedBinomialLogit)
    return rand.(Ref(rng), BinomialLogit.(d.n, d.logitp))
end
MB.asmeasure(d::BatchedBinomialLogit) = _count_product(BinomialLogit, d.n, d.logitp)
function DensityInterface.logdensityof(d::BatchedBinomialLogit, x)
    n, η = d.n, d.logitp
    T = float(promote_type(eltype(x), eltype(n), eltype(η)))
    if within_compile()
        # Mask each input array before the broadcast so a NaN count has zero logit gradient.
        valid = _binomial_support.(n, x)
        k = @. ifelse(valid, x, zero(x))
        safe_η = @. ifelse(valid, η, zero(η))
        lp = _binomial_logit_mass.(T.(n), T.(k), T.(safe_η))
        return sum(@. ifelse(valid, lp, oftype(lp, -Inf)))
    end
    s = zero(T)
    valid = true
    for i in eachindex(x, n, η)
        supported = _binomial_support(n[i], x[i])
        valid &= supported
        k = convert(T, ifelse(supported, x[i], zero(x[i])))
        s += _binomial_logit_mass(convert(T, n[i]), k, convert(T, η[i]))
    end
    return ifelse(valid, s, oftype(s, -Inf))
end
