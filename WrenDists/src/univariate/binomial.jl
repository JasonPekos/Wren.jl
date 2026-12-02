"""
    Binomial(n, p)
    Binomial(n)
    Binomial()

Binomial distribution for `n` (default 1) trials with success probability `p` (default 0.5).

**Customised batched implementations**: Yes
"""
struct Binomial{N<:Integer,P<:Number} <: DiscreteUnivariateDist
    n::N
    p::P
end

Binomial(n::Integer) = Binomial(n, 0.5)
Binomial() = Binomial(1, 0.5)

Base.eltype(::Type{Binomial{N,P}}) where {N,P} = float(P)

_distribution_measure(d::Binomial) = MB.asmeasure(Dist.Binomial(d.n, d.p; check_args=false))
@inline _binomial_support(n, x) = isinteger(x) & (0 <= x) & (x <= n)
@inline insupport(d::Binomial, x::Number) = _binomial_support(d.n, x)

# On a device loggamma(1f0) and loggamma(2f0) can differ from zero.
# At either endpoint the coefficient is one. Its slope is the derivative
# of the same continuous extension used for floating trial columns.
@inline function _count_logchoose(n, k)
    m = n - k
    return select(
        iszero(k) | iszero(m),
        () -> ifelse(iszero(k), k, m) * (digamma(n + 1) - digamma(one(n))),
        () -> loggamma(n + 1) - loggamma(k + 1) - loggamma(m + 1),
    )
end

@inline function _binomial_mass(n, k, p)
    m = n - k
    return _count_logchoose(n, k) +
           k * log(ifelse(iszero(k) & iszero(p), one(p), p)) +
           m * log1p(-ifelse(iszero(m) & isone(p), zero(p), p))
end

@inline function _binomial_score(x, n, p)
    if n isa Integer && x isa Real && p isa Real
        return MB.logdensityof(_distribution_measure(Binomial(n, p)), x)
    end
    # A batched floating-point trial column can carry a tangent at an integer n.
    T = float(promote_type(typeof(x), typeof(n), typeof(p)))
    p = convert(T, p)
    valid = _binomial_support(n, x)
    k = convert(T, ifelse(valid, x, zero(x)))
    p = ifelse(valid, p, one(p) / 2)
    n = convert(T, n)
    lp = _binomial_mass(n, k, p)
    return ifelse(valid, lp, oftype(lp, -Inf))
end
DensityInterface.logdensityof(d::Binomial, x::Number) = _binomial_score(x, d.n, d.p)
function _draw_family(rng, ::Type{F}, d::Binomial) where {F}
    ctx = MB.GenContext{F}(rng)
    T = eltype(d)
    if d.n >= 128 && d.n <= typemax(Int) && d.p isa AbstractFloat && !within_compile()
        return T(rand(ctx, _distribution_measure(d)))
    end
    # Drawing individual trials preserves the small-count stream and supports tracing.
    k = zero(T)
    for _ in 1:(d.n)
        k += ifelse(rand(ctx, MB.StdUniform()) < d.p, one(T), zero(T))
    end
    return k
end

# --- Batched Binomial ---

struct BatchedBinomial{N<:AbstractArray,P<:AbstractArray} <: DiscreteBatchedUnivariate
    n::N
    p::P
end
Base.size(d::BatchedBinomial) = size(d.p)
Base.rand(rng::AbstractRNG, d::BatchedBinomial) = rand.(Ref(rng), Binomial.(d.n, d.p))
MB.asmeasure(d::BatchedBinomial) = _count_product(Binomial, d.n, d.p)
function DensityInterface.logdensityof(d::BatchedBinomial, x)
    n, p = d.n, d.p
    within_compile() && return sum(_binomial_score.(x, n, p))
    T = float(promote_type(eltype(x), eltype(n), eltype(p)))
    s = zero(T)
    valid = true
    for i in eachindex(x, n, p)
        supported = _binomial_support(n[i], x[i])
        valid &= supported
        k = convert(T, ifelse(supported, x[i], zero(x[i])))
        s += _binomial_mass(convert(T, n[i]), k, convert(T, p[i]))
    end
    return ifelse(valid, s, oftype(s, -Inf))
end
