"""
    Bernoulli(p)
    Bernoulli()

Bernoulli distribution with success probability `p` (default 0.5).

**Customised batched implementations**: Yes
"""
struct Bernoulli{P<:Number} <: DiscreteUnivariateDist
    p::P
end

Bernoulli() = Bernoulli(0.5)

Base.eltype(::Type{Bernoulli{P}}) where {P} = float(P)
_distribution_measure(d::Bernoulli) = MB.asmeasure(Dist.Bernoulli(d.p; check_args=false))

@inline function _bernoulli_score(x, p)
    if p isa Real && x isa Real
        return MB.logdensityof(_distribution_measure(Bernoulli(p)), x)
    end
    p = convert(float(promote_type(typeof(x), typeof(p))), p)
    a = log(ifelse(isone(x), p, one(p)))
    b = log1p(-ifelse(iszero(x), p, zero(p)))
    return ifelse(isone(x) | iszero(x), a + b, oftype(p, -Inf))
end
@inline DensityInterface.logdensityof(d::Bernoulli, x::Number) = _bernoulli_score(x, d.p)

function _draw_family(rng, ::Type{F}, d::Bernoulli) where {F}
    u = rand(rng, F, MB.StdUniform())
    return ifelse(u < d.p, one(eltype(d)), zero(eltype(d)))
end

_count_product(f, args...) = MB.productmeasure(((a...) -> MB.asmeasure(f(a...))).(args...))

# --- Batched Bernoulli ---

struct BatchedBernoulli{P<:AbstractArray} <: DiscreteBatchedUnivariate
    p::P
end
Base.size(d::BatchedBernoulli) = size(d.p)
MB.asmeasure(d::BatchedBernoulli) = _count_product(Bernoulli, d.p)
function Base.rand(rng::AbstractRNG, d::BatchedBernoulli)
    T = float(eltype(d.p))
    u = rand(rng, rngtype(d), MB.powermeasure(MB.StdUniform(), size(d)))
    return T.(u .< d.p)
end
function DensityInterface.logdensityof(d::BatchedBernoulli, x)
    p = d.p
    within_compile() && return sum(_bernoulli_score.(x, p))
    T = float(promote_type(eltype(x), eltype(p)))
    s = zero(T)
    for i in eachindex(x, p)
        pi = convert(T, p[i])
        s += select(
            isone(x[i]),
            () -> log(pi),
            () -> select(iszero(x[i]), () -> log1p(-pi), () -> T(-Inf)),
        )
    end
    return s
end
