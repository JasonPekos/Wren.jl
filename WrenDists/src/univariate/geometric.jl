"""
    Geometric(p)
    Geometric()

Geometric distribution with success probability `p` (default 0.5), counting the number of
failures before the first success.

**Customised batched implementations**: Not yet (will fall back to a product of scalar
distributions)
"""
struct Geometric{P<:Number} <: DiscreteUnivariateDist
    p::P
end

Geometric() = Geometric(0.5)

Base.eltype(::Type{Geometric{P}}) where {P} = float(P)

_distribution_measure(d::Geometric) = MB.asmeasure(Dist.Geometric(d.p; check_args=false))
@inline insupport(::Geometric, x::Number) = isinteger(x) & (x >= zero(x))

@inline function DensityInterface.logdensityof(d::Geometric, x::Number)
    if x isa Real && d.p isa Real
        return MB.logdensityof(_distribution_measure(d), x)
    end
    p = convert(masstype(d, x), d.p)
    valid = insupport(d, x)
    k = ifelse(valid, x, zero(x))
    lp = log(p) + k * log1p(-ifelse(iszero(k), zero(p), p))
    return ifelse(valid, lp, oftype(lp, -Inf))
end
function _draw_family(rng, ::Type{F}, d::Geometric) where {F}
    u = rand(rng, F, MB.StdUniform())
    return floor(log1p(-u) / log1p(-convert(eltype(d), d.p)))
end
