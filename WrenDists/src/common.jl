# A minimal abstract type for dispatch (SamplerTrivial, DensityKind, etc.)
abstract type WrenDist end

DensityInterface.DensityKind(::WrenDist) = DensityInterface.HasDensity()

@inline DensityInterface.logdensityof(d::WrenDist, x) = MB.logdensityof(MB.asmeasure(d), x)
Base.rand(rng::AbstractRNG, d::WrenDist) = rand(rng, rngtype(d), MB.asmeasure(d))

# Standardizing first also accepts traced parameters that Distributions cannot store.
@inline function _location_scale_logdensity(standard, μ, σ, x)
    z = (x - μ) / σ
    return MB.logdensityof(standard, z) - log(oftype(z, σ))
end

_unit_measure(family, ::Type{T}) where {T} =
    MB.asmeasure(family(zero(T), one(T); check_args=false))

function Random.rand(rng::AbstractRNG, sp::Random.SamplerTrivial{<:WrenDist})
    return rand(rng, sp[])
end

Base.rand(d::WrenDist) = rand(Random.default_rng(), d)

# --- Shared utilities ---

const INVALID_INT_VALUE = -10_000

@inline select(cond::Bool, iftrue, iffalse) = cond ? iftrue() : iffalse()

# Differentiating logbeta's recursive implementation allocates a tape per sample.
_logbeta(a, b) = logbeta(a, b)
EnzymeRules.@easy_rule(
    _logbeta(a, b),
    @setup(ψ=digamma(a + b)),
    (digamma(a) - ψ, digamma(b) - ψ),
)

wrappedconditions(::Type) = false


@inline function erfcinvt(y::Number)
    valid = (y >= zero(y)) & (y <= 2 * one(y))
    return select(valid, () -> erfcinv(y), () -> oftype(float(y), NaN))
end

basefloat(::Type{T}) where {T<:AbstractFloat} = T
basefloat(::Type{T}) where {T<:Real} = float(T)
basefloat(::Type{Bool}) = Float64
basefloat(::Type{<:Irrational}) = Float64

@inline function noisetype(d::D) where {D<:WrenDist}
    return basefloat(_promoted_paramtype(D))
end

# AD number types either have no rand/randn method, or they draw a different
# stream from the Float64 bulk fill, so draw plain noise. ForwardDiff and
# ReverseDiff define eps(::Type) as eps(valtype(T)), recursively, so
# typeof(eps(T)) is the plain float. A new AD number type needs the same method.
# See https://github.com/JuliaBayes/Wren.jl/pull/238.
@inline function rngtype(d::WrenDist)
    T = noisetype(d)
    return T <: AbstractFloat ? T : typeof(eps(T))
end

@inline function _promoted_paramtype(::Type{D}) where {D}
    return promote_type(ntuple(i -> eltype(fieldtype(D, i)), Val(fieldcount(D)))...)
end

@inline function masstype(d::D, x::Number) where {D<:WrenDist}
    return float(promote_type(_promoted_paramtype(D), typeof(x)))
end
