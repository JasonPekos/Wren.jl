"""
    PoissonLog{R}(logλ)
    PoissonLog{R}()
    PoissonLog(logλ)
    PoissonLog()

Poisson distribution with rate `exp(logλ)` (default `logλ = 0.0`, i.e. rate 1.0).

The type parameter `R` is the type that `rand()` will return; by default it is equal to
`typeof(logλ)`. To force `rand` to return an integer, one can use `PoissonLog{Int}(logλ)`.
As with [`Poisson`](@ref), with an integer return type, invalid parameters cause `rand` to
return an arbitrary invalid value (currently `$INVALID_INT_VALUE`) instead of `NaN`. **If
you are using an integer return type, you should be aware of this behaviour.**

**Customised batched implementations**: Yes
"""
struct PoissonLog{R<:Number,L<:Number} <: DiscreteUnivariateDist
    logλ::L
end

PoissonLog{R}(logλ::Number) where {R} = PoissonLog{R,typeof(logλ)}(logλ)
PoissonLog(logλ::Number) = PoissonLog{float(typeof(logλ)),typeof(logλ)}(logλ)
PoissonLog{R}() where {R} = PoissonLog{R}(0.0)
PoissonLog() = PoissonLog(0.0)

Base.eltype(::Type{<:PoissonLog{R}}) where {R} = R

MB.asmeasure(d::PoissonLog) = _family_logmeasure(d)
@inline insupport(::PoissonLog, x::Number) = _count_support(x)

# Near a large count k, subtracting log(k!) from k*η-exp(η) loses the
# entire log mass. Anchor at the mode using MeasureBase's Poisson density.
_poisson_mode_value(k) =
    (log(k), MB.logdensityof(MB.asmeasure(Dist.Poisson(k; check_args=false)), k))
const _small_poisson_modes = map(1:512) do i
    k = BigFloat(i)
    logk = log(k)
    return Float64(logk), Float64(k * (logk - 1) - loggamma(k + 1))
end
_poisson_mode(k) = _poisson_mode_value(k)
function _poisson_mode(k::BigFloat)
    lk = log(k)
    # The next Stirling term is smaller than a working-precision ulp here.
    # Below this range evaluate the exact log gamma at the caller's precision.
    if exponent(k) >= cld(precision(k), 7)
        r = inv(k)
        correction = r * evalpoly(r^2, (1//12, -1//360, 1//1260))
        return lk, -(lk + log(2 * big(π))) / 2 - correction
    end
    return lk, k * (lk - 1) - loggamma(k + 1)
end
@inline function _poisson_mode(k::T) where {T<:Union{Float32,Float64}}
    if k <= length(_small_poisson_modes)
        lk, lp = _small_poisson_modes[Int(k)]
        return T(lk), T(lp)
    end
    return _poisson_mode_value(k)
end
# Keep the log rate when its exponential underflows. At zero counts, 0 * -Inf is zero.
@inline function _poisson_lograte_direct(η, k)
    lograte = ifelse(iszero(MB._count_value(k)) & !isfinite(η), zero(η), η)
    return k * lograte - exp(η) - MB._count_logfactorial(k)
end
@inline function _poisson_lograte(η, k::Real)
    if iszero(MB._count_value(k))
        iszero(k) && return -exp(η)
        # A count tangent at zero needs the derivative of log Γ(k + 1).
        return _poisson_lograte_direct(η, k)
    end
    lk, atmode = _poisson_mode(k)
    δ = η - lk
    return ifelse(δ == Inf, oftype(atmode + δ, -Inf), atmode - k * (expm1(δ) - δ))
end

# The analytic score avoids differentiating the mode lookup. If exp(η)
# overflows, the difference can still be representable near a large count.
@inline function _poisson_lograte_score(η, k)
    λ = exp(η)
    if isinf(λ) && k > 0
        return -k * expm1(η - log(k))
    end
    return k - λ
end
EnzymeRules.@easy_rule(
    _poisson_lograte(η::Real, k::Real),
    (_poisson_lograte_score(η, k), η - digamma(k + 1)),
)

# A traced count evaluates both formulas. Clamp the argument used by the Stirling expansion.
@inline function _poisson_lograte(η, k::Number)
    c = max(k, oftype(k, 32))
    δ = η - log(c)
    large = -(log(c) + log(oftype(c, 2π))) / 2 - MB._stirling_err(c) - c * (expm1(δ) - δ)
    lp = ifelse(k < 32, _poisson_lograte_direct(η, k), large)
    return ifelse(η == Inf, oftype(lp, -Inf), lp)
end
_poisson_count(η, x) = float(x + zero(η))
function _poisson_count(η::Real, x::Real)
    P = typeof(eps(float(typeof(η))))
    return convert(float(promote_type(P, typeof(x))), x)
end
@inline function _poisson_logdensity(η, x)
    valid = _count_support(x)
    k = _poisson_count(η, ifelse(valid, x, zero(x)))
    lp = _poisson_lograte(η + zero(k), k)
    return ifelse(valid, lp, oftype(lp, -Inf))
end
DensityInterface.logdensityof(d::PoissonLog, x::Number) = _poisson_logdensity(d.logλ, x)
_draw_family(rng, ::Type{F}, d::PoissonLog{R}) where {F,R} =
    _draw_family(rng, F, Poisson{R}(exp(d.logλ)))

# --- Batched PoissonLog ---

struct BatchedPoissonLog{R<:Number,L<:AbstractArray} <: DiscreteBatchedUnivariate
    logλ::L
end
BatchedPoissonLog{R}(logλ::AbstractArray) where {R} =
    BatchedPoissonLog{R,typeof(logλ)}(logλ)
BatchedPoissonLog(logλ::AbstractArray) =
    BatchedPoissonLog{float(eltype(logλ)),typeof(logλ)}(logλ)

Base.size(d::BatchedPoissonLog) = size(d.logλ)
function Base.rand(rng::AbstractRNG, d::BatchedPoissonLog{R}) where {R}
    return rand.(Ref(rng), PoissonLog{R}.(d.logλ))
end
MB.asmeasure(d::BatchedPoissonLog{R}) where {R} = _count_product(PoissonLog{R}, d.logλ)
DensityInterface.logdensityof(d::BatchedPoissonLog, x) =
    _sum_poisson_scores(_poisson_logdensity, d.logλ, x)
