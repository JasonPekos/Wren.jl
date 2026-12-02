"""
    Gamma(α, θ)
    Gamma(α)
    Gamma()

Gamma distribution with shape `α` (default 1.0) and scale `θ` (default 1.0).

**Customised batched implementations**: Yes
"""
struct Gamma{A<:Number,T<:Number} <: PositiveUnivariateDist
    α::A
    θ::T
end

Gamma(α::Number) = Gamma(α, one(α))
Gamma() = Gamma(1.0, 1.0)
_distribution_measure(d::Gamma) = MB.asmeasure(Dist.Gamma(d.α, d.θ; check_args=false))

@inline function _valuetype(d::Gamma, x::Number)
    return float(promote_type(typeof(d.α), typeof(d.θ), typeof(x)))
end

function checkparams(d::Gamma)
    return isfinite(d.α) & isfinite(d.θ) & (d.α > zero(d.α)) & (d.θ > zero(d.θ))
end

@inline function insupport(d::Gamma, x::Number)
    return isfinite(x) & (x >= zero(x))
end

@inline function DensityInterface.logdensityof(d::Gamma, x::Number)
    T = _valuetype(d, x)
    α, θ, y = convert(T, d.α), convert(T, d.θ), convert(T, x)
    valid = insupport(d, y)
    shape = ifelse(α > 0, α, one(α))
    value = MB._gamma_logpdf(shape, ifelse(valid, y, θ)/θ) - log(θ)
    return ifelse(valid, ifelse(α > 0, value, oftype(value, NaN)), oftype(value, -Inf))
end

# --- Gamma quantile machinery (needed by rand) ---

const GAMMAQUANTILE_MAXITER = 100
const GAMMAQUANTILE_STEPS = 8

gammaquantile(a::Number, p::Number) = exp(gammalogquantile(a, p))
gammaquantile(a::AbstractFloat, p::AbstractFloat) =
    MB.invsmf(MB.asmeasure(Dist.Gamma(a, one(a); check_args=false)), p)

function gammalogquantile(a::AbstractFloat, p::AbstractFloat)
    q = gammaquantile(a, p)
    return q >= floatmin(typeof(q)) || iszero(p) ? log(q) : _gammalogquantile(a, p)
end
gammalogquantile(a::Number, p::Number) = _gammalogquantile(a, p)

# Below the normal range a log quantile retains information lost in the variate.
function _gammalogquantile(a::Number, p::Number)
    # Reactant's fixed loop carries the shape and the probability at a common precision.
    fixedlength(a, p) && return gammalogquantile_fixed(promote(a, p)...)
    lower = p <= one(p) / 2
    target = lower ? log(p) : log1p(-p)
    lg = loggamma(a)
    u = gammaquantile_start(a, p)
    tol = sqrt(eps(basefloat(typeof(p))))
    for _ in 1:GAMMAQUANTILE_MAXITER
        step = gammaquantile_step(a, lg, u, exp(u), lower, target)
        u -= step
        abs(step) <= tol && break
    end
    #=
      The value is now accurate to the rounding error, but the derivative automatic
      differentiation carries through the iteration lags one step behind. One more step
      brings it to the same accuracy.
    =#
    return u - gammaquantile_step(a, lg, u, exp(u), lower, target)
end

gammaquantile_fixed(a::Number, p::Number) = exp(gammalogquantile_fixed(a, p))

function gammalogquantile_fixed(a::Number, p::Number)
    lower = p <= one(p) / 2
    target = select(lower, () -> log(p), () -> log1p(-p))
    lg = loggamma(a)
    u = gammaquantile_start(a, p)
    for _ in 1:GAMMAQUANTILE_STEPS
        u -= gammaquantile_step(a, lg, u, exp(u), lower, target)
    end
    return u
end

#=
  Far from the root the step can overshoot deep into the upper tail, from where Newton
  crawls back one unit of `u` per step, so the step is bounded. A subnormal `y` carries
  too few digits for the tails to settle, and a zero or infinite one gives `NaN`; the
  quantile is then beyond the normal range and the current `u` is as good as it gets.
=#
@inline function gammaquantile_step(a, lg, u, y, lower, target)
    g = muladd(a - one(a), u, -y) - lg
    tail = select(lower, () -> loggammap(a, y), () -> loggammaq(a, y))
    step = (tail - target) * exp(tail - g - u)
    bounded = min(max(step, -2 * one(step)), 2 * one(step))
    normal = (y > oftype(y, floatmin(basefloat(typeof(y))))) & isfinite(y)
    safe = select(normal, () -> bounded, () -> zero(bounded))
    return select(lower, () -> safe, () -> -safe)
end

#=
  Near zero, `P(a, y) ≈ y^a / Γ(a+1)` inverts directly. Elsewhere, Wilson and
  Hilferty's cube-root normal approximation is good to a few digits.
=#
@inline function gammaquantile_start(a::Number, p::Number)
    logr = (log(p) + loggamma(a + one(a))) / a
    z = -(sqrt2 * erfcinvt(2 * p))
    w = a * (one(a) - inv(9 * a) + z / (3 * sqrt(a)))^3
    small = logr < log((one(a) + a) / (5 * a))
    usable = isfinite(w) & (w > zero(w))
    return select(small | !usable, () -> logr, () -> log(w))
end

function _gamma_quantile(d::Gamma, p::Number)
    T = _valuetype(d, p)
    α, θ, q = convert(T, d.α), convert(T, d.θ), convert(T, p)
    valid = checkparams(d) & (q >= zero(T)) & (q <= one(T))
    inside = (q > zero(T)) & (q < one(T))
    edge = select(q == one(T), () -> convert(T, Inf), () -> zero(T))
    value = select(valid & inside, () -> θ * gammaquantile(α, q), () -> edge)
    return select(valid, () -> value, () -> convert(T, NaN))
end

# A fixed uniform draw carries the shape and scale derivatives through the quantile.
@inline function _draw_family(rng, ::Type{F}, d::Gamma) where {F}
    return _gamma_quantile(d, rand(rng, F))
end

# --- Batched Gamma ---

struct BatchedGamma{A<:AbstractArray,T<:AbstractArray} <: BatchedUnivariate
    α::A
    θ::T
end
Base.size(d::BatchedGamma) = size(d.α)
Base.rand(rng::AbstractRNG, d::BatchedGamma) = rand.(Ref(rng), Gamma.(d.α, d.θ))
function DensityInterface.logdensityof(d::BatchedGamma, x)
    α, θ = d.α, d.θ
    T = float(promote_type(eltype(x), eltype(α), eltype(θ)))
    return if within_compile()
        sum(
            @. ifelse(
                isfinite(x) & (x >= zero(x)),
                ifelse(
                    (x == zero(x)) & (α == one(α)),
                    -log(θ),
                    (α - one(α)) * log(abs(x)) - x / θ - loggamma(α) - α * log(θ),
                ),
                convert(T, -Inf),
            )
        )
    else
        s = zero(T)
        for i in eachindex(x, α, θ)
            ai, ti, xi = convert(T, α[i]), convert(T, θ[i]), convert(T, x[i])
            lt = log(ti)
            value = muladd(ai - one(T), log(abs(xi)), -(xi / ti)) - loggamma(ai) - ai * lt
            value = ifelse((xi == zero(T)) & (ai == one(T)), -lt, value)
            s += ifelse(isfinite(xi) & (xi >= zero(T)), value, convert(T, -Inf))
        end
        s
    end
end
Plaice.scalar_to_scalar_bijector(d::BatchedGamma) = Plaice.Log(zero(noisetype(d)), 1)

# Native Gamma, InverseGamma, and Dirichlet prior draws share this quantile.
precompile(gammaquantile, (Float64, Float64))
