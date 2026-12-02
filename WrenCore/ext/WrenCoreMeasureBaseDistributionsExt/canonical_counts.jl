using LogExpFunctions: log1pexp, logistic
using SpecialFunctions: loggamma

# These model parameters enter the log likelihood directly. Converting log odds
# or log rates to a probability can discard a finite tail or its derivative.
abstract type CanonicalCount{T} <: MB.AbstractMeasure end
Base.eltype(::Type{<:CanonicalCount{T}}) where {T} = T
MB.mspace_flatsize(::Type{<:CanonicalCount}) = ()
MB.mspace_flatsize(::CanonicalCount) = ()
MB.mspace_elsize(::CanonicalCount) = ()
MB.massof(::CanonicalCount) = 1
MB.basemeasure(::CanonicalCount) = MB.Counting()
MB.getdof(::CanonicalCount) = 1
Plaice.has_constant_vec_bijector(::Type{<:CanonicalCount}) = true
for f in (
    :from_vec,
    :to_vec,
    :vec_length,
    :optic_vec,
    :from_unconstrained_vec,
    :to_unconstrained_vec,
    :unconstrained_vec_length,
    :unconstrained_optic_vec,
    :scalar_to_scalar_bijector,
)
    @eval Plaice.$f(::CanonicalCount) = Plaice.$f(Dist.Bernoulli())
end
@inline MB.logdensity_def(d::CanonicalCount, x) = MB.logdensityof_impl(d, x)

struct BernoulliLogOdds{T,L} <: CanonicalCount{T}
    η::L
end
Dists.BernoulliLogit(η=0.0) = BernoulliLogOdds{float(typeof(η)),typeof(η)}(η)
@inline MB.insupportof(::BernoulliLogOdds, x) = iszero(x) | isone(x)
@inline function MB.logdensityof_impl(d::BernoulliLogOdds, x)
    η = convert(float(promote_type(typeof(d.η), typeof(x))), d.η)
    lp = -log1pexp(ifelse(isone(x), -η, η))
    return ifelse(MB.insupportof(d, x), lp, oftype(lp, -Inf))
end
MB.rand_impl(ctx::MB.GenContext, d::BernoulliLogOdds{T}) where {T} =
    T(rand(ctx, MB.StdUniform()) < logistic(d.η))

struct BinomialLogOdds{T,N,L} <: CanonicalCount{T}
    n::N
    η::L
end
Dists.BinomialLogit(n=1, η=0.0) =
    BinomialLogOdds{float(typeof(η)),typeof(n),typeof(η)}(n, η)
@inline MB.insupportof(d::BinomialLogOdds, x) = (x == floor(x)) & (x >= 0) & (x <= d.n)
@inline function MB.logdensityof_impl(d::BinomialLogOdds, x)
    valid = MB.insupportof(d, x)
    k = float(ifelse(valid, x, zero(x)))
    n = d.n + zero(k)
    η = d.η + zero(k)
    a = ifelse(η >= 0, -η, η)
    c = ifelse(η >= 0, n - k, k)
    logchoose = loggamma(n + 1) - loggamma(k + 1) - loggamma(n - k + 1)
    lp = logchoose + c * ifelse(iszero(c) & isinf(a), zero(a), a) - n * log1pexp(a)
    return ifelse(valid, lp, oftype(lp, -Inf))
end
function MB.rand_impl(ctx::MB.GenContext, d::BinomialLogOdds{T}) where {T}
    p = logistic(-abs(d.η))
    k = _binomial_draw(ctx, d.n, p)
    return T(ifelse(d.η > 0, d.n - k, k))
end

struct PoissonLogRate{T,L} <: CanonicalCount{T}
    η::L
end
Dists.PoissonLog{T}(η=0.0) where {T} = PoissonLogRate{T,typeof(η)}(η)
Dists.PoissonLog(η=0.0) = Dists.PoissonLog{float(typeof(η))}(η)
@inline _poisson_support(x) = isfinite(x) & (x >= 0) & (x == floor(x))
@inline MB.insupportof(::PoissonLogRate, x) = _poisson_support(x)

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
@inline function _poisson_lograte(η, k::Real)
    iszero(k) && return -exp(η)
    lk, atmode = _poisson_mode(k)
    δ = η - lk
    return ifelse(δ == Inf, oftype(atmode + δ, -Inf), atmode - k * (expm1(δ) - δ))
end
# For a traced count all branches must be defined. Above 32 the next
# term in the Stirling correction is smaller than double precision.
@inline function _poisson_lograte(η, k::Number)
    c = max(k, oftype(k, 32))
    invc = inv(c)
    correction = invc * evalpoly(invc^2, (1/12, -1/360, 1/1260, -1/1680))
    δ = η - log(c)
    large = -(log(c) + log(oftype(c, 2π))) / 2 - correction - c * (expm1(δ) - δ)
    small = k * ifelse(iszero(k), zero(η), η) - exp(η) - loggamma(k + 1)
    lp = ifelse(k < 32, small, large)
    return ifelse(η == Inf, oftype(lp, -Inf), lp)
end
_poisson_count(η, x) = float(x)
function _poisson_count(η::Real, x::Real)
    P = typeof(eps(float(typeof(η))))
    return convert(float(promote_type(P, typeof(x))), x)
end
@inline function _poisson_logdensity(η, x)
    valid = _poisson_support(x)
    k = _poisson_count(η, ifelse(valid, x, zero(x)))
    lp = _poisson_lograte(η + zero(k), k)
    return ifelse(valid, lp, oftype(lp, -Inf))
end
@inline MB.logdensityof_impl(d::PoissonLogRate, x) = _poisson_logdensity(d.η, x)
function MB.rand_impl(ctx::MB.GenContext, d::PoissonLogRate{T}) where {T}
    return rand(ctx, Dists.Poisson{T}(exp(d.η)))
end
