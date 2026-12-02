# Some compilers trace real-valued parameters as Number rather than Real.
# Distributions cannot store those numbers. Evaluate the same scalar score
# for a traced constructor and a row of a parameter batch.
@inline function _batch_score(::typeof(Dists.Uniform), x, a, b)
    lp = zero(float(x)) - log(b - a)
    return ifelse((a <= x) & (x <= b), lp, oftype(lp, -Inf))
end
for f in (:Cauchy, :Laplace)
    @eval @inline function _batch_score(::typeof(Dists.$f), x, μ, σ)
        standard = MB.asmeasure(Dist.$f(Float16(0), Float16(1); check_args=false))
        return MB.logdensityof(standard, (x - μ) / σ) - log(σ)
    end
end
@inline _batch_score(::typeof(Dists.Logistic), x, μ, σ) =
    MB.logdensityof(MB.StdLogistic(), (x - μ) / σ) - log(σ)

# Use the same shape kernels as MeasureBase's wrapped distributions, including
# their centered expansions for concentrated Gamma and Beta densities.
@inline function _batch_score(::typeof(Dists.Gamma), x, α, θ=one(α))
    valid = (x >= 0) & isfinite(x)
    y = ifelse(valid, x, θ) / θ
    lp = MB._gamma_logpdf(α, y) - log(θ)
    return ifelse(valid, lp, oftype(lp, -Inf))
end
@inline function _batch_score(::typeof(Dists.InverseGamma), x, α, θ=one(α))
    valid = (x > 0) & isfinite(x)
    y = ifelse(valid, x, θ)
    lp = MB._gamma_logpdf(α, θ / y) + log(θ) - 2log(y)
    return ifelse(valid, lp, oftype(lp, -Inf))
end
@inline function _batch_score(::typeof(Dists.Beta), x, α, β)
    valid = (x >= 0) & (x <= 1)
    y = ifelse(valid, x, one(x) / 2)
    lp = MB._beta_logpdf(α, β, y)
    return ifelse(valid, lp, oftype(lp, -Inf))
end
@inline function _batch_score(::typeof(Dists.Weibull), x, α, θ=one(α))
    valid = (x >= 0) & isfinite(x)
    y = ifelse(valid, x, θ) / θ
    c = α - 1
    logjac = log(α) - log(θ) + c * log(ifelse(iszero(y) & iszero(c), one(y), y))
    lp = MB.logdensityof(MB.StdExponential(), y^α) + logjac
    return ifelse(valid, lp, oftype(lp, -Inf))
end
@inline function _failures_logmass(k, p)
    return k * log1p(-ifelse(iszero(k) & isone(p), zero(p), p))
end
@inline function _batch_score(::typeof(Dists.Geometric), x, p)
    valid = isfinite(x) & (x == floor(x)) & (x >= 0)
    k = ifelse(valid, x, zero(x))
    lp = log(p) + _failures_logmass(k, p)
    return ifelse(valid, lp, oftype(lp, -Inf))
end
@inline function _batch_score(::typeof(Dists.NegativeBinomial), x, r, p=one(r)/2)
    valid = isfinite(x) & (x == floor(x)) & (x >= 0)
    k = float(ifelse(valid, x, zero(x)))
    lp =
        loggamma(r + k) - loggamma(r) - loggamma(k + 1) +
        r * log(p) +
        _failures_logmass(k, p)
    return ifelse(valid, lp, oftype(lp, -Inf))
end

for f in (:Binomial, :Geometric, :NegativeBinomial)
    @eval @inline function MB.logdensityof_impl(
        m::CountDraw{T,<:MB.AsMeasure{<:Dist.$f}},
        x::Number,
    ) where {T}
        x isa Real && return MB.logdensityof_impl(m.measure, x)
        return _batch_score(Dists.$f, x, Dist.params(Dist.Distribution(m.measure))...)
    end
end
@inline function MB.logdensityof_impl(
    m::CountDraw{T,<:MB.AsMeasure{<:Dist.Bernoulli}},
    x::Number,
) where {T}
    return _batch_score(Dists.Bernoulli, x, only(Dist.params(Dist.Distribution(m.measure))))
end
@inline function MB.logdensityof_impl(
    m::SampleMeasure{T,<:MB.AsMeasure{<:Dist.InverseGamma}},
    x::Number,
) where {T}
    x isa Real && return MB.logdensityof_impl(m.measure, x)
    return _batch_score(Dists.InverseGamma, x, Dist.params(Dist.Distribution(m.measure))...)
end
