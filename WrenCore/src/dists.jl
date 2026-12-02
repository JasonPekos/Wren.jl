module Dists

using DensityInterface: logdensityof
export logdensityof

function _unit_gamma_quantile end
function _student_logcdf end

"""
    Normal(μ, σ)
    Normal(μ)
    Normal()

Normal distribution with mean `μ` (default 0.0) and standard deviation `σ` (default 1.0).
"""
function Normal end
export Normal

"""
    LogNormal(μ, σ)
    LogNormal(μ)
    LogNormal()

Log-normal distribution with log-scale mean `μ` (default 0.0) and log-scale standard
deviation `σ` (default 1.0).
"""
function LogNormal end
export LogNormal

"""
    Uniform(a, b)
    Uniform()

Continuous uniform distribution on the interval `[a, b]` (defaults to `[0.0, 1.0]`).
"""
function Uniform end
export Uniform

"""
    Exponential(θ)
    Exponential()

Exponential distribution with scale `θ` (default 1.0).
"""
function Exponential end
export Exponential

"""
    Gamma(α, θ)
    Gamma(α)
    Gamma()

Gamma distribution with shape `α` (default 1.0) and scale `θ` (default 1.0).
"""
function Gamma end
export Gamma

"""
    InverseGamma(α, θ)
    InverseGamma(α)
    InverseGamma()

Inverse gamma distribution with shape `α` (default 1.0) and scale `θ` (default 1.0).
If `X ~ Gamma(α, 1/θ)`, then `1/X ~ InverseGamma(α, θ)`.
"""
function InverseGamma end
export InverseGamma

"""
    Beta(α, β)
    Beta()

Beta distribution with shape parameters `α` (default 1.0) and `β` (default 1.0).
"""
function Beta end
export Beta

"""
    Weibull(α, θ)
    Weibull(α)
    Weibull()

Weibull distribution with shape `α` (default 1.0) and scale `θ` (default 1.0).
"""
function Weibull end
export Weibull

"""
    Cauchy(μ, σ)
    Cauchy(μ)
    Cauchy()

Cauchy distribution with location `μ` (default 0.0) and scale `σ` (default 1.0).
"""
function Cauchy end
export Cauchy

"""
    Laplace(μ, b)
    Laplace(μ)
    Laplace()

Laplace distribution with location `μ` (default 0.0) and scale `b` (default 1.0).
"""
function Laplace end
export Laplace

"""
    Logistic(μ, θ)
    Logistic(μ)
    Logistic()

Logistic distribution with location `μ` (default 0.0) and scale `θ` (default 1.0).
"""
function Logistic end
export Logistic

"""
    TDist(ν, μ, σ)
    TDist(ν, μ)
    TDist(ν)

Student's t distribution with `ν` degrees of freedom, location `μ` (default 0.0) and
scale `σ` (default 1.0). The density is

```math
p(x) = \\frac{\\Gamma\\!\\left(\\frac{\\nu+1}{2}\\right)}
             {\\Gamma\\!\\left(\\frac{\\nu}{2}\\right)\\sqrt{\\nu\\pi}\\,\\sigma}
       \\left(1 + \\frac{1}{\\nu}\\left(\\frac{x-\\mu}{\\sigma}\\right)^{2}\\right)
       ^{-\\frac{\\nu+1}{2}}.
```

`σ` sets the scale. The variance is
``σ^2 ν / (ν - 2)`` and exists only for ``ν > 2``.
"""
function TDist end
export TDist

"""
    HalfNormal(μ, σ)
    HalfNormal()

Normal distribution with mean `μ` (default 0.0) and standard deviation `σ` (default 1.0),
truncated to `[0, ∞)`.

The density includes the parent's probability of the positive half-line.
"""
function HalfNormal end
export HalfNormal

"""
    HalfCauchy(μ, σ)
    HalfCauchy()

Cauchy distribution with location `μ` (default 0.0) and scale `σ` (default 1.0),
truncated to `[0, ∞)`.

The density includes the parent's probability of the positive half-line.
"""
function HalfCauchy end
export HalfCauchy

"""
    HalfTDist(ν, μ, σ)
    HalfTDist(ν, μ)
    HalfTDist(ν)

Student's t distribution with `ν` degrees of freedom, location `μ` (default 0) and scale
`σ` (default 1), truncated to `[0, ∞)`.

`σ` sets the scale.

The density includes the parent's probability of the positive half-line.
"""
function HalfTDist end
export HalfTDist

"""
    Flat()
    Flat{T}()

Improper flat distribution over the real line, i.e. a log-density of zero everywhere.

This is mostly useful as a prior when you want the posterior to be determined by the
likelihood alone (like a parameter without a prior in Stan).

For initialization, `rand` draws uniformly from `(-2, 2)` using precision `T`, which defaults to `Float64`.
"""
abstract type Flat{T} end
export Flat

"""
    PositiveFlat()
    PositiveFlat{T}()

Improper flat distribution over the positive real line, i.e. a log-density of zero for
`x >= 0` and `-Inf` otherwise.

For initialization, `rand` returns `exp(u)` with `u` uniform on `(-2, 2)`.
Specify its precision with `PositiveFlat{T}()`. The default is `Float64`.
"""
abstract type PositiveFlat{T} end
export PositiveFlat

"""
    TruncatedFlat(lower, upper)

Flat distribution on the finite interval `[lower, upper]`, i.e. a log-density of zero inside
the bounds and `-Inf` outside. If `lower >= upper`, the log-density is `-Inf` everywhere
(rather than an error).

No normalising constant is added, so unlike `Uniform(lower, upper)`, the log-density does
not depend on the bounds.

This is like a Stan `real<lower=lower, upper=upper>` parameter without a prior.

Both bounds must be finite. For a flat distribution on `[0, ∞)`, use
[`PositiveFlat`](@ref).
"""
function TruncatedFlat end
export TruncatedFlat

"""
    Bernoulli(p)
    Bernoulli()

Bernoulli distribution with success probability `p` (default 0.5).
"""
function Bernoulli end
export Bernoulli

"""
    BernoulliLogit(logitp)
    BernoulliLogit()

Bernoulli distribution with success probability `logistic(logitp)` (default `logitp = 0.0`,
i.e. probability 0.5).
"""
function BernoulliLogit end
export BernoulliLogit

"""
    Binomial(n, p)
    Binomial(n)
    Binomial()

Binomial distribution for `n` (default 1) trials with success probability `p` (default 0.5).
"""
function Binomial end
export Binomial

"""
    BinomialLogit(n, logitp)
    BinomialLogit(n)
    BinomialLogit()

Binomial distribution for `n` (default 1) trials with success probability
`logistic(logitp)` (default `logitp = 0.0`, i.e. probability 0.5).
"""
function BinomialLogit end
export BinomialLogit

"""
    Categorical(p)

Categorical distribution over `1:length(p)` with probability vector `p`.
"""
function Categorical end
export Categorical

"""
    Geometric(p)
    Geometric()

Geometric distribution with success probability `p` (default 0.5), counting the number of
failures before the first success.
"""
function Geometric end
export Geometric

"""
    NegativeBinomial(r, p)
    NegativeBinomial(r)
    NegativeBinomial()

Negative binomial distribution counting failures before `r` successes, with success
probability `p` (default 0.5). The shape `r` (default 1.0) may be any positive number.
"""
function NegativeBinomial end
export NegativeBinomial

"""
    Poisson{R}(λ)
    Poisson{R}()
    Poisson(λ)
    Poisson()

Poisson distribution with rate `λ` (default 1.0).

`rand` uses the parameter's floating precision by default. Choose an integer sample type
with `Poisson{Int}(x)`. Larger valid counts saturate at the largest representable integer.
Invalid rates give `NaN` for floating draws and the Wren invalid-count sentinel for integer draws.
"""
abstract type Poisson{T} end
export Poisson

"""
    PoissonLog{R}(logλ)
    PoissonLog{R}()
    PoissonLog(logλ)
    PoissonLog()

Poisson distribution with rate `exp(logλ)` (default `logλ = 0.0`, i.e. rate 1.0).

`rand` uses the parameter's floating precision by default. Choose an integer sample type
with `PoissonLog{Int}(x)`. Larger valid counts saturate at the largest representable integer.
Invalid rates give `NaN` for floating draws and the Wren invalid-count sentinel for integer draws.
"""
abstract type PoissonLog{T} end
export PoissonLog

"""
    Dirichlet(α)

Dirichlet distribution with concentration parameter vector `α`.
"""
function Dirichlet end
export Dirichlet

"""
    Multinomial(n, p)

Multinomial distribution for `n` trials with category probability vector `p`.
"""
function Multinomial end
export Multinomial

"""
    MvNormalScale(μ, L)

Multivariate normal distribution with mean vector `μ` and scale factor `L`, where `L` can be
a lower-triangular matrix, a `Diagonal`, or a `UniformScaling`.

The covariance is `L * L'`. For a diagonal covariance, pass `Diagonal(standard_deviations)`.
A supplied factor avoids a covariance factorization inside the model.
"""
function MvNormalScale end
export MvNormalScale

end # module Dists
