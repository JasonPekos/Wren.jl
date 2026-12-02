# Distributions stores real parameters. When tracing produces other Number
# types, express the same law as its log density against the reference measure.
const WrappedFamily = Union{
    Normal,
    Uniform,
    Logistic,
    Laplace,
    Cauchy,
    Exponential,
    LogNormal,
    Weibull,
    TDist,
    HalfNormal,
    HalfCauchy,
    HalfTDist,
    Gamma,
    InverseGamma,
    Beta,
    Bernoulli,
    BernoulliLogit,
    Poisson,
    Geometric,
    NegativeBinomial,
    Binomial,
    BinomialLogit,
    PoissonLog,
    Categorical,
    BatchedCategorical,
    Dirichlet,
    Multinomial,
}

function MB.asmeasure(d::D) where {D<:WrappedFamily}
    _promoted_paramtype(D) <: Real && return _distribution_measure(d)
    return _family_logmeasure(d)
end

_family_logmeasure(d) = MB.mintegrate_exp(Base.Fix1(logdensityof, d), _family_reference(d))
_family_reference(::UnconstrainedUnivariateDist) = MB.Lebesgue()
_family_reference(d::PositiveUnivariateDist) =
    MB.Lebesgue(MB.Interval(zero(rngtype(d)), rngtype(d)(Inf)))
_family_reference(::Beta) = MB.Lebesgue(MB.Interval(0, 1))
_family_reference(d::Uniform) = MB.Lebesgue(MB.Interval(promote(d.a, d.b)...))
_family_reference(d::DiscreteUnivariateDist) =
    MB.Counting(MB.BoundedInts(0, rngtype(d)(Inf)))
_family_reference(::Union{Bernoulli,BernoulliLogit}) = MB.Counting(MB.BoundedInts(0, 1))
_family_reference(d::Union{Binomial,BinomialLogit}) = MB.Counting(MB.BoundedInts(0, d.n))
_family_reference(d::Categorical) = MB.Counting(MB.BoundedInts(1, length(d.p)))
function _family_reference(d::BatchedCategorical)
    labels = MB.BoundedInts(1, size(d.P, 1))
    # Tracing supports the product of scalar counting measures. Native AD can
    # check the same joint domain without differentiating a sum of zero densities.
    return within_compile() ? MB.Counting(labels)^size(d) :
           MB.Counting(MB.setcartpower(labels, size(d)))
end
_family_reference(d::Dirichlet) = MB.Lebesgue(MB.StdSimplex(length(d.α)))
_family_reference(d::Multinomial) = MB.Counting(MB.BoundedInts(0, d.n))^length(d.p)

# The fixed argument keeps the normalized family and its sampler with the density.
const FamilyLogDensity = Base.Fix1{typeof(logdensityof),<:WrappedFamily}
const FamilyMeasure =
    MB.DensityMeasure{<:DensityInterface.LogFuncDensity{<:FamilyLogDensity}}
MB.massof(::FamilyMeasure) = 1
function MB.rand_impl(ctx::MB.GenContext, m::FamilyMeasure)
    T = MB.get_precision(ctx)
    d = logdensityof(m.f).x
    # Generate noise at the requested precision before the family transforms it.
    return MB.convert_realtype(T, _draw_family(MB.get_rng(ctx), T, d))
end

Base.rand(rng::AbstractRNG, d::WrappedFamily) = _draw_family(rng, rngtype(d), d)
# The inverse-CDF samplers preserve Wren's seeded draws for AD-valued parameters.
Base.rand(rng::AbstractRNG, d::Union{Gamma,InverseGamma,Beta,HalfTDist}) =
    _draw_family(rng, noisetype(d), d)
