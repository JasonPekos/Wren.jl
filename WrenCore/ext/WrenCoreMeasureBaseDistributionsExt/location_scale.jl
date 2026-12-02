# Distributions stores real-valued parameters as subtypes of Real. Some array
# compilers represent them as subtypes of Number. Keep those parameters in
# the model and apply the same standardized likelihood as a parameter batch.
struct ParameterMeasure{F,P} <: MB.AbstractMeasure
    family::F
    parameters::P
end
for f in (:Normal, :LogNormal, :Cauchy, :Laplace, :Logistic)
    @eval Dists.$f(μ=0.0, σ=one(μ)) = _parameter_measure(Dists.$f, (μ, σ))
    @eval _host_dist(::typeof(Dists.$f), μ, σ) = Dist.$f(μ, σ; check_args=false)
end
for f in (:Gamma, :InverseGamma, :Weibull)
    @eval Dists.$f(α=1.0, θ=one(α)) = _parameter_measure(Dists.$f, (α, θ))
    @eval _host_dist(::typeof(Dists.$f), α, θ) = Dist.$f(α, θ; check_args=false)
end
Dists.Beta(α, β) = _parameter_measure(Dists.Beta, (α, β))
Dists.Beta() = Dists.Beta(1.0, 1.0)
_host_dist(::typeof(Dists.Beta), α, β) = Dist.Beta(α, β; check_args=false)
Dists.Uniform(a, b) = _parameter_measure(Dists.Uniform, (a, b))
Dists.Uniform() = Dists.Uniform(0.0, 1.0)
_host_dist(::typeof(Dists.Uniform), a, b) = Dist.Uniform(a, b; check_args=false)
Dists.Exponential(θ=1.0) = _parameter_measure(Dists.Exponential, (θ,))
Dists.TDist(ν) = _parameter_measure(Dists.TDist, (ν,))
Dists.TDist(ν, μ, σ=one(μ)) = _parameter_measure(Dists.TDist, (ν, μ, σ))
_host_dist(::typeof(Dists.Exponential), θ) = Dist.Exponential(θ; check_args=false)
_host_dist(::typeof(Dists.TDist), ν) = Dist.TDist(ν; check_args=false)
_host_dist(::typeof(Dists.TDist), ν, μ, σ) =
    Dist.AffineDistribution(μ, σ, Dist.TDist(ν; check_args=false); check_args=false)
_parameter_measure(f, p::Tuple{Vararg{Real}}) = _wren_measure(_host_dist(f, p...))
_parameter_measure(f, p) = ParameterMeasure(f, p)
MB.mspace_flatsize(::Type{<:ParameterMeasure}) = ()
MB.mspace_flatsize(::ParameterMeasure) = ()
MB.mspace_elsize(::ParameterMeasure) = ()
MB.massof(::ParameterMeasure) = 1
MB.getdof(::ParameterMeasure) = 1
MB.basemeasure(::ParameterMeasure) = MB.Lebesgue()
const CountFamily = Union{
    typeof(Dists.Bernoulli),
    typeof(Dists.Binomial),
    typeof(Dists.Geometric),
    typeof(Dists.NegativeBinomial),
}
const PositiveFamily = Union{
    typeof(Dists.Exponential),
    typeof(Dists.LogNormal),
    typeof(Dists.Gamma),
    typeof(Dists.InverseGamma),
    typeof(Dists.Weibull),
}
MB.basemeasure(::ParameterMeasure{<:CountFamily}) = MB.Counting()
MB.insupportof(::ParameterMeasure, x) = isfinite(x)
MB.insupportof(::ParameterMeasure{<:PositiveFamily}, x) = (x >= 0) & isfinite(x)
MB.insupportof(::ParameterMeasure{typeof(Dists.Beta)}, x) = (x >= 0) & (x <= 1)
MB.insupportof(m::ParameterMeasure{typeof(Dists.Uniform)}, x) =
    (first(m.parameters) <= x) & (x <= last(m.parameters))
MB.insupportof(::ParameterMeasure{<:CountFamily}, x) =
    isfinite(x) & (x == floor(x)) & (x >= 0)
MB.insupportof(::ParameterMeasure{typeof(Dists.Bernoulli)}, x) = iszero(x) | isone(x)
MB.insupportof(m::ParameterMeasure{typeof(Dists.Binomial)}, x) =
    (x == floor(x)) & (x >= 0) & (x <= first(m.parameters))
@inline MB.logdensityof_impl(m::ParameterMeasure, x) =
    _batch_score(m.family, x, m.parameters...)
@inline MB.logdensity_def(m::ParameterMeasure, x) = MB.logdensityof_impl(m, x)
_chart_reference(m::ParameterMeasure) = _batch_reference(m.family)
_chart_reference(m::ParameterMeasure{typeof(Dists.Uniform)}) =
    MB.Lebesgue(MB.Interval(m.parameters...))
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
    @eval Plaice.$f(m::ParameterMeasure) = Plaice.$f(_chart_reference(m))
end
Plaice.has_constant_vec_bijector(::Type{<:ParameterMeasure}) = true
function MB.rand_impl(ctx::MB.GenContext, m::ParameterMeasure{typeof(Dists.Normal)})
    μ, σ = m.parameters
    return muladd(σ, rand(ctx, MB.StdNormal()), μ)
end
function MB.rand_impl(ctx::MB.GenContext, m::ParameterMeasure{typeof(Dists.LogNormal)})
    μ, σ = m.parameters
    return exp(muladd(σ, rand(ctx, MB.StdNormal()), μ))
end
MB.rand_impl(ctx::MB.GenContext, m::ParameterMeasure{typeof(Dists.Exponential)}) =
    only(m.parameters) * rand(ctx, MB.StdExponential())
