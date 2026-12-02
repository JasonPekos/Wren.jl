# Distributions stores real-valued parameters as subtypes of Real. Some array
# compilers represent them as subtypes of Number. Keep those parameters in
# the model and apply the same standardized likelihood as a parameter batch.
struct ParameterMeasure{F,P} <: MB.AbstractMeasure
    family::F
    parameters::P
end
for f in (:Normal, :LogNormal)
    @eval Dists.$f(μ=0.0, σ=one(μ)) = _parameter_measure(Dists.$f, (μ, σ))
    @eval _host_dist(::typeof(Dists.$f), μ, σ) = Dist.$f(μ, σ; check_args=false)
end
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
MB.insupportof(::ParameterMeasure, x) = isfinite(x)
MB.insupportof(::ParameterMeasure{typeof(Dists.Exponential)}, x) = (x >= 0) & isfinite(x)
MB.insupportof(::ParameterMeasure{typeof(Dists.LogNormal)}, x) = (x >= 0) & isfinite(x)
@inline MB.logdensityof_impl(m::ParameterMeasure, x) = _batch_score(m.family, x, m.parameters...)
@inline MB.logdensity_def(m::ParameterMeasure, x) = MB.logdensityof_impl(m, x)
_chart_reference(::Union{typeof(Dists.Normal),typeof(Dists.TDist)}) = MB.StdNormal()
_chart_reference(::Union{typeof(Dists.LogNormal),typeof(Dists.Exponential)}) = MB.StdExponential()
for f in (:from_vec, :to_vec, :vec_length, :optic_vec, :from_unconstrained_vec,
          :to_unconstrained_vec, :unconstrained_vec_length, :unconstrained_optic_vec,
          :scalar_to_scalar_bijector)
    @eval Plaice.$f(m::ParameterMeasure) = Plaice.$f(_chart_reference(m.family))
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
