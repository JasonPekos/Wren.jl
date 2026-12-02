module WrenCoreMeasureBaseDistributionsExt

import Distributions
import MeasureBase
import Plaice
import WrenCore

const DistributionMeasure = MeasureBase.AsMeasure{<:Distributions.Distribution}

for f in (
    :from_vec,
    :to_vec,
    :from_unconstrained_vec,
    :to_unconstrained_vec,
    :vec_length,
    :unconstrained_vec_length,
    :optic_vec,
    :unconstrained_optic_vec,
    :scalar_to_scalar_bijector,
)
    @eval Plaice.$f(m::DistributionMeasure) = Plaice.$f(Distributions.Distribution(m))
end
Plaice.has_constant_vec_bijector(
    ::Type{MeasureBase.AsMeasure{D}},
) where {D<:Distributions.Distribution} = Plaice.has_constant_vec_bijector(D)

# Distributions reports some constant support endpoints as Float64. The
# endpoints 0 and 1 are exact at every supported sampling precision.
const PositiveDistribution = Union{
    Distributions.LogNormal,
    Distributions.Gamma,
    Distributions.InverseGamma,
    Distributions.Exponential,
    Distributions.Weibull,
}
const PositiveMeasure = MeasureBase.AsMeasure{<:PositiveDistribution}
const BetaMeasure = MeasureBase.AsMeasure{<:Distributions.Beta}
Plaice.scalar_to_scalar_bijector(::PositiveMeasure) = Plaice.Log(0, 1)
Plaice.scalar_to_scalar_bijector(::BetaMeasure) = Plaice.Untruncate(Float16(0), Float16(1))
Plaice.to_unconstrained_vec(m::Union{PositiveMeasure,BetaMeasure}) =
    Plaice.VectWrap(Plaice.scalar_to_scalar_bijector(m))
Plaice.from_unconstrained_vec(m::Union{PositiveMeasure,BetaMeasure}) =
    Plaice.inverse(Plaice.to_unconstrained_vec(m))

function WrenCore._dealias(m::MeasureBase.AsMeasure{<:Distributions.Dirichlet})
    α = only(Distributions.params(Distributions.Distribution(m)))
    return MeasureBase.asmeasure(
        Distributions.Dirichlet(WrenCore._dealias(α); check_args=false),
    )
end

function Plaice.scalar_to_scalar_bijector(m::MeasureBase.Half{<:DistributionMeasure})
    d = Distributions.Distribution(MeasureBase.unhalf(m))
    upper = maximum(d)
    return isfinite(upper) ? Plaice.Untruncate(zero(upper), upper) :
           Plaice.Log(zero(Distributions.partype(d)), 1)
end

include("families.jl")
include("batches.jl")
include("sampling.jl")
include("half_student.jl")
include("parameter_scores.jl")

end # module
