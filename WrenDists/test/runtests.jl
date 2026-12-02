module WrenDistsTests

using WrenDists
using LinearAlgebra: Diagonal, I
using Random: AbstractRNG, Xoshiro
using Test
import Distributions as D
import ForwardDiff
import MeasureBase as MB
import Plaice
import WrenCore

@testset "WrenDists" begin
    @testset "constructor identity" begin
        @test all(
            n -> getproperty(WrenDists, n) === getproperty(WrenCore.Dists, n),
            filter(!=(:Dists), names(WrenCore.Dists)),
        )
        @test WrenDists.Normal() isa MB.AbstractMeasure
        @test logdensityof === WrenCore.logdensityof
    end
    include("families.jl")
    include("family_sampling.jl")
    include("regressions.jl")
end

end # module

module WrenFamilyTests

using Test
import WrenCore
import MeasureBase
import SpecialFunctions

const RUN_REACTANT = !Sys.iswindows()
if RUN_REACTANT
    using Reactant
end
include("family_tests.jl")

@testset "Family regressions" begin
    include("precision.jl")
    include("sampling.jl")
    RUN_REACTANT && include("traced_parameters.jl")

    # Continuous unconstrained
    include("univariate/normal.jl")
    include("univariate/laplace.jl")
    include("univariate/cauchy.jl")
    include("univariate/logistic.jl")
    include("univariate/tdist.jl")
    include("univariate/flat.jl")

    # Continuous positive
    include("univariate/lognormal.jl")
    include("univariate/exponential.jl")
    include("univariate/weibull.jl")
    include("univariate/gamma.jl")
    include("univariate/inversegamma.jl")
    include("univariate/halfnormal.jl")
    include("univariate/halfcauchy.jl")
    include("univariate/halftdist.jl")
    include("univariate/positiveflat.jl")

    # Continuous bounded
    include("univariate/beta.jl")
    include("univariate/uniform.jl")
    include("univariate/truncatedflat.jl")

    # Discrete univariate
    include("univariate/bernoulli.jl")
    include("univariate/categorical.jl")
    include("univariate/binomial.jl")
    include("univariate/poisson.jl")
    include("univariate/geometric.jl")
    include("univariate/negativebinomial.jl")

    # Multivariate
    include("multivariate/mvnormalscale.jl")
    include("multivariate/dirichlet.jl")
    include("multivariate/multinomial.jl")

    include("independent.jl")
end

end # module
