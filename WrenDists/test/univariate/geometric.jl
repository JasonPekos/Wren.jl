using WrenDists
using WrenDists: logdensityof, test_dist, ADTestCase
import DifferentiationInterface as DI
using Distributions
using ForwardDiff
using ReverseDiff
using Mooncake
using Enzyme
using Plaice
using Test

const RUN_REACTANT = !Sys.iswindows()

if RUN_REACTANT
    using Pkg
    Pkg.add("Reactant")
    using Reactant
end

@static if RUN_REACTANT
    @testset "Geometric draw with a traced probability" begin
        sample(p, rng) = (rand(copy(rng), WrenDists.Geometric(p)), rand(rng, Float32))
        tracked(p) = Reactant.to_rarray(p; track_numbers=true)
        rng = Reactant.ReactantRNG(Reactant.to_rarray(UInt64[8675309, 0]))
        compiled = Reactant.@compile sample(tracked(0.2f0), rng)
        for p in (0.2f0, 0.7f0, 1.0f0)
            k, u = compiled(tracked(p), rng)
            @test Float32(k) == floor(log1p(-Float32(u)) / log1p(-p))
        end
    end
end

test_dist(
    "Geometric",
    WrenDists.Geometric(0.3),
    Distributions.Geometric(0.3);
    plaice_zero_allocs=(from_vec, from_unconstrained_vec),
    other_ad_testcases=(let f(x) = logdensityof(WrenDists.Geometric(x[1]), 3)
        ADTestCase(f, [0.3], (), ())
    end,),
)

@testset "Geometric point mass at zero" begin
    @test logdensityof(WrenDists.Geometric(1.0), 0) == 0
    @test ForwardDiff.derivative(p -> logdensityof(WrenDists.Geometric(p), 0), 1.0) == 1
end
