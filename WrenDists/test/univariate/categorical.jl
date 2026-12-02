using WrenDists
using WrenDists: logdensityof, test_dist, ADTestCase
import DifferentiationInterface as DI
using Distributions
import MeasureBase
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

@testset "BatchedCategorical labels" begin
    P = [0.25 0.75; 0.75 0.25]
    d = WrenDists.BatchedCategorical(P)
    @test logdensityof(d, [1.0, 2.0]) == logdensityof(d, [1, 2])
    for x in (0.0, 3.0, 1.5)
        @test logdensityof(d, [x, 2.0]) == -Inf
    end
    @static if RUN_REACTANT
        dr = WrenDists.BatchedCategorical(Reactant.to_rarray(P))
        compiled = Reactant.@compile logdensityof(dr, Reactant.to_rarray([1.0, 2.0]))
        for x in ([1.0, 2.0], [1.5, 2.0], [3.0, 2.0])
            @test Float64(compiled(dr, Reactant.to_rarray(x))) == logdensityof(d, x)
        end
    end
end

@testset "BatchedCategorical mixed precision" begin
    P = Float32[0.17 0.42 0.31; 0.31 0.58 0.29; 0.52 0 0.40]
    score(P, x) = logdensityof(WrenDists.BatchedCategorical(P), x)
    converted(P, x) =
        MeasureBase.logdensityof(MeasureBase.asmeasure(WrenDists.BatchedCategorical(P)), x)
    labels = [1.0, 2.0, 3.0]
    expected = sum(i -> log(Float64(P[Int(labels[i]), i])), eachindex(labels))
    expected_gradient = zero(P)
    for i in eachindex(labels)
        k = Int(labels[i])
        expected_gradient[k, i] = inv(P[k, i])
    end
    for f in (score, converted)
        @test f(P, labels) isa Float64
        @test f(P, labels) ≈ expected rtol=2eps(Float64)
        @test only(Enzyme.gradient(Reverse, p -> f(p, labels), P)) ≈ expected_gradient
        @test f(P, [3.0, 3.0, 1.0]) == -Inf
        @test f(P, [0.0, 2.0, 3.0]) == -Inf
        @static if RUN_REACTANT
            rp, rx = Reactant.to_rarray(P), Reactant.to_rarray(labels)
            compiled = Reactant.@compile f(rp, rx)
            @test Float64(compiled(rp, rx)) ≈ expected rtol=2eps(Float64)
            @test Float64(compiled(rp, Reactant.to_rarray([3.0, 3.0, 1.0]))) == -Inf
            @test Float64(compiled(rp, Reactant.to_rarray([0.0, 2.0, 3.0]))) == -Inf
        end
    end
end

@static if RUN_REACTANT
    @testset "traced categorical draw" begin
        draw(p, seed) = rand(Reactant.ReactantRNG(seed), WrenDists.Categorical(p))
        p = Reactant.to_rarray(Float32[0, 1, 0])
        seed = Reactant.to_rarray(UInt64[83, 0])
        f = Reactant.@compile draw(p, seed)
        @test Float32(f(p, seed)) === 2.0f0
    end
end

test_dist(
    "Categorical",
    WrenDists.Categorical([0.2, 0.3, 0.5]),
    Distributions.Categorical([0.2, 0.3, 0.5]);
    plaice_zero_allocs=(from_vec, from_unconstrained_vec),
    other_ad_testcases=(let f(x) = logdensityof(WrenDists.Categorical(x), 2)
        ADTestCase(f, [0.2, 0.3, 0.5], (), ())
    end,),
)
