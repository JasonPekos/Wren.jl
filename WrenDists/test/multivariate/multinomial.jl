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
    @testset "traced multinomial count precision" begin
        n = 2^24
        p1 = prevfloat(1.0f0)
        p = [p1, 1.0f0 - p1]
        score(p, x) = logdensityof(WrenDists.Multinomial(n, p), x)
        rp = Reactant.to_rarray(p)
        for T in (Int, Float32)
            rx = Reactant.to_rarray(T[n, 0])
            f = Reactant.@compile score(rp, rx)
            @test Float32(f(rp, rx)) ≈ n * log(Float64(p1)) rtol=8eps(Float32)
            @test Float32(f(rp, Reactant.to_rarray(T[n, 1]))) == -Inf
        end
    end

    @testset "traced multinomial draw" begin
        draw(p, seed) = rand(Reactant.ReactantRNG(seed), WrenDists.Multinomial(8, p))
        p = Reactant.to_rarray(Float32[0, 1, 0])
        seed = Reactant.to_rarray(UInt64[83, 0])
        f = Reactant.@compile draw(p, seed)
        @test Array(f(p, seed)) == Float32[0, 8, 0]
    end
end

test_dist(
    "Multinomial",
    WrenDists.Multinomial(10, [0.2, 0.3, 0.5]),
    Distributions.Multinomial(10, [0.2, 0.3, 0.5]);
    plaice_zero_allocs=(to_vec, from_vec, to_unconstrained_vec, from_unconstrained_vec),
    # https://github.com/JuliaDiff/ReverseDiff.jl/issues/289
    skipped_adtypes=["ReverseDiff", "ReverseDiffCpl"],
    other_ad_testcases=(
        let f(x) = logdensityof(WrenDists.Multinomial(10, x), [2, 3, 5])
            ADTestCase(f, [0.2, 0.3, 0.5], (), ("ReverseDiff", "ReverseDiffCpl"))
        end,
    ),
)
