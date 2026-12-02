using WrenDists
using WrenDists: logdensityof
using .FamilyTests: test_dist, ADTestCase
import DifferentiationInterface as DI
using Distributions
using ForwardDiff
using ReverseDiff
using Mooncake
using Enzyme
using Plaice
using Test
using Random: Xoshiro
using .FamilyTests: test_halft_quantile_reactant


for (ν, μ, σ) in ((3.0, 0.0, 2.0), (3.5, -1.5, 0.7), (40.0, 1.0, 2.0))
    test_dist(
        "HalfTDist($ν,$μ,$σ)",
        WrenDists.HalfTDist(ν, μ, σ),
        truncated(μ + σ * Distributions.TDist(ν); lower=0);
        plaice_zero_allocs=(from_vec, from_unconstrained_vec),
        other_ad_testcases=(
            let f(x) = logdensityof(WrenDists.HalfTDist(x[1], x[2], x[3]), 1.0)
                ADTestCase(f, [ν, μ, σ], (), ())
            end,
        ),
    )
end

@testset "HalfTDist keeps Float32" begin
    d = WrenDists.HalfTDist(4.0f0, -1.0f0, 2.0f0)
    @test rand(Xoshiro(468), d) isa Float32
    @test logdensityof(d, 1.0f0) isa Float32
    @test logdensityof(d, 1.0f0) ≈ logdensityof(WrenDists.HalfTDist(4.0, -1.0, 2.0), 1.0)
end

@testset "HalfTDist parameter scores across the centre" begin
    score(p) = logdensityof(WrenDists.HalfTDist(p...), 1.0)
    tape = ReverseDiff.compile(ReverseDiff.GradientTape(score, [4.0, 0.0, 1.3]))
    for p in ([2.0, -2.0, 2.0], [3.5, 1.0, 0.7])
        g = zero(p)
        ReverseDiff.gradient!(g, tape, p)
        @test g ≈ ForwardDiff.gradient(score, p)
        ν, μ, σ = p
        reference(n) = logpdf(truncated(μ + σ * Distributions.TDist(n); lower=0), 1.0)
        h = 1e-4
        @test g[1] ≈ (reference(ν+h) - reference(ν-h)) / (2h) rtol = 1e-6
    end
    if RUN_REACTANT
        FamilyTests.test_halft_parameters_reactant()
    end
end

@testset "HalfTDist sampling" begin
    us = (0.01, 0.1, 0.3, 0.5, 0.9, 0.99)
    for (ν, μ, σ) in (
        (3.0, 0.0, 2.0),
        (3.5, -1.5, 0.7),
        (40.0, 1.0, 2.0),
        (1.0, 0.0, 1.0),
        (3.0, -8.0, 1.0),
    )
        d = WrenDists.HalfTDist(ν, μ, σ)
        mass = ccdf(Distributions.TDist(ν), -μ / σ)
        xs = [MeasureBase.invcsmf(d, u) for u in us]
        for (u, x) in zip(us, xs)
            @test x >= 0
            @test ccdf(Distributions.TDist(ν), (x - μ) / σ) / mass ≈ u rtol = 1e-8
        end
        @test issorted(xs; rev=true)
        # The whole mass lies above the draw at `u = 1`, which rounding can place
        # either side of zero.
        @test 0 <= MeasureBase.invcsmf(d, 1.0) <= 1e-12 * σ
        if RUN_REACTANT
            test_halft_quantile_reactant(d, us)
        end
    end
    for (ν, μ, σ) in ((50.0f0, -30.0f0, 0.5f0), (200.0, -1000.0, 0.7))
        d = WrenDists.HalfTDist(ν, μ, σ)
        p = oftype(ν, 0.5)
        x = MeasureBase.invcsmf(d, p)
        @test isfinite(x)
        @test MeasureBase.csmf(d, x) ≈ p rtol = 3sqrt(eps(p))
    end
end
