using WrenDists
using WrenDists: logdensityof, test_dist, ADTestCase
import DifferentiationInterface as DI
using Distributions
import MeasureBase as MB
using ForwardDiff
using ReverseDiff
using Mooncake
using Enzyme
using Plaice
using Test
using Random: Xoshiro

const RUN_REACTANT = !Sys.iswindows()

if RUN_REACTANT
    using Pkg
    Pkg.add("Reactant")
    using Reactant
end

test_dist(
    "Poisson",
    WrenDists.Poisson(7.0),
    Distributions.Poisson(7.0);
    plaice_zero_allocs=(from_vec, from_unconstrained_vec),
    other_ad_testcases=(let f(x) = logdensityof(WrenDists.Poisson(x[1]), 7)
        ADTestCase(f, [7.0], (), ())
    end,),
)

test_dist(
    "Poisson{Int}",
    WrenDists.Poisson{Int}(7.0),
    Distributions.Poisson(7.0);
    plaice_zero_allocs=(from_vec, from_unconstrained_vec),
    other_ad_testcases=(let f(x) = logdensityof(WrenDists.Poisson{Int}(x[1]), 7)
        ADTestCase(f, [7.0], (), ())
    end,),
)

test_dist(
    "PoissonLog",
    WrenDists.PoissonLog(log(7.0)),
    Distributions.Poisson(7.0);
    plaice_zero_allocs=(from_vec, from_unconstrained_vec),
    other_ad_testcases=(let f(x) = logdensityof(WrenDists.PoissonLog(x[1]), 7)
        ADTestCase(f, [log(7.0)], (), ())
    end,),
)

test_dist(
    "PoissonLog{Int}",
    WrenDists.PoissonLog{Int}(log(7.0)),
    Distributions.Poisson(7.0);
    plaice_zero_allocs=(from_vec, from_unconstrained_vec),
    other_ad_testcases=(let f(x) = logdensityof(WrenDists.PoissonLog{Int}(x[1]), 7)
        ADTestCase(f, [log(7.0)], (), ())
    end,),
)

test_dist(
    "BatchedPoisson",
    WrenDists.BatchedPoisson([1.0, 3.0, 7.0]),
    Distributions.product_distribution(Distributions.Poisson.([1.0, 3.0, 7.0]));
    other_ad_testcases=(
        let
            f(x) = logdensityof(WrenDists.BatchedPoisson(x), [1.0, 2.0, 8.0])
            ADTestCase(f, [1.0, 3.0, 7.0], (), ())
        end,
        let
            f(x) = logdensityof(WrenDists.BatchedPoisson(x), [0.0, 0.0])
            ADTestCase(f, [0.0, 1.0], (), ())
        end,
    ),
)

test_dist(
    "BatchedPoissonLog",
    WrenDists.BatchedPoissonLog(log.([1.0, 3.0, 7.0])),
    Distributions.product_distribution(Distributions.Poisson.([1.0, 3.0, 7.0]));
    other_ad_testcases=(
        let
            f(x) = logdensityof(WrenDists.BatchedPoissonLog(x), [1.0, 2.0, 8.0])
            ADTestCase(f, log.([1.0, 3.0, 7.0]), (), ())
        end,
        let
            f(x) = logdensityof(WrenDists.BatchedPoissonLog(x), [0.0, 0.0])
            ADTestCase(f, [-Inf, 0.0], (), ())
        end,
    ),
)

@testset "(Batched)Poisson(Log) rand output type" begin
    for (dist, elt) in (
        # Basic cases
        (WrenDists.Poisson(7.0), Float64),
        (WrenDists.Poisson{Int}(7.0), Int),
        (WrenDists.PoissonLog(log(7.0)), Float64),
        (WrenDists.PoissonLog{Int}(log(7.0)), Int),
        # Check that if unspecified, int params are promoted to float return values
        (WrenDists.Poisson(7), Float64),
        (WrenDists.PoissonLog(7), Float64),
        # F32
        (WrenDists.Poisson(7.0f0), Float32),
        (WrenDists.Poisson{Float32}(7.0f0), Float32),
        (WrenDists.Poisson{Int}(7.0f0), Int),
        (WrenDists.PoissonLog(log(7.0f0)), Float32),
        (WrenDists.PoissonLog{Float32}(log(7.0f0)), Float32),
        (WrenDists.PoissonLog{Int}(log(7.0f0)), Int),
    )
        @test eltype(dist) == elt
        @test rand(dist) isa elt
    end
    for (batched_dist, elt) in (
        (WrenDists.BatchedPoisson([7.0]), Float64),
        (WrenDists.BatchedPoisson{Int}([7.0]), Int),
        (WrenDists.BatchedPoissonLog([log(7.0)]), Float64),
        (WrenDists.BatchedPoissonLog{Int}([log(7.0)]), Int),
        (WrenDists.BatchedPoisson([7]), Float64),
        (WrenDists.BatchedPoissonLog([7]), Float64),
        (WrenDists.BatchedPoisson([7.0f0]), Float32),
        (WrenDists.BatchedPoissonLog([7.0f0]), Float32),
        (WrenDists.BatchedPoisson{Int}([7.0f0]), Int),
        (WrenDists.BatchedPoissonLog{Int}([7.0f0]), Int),
        (WrenDists.BatchedPoisson{Float32}([7.0f0]), Float32),
        (WrenDists.BatchedPoissonLog{Float32}([7.0f0]), Float32),
    )
        @test rand(batched_dist) isa Vector{elt}
    end
end

@testset "Poisson sampling beyond maxintfloat" begin
    # Counts this large cannot step by one in their float type, which used to hang `rand`.
    for λ in (1.0f8, 1.0f12, 1.0e17),
        d in (
            WrenDists.Poisson(λ),
            WrenDists.Poisson{Int}(λ),
            WrenDists.PoissonLog(log(λ)),
            WrenDists.PoissonLog{Int}(log(λ)),
        )

        xs = [rand(Xoshiro(i), d) for i in 1:1_000]
        @test eltype(xs) == eltype(d)
        @test all(x -> isinteger(x) && x >= 0, xs)
        @test isapprox(mean(xs), λ; rtol=1e-3)
    end
end

@testset "Poisson integer draws saturate at typemax" begin
    for d in (
        WrenDists.Poisson{Int32}(1e10),
        WrenDists.Poisson{Int32}(1.0f10),
        WrenDists.PoissonLog{Int32}(log(1e10)),
        WrenDists.Poisson{Int16}(1e6),
    )
        R = eltype(d)
        xs = [rand(Xoshiro(i), d) for i in 1:100]
        @test eltype(xs) == R
        @test all(==(typemax(R)), xs)
    end
end

@testset "batched Poisson support (issue #158)" begin
    for (scalar, batched, rates) in (
        (WrenDists.Poisson, WrenDists.BatchedPoisson, [0.0, 1.0]),
        (WrenDists.PoissonLog, WrenDists.BatchedPoissonLog, [-Inf, 0.0]),
    )
        d = batched(rates)
        points = [[0.0, 0.0], [1.0, 0.0], [0.0, 0.5], [0.0, -2.0], [0.0, Inf]]
        for x in points
            @test logdensityof(d, x) == sum(logdensityof.(scalar.(rates), x))
        end
        RUN_REACTANT && WrenDists.test_dist_reactant(d, points)
    end
end

@testset "PoissonLog accuracy vs analytical BigFloat" begin
    ref(logλ, k) = Float64(k * big(logλ) - exp(big(logλ)) - WrenDists.loggamma(big(k) + 1))
    # Note: above 1e20 it starts to drift anyway. See #319.
    for k in (1, 2, 15, 16, 17, 100, 1e4, 1e10, 1e15, 1e20), logλ in log(k) .+ (-1, 0, 1)
        @test logdensityof(WrenDists.PoissonLog(logλ), k) ≈ ref(logλ, k) rtol = 1e-8
    end
end

@testset "PoissonLog BigFloat rates" begin
    setprecision(256) do
        for n in (63, 1_000_000, 1_000_000_000_000)
            η = log(BigFloat(n))
            value, score = setprecision(608) do
                p = BigFloat(η)
                (n * p - exp(p) - WrenDists.loggamma(BigFloat(n) + 1), n - exp(p))
            end
            for x in (n, Float64(n), BigFloat(n))
                f(p) = logdensityof(WrenDists.PoissonLog(p), x)
                tol = 32n * eps(η)
                @test f(η) ≈ value atol=tol rtol=0
                @test ForwardDiff.derivative(f, η) ≈ score atol=tol rtol=0
            end
        end
    end
end

@testset "PoissonLog measure in the far tail" begin
    μ(η) = MB.asmeasure(WrenDists.PoissonLog{Int}(η))
    f(η) = MB.logdensityof(μ(η), 1)
    @test f(-1000.0) == -1000.0
    @test ForwardDiff.derivative(f, -1000.0) == 1
    @test MB.massof(μ(-1000.0)) == 1
    @test MB.logdensityof(μ(-1000.0), -1) == -Inf
    @test rand(Xoshiro(468), Float32, μ(0.0f0)) ===
          rand(Xoshiro(468), WrenDists.PoissonLog{Int}(0.0f0))
    @test eltype(rand(Xoshiro(468), Float32, μ(0.0f0)^3)) === Int
end

@testset "Typed Poisson products at zero counts" begin
    @test rand(Xoshiro(468), WrenDists.Poisson{BigInt}(4)) isa BigInt
    @test rand(Xoshiro(468), WrenDists.Poisson{BigInt}(-1)) == WrenDists.INVALID_INT_VALUE
    for (family, rates, expected) in (
        (WrenDists.BatchedPoisson{Int}, [0.0, 1.0], [-1.0, -1.0]),
        (WrenDists.BatchedPoissonLog{Int}, [-Inf, 0.0], [0.0, -1.0]),
    )
        x = zeros(2)
        f(p) = logdensityof(family(p), x)
        @test first(Enzyme.gradient(Reverse, f, rates)) ≈ expected
        @test only(Enzyme.autodiff(Forward, f, Duplicated(rates, ones(2)))) ≈ sum(expected)
        RUN_REACTANT && WrenDists.test_dist_reactant(family(rates), [x, [1.0, 0.0]])
    end
end

@static if RUN_REACTANT
    @testset "Poisson scores with traced counts" begin
        logmass(k) = logdensityof(WrenDists.PoissonLog(0.0f0), k)
        counts = Reactant.to_rarray(Float32[0, 1])
        scores = Array(Reactant.@jit logmass.(counts))
        @test scores == Float32[-1, -1]
        @test eltype(scores) === Float32
        score(x) = sum(y -> logdensityof(WrenDists.PoissonLog(0.5f0), y), x)
        slopes = only(Reactant.@jit Enzyme.gradient(Reverse, score, counts))
        γ = Float32(Base.MathConstants.eulergamma)
        @test Array(slopes) ≈ [0.5f0 + γ, 0.5f0 + γ - 1]

        mixed_logmass(k) = logdensityof(WrenDists.Poisson(30.0f0), k)
        k = Reactant.to_rarray(31.0; track_numbers=true)
        observed = Float64(Reactant.@jit mixed_logmass(k))
        @test observed ≈ logpdf(Distributions.Poisson(30.0), 31) rtol = 16eps()
    end

    @testset "Poisson draws with a traced rate" begin
        sample(λ, rng) =
            (rand(rng, WrenDists.Poisson(λ)), rand(rng, WrenDists.Poisson{Int}(λ)))
        tracked(x) = Reactant.to_rarray(x; track_numbers=true)
        rng = Reactant.ReactantRNG(Reactant.to_rarray(UInt64[8675309, 0]))
        compiled = Reactant.@compile sample(tracked(0.0f0), rng)
        a, b = compiled(tracked(0.0f0), rng)
        @test Reactant.unwrapped_eltype(a) === Float32
        @test Reactant.unwrapped_eltype(b) === Int
        @test Float32(a) == Int(b) == 0
        a, b = compiled(tracked(-1.0f0), rng)
        @test isnan(Float32(a))
        @test Int(b) == WrenDists.INVALID_INT_VALUE
    end
end

@testset "PoissonLog edge cases" begin
    for (logλ, k, expected) in (
        (log(7.0), 2.5, -Inf),
        (log(7.0), -1, -Inf),
        (-Inf, 0, 0.0),
        (-Inf, 3, -Inf),
        # The true value (about -7e308) is too large for Float64.
        (0.0, 1e306, -Inf),
    )
        @test logdensityof(WrenDists.PoissonLog(logλ), k) == expected
    end
    # `log(k!)` overflows here, but the log-mass does not.
    @test isfinite(logdensityof(WrenDists.PoissonLog(log(1e306)), 1e306))
    d = WrenDists.PoissonLog(0.5)
    for seed in (-1.0, 1.0)
        y = logdensityof(d, ForwardDiff.Dual(0.0, seed))
        @test ForwardDiff.value(y) == logdensityof(d, 0.0)
        @test only(ForwardDiff.partials(y)) ≈ seed * (0.5 + Base.MathConstants.eulergamma)
    end
end

@testset "PoissonLog Enzyme gradient when exp(logλ) overflows" begin
    # The gradient wrt logλ is `k - exp(logλ)`. Here `exp(logλ)` overflows but the gradient
    # itself does not.
    for (logλ, k) in ((710.0, 1e308), (88.8f0, 3.0f38))
        f(x) = logdensityof(WrenDists.PoissonLog(x), k)
        grad = Enzyme.autodiff(Reverse, f, Active, Active(logλ))[1][1]
        expected = oftype(logλ, big(k) - exp(big(logλ)))
        @test isfinite(grad)
        @test grad ≈ expected rtol = 1e-4
    end
end
