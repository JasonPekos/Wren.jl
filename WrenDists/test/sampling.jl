using WrenDists, Distributions, ForwardDiff, ReverseDiff, Mooncake, Enzyme, Test
using Random: Xoshiro
import DifferentiationInterface as DI

@testset "Sampling noise under AD: $T" for T in (Float32, Float64)
    x = T[0.7]
    z = randn(Xoshiro(8675309), T)
    zs = randn(Xoshiro(8675309), T, 8)
    es = -log.(rand(Xoshiro(8675309), T, 2, 4))
    cases = (
        (
            "Normal",
            s -> rand(Xoshiro(8675309), WrenDists.Normal(zero(only(s)), only(s))),
            z,
        ),
        (
            "IID Normal",
            s -> sum(
                rand(
                    Xoshiro(8675309),
                    FamilyTests.Independent(
                        WrenCore.iid(WrenDists.Normal(zero(only(s)), only(s)), (8,)),
                    ),
                ),
            ),
            sum(zs),
        ),
        (
            "BatchedExponential",
            s -> sum(
                rand(Xoshiro(8675309), FamilyTests.BatchedExponential(fill(only(s), 2, 4))),
            ),
            sum(es),
        ),
    )
    backends = FamilyTests.TESTED_ADTYPES
    @testset "$name / $adname" for (name, f, expected) in cases,
        (adname, backend) in backends

        value, gradient = DI.value_and_gradient(f, backend, x)
        @test value ≈ f(x) rtol = 1e-5
        @test gradient ≈ [expected] rtol = 1e-5
    end
end

@testset "Gamma sampling gradients: $T" for T in (Float32, Float64)
    # An integer shape terminates the fraction before its shape derivative settles.
    x = T[5.0, 0.7]
    u = Float64(rand(Xoshiro(8675309), T))
    q = quantile(Distributions.Gamma(5.0), u)
    h = 1e-4
    dq =
        (
            quantile(Distributions.Gamma(5.0 + h), u) -
            quantile(Distributions.Gamma(5.0 - h), u)
        ) / (2h)
    expected = [x[2] * dq, q]
    draw(p) = rand(Xoshiro(8675309), WrenDists.Gamma(p[1], p[2]))
    backends = FamilyTests.TESTED_ADTYPES
    @testset "$name" for (name, backend) in backends
        value, gradient = DI.value_and_gradient(draw, backend, x)
        @test value ≈ x[2] * q rtol = sqrt(eps(T))
        @test gradient ≈ expected rtol = max(1e-6, sqrt(eps(T)))
    end
end

@testset "TDist shape sampling gradient" begin
    rng = Xoshiro(8675309)
    z, u = randn(rng), rand(rng)
    reference(v) = z / sqrt(Distributions.quantile(Distributions.Gamma(v / 2), u) / (v / 2))
    h = 1e-4
    expected = (reference(3.2 + h) - reference(3.2 - h)) / (2h)
    draw(v) = rand(Xoshiro(8675309), WrenDists.TDist(only(v), zero(only(v)), one(only(v))))
    backends = FamilyTests.TESTED_ADTYPES
    @testset "$name" for (name, backend) in backends
        @test DI.gradient(draw, backend, [3.2]) ≈ [expected] rtol = 1e-6
    end
end

@testset "Gamma and TDist draws reuse a ReverseDiff tape across shapes" begin
    p = rand(Xoshiro(8675309))
    rng = Xoshiro(8675309)
    z, u = randn(rng), rand(rng)
    cases = (
        (
            v -> rand(Xoshiro(8675309), WrenDists.Gamma(only(v), 0.7)),
            a -> 0.7 * quantile(Distributions.Gamma(a), p),
        ),
        (
            v -> rand(Xoshiro(8675309), WrenDists.TDist(only(v))),
            a -> z / sqrt(quantile(Distributions.Gamma(a/2), u) / (a/2)),
        ),
    )
    for (draw, ref) in cases,
        ad in (DI.AutoReverseDiff(), DI.AutoReverseDiff(; compile=true))

        prep = DI.prepare_gradient(draw, ad, [2.4])
        for α in (0.65, 2.4, 5.0, 12.0)
            h = 2e-5 * α
            value, g = DI.value_and_gradient(draw, prep, ad, [α])
            @test value ≈ ref(α)
            @test only(g) ≈ (ref(α + h) - ref(α - h)) / (2h) rtol = 1e-7
        end
    end
end
