@testset "support and parameterization" begin
    for (m, point) in ((LogNormal(0f0), 0f0), (Gamma(2f0), -1f0),
                       (Bernoulli(0.2), 2.0), (Binomial(5, 0.3), 0.5),
                       (Poisson(2.0), -1.0), (Categorical([0.3,0.7]), 1.5))
        @test logdensityof(m, point) == -Inf
    end
    @test logdensityof(Bernoulli(1.0), 1.0) == logdensityof(Bernoulli(0.0), 0.0) == 0
    @test ForwardDiff.derivative(a -> logdensityof(Beta(a, 1.0), 0.25), 1.0) ≈ 1 + log(0.25)
    for T in (Float32, Float64)
        b = T(0.75) * floatmax(T)
        @test logdensityof(Laplace(zero(T), b), zero(T)) ≈ -log(T(2)) - log(b)
        x = 2 * sqrt(floatmax(T))
        @test logdensityof(TDist(one(T)), x) ≈ -log(T(π)) - 2log(hypot(one(T),x))
        fixed = MvNormalScale(T[], Diagonal(T[]))
        @test logdensityof(fixed, T[]) == 0
    end
    @test_throws DimensionMismatch MvNormalScale(zeros(3), ones(2,2))
    @test_throws DimensionMismatch MvNormalScale(zeros(3), Diagonal(ones(2)))
end

@testset "logit and log-rate counts" begin
    for η in (-100.0, -40.0, 40.0, 100.0), y in (0,1)
        s = y == 1 ? 1 : -1
        expected = -log1p(exp(-s*η))
        for f in (v -> BernoulliLogit(v), v -> BinomialLogit(1, v))
            @test logdensityof(f(η), y) ≈ expected rtol=1e-12 atol=0
            @test ForwardDiff.derivative(v -> logdensityof(f(v), y),η) ≈ s/(1+exp(s*η)) rtol=1e-12 atol=0
        end
    end
    @test logdensityof(BinomialLogit(0, Inf), 0) == 0
    @test logdensityof(PoissonLog(-Inf), 0) == 0
    @test logdensityof(PoissonLog(-Inf), 3) == -Inf
    @test logdensityof(PoissonLog(log(7.0)), 2.5) == -Inf
    for T in (Float32, Float64, Int16), f in (Poisson, PoissonLog)
        @test rand(Xoshiro(468), f{T}(2.0f0)) isa T
    end
    @test rand(Xoshiro(468), Poisson{Int16}(1e6)) == typemax(Int16)
    @test rand(Xoshiro(468), PoissonLog{Int32}(log(1e10))) == typemax(Int32)
    @test isfinite(logdensityof(PoissonLog(log(1e306)), 1e306))
    for (η, k) in ((710.0, 1e308), (88.8f0, 3f38))
        @test ForwardDiff.derivative(v -> logdensityof(PoissonLog(v),k),η) ≈ oftype(η,big(k)-exp(big(η))) rtol=1e-4
    end
end
