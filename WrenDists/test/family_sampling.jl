@testset "improper prior initializations" begin
    for (d, f) in ((Flat{Float32}(), identity), (PositiveFlat{Float32}(), exp))
        u = 4.0f0 .* rand(Xoshiro(468), Float32, 3) .- 2.0f0
        @test rand(Xoshiro(468), d, 3) == f.(u)
        @test rand(Xoshiro(468), WrenCore.iid(d, 3)) == f.(u)
        @test rand(d) isa Float32
        @test logdensityof(d, 1.0f0) === 0.0f0
    end
    @test logdensityof(PositiveFlat(), -0.5) == -Inf
    @test logdensityof(PositiveFlat(), 0.0) == 0.0
    d = TruncatedFlat(-1.0f0, 3.0f0)
    @test rand(Xoshiro(468), d) isa Float32
    @test logdensityof.(Ref(d), [-2, -1, 2, 3, 4]) == [-Inf, 0, 0, 0, -Inf]
    @test logdensityof(TruncatedFlat(1.0, 1.0), 1.0) == -Inf
    @test logdensityof(TruncatedFlat(2.0, 1.0), 1.5) == -Inf
end

@testset "sampling dimensions and conditional normal tails" begin
    @test rand(Xoshiro(12), Normal(0.0f0), Int16(3), UInt8(2)) isa Matrix{Float32}
    for μ in (-8.0, -40.0)
        p = rand(Xoshiro(42))
        x = rand(Xoshiro(42), HalfNormal(μ, 1.0))
        parent = D.Normal(μ, 1.0)
        @test D.logccdf(parent, x) - D.logccdf(parent, 0) ≈ log1p(-p) atol=2e-12
    end
end

@testset "pathwise sampling scores" begin
    for T in (Float32, Float64)
        s = T(0.7)
        noise = randn(Xoshiro(8675309), T)
        f(σ) = rand(Xoshiro(8675309), Normal(zero(σ), σ))
        @test f(s) ≈ s * noise
        @test ForwardDiff.derivative(f, s) ≈ noise
        fsum(σ) = sum(rand(Xoshiro(8675309), WrenCore.iid(Normal(zero(σ), σ), 8)))
        @test ForwardDiff.derivative(fsum, s) ≈ sum(randn(Xoshiro(8675309), T, 8))

        u = Float64(rand(Xoshiro(8675309), T))
        q(a) = D.quantile(D.Gamma(a), u)
        h = 1e-4
        x = T[5, 0.7]
        draw(p) = rand(Xoshiro(8675309), Gamma(p[1], p[2]))
        expected = [x[2] * (q(5+h)-q(5-h)) / (2h), q(5)]
        @test draw(x) ≈ x[2] * q(5) rtol=sqrt(eps(T))
        @test ForwardDiff.gradient(draw, x) ≈ expected rtol=max(1e-6, sqrt(eps(T)))
    end
    rng = Xoshiro(8675309)
    z, u = randn(rng), rand(rng)
    t(ν) = z / sqrt(D.quantile(D.Gamma(ν/2), u) / (ν/2))
    expected = (t(3.2 + 1e-4) - t(3.2 - 1e-4)) / 2e-4
    @test ForwardDiff.derivative(ν -> rand(Xoshiro(8675309), TDist(ν)), 3.2) ≈ expected rtol=1e-6
end
