@testset "public family densities and draws" begin
    p = Float32[0.2, 0.3, 0.5]
    α = Float32[1.1, 2.2, 0.8]
    μ = Float32[0.3, -0.5]
    L = Float32[1.2 0; -0.6 0.7]
    refs = (
        (Normal(1f0, 2f0), D.Normal(1f0, 2f0)),
        (LogNormal(0.1f0), D.LogNormal(0.1f0, 1f0)),
        (Laplace(1f0), D.Laplace(1f0, 1f0)),
        (Cauchy(1f0), D.Cauchy(1f0, 1f0)),
        (Logistic(1f0), D.Logistic(1f0, 1f0)),
        (Uniform(-1f0, 3f0), D.Uniform(-1f0, 3f0)),
        (Beta(2f0, 3f0), D.Beta(2f0, 3f0)),
        (Gamma(2f0), D.Gamma(2f0, 1f0)),
        (InverseGamma(2f0), D.InverseGamma(2f0, 1f0)),
        (Exponential(2f0), D.Exponential(2f0)),
        (Weibull(2f0, 3f0), D.Weibull(2f0, 3f0)),
        (TDist(3f0, 2f0, 0.5f0), 2f0 + 0.5f0 * D.TDist(3f0)),
        (HalfTDist(3f0, -0.2f0, 0.7f0), D.truncated(-0.2f0 + 0.7f0 * D.TDist(3f0); lower=0f0)),
        (HalfNormal(-1f0, 2f0), D.truncated(D.Normal(-1f0, 2f0); lower=0f0)),
        (HalfCauchy(0.8f0, 2f0), D.truncated(D.Cauchy(0.8f0, 2f0); lower=0f0)),
        (Dirichlet(α), D.Dirichlet(α)),
        (MvNormalScale(μ, L), D.MvNormal(μ, L * L')),
        (Bernoulli(0.3f0), D.Bernoulli(0.3f0)),
        (BernoulliLogit(0.4f0), D.BernoulliLogit(0.4f0)),
        (Binomial(9, 0.3f0), D.Binomial(9, 0.3f0)),
        (BinomialLogit(9, -0.4f0), D.Binomial(9, inv(1 + exp(0.4f0)))),
        (NegativeBinomial(3f0, 0.4f0), D.NegativeBinomial(3f0, 0.4f0)),
        (Poisson(3f0), D.Poisson(3f0)),
        (PoissonLog(0.8f0), D.Poisson(exp(0.8f0))),
        (Geometric(0.3f0), D.Geometric(0.3f0)),
        (Categorical(p), D.Categorical(p)),
        (Multinomial(8, p), D.Multinomial(8, p)),
    )
    @testset "$(nameof(typeof(ref)))" for (d, ref) in refs
        x = rand(Xoshiro(468), d)
        @test x == rand(Xoshiro(468), d)
        @test eltype(x) == Float32
        @test D.insupport(ref, x)
        @test logdensityof(d, x) isa Float32
        @test logdensityof(d, x) ≈ D.logpdf(ref, x) atol=5f-6
        z, jac = Plaice.with_logabsdet_jacobian(Plaice.to_unconstrained_vec(d), x)
        x2, inv_jac = Plaice.with_logabsdet_jacobian(Plaice.from_unconstrained_vec(d), z)
        @test eltype(z) == eltype(x2) == Float32
        @test typeof(jac) == typeof(inv_jac) == Float32
        @test x2 ≈ x
        @test jac ≈ -inv_jac atol=5f-6
    end
    @test rand(Xoshiro(1), TDist(4f0)) === rand(Xoshiro(1), TDist(4f0, 0f0, 1f0))
end
