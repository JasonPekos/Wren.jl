import Distributions as D
import Enzyme
import ForwardDiff
import WrenDists as W

@testset "traced distribution parameters" begin
    for (family, reference, parameters, x) in (
        (W.Gamma, D.Gamma, (2.5, 0.7), 1.2),
        (W.Beta, D.Beta, (1.0, 3.5), 0.8),
        (W.InverseGamma, D.InverseGamma, (2.5, 0.7), 1.2),
        (W.Weibull, D.Weibull, (1.5, 2.0), 0.6),
        (W.Cauchy, D.Cauchy, (1.0, 2.0), 0.6),
        (W.Laplace, D.Laplace, (1.0, 2.0), 0.6),
        (W.Logistic, D.Logistic, (1.0, 2.0), 0.6),
        (W.Uniform, D.Uniform, (0.0, 2.0), 0.6),
        (W.NegativeBinomial, D.NegativeBinomial, (2.5, 0.4), 3),
        (W.Geometric, D.Geometric, (0.3,), 4),
        (W.Bernoulli, D.Bernoulli, (0.3,), 1),
        (p -> W.Binomial(5, p), p -> D.Binomial(5, p), (0.3,), 2),
    )
        score(p...) = W.logdensityof(family(p...), x)
        value_and_gradient(p...) =
            (score(p...), Enzyme.gradient(Enzyme.Reverse, score, p...))
        p = map(v -> Reactant.to_rarray(v; track_numbers=true), parameters)
        value, gradient = Reactant.@jit value_and_gradient(p...)
        expected = θ -> D.logpdf(reference(θ...), x)
        @test Float64(value) ≈ expected(parameters)
        @test collect(Float64.(gradient)) ≈
              ForwardDiff.gradient(expected, collect(parameters))
    end
end
