# [Distributions](@id reference-distributions)

This page lists [Wren's built-in distributions](@ref wrendists).

Import these constructors with `using Wren.Dists`. In [a `@batch` loop](@ref batched), Wren sums the component log densities of the independent product.
The standalone package `WrenDists` exports these same MeasureBase-backed constructors. Existing model imports work with either spelling.

## Univariate

### Continuous unbounded

```@docs
Wren.Dists.Normal
Wren.Dists.Laplace
Wren.Dists.Cauchy
Wren.Dists.Logistic
Wren.Dists.TDist
Wren.Dists.Flat
```

### Continuous $\mathbb{R}^+$

```@docs
Wren.Dists.LogNormal
Wren.Dists.Exponential
Wren.Dists.Gamma
Wren.Dists.InverseGamma
Wren.Dists.Weibull
Wren.Dists.HalfNormal
Wren.Dists.HalfCauchy
Wren.Dists.HalfTDist
Wren.Dists.PositiveFlat
```

### Continuous bounded

```@docs
Wren.Dists.Uniform
Wren.Dists.Beta
Wren.Dists.TruncatedFlat
```

### Discrete

```@docs
Wren.Dists.Bernoulli
Wren.Dists.BernoulliLogit
Wren.Dists.Binomial
Wren.Dists.BinomialLogit
Wren.Dists.NegativeBinomial
Wren.Dists.Poisson
Wren.Dists.PoissonLog
Wren.Dists.Categorical
Wren.Dists.Geometric
```

## Multivariate

```@docs
Wren.Dists.MvNormalScale
Wren.Dists.Dirichlet
Wren.Dists.Multinomial
```
