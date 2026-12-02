# [Distributions](@id distributions)

To define Wren models, you will (probably...) need to use a few probability distributions.

## [Built-in distributions](@id wrendists)

Use `using Wren.Dists` to load Wren's [model constructors](@ref reference-distributions).
Existing models can keep `using WrenDists`. The standalone package exports the same constructors as `Wren.Dists`.
They return MeasureBase measures. For example, `Normal(μ, σ)` wraps the normal distribution from Distributions.jl.
`@iid` builds an independent power of the measure, and `@batch` evaluates independent likelihood contributions with indexed parameters.

`Flat()` and `PositiveFlat()` are improper priors. Wren draws their initial values from a uniform interval in unconstrained coordinates.

## Distributions.jl

You can also use all the distributions from [Distributions.jl](https://juliastats.org/Distributions.jl/stable/), as they already obey the interface above.

This is useful if you just want a familiar interface and don't need any of the features of Wren's built-in distributions.
Indeed, Wren promises that `@batch` will still work _correctly_ with these distributions; it's just that it will fall back to using `product_distribution`, which won't give you any speedups over the unbatched loop.

## Custom distributions

Wren has a fully generic interface which allows you to create custom distributions so long as they provide:

  - `Base.rand(rng, dist)`
  - `DensityInterface.logdensityof(dist, sample)`

For more information and a worked example, please see the [custom distributions page](@ref custom-distributions).
