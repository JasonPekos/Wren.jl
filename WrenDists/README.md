# WrenDists

WrenDists provides the distribution names used by existing Wren models.
`using WrenDists` loads the same constructors exposed by `Wren.Dists`, together
with their MeasureBase and Distributions implementations.

```julia
using Random: Xoshiro
using WrenDists

d = Normal(0.0f0, 2.0f0)
x = rand(Xoshiro(12), d)
logdensityof(d, x)
```

`rand([rng,] d)` samples a proper distribution in its parameter precision.
`Flat{T}()` and `PositiveFlat{T}()` retain Wren's initialization laws for
improper priors. They draw `u` uniformly from `(-2, 2)` and return `u` or
`exp(u)`, respectively.

Model syntax and distribution parameters stay the same. Concrete Julia types
and their fields can differ. Use `rand` and `logdensityof` with the returned
measure. For exact replay of a chain, keep its original environment and seed.

The supported family names and parameterizations are listed in the [Wren distribution documentation](https://juliabayes.org/Wren.jl/dev/tutorials/distributions/).
