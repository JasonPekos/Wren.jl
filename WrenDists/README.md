# WrenDists

WrenDists provides distribution types for Wren models. Each family keeps its own
Julia type, and its parameters keep their individual types. Both `using WrenDists` and
`using Wren.Dists` expose the same families.

Wren models use two operations on these distributions.

  - `Base.rand([rng, ]dist)`
  - `DensityInterface.logdensityof(dist, x)`

WrenDists uses MeasureBase for the underlying measures. WrenDists supplies Wren's
constrained coordinates, batched likelihoods, and differentiable sampling methods.
Use `MeasureBase.asmeasure(d)` to pass a family to code that accepts a MeasureBase measure.

```julia
using WrenDists
import MeasureBase

score(d::Normal, x) = logdensityof(d, x)
d = Normal(0.25f0, 2.0)
score(d, 1.0)
MeasureBase.logdensityof(MeasureBase.asmeasure(d), 1.0)
```

Changing the sampling method can change the draws produced by a fixed seed.
Keep the original project and manifest to reproduce earlier chains.

### Testing this branch

From a checkout of `measurebase-distributions`, start Julia with `julia --project=Wren`
and run `using Pkg; Pkg.instantiate()`.

To try the same wrappers in an existing Wren application before HeterogeneousComputing
0.3 is registered, run these commands in the application's Julia project.

```julia
using Pkg
Pkg.add(url="https://github.com/oschulz/HeterogeneousComputing.jl",
        rev="a6095166801f916cd227a45428f5e52b84729905")
Pkg.develop(path="/path/to/Wren.jl/WrenDists")
```

See https://juliabayes.org/Wren.jl/dev/tutorials/distributions/#wrendists for more information.
