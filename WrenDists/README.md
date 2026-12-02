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

On Julia 1.12 or later, start `julia --project=Wren` from a checkout of
`measurebase-distributions` and run `using Pkg; Pkg.instantiate()`.

To try the wrappers in an existing Wren application before the dependencies are
registered, install the branch's pinned revisions in the application's Julia project.
Julia 1.10 needs the explicit MeasureBase pin.

```julia
using Pkg, TOML
wrendists = "/path/to/Wren.jl/WrenDists"
mb = TOML.parsefile(joinpath(wrendists, "Project.toml"))["sources"]["MeasureBase"]
Pkg.add(url="https://github.com/oschulz/HeterogeneousComputing.jl",
        rev="a6095166801f916cd227a45428f5e52b84729905")
Pkg.add(url=mb["url"], rev=mb["rev"])
Pkg.develop(path=wrendists)
```

See https://juliabayes.org/Wren.jl/dev/tutorials/distributions/#wrendists for more information.
