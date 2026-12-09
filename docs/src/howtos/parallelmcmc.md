# [ParallelMCMC](@id parallelmcmc)

[ParallelMCMC.jl](https://juliabayes.org/ParallelMCMC.jl/stable/) provides MALA samplers.
Its `ParallelMALASampler` parallelises MALA within a single chain.
It draws the random numbers for a block of `T` transitions up front.
It then solves for all `T` states at once with DEER, a Newton method whose linear solves are parallel scans.
With Reactant, each DEER iteration compiles into one program that evaluates all `T` states together.

Load ParallelMCMC and Reactant to sample Wren models with it:

```@example parallelmcmc; continued=true
using Wren
using Wren.Dists: Normal, LogNormal
using Random: Xoshiro
using ParallelMCMC
using Reactant
import Enzyme # Wren's default AD backend.
import FlexiChains

@wren function regression(x, y)
    α ~ Normal(0.0, 10.0)
    β ~ Normal(0.0, 10.0)
    σ ~ LogNormal(0.0, 1.0)
    μ = α .+ β .* x
    @batch for i in eachindex(y)
        @observe y[i] ~ Normal(μ[i], σ)
    end
end

rng = Xoshiro(1)
x = randn(rng, 100)
y = 1.0 .+ 2.0 .* x .+ 0.5 .* randn(rng, 100)
model = regression(x, y)
```

MALA is sensitive to its step size, and `ParallelMALASampler` keeps it fixed.
`AdaptiveMALASampler` tunes the step size during warmup, so run it first:

```@example parallelmcmc
tuning = sample(
    Xoshiro(43),
    model,
    AdaptiveMALASampler(1e-4),
    1;
    num_warmup=1000,
    progress=false,
)
epsilon = only(tuning[:step_size])
```

Then pass the tuned step size to `ParallelMALASampler`, with `adtype=AutoReactant()`.
Start it where the tuning run ended:

```@example parallelmcmc
init = only(FlexiChains.parameters_at(tuning))
chain = sample(
    Xoshiro(44),
    model,
    ParallelMALASampler(epsilon),
    1000;
    adtype=AutoReactant(),
    init,
    progress=false,
)
mean(chain[@vn(β)])
```

[`ParallelMCMC.sample`](@ref) returns a model-space `FlexiChains.VNChain`, as [`nuts`](@ref) does.
The sampler itself works in unconstrained coordinates.
The `log_density` statistic in the chain is the log density in those coordinates, including the change-of-variables Jacobian.

## Step size and starting point

By default, each chain starts from a prior draw, which can be far from the posterior.
Gradients there can be much larger than in the posterior.
A step size tuned to the posterior then overshoots, every proposal is rejected, and the chain does not move.
This is why `ParallelMALASampler` starts where the tuning run ended.
The tuning run itself starts from a prior draw, and a small initial step keeps it stable there.

## Writing models for Reactant

ParallelMCMC traces the model's log density with Reactant and differentiates it inside Reactant.
The model must be traceable, as described in [Working with Reactant](@ref reactant).
In the model above, [`@batch`](@ref batched) vectorises the loop over observations, so Reactant traces one operation instead of one per observation.

The model arguments stay ordinary arrays, and Reactant compiles them into the program as constants.
The model therefore cannot write values that depend on its parameters into its arguments.

## Without Reactant

The tuning run above did not use Reactant.
Without `adtype`, the samplers use Wren's default AD backend, reverse-mode Enzyme, on the CPU.
`MALASampler` and `AdaptiveMALASampler` evaluate one gradient per step, which suits the CPU.
Their chains record whether each proposal was `accepted`:

```@example parallelmcmc
chain = sample(Xoshiro(45), model, MALASampler(epsilon), 1000; init, progress=false)
mean(chain[:accepted])
```

`ParallelMALASampler` also runs without Reactant, but there it is slower than `MALASampler`.
ParallelMCMC then runs DEER's scans one step at a time on the CPU.
Each DEER iteration evaluates gradients and Hessian-vector products at all `T` states of a block, and a block takes several iterations.

Without Reactant, gradients use `adtype`, as for [`nuts`](@ref).
Hessian-vector products use forward-mode differentiation of that gradient by default.
To use another backend for them, pass it to the sampler:

```julia
ParallelMALASampler(epsilon; backend=AutoForwardDiff())
```

## Options

`init` and `track` work as for [`nuts`](@ref).
Other keyword arguments, such as `num_warmup` and `thinning`, are passed to ParallelMCMC's `sample`.
See the [ParallelMCMC documentation](https://juliabayes.org/ParallelMCMC.jl/stable/) for the sampler options, such as the block length `T` and the solver tolerances.

Each call to `sample` runs one chain.
Calling `sample` with an `MCMCThreads()` or `MCMCSerial()` ensemble is not supported yet.
Wren copies the model arguments before sampling, so a model can safely write into them when it runs without Reactant.

## Performance

With Reactant, every call to `sample` compiles the DEER iteration again, which takes seconds even for a small model.
The first call in a Julia session also compiles Reactant's own code, and takes longer.
Reactant runs the compiled program on its default device.
ParallelMCMC's [GPU guide](https://juliabayes.org/ParallelMCMC.jl/stable/15-gpu/) describes how to run it on a GPU.
