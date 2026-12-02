# Wren

Wren is a high-level library for probabilistic programming.
It wraps WrenCore, provides MeasureBase-backed distributions in `Wren.Dists`, and returns MCMC samples as FlexiChains.jl chains.
Existing code can keep `using WrenDists`. Both import paths share the same constructors.
Please see https://juliabayes.org/Wren.jl for more information.
