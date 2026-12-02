using DensityInterface: logdensityof
using Wren: Dists
using WrenCore: WrenCore

# Construct the same indexed parameter columns as a Wren @batch observation.
function batched_measure(f, first_param::AbstractVector, params::AbstractVector...)
    indexed = map(WrenCore.Indexed{1,1}, (first_param, params...))
    return WrenCore.batched(eachindex(first_param), Val(f), indexed...)
end
