module WrenCoreMeasureBaseReverseDiffExt

import Distributions
import MeasureBase
import ReverseDiff
using WrenCore: Dists

# The noise is fixed when differentiating a draw. Record the quantile as one
# scalar tape instruction so ReverseDiff uses MeasureBase's shape derivative.
function Dists._unit_gamma_quantile(α::ReverseDiff.TrackedReal, p::Real)
    return ReverseDiff.@forward(Dists._unit_gamma_quantile)(α, p)
end

# Recompute the Student tail when a tape crosses its centre or changes shape.
for (N, X) in (
    (ReverseDiff.TrackedReal, ReverseDiff.TrackedReal),
    (ReverseDiff.TrackedReal, Real),
    (Real, ReverseDiff.TrackedReal),
)
    @eval Dists._student_logcdf(ν::$N, t::$X, _) =
        ReverseDiff.@forward(Dists._student_logcdf)(ν, t)
end

end # module
