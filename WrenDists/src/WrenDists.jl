module WrenDists

import Distributions
import MeasureBase
using WrenCore: Dists
using WrenCore.Dists

for name in names(Dists)
    name === :Dists || @eval export $name
end

end # module WrenDists
