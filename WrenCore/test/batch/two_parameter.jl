module WrenBatchTwoParameterTests

using Test
using WrenCore
using WrenCore.TestUtils: test_model_equivalence
using WrenCore.Dists
import Enzyme

@wren function paired_batch(D, y)
    a ~ WrenCore.iid(Dists.LogNormal(), 3)
    b ~ WrenCore.iid(Dists.Beta(2.0, 2.0), 3)
    @batch force=true for i in 1:3
        @observe y[i] ~ D(a[i], b[i])
        @observe y[i] ~ D(a[i], b[1])
        @observe y[i] ~ D(a[1], b[i])
    end
end

@wren function paired_nobatch(D, y)
    a ~ WrenCore.iid(Dists.LogNormal(), 3)
    b ~ WrenCore.iid(Dists.Beta(2.0, 2.0), 3)
    for i in 1:3
        @observe y[i] ~ D(a[i], b[i])
        @observe y[i] ~ D(a[i], b[1])
        @observe y[i] ~ D(a[1], b[i])
    end
end

@wren function default_batch(D, y)
    a ~ WrenCore.iid(Dists.LogNormal(), 3)
    @batch force=true for i in 1:3
        @observe y[i] ~ D(a[i])
    end
end

@wren function default_nobatch(D, y)
    a ~ WrenCore.iid(Dists.LogNormal(), 3)
    for i in 1:3
        @observe y[i] ~ D(a[i])
    end
end

@testset "batch: two-parameter distributions" begin
    @testset "$D" for D in (
        Dists.Gamma,
        Dists.InverseGamma,
        Dists.Beta,
        Dists.Weibull,
        Dists.NegativeBinomial,
    )
        y = D === Dists.NegativeBinomial ? [0.0, 3.0, 8.0] : [0.2, 0.5, 0.8]
        test_model_equivalence(
            paired_batch(D, y),
            paired_nobatch(D, y),
            AutoEnzyme(; mode=Reverse),
        )
        if D !== Dists.Beta
            test_model_equivalence(
                default_batch(D, y),
                default_nobatch(D, y),
                AutoEnzyme(; mode=Reverse),
            )
        end
    end
end

end # module WrenBatchTwoParameterTests
