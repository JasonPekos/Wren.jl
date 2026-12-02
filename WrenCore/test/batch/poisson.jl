module WrenBatchPoissonTests

@info "testing batch/poisson.jl"

using Test
using WrenCore
using WrenCore.TestUtils: test_model_equivalence
using WrenCore.Dists

@testset "batch: Dists.Poisson" begin
    @testset "batched: Poisson(exp(mu[i])) -> BatchedPoisson" begin
        @wren function log_batch(y)
            mu ~ WrenCore.iid(Dists.Normal(), 3)
            expmu = exp.(mu)
            @batch for i in 1:3
                @observe y[i] ~ Dists.Poisson(expmu[i])
            end
        end
        @wren function log_nobatch(y)
            mu ~ WrenCore.iid(Dists.Normal(), 3)
            expmu = exp.(mu)
            for i in 1:3
                @observe y[i] ~ Dists.Poisson(expmu[i])
            end
        end
        y = [1.0, 2.0, 3.0]
        test_model_equivalence(log_batch(y), log_nobatch(y))
    end

    @testset "batched: Poisson{Int}(expmu[i]) -> BatchedPoisson{Int}" begin
        @wren function log_batch(y)
            mu ~ WrenCore.iid(Dists.Normal(), 3)
            expmu = exp.(mu)
            @batch for i in 1:3
                @observe y[i] ~ Dists.Poisson{Int}(expmu[i])
            end
        end
        @wren function log_nobatch(y)
            mu ~ WrenCore.iid(Dists.Normal(), 3)
            expmu = exp.(mu)
            for i in 1:3
                @observe y[i] ~ Dists.Poisson{Int}(expmu[i])
            end
        end
        y = [1, 2, 3]
        test_model_equivalence(log_batch(y), log_nobatch(y))
    end
end

@testset "batch: Dists.PoissonLog" begin
    @testset "batched: PoissonLog(mu[i]) -> BatchedPoissonLog" begin
        @wren function lograte_batch(y)
            mu ~ WrenCore.iid(Dists.Normal(), 3)
            @batch force=true for i in 1:3
                @observe y[i] ~ Dists.PoissonLog(mu[i])
            end
        end
        @wren function lograte_nobatch(y)
            mu ~ WrenCore.iid(Dists.Normal(), 3)
            for i in 1:3
                @observe y[i] ~ Dists.PoissonLog(mu[i])
            end
        end
        y = [1.0, 2.0, 3.0]
        test_model_equivalence(lograte_batch(y), lograte_nobatch(y))
    end

    @testset "batched: PoissonLog{Int}(mu[i]) -> BatchedPoissonLog{Int}" begin
        @wren function lograte_batch(y)
            mu ~ WrenCore.iid(Dists.Normal(), 3)
            @batch for i in 1:3
                @observe y[i] ~ Dists.PoissonLog{Int}(mu[i])
            end
        end
        @wren function lograte_nobatch(y)
            mu ~ WrenCore.iid(Dists.Normal(), 3)
            for i in 1:3
                @observe y[i] ~ Dists.PoissonLog{Int}(mu[i])
            end
        end
        y = [1, 2, 3]
        test_model_equivalence(lograte_batch(y), lograte_nobatch(y))
    end
end

end # module WrenBatchPoissonTests
