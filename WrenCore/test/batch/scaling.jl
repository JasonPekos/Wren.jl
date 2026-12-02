module WrenBatchScalingTests

using Test, ForwardDiff, Enzyme
using WrenCore, WrenDists

@wren function scaled_batch(z, y, full_size)
    offset ~ Exponential(one(eltype(y)))
    @batch size=full_size force=true for i in eachindex(y)
        z[i] ~ Exponential(one(eltype(z)))
        @observe y[i] ~ Normal(offset)
    end
end

@testset "batch density scaling" begin
    y, z, offset = Float32[1, 2], Float32[2, 3], 2.0f0
    model = scaled_batch(zero(z), y, 5)
    source = FromValues(VarNamedTuple(; offset, z))
    scale = 5 / length(y)
    batch_prior = -scale * sum(z)
    batch_likelihood = scale * sum(logdensityof(Normal(offset), value) for value in y)
    result = simulate(model, source)
    @test logprior(result) ≈ -offset + batch_prior
    @test loglikelihood(result) ≈ batch_likelihood
    @test parameters(result)[@vn(z)] == z

    conditioned = simulate(model | (; z), FromValues(VarNamedTuple(; offset)))
    @test logprior(conditioned) ≈ -offset
    @test loglikelihood(conditioned) ≈ batch_prior + batch_likelihood

    for adtype in (AutoForwardDiff(), AutoEnzyme(; mode=Reverse))
        vm = VecModel(model, adtype; latent_source=source)
        value, gradient = lp_and_grad(vm, vector_parameters(vm, source))
        @test value ≈ -offset + batch_prior + batch_likelihood + log(offset) + sum(log, z)
        @test gradient ≈ [1 - offset + scale * offset * sum(y .- offset); 1 .- scale .* z]
    end

    # The batch weight exceeds Float16's range but the weighted density is finite.
    small = Float16[0.001]
    model = scaled_batch(small, small, 100000) | (offset=1.0f0,)
    _, accs = evaluate(
        model,
        FromValues(VarNamedTuple(z=small)),
        OriginalSpace(),
        AccumulatorTuple(LogPriorAccumulator{Float64}()),
        EvalContext{false}(),
    )
    @test logprior(accs) == -100000 * Float64(only(small))
end

end
