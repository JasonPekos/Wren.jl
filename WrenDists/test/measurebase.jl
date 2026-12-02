module MeasureBaseWrapperTests

import Distributions
import ForwardDiff
import MeasureBase
import WrenDists
using HeterogeneousComputing: GenContext
using Random: Xoshiro
using Test

@static if !Sys.iswindows()
    import Enzyme, Reactant
end

observation(d::WrenDists.Normal, x) = WrenDists.logdensityof(d, x)

@testset "Named families backed by MeasureBase" begin
    μ, σ = 0.25f0, big"1.012345678901234567890123456789"
    x = big"0.75000000000000000001"
    d = WrenDists.Normal(μ, σ)
    m = MeasureBase.asmeasure(d)
    expected = -(log(2big(π)) + ((x - μ) / σ)^2) / 2 - log(σ)
    @test observation(d, x) ≈ expected rtol=8eps(x)
    @test MeasureBase.logdensityof(m, x) ≈ expected rtol=8eps(x)
    @test ForwardDiff.derivative(s -> observation(WrenDists.Normal(μ, s), x), σ) ≈
          (((x - μ) / σ)^2 - 1) / σ rtol=8eps(x)

    rate = 1.5f0
    m = MeasureBase.asmeasure(WrenDists.Exponential(rate))
    ctx = GenContext{Float32}(Xoshiro(42))
    @test rand(ctx, m) isa Float32
    @test MeasureBase.logdensityof(m, 0.75f0) ≈
          Distributions.logpdf(Distributions.Exponential(rate), 0.75f0)
end

@static if !Sys.iswindows()
    @testset "MeasureBase conversion with runtime parameters" begin
        score(μ, σ, x) =
            MeasureBase.logdensityof(MeasureBase.asmeasure(WrenDists.Normal(μ, σ)), x)
        value_and_gradient(μ, σ, x) =
            (score(μ, σ, x), Enzyme.gradient(Enzyme.Reverse, score, μ, σ, x))
        p = map(v -> Reactant.to_rarray(v; track_numbers=true), (0.25f0, 1.5f0, 0.75f0))
        value, gradient = Reactant.@jit value_and_gradient(p...)
        expected = Distributions.logpdf(Distributions.Normal(0.25f0, 1.5f0), 0.75f0)
        @test Float32(value) ≈ expected
        z = (0.75f0 - 0.25f0) / 1.5f0
        @test collect(Float32.(gradient)) ≈ [z, z^2 - 1, -z] ./ 1.5f0

        logmass(p, x) =
            MeasureBase.logdensities(MeasureBase.asmeasure(WrenDists.Bernoulli(p)), x)
        probability = Reactant.to_rarray(0.25f0; track_numbers=true)
        points = Reactant.to_rarray(Float32[0, 1, 0.5])
        values = Array(Reactant.@jit logmass(probability, points))
        @test eltype(values) == Float32
        @test values ≈ [log1p(-0.25f0), log(0.25f0), -Inf32]

        draw(::Type{T}, rng, μ) where {T} =
            rand(GenContext{T}(rng), MeasureBase.asmeasure(WrenDists.Normal(μ, one(μ))))
        for T in (Float32, Float64), P in (Float32, Float64)
            μ = Reactant.to_rarray(zero(P); track_numbers=true)
            rng = Reactant.ReactantRNG(Reactant.to_rarray(UInt64[467, 0]))
            sample = Reactant.@jit draw(T, rng, μ)
            @test typeof(sample) === typeof(Reactant.to_rarray(zero(T); track_numbers=true))
            if T === Float64
                @test Float64(sample) != Float64(Float32(Float64(sample)))
            end
        end
    end
end

end
