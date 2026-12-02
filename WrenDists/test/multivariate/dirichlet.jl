using WrenDists
using WrenDists: logdensityof, test_dist, ADTestCase
import DifferentiationInterface as DI
using Distributions
using ForwardDiff
using ReverseDiff
using Mooncake
using Enzyme
using Plaice
using Random: Xoshiro
using Test

@testset "shared Dirichlet concentrations" begin
    α = Float32[0.5, 1.5, 3.75]
    x = reshape([0.25, 0.25, 0.5, 0.5, 0.375, 0.125], 3, 2)
    m = WrenDists.Independent(WrenDists.Repeated(WrenDists.Dirichlet(α), (2,)))
    ref = Distributions.Dirichlet(Float64.(α))
    @test logdensityof(m, x) ≈ sum(logpdf(ref, col) for col in eachcol(x)) rtol=2e-14
    x[1, 2] = -0.5
    @test logdensityof(m, x) == -Inf
    empty_m = WrenDists.Independent(WrenDists.Repeated(WrenDists.Dirichlet(α), (0, 2)))
    @test logdensityof(empty_m, zeros(Float32, 3, 0, 2)) === 0.0f0
end

const RUN_REACTANT = !Sys.iswindows()

if RUN_REACTANT
    using Pkg
    Pkg.add("Reactant")
    using Reactant
end

@testset "fixed-noise Dirichlet draw" begin
    f(a) = sum([1, 2, 3] .* rand(Xoshiro(73), WrenDists.Dirichlet(a)))
    a = [0.75, 2.0, 3.5]
    h = 1e-5
    score = map(eachindex(a)) do i
        Δ = h .* (eachindex(a) .== i)
        (f(a .+ Δ) - f(a .- Δ)) / (2h)
    end
    @test ForwardDiff.gradient(f, a) ≈ score rtol=1e-7
    @test ReverseDiff.gradient(f, a) ≈ score rtol=1e-7
    @static if RUN_REACTANT
        draw(p, seed) = rand(Reactant.ReactantRNG(seed), WrenDists.Dirichlet(p))
        p = Reactant.to_rarray(Float32.(a))
        seed = Reactant.to_rarray(UInt64[83, 0])
        compiled = Reactant.@compile draw(p, seed)
        x = Array(compiled(p, seed))
        @test eltype(x) === Float32 && all(>(0), x) && sum(x) ≈ 1.0f0
    end
end

test_dist(
    "Dirichlet",
    WrenDists.Dirichlet([2.0, 3.0, 1.0]),
    Distributions.Dirichlet([2.0, 3.0, 1.0]);
    plaice_zero_allocs=(to_vec, from_vec),
    # https://github.com/JuliaDiff/ReverseDiff.jl/issues/289
    skipped_adtypes=["ReverseDiff", "ReverseDiffCpl"],
    # α != 1 to avoid xlogy(0, x) gradient disagreement across AD backends
    other_ad_testcases=(
        let f(x) = logdensityof(WrenDists.Dirichlet(x), [0.3, 0.5, 0.2])
            ADTestCase(f, [2.0, 3.0, 1.5], (), ("ReverseDiff", "ReverseDiffCpl"))
        end,
    ),
)
