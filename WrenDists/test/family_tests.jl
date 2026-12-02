module FamilyTests

using WrenDists: WrenDists, logdensityof
import WrenCore
import MeasureBase
import Distributions
import Enzyme
import DifferentiationInterface as DI
using Distributions: logpdf
using Plaice: Plaice
using Random: Xoshiro
using Test

const TESTED_ADTYPES = (
    "ForwardDiff" => DI.AutoForwardDiff(),
    "ReverseDiff" => DI.AutoReverseDiff(),
    "ReverseDiffCpl" => DI.AutoReverseDiff(; compile=true),
    "MooncakeFwd" => DI.AutoMooncakeForward(),
    "MooncakeRvs" => DI.AutoMooncake(),
    "EnzymeFwd" => DI.AutoEnzyme(; mode=Enzyme.Forward),
    "EnzymeRvs" => DI.AutoEnzyme(; mode=Enzyme.Reverse),
)
const REF_ADTYPE = DI.AutoForwardDiff()

struct ADTestCase{F,X,C,S}
    f::F
    x::X
    contexts::C
    skipped_adtypes::S
end

# Exercise the same dispatch used by @batch while preserving the original
# family fixtures, including matrix-valued parameter arrays.
function parameter_batch(f, parameters...)
    iters = CartesianIndices(first(parameters))
    return WrenCore.batched(iters, Val(f), map(WrenCore.Indexed{1,1}, parameters)...)
end
for family in (:Normal, :LogNormal, :Exponential, :Weibull, :Gamma, :InverseGamma,
               :Beta, :TDist, :Bernoulli, :BernoulliLogit, :Binomial, :BinomialLogit,
               :NegativeBinomial)
    batch = Symbol(:Batched, family)
    @eval $batch(p...) = parameter_batch(WrenDists.$family, p...)
end
for family in (:Poisson, :PoissonLog)
    batch = Symbol(:Batched, family)
    @eval begin
        abstract type $batch{T} end
        $batch(p) = parameter_batch(WrenDists.$family, p)
        $batch{T}(p) where {T} = parameter_batch(WrenDists.$family{T}, p)
    end
end
function BatchedCategorical(p)
    return WrenCore.batched(axes(p, 2), Val(WrenDists.Categorical), WrenCore.Indexed{2,2}(p))
end
Independent(m::MeasureBase.AbstractMeasure) = m
Independent(ms::AbstractArray) = WrenCore.independent(ms)
IIDTDist(dims, p...) = WrenCore.iid(WrenDists.TDist(p...), dims)

# The reference supplies independent support information to Plaice's test
# harness. Every chart, optic and draw comes from the measure under test.
struct ChartCase{M,R}
    measure::M
    reference::R
end
for f in (:from_vec, :to_vec, :from_unconstrained_vec, :to_unconstrained_vec,
          :optic_vec, :unconstrained_optic_vec, :vec_length, :unconstrained_vec_length)
    @eval Plaice.$f(c::ChartCase) = Plaice.$f(c.measure)
end
Base.rand(c::ChartCase) = rand(c.measure)
Plaice.rand_safe_ad(c::ChartCase) = rand(c)
Plaice.test_name(c::ChartCase) = string(nameof(typeof(c.reference)))
Plaice.is_continuous(c::ChartCase) = !(c.reference isa Distributions.DiscreteDistribution)
Plaice.can_test_in_support(::ChartCase, x) = true
Plaice.test_in_support(c::ChartCase, x) = @test isfinite(Distributions.logpdf(c.reference, x))
Plaice.to_vec_for_logjac_test(::ChartCase{<:Any,<:Distributions.Dirichlet}) = x -> x[1:end-1]
Plaice.from_vec_for_logjac_test(::ChartCase{<:Any,<:Distributions.Dirichlet}) = y -> vcat(y, 1-sum(y))

if !Sys.iswindows()
    import Reactant
    include("reactant.jl")
end

function logp_from_uncons(y, dist)
    finv = Plaice.from_unconstrained_vec(dist)
    x = finv(y)
    # Just checking that the logdensity is differentiable, so no need to include the
    # Jacobian
    return logdensityof(dist, x)
end

function test_ad(t::ADTestCase)
    ref_prep = DI.prepare_gradient(t.f, REF_ADTYPE, t.x, t.contexts...)
    g_ref = DI.gradient(t.f, ref_prep, REF_ADTYPE, t.x, t.contexts...)
    @testset "$adtype_name" for (adtype_name, adtype) in TESTED_ADTYPES
        adtype == REF_ADTYPE || adtype_name in t.skipped_adtypes && continue
        prep = DI.prepare_gradient(t.f, adtype, t.x, t.contexts...)
        g = DI.gradient(t.f, prep, adtype, t.x, t.contexts...)
        @test isapprox(g, g_ref; rtol=1e-6, atol=1e-6)
    end
end

function test_dist(
    name,
    d_wd,
    d_ref;
    plaice_zero_allocs=(),
    test_reactant=true,
    skipped_adtypes=(),
    other_ad_testcases=(),
)
    @testset "test_dist: $name" begin
        @info "test_dist: $name"

        rng = Xoshiro(468)

        @testset "logdensityof consistent with Distributions" begin
            for _ in 1:100
                x = rand(rng, d_ref)
                @test logdensityof(d_wd, x) ≈ logpdf(d_ref, x)
            end
        end

        @testset "logdensityof is differentiable wrt sample" begin
            if !(d_ref isa Distributions.DiscreteDistribution)
                f = logp_from_uncons
                x = rand(rng, Plaice.unconstrained_vec_length(d_wd))
                test_ad(ADTestCase(f, x, (DI.Constant(d_wd),), skipped_adtypes))
            end
        end

        @testset "logdensityof is differentiable wrt params" begin
            for t in other_ad_testcases
                test_ad(t)
            end
        end

        @testset "rand obeys rng" begin
            @test rand(Xoshiro(468), d_wd) == rand(Xoshiro(468), d_wd)
            @test rand(Xoshiro(468), d_wd) != rand(Xoshiro(469), d_wd)
        end

        @testset "type stability" begin
            x = @inferred rand(rng, d_wd)
            @inferred logdensityof(d_wd, x)
        end

        @testset "Plaice" begin
            Plaice.test_all(ChartCase(d_wd, d_ref); expected_zero_allocs=plaice_zero_allocs)
        end

        @testset "Reactant" begin
            if !test_reactant || Sys.iswindows()
                # Marker so that disabled Reactant tests show up as broken rather than
                # silently passing.
                @test_broken false
            else
                points = [rand(rng, d_ref) for _ in 1:10]
                test_dist_reactant(d_wd, points)
            end
        end
    end
end

end
