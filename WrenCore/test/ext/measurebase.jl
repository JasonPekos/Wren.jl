module WrenCoreMeasureBaseTests

using Test
using LinearAlgebra: I
using Random: Xoshiro
using WrenCore
import Distributions as D
import ForwardDiff
import MeasureBase as MB
import Plaice

@wren function measure_model(m)
    x ~ m
end

@testset "MeasureBase product coordinates" begin
    @testset "scalar supports" begin
        x, jac = Plaice.with_logabsdet_jacobian(
            Plaice.from_unconstrained_vec(MB.StdUniform()),
            Float32[0],
        )
        @test x === 0.5f0 && jac ≈ log(0.25f0) && jac isa Float32
        m = MB.normalize(truncate(MB.asmeasure(D.Uniform(-2, 1)), MB.Interval(-1.0, 3.0)))
        x, jac = Plaice.with_logabsdet_jacobian(Plaice.from_unconstrained_vec(m), [0.0])
        @test x == 0.0 && jac ≈ log(0.5)
        @test MB.logdensityof(m, 1.1) == -Inf
    end
    @testset "different scalar bounds" begin
        lo = [-3.0 0.0; 4.0 8.0]
        hi = [-1.0 3.0; 9.0 9.0]
        m = independent(MB.asmeasure.(D.Uniform.(lo, hi)))
        z = [-0.5, 0.2, 0.8, -0.3]
        p = reshape(inv.(1 .+ exp.(-z)), size(lo))
        x, jac = Plaice.with_logabsdet_jacobian(Plaice.from_unconstrained_vec(m), z)
        @test x ≈ lo .+ (hi .- lo) .* p
        @test jac ≈ sum(log.((hi .- lo) .* p .* (1 .- p)))
        @test Plaice.to_unconstrained_vec(m)(x) ≈ z
        @test Plaice.inverse(Plaice.to_unconstrained_vec(m)) ==
              Plaice.from_unconstrained_vec(m)
        @test Plaice.inverse(Plaice.from_unconstrained_vec(m)) ==
              Plaice.to_unconstrained_vec(m)
        @test [o(x) for o in Plaice.unconstrained_optic_vec(m)] == vec(x)
        vm = VecModel(measure_model(m), AutoForwardDiff())
        lp, grad = lp_and_grad(vm, z)
        @test lp ≈ sum(log.(p .* (1 .- p)))
        @test grad ≈ vec(1 .- 2p)
    end

    @testset "repeated simplexes" begin
        α = [1.5, 2.0, 3.5]
        d = D.Dirichlet(α)
        base = MB.asmeasure(d)
        m = iid(base, (2, 2))
        draw = rand(Xoshiro(12), m)
        @test size(draw) == (3, 2, 2)
        @test vec(sum(draw; dims=1)) ≈ ones(4)
        @test Plaice.vec_length(m) == 12
        @test Plaice.unconstrained_vec_length(m) == 8
        @test Plaice.unconstrained_optic_vec(m) == fill(nothing, 8)
        @test map(o -> o(draw), Plaice.optic_vec(m)) == vec(draw)

        z = collect(range(-1.0, 1.0; length=8))
        x, jac = Plaice.with_logabsdet_jacobian(Plaice.from_unconstrained_vec(m), z)
        @test jac ≈ sum(log, x)
        @test Plaice.to_unconstrained_vec(m)(x) ≈ z
        vm = VecModel(measure_model(m), AutoForwardDiff())
        lp, grad = lp_and_grad(vm, z)
        @test lp ≈ sum(col -> D.logpdf(d, col), eachcol(reshape(x, 3, 4))) + jac
        sticks = inv.(1 .+ exp.(-(reshape(z, 2, 4) .- [log(2), 0])))
        @test grad ≈ vec(α[1:2] .- [sum(α), sum(α[2:3])] .* sticks)

        native = MB.powermeasure(base, (2, 2))
        nested = Plaice.from_unconstrained_vec(native)(z)
        @test size(nested) == (2, 2)
        @test stack(nested) ≈ x
        @test MB.logdensityof(native, nested) ≈ MB.logdensityof(m, x)

        empty_iid = iid(base, (0, 2))
        @test size(rand(Xoshiro(12), empty_iid)) == (3, 0, 2)
        empty_chart = Plaice.from_unconstrained_vec(empty_iid)
        x0, jac0 = @inferred Plaice.with_logabsdet_jacobian(empty_chart, view(z, 1:0))
        @test size(x0) == (3, 0, 2) && iszero(jac0)
        @test_throws DimensionMismatch empty_chart(view(z, 1:1))
        @test iszero(MB.logdensityof(empty_iid, x0))
    end

    @testset "array-valued marginal optics" begin
        m = iid(MB.asmeasure(D.MvNormal(zeros(3), I)), (2, 2))
        x = reshape(collect(1.0:12.0), 3, 2, 2)
        @test map(o -> o(x), Plaice.unconstrained_optic_vec(m)) == vec(x)
        @test Plaice.from_unconstrained_vec(m)(vec(x)) == x

        ms = MB.asmeasure.([D.Dirichlet(ones(2)), D.Dirichlet(ones(3))])
        m = independent(ms)
        z = [-0.8, 0.3, 0.4]
        x, jac = Plaice.with_logabsdet_jacobian(Plaice.from_unconstrained_vec(m), z)
        @test length.(x) == [2, 3]
        @test Plaice.to_unconstrained_vec(m)(x) ≈ z
        @test jac ≈ sum(v -> sum(log, v), x)
        @test [o(x) for o in Plaice.optic_vec(m)] == vcat(x...)
    end
end

end # module
