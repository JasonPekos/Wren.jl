using WrenDists
using WrenDists: logdensityof, test_dist, ADTestCase
import DifferentiationInterface as DI
using Distributions
using ForwardDiff
using ReverseDiff
using Mooncake
using Enzyme
using LinearAlgebra
using Plaice
using Random: Xoshiro
using Test

#=
  Reactant is not loaded here, which also skips Plaice's Reactant checks of the bijector.
  - `Reactant.to_rarray` cannot convert a `Cholesky` (it fails on the `info` field), so
    `test_dist` cannot pass points to a compiled `logdensityof`.
  - Reactant 0.2.312 negates the derivative of `atanh`, which the link transform uses, so
    Plaice's gradient checks of `to_unconstrained_vec` fail.
=#

# A fixed correlation factor to differentiate the density with respect to η.
const R0 = [1.0 0.3 -0.2; 0.3 1.0 0.4; -0.2 0.4 1.0]
factor(R, uplo) =
    Cholesky(uplo == 'L' ? Matrix(cholesky(R).L) : cholesky(R).factors, uplo, 0)
lkj_eta(η, x) = logdensityof(WrenDists.LKJCholesky(3, only(η), x.uplo), x)

for (n, η, uplo) in ((3, 2.5, 'L'), (3, 0.5, 'U'), (5, 1.0, 'L'), (5, 1.5, 'U'))
    test_dist(
        "LKJCholesky($n, $η, '$uplo')",
        WrenDists.LKJCholesky(n, η, uplo),
        Distributions.LKJCholesky(n, η, uplo);
        # See the note on Reactant above.
        test_reactant=false,
        other_ad_testcases=(
            ADTestCase(lkj_eta, [η], (DI.Constant(factor(R0, uplo)),), ()),
        ),
    )
end

@testset "LKJCholesky normalising constant" begin
    # At the identity factor the kernel vanishes, so this compares the constants alone,
    # including at η = 1 where Distributions uses a separate closed form.
    for n in 1:8, η in (0.3, 1.0, 1.0 + 1e-9, 2.5, 50.0)
        x = cholesky(Matrix(1.0I, n, n))
        @test logdensityof(WrenDists.LKJCholesky(n, η), x) ≈
              logpdf(Distributions.LKJCholesky(n, η), x)
    end
end

@testset "LKJCholesky sampling" begin
    # Each correlation is 2B - 1 for B ~ Beta(a, a), a = η - 1 + n/2, so its variance is
    # 1 / (2η + n - 1).
    for (n, η, uplo) in ((2, 0.7, 'L'), (4, 1.0, 'U'), (6, 3.0, 'L'))
        d = WrenDists.LKJCholesky(n, η, uplo)
        xs = [rand(Xoshiro(i), d) for i in 1:20_000]
        @test all(x -> x.uplo == uplo && WrenDists.insupport(d, x), xs)
        rs = [Matrix(x)[1, n] for x in xs]
        @test abs(mean(rs)) < 0.02
        @test isapprox(var(rs), 1 / (2η + n - 1); rtol=0.05)
    end
end

@testset "LKJCholesky edge cases" begin
    @testset "d = 1" begin
        d = WrenDists.LKJCholesky(1, 2.0)
        x = rand(d)
        @test x.L == ones(1, 1)
        @test logdensityof(d, x) == 0
    end

    @testset "Float32" begin
        d = WrenDists.LKJCholesky(4, 2.0f0, 'U')
        x = @inferred rand(Xoshiro(1), d)
        @test x isa Cholesky{Float32,Matrix{Float32}}
        @test @inferred(logdensityof(d, x)) isa Float32
    end

    @testset "outside the support" begin
        d = WrenDists.LKJCholesky(3, 2.0)
        L = Matrix(factor(R0, 'L').factors)
        @test logdensityof(d, Cholesky(2 .* L, :L, 0)) == -Inf
        L[3, :] .*= -1  # unit-norm row with a negative diagonal
        @test logdensityof(d, Cholesky(L, :L, 0)) == -Inf
        @test logdensityof(WrenDists.LKJCholesky(2, 2.0), cholesky(R0)) == -Inf
    end

    @testset "invalid parameters" begin
        x = cholesky(R0)
        for η in (0.0, -1.0, Inf, NaN)
            d = WrenDists.LKJCholesky(3, η)
            @test logdensityof(d, x) == -Inf
            @test all(isnan, rand(d).factors)
        end
        @test_throws ArgumentError WrenDists.LKJCholesky(0, 1.0)
        @test_throws ArgumentError WrenDists.LKJCholesky(3, 1.0, 'X')
        @test WrenDists.LKJCholesky(3, 1.0, :U).uplo == 'U'
    end
end
