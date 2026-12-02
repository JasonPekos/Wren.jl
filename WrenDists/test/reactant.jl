function test_dist_reactant(d, points)
    d_ra = Reactant.to_rarray(d)
    x_ra = Reactant.to_rarray(first(points); track_numbers=true)
    f = Reactant.@compile logdensityof(d_ra, x_ra)
    for x in points
        x_ra = Reactant.to_rarray(x; track_numbers=true)
        @test Float64(f(d_ra, x_ra)) ≈ logdensityof(d, x)
    end
end

function test_halft_quantile_reactant(d, us)
    u_ra = Reactant.to_rarray(first(us); track_numbers=true)
    f = Reactant.@compile MeasureBase.invcsmf(d, u_ra)
    for u in us
        u_ra = Reactant.to_rarray(u; track_numbers=true)
        @test Float64(f(d, u_ra)) ≈ MeasureBase.invcsmf(d, u) rtol = 1e-10
    end
end

function test_halft_parameters_reactant()
    score(ν, μ, σ) = logdensityof(WrenDists.HalfTDist(ν, μ, σ), 1.0)
    gradient(ν, μ, σ) = Enzyme.gradient(Enzyme.Reverse, score, ν, μ, σ)
    ra(p) = map(x -> Reactant.to_rarray(x; track_numbers=true), p)
    f = Reactant.@compile gradient(ra((3.0, 0.0, 2.0))...)
    for p in ((3.0, 0.0, 2.0), (3.5, -1.5, 0.7), (40.0, 1.0, 2.0))
        expected = DI.gradient(x -> score(x...), DI.AutoForwardDiff(), collect(p))
        @test collect(Float64.(f(ra(p)...))) ≈ expected
    end
end
