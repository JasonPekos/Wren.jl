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
