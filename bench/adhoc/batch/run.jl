# Benchmarks `@batch` loops against the equivalent plain `for` loops, for each of the
# Wren likelihoods that have specialised batching methods.
#
# Each model has a latent vector `mu` of length N and an observed vector `y`, with the
# likelihood of `y[i]` depending on `mu[i]`. The batched and looped models are evaluated
# on the same parameters, across a range of N, so that we can see where vectorisation
# starts to pay off.
#
# Run from `bench/adhoc` with `julia --project=. ./batch/run.jl`. `WREN_BENCH_NS`
# is a comma-separated list of N values (default 10,100,1000,10000).

using ADTypes
using Chairmarks: @be
using Enzyme: Reverse
using Printf: @printf, @sprintf
using Random: Xoshiro
using Statistics: median
using WrenCore
using Wren: Dists

const NS = parse.(Int, split(get(ENV, "WREN_BENCH_NS", "10,100,1000,10000"), ","))

const ENZYME = AutoEnzyme(; mode=Reverse)

# Defines a batched and a looped model that differ only in the `@batch` annotation.
macro batch_vs_loop(name, parameter_expr, dist_expr)
    batch_name = Symbol(name, :_batch)
    loop_name = Symbol(name, :_loop)
    return esc(quote
        @wren function $batch_name(N, y, n)
            mu ~ WrenCore.iid(Dists.Normal(), N)
            param = $parameter_expr
            @batch force=true for i in 1:N
                @observe y[i] ~ $dist_expr
            end
        end
        @wren function $loop_name(N, y, n)
            mu ~ WrenCore.iid(Dists.Normal(), N)
            param = $parameter_expr
            for i in 1:N
                @observe y[i] ~ $dist_expr
            end
        end
        push!(MODELS, ($(string(name)), $batch_name, $loop_name))
    end)
end

const MODELS = Tuple{String,Any,Any}[]
@batch_vs_loop normal mu Dists.Normal(param[i], 1.0)
@batch_vs_loop lognormal mu Dists.LogNormal(param[i], 1.0)
@batch_vs_loop exponential exp.(mu) Dists.Exponential(param[i])
@batch_vs_loop bernoulli (1 ./ (1 .+ exp.(-mu))) Dists.Bernoulli(param[i])
@batch_vs_loop binomial (1 ./ (1 .+ exp.(-mu))) Dists.Binomial(n[i], param[i])
@batch_vs_loop poisson exp.(mu) Dists.Poisson(param[i])

function pretty_time(seconds)
    return if seconds < 1e-6
        @sprintf("%.3f ns", seconds * 1e9)
    elseif seconds < 1e-3
        @sprintf("%.3f μs", seconds * 1e6)
    elseif seconds < 1
        @sprintf("%.3f ms", seconds * 1e3)
    else
        @sprintf("%.3f s", seconds)
    end
end

# Median time for one log-density-and-gradient evaluation.
function grad_time(model, adtype)
    vecmodel = VecModel(model, adtype; latent_source=FromPrior(Xoshiro(468)))
    params = vecmodel.sample
    result = lp_and_grad(vecmodel, params)
    return median(@be lp_and_grad($vecmodel, $params)).time, result
end

function compare_models(name, batch_model, loop_model, N)
    rng = Xoshiro(468)
    support = name == "bernoulli" ? (0:1) : name == "lognormal" ? (1:3) : (0:3)
    y = Float64.(rand(rng, support, N))
    n = rand(rng, 3:10, N)
    t_loop, (v_loop, g_loop) = grad_time(loop_model(N, y, n), ENZYME)
    t_batch, (v_batch, g_batch) = grad_time(batch_model(N, y, n), ENZYME)
    @assert isfinite(v_loop) && v_loop ≈ v_batch && g_loop ≈ g_batch
    @printf(
        "%-12s %7d %14s %14s %7.2fx\n",
        name,
        N,
        pretty_time(t_loop),
        pretty_time(t_batch),
        t_loop / t_batch,
    )
end

println("Times are for one gradient evaluation\n")
@printf("%-12s %7s %14s %14s %8s\n", "model", "N", "enzyme loop", "enzyme batch", "speedup")
failures = String[]
for (name, batch_model, loop_model) in MODELS, N in NS
    try
        compare_models(name, batch_model, loop_model, N)
    catch err
        @error "Benchmark failed" name N exception=(err, catch_backtrace())
        push!(failures, "$name(N=$N)")
    end
end
isempty(failures) || error("Failed benchmarks: ", join(failures, ", "))
