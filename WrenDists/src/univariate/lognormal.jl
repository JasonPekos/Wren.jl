"""
    LogNormal(μ, σ)
    LogNormal(μ)
    LogNormal()

Log-normal distribution with log-scale mean `μ` (default 0.0) and log-scale standard
deviation `σ` (default 1.0).

**Customised batched implementations**: Yes
"""
struct LogNormal{M<:Number,S<:Number} <: PositiveUnivariateDist
    μ::M
    σ::S
end

LogNormal(μ) = LogNormal(μ, one(μ))
LogNormal() = LogNormal(0.0, 1.0)

_distribution_measure(d::LogNormal) =
    MB.asmeasure(Dist.LogNormal(d.μ, d.σ; check_args=false))
@inline xval(d::LogNormal, z::Number) = exp(muladd(d.σ, z, d.μ))

@inline function DensityInterface.logdensityof(d::LogNormal, x::Number)
    lx = log(ifelse(x > 0, x, one(x)))
    lp = _location_scale_logdensity(MB.StdNormal(), d.μ, d.σ, lx) - lx
    return ifelse(x > 0, lp, oftype(lp, -Inf))
end

# Apply `μ` and `σ` after drawing noise so automatic differentiation can follow them.
@inline _draw_family(rng, ::Type{F}, d::LogNormal) where {F} =
    xval(d, rand(rng, F, MB.StdNormal()))

# --- Batched LogNormal ---

using FillArrays: AbstractFill, getindex_value

struct BatchedLogNormal{M<:AbstractArray,S<:AbstractArray} <: BatchedUnivariate
    μ::M
    σ::S
end
Base.size(d::BatchedLogNormal) = size(d.μ)
function Base.rand(rng::AbstractRNG, d::BatchedLogNormal)
    return exp.(randn(rng, rngtype(d), size(d)) .* d.σ .+ d.μ)
end

function _lognormal_loop(mu, sigma, x)
    T = float(promote_type(eltype(x), eltype(mu), eltype(sigma)))
    s = zero(T)
    for i in eachindex(x, mu, sigma)
        lx = log(x[i])
        z = (lx - mu[i]) / sigma[i]
        s -= abs2(z) / 2 + log(sigma[i]) + lx
    end
    s
end

# A shared scale needs only one logarithm for the whole batch.
function _lognormal_loop(mu, sigma::AbstractFill, x)
    T = float(promote_type(eltype(x), eltype(mu), eltype(sigma)))
    s = zero(T)
    indices = eachindex(x, mu, sigma)
    isempty(indices) && return s
    log_sigma = log(getindex_value(sigma))
    for i in indices
        lx = log(x[i])
        z = (lx - mu[i]) / sigma[i]
        s -= abs2(z) / 2 + log_sigma + lx
    end
    s
end

# The rule returns dense tangents. Differentiate the loop for Fill.
EnzymeRules.@easy_rule(
    _lognormal_loop(mu::StridedArray, sigma::StridedArray, x::StridedArray),
    @setup(z=(log.(x) .- mu) ./ sigma),
    (z ./ sigma, (abs2.(z) .- 1) ./ sigma, -(z ./ (x .* sigma) .+ inv.(x))),
)

function DensityInterface.logdensityof(d::BatchedLogNormal, x)
    # Benchmarks @ https://github.com/JuliaBayes/Wren.jl/issues/106
    mu, sigma = d.μ, d.σ
    lognorm = length(x) * convert(float(eltype(x)), log2π) / 2
    return if within_compile()
        safe_x = ifelse.(x .> 0, x, one.(x))
        value =
            sum(@. -(abs2((log(safe_x) - mu) / sigma)) / 2 - log(sigma) - log(safe_x)) -
            lognorm
        ifelse(all(x .> 0), value, oftype(value, -Inf))
    else
        T = float(promote_type(eltype(x), eltype(mu), eltype(sigma)))
        # Keep unsupported data out of the kernel and its Enzyme rule.
        value = all(>(0), x) ? _lognormal_loop(mu, sigma, x) : convert(T, -Inf)
        value - lognorm
    end
end
Plaice.scalar_to_scalar_bijector(d::BatchedLogNormal) = Plaice.Log(zero(noisetype(d)), 1)
