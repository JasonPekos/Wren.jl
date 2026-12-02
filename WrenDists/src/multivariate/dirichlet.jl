"""
    Dirichlet(α)

Dirichlet distribution with concentration parameter vector `α`.

**Customised batched implementations**: Repeated draws with a shared concentration vector.
"""
struct Dirichlet{V<:AbstractVector{<:Number}} <: MultivariateDist
    α::V
end

Base.size(d::Dirichlet) = (length(d.α),)

Base.eltype(::Type{Dirichlet{V}}) where {V} = Vector{float(eltype(V))}

function _distribution_measure(d::Dirichlet)
    # Strict Enzyme needs independent storage for a constant concentration.
    α = EnzymeCore.within_autodiff() ? copy(d.α) : d.α
    return MB.asmeasure(Dist.Dirichlet(α; check_args=false))
end

_valid_dirichlet(α) = !isempty(α) && all(a -> isfinite(a) & (a > 0), α)

# A traced concentration array cannot be stored in Dist.Dirichlet.
function _traced_dirichlet_logdensity(α, x, valid, T)
    a = ifelse.(valid, T.(α), one(T))
    return ifelse.(valid, MB._dirichlet_logpdf(a, x), T(-Inf))
end

function DensityInterface.logdensityof(d::Dirichlet, x::AbstractVector{<:Number})
    T = float(promote_type(eltype(d.α), eltype(x)))
    (length(x) == length(d.α) && !isempty(x)) || return T(-Inf)
    valid = _valid_dirichlet(d.α)
    if within_compile()
        return _traced_dirichlet_logdensity(d.α, x, valid, T)
    end
    valid || return T(-Inf)
    return MB.logdensityof(MB.asmeasure(d), x)
end

function _iid_logdensityof(d::Dirichlet, x::AbstractArray{T}) where {T<:Number}
    R = float(promote_type(eltype(d.α), T))
    any(iszero, Base.tail(size(x))) && return zero(R)
    valid = _valid_dirichlet(d.α)
    if within_compile()
        return sum(_traced_dirichlet_logdensity(d.α, x, valid, R))
    end
    valid || return R(-Inf)
    return sum(MB.logdensities(MB.asmeasure(d), x))
end

# Independent log-Gamma quantiles keep small concentrations representable
# and give the same fixed-noise function to the sampler and its derivatives.
function _draw_family(rng, ::Type{F}, d::Dirichlet) where {F}
    valid = _valid_dirichlet(d.α)
    logs = map(d.α) do α
        a = float(α)
        select(valid, () -> gammalogquantile(a, rand(rng, F)), () -> oftype(a, NaN))
    end
    weights = exp.(logs .- maximum(logs))
    return weights ./ sum(weights)
end
