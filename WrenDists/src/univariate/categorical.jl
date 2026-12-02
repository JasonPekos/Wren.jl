"""
    Categorical(p)

Categorical distribution over `1:length(p)` with probability vector `p`.

**Customised batched implementations**: Yes
"""
struct Categorical{V<:AbstractVector{<:Number}} <: DiscreteUnivariateDist
    p::V
end

Base.eltype(::Type{Categorical{V}}) where {V} = float(eltype(V))

_observation_precision(p, ::Type) = p
_observation_precision(
    p::AbstractVector{P},
    ::Type{X},
) where {P<:AbstractFloat,X<:AbstractFloat} = convert(AbstractVector{promote_type(P, X)}, p)

_distribution_measure(d::Categorical) =
    MB.asmeasure(Dist.Categorical(d.p; check_args=false))

function DensityInterface.logdensityof(d::Categorical, x::Number)
    if within_compile()
        mass = sum(ifelse.(eachindex(d.p) .== x, d.p, zero(eltype(d.p))))
        return log(masstype(d, x)(mass))
    end
    return MB.logdensityof(
        MB.asmeasure(Categorical(_observation_precision(d.p, typeof(x)))),
        x,
    )
end

function _draw_family(rng, ::Type{F}, d::Categorical) where {F}
    q = rand(rng, F, MB.StdUniform())
    if within_compile()
        return oftype(q, 1 + sum(_category_cutoffs(d.p) .< q))
    end
    return eltype(d)(_category_from_uniform(d.p, q))
end

_category_cutoffs(p) = view(cumsum(p), 1:(length(p)-1))

@inline function _category_from_uniform(p, q)
    cumulative = zero(q)
    label = 1
    for mass in p
        cumulative += mass
        label += cumulative < q
    end
    return min(label, length(p))
end

# --- Batched Categorical ---
# P is a (K, N) matrix: K categories × N batch elements, each column a probability vector.

struct BatchedCategorical{P<:AbstractMatrix} <: DiscreteBatchedUnivariate
    P::P
end
Base.size(d::BatchedCategorical) = (size(d.P, 2),)
MB.asmeasure(d::BatchedCategorical) =
    MB.productmeasure(map(p -> MB.asmeasure(Categorical(p)), eachcol(d.P)))
function Base.rand(rng::AbstractRNG, d::BatchedCategorical)
    if within_compile()
        q = reshape(rand(rng, rngtype(d), MB.StdUniform()^size(d)), 1, :)
        cuts = view(cumsum(d.P; dims=1), 1:(size(d.P, 1)-1), :)
        return vec(1 .+ sum(cuts .< q; dims=1))
    end
    return map(p -> Int(rand(rng, Categorical(p))), eachcol(d.P))
end
function DensityInterface.logdensityof(d::BatchedCategorical, x)
    P = d.P
    return if within_compile()
        K = size(P, 1)
        T = eltype(P)
        H = T.(1:K) .== reshape(x, 1, :)
        sum(log.(sum(P .* H; dims=1)))
    else
        T = float(eltype(P))
        s = zero(T)
        valid = true
        for i in eachindex(x)
            # don't return -Inf inside the loop: see #317
            k = x[i]
            validi = isinteger(k) & (1 <= k) & (k <= size(P, 1))
            valid &= validi
            # if `k` is invalid, we will return -Inf at the end of the loop; so the
            # one(T) is just a placeholder.
            s += log(validi ? convert(T, P[Int(k), i]) : one(T))
        end
        ifelse(valid, s, convert(T, -Inf))
    end
end
