"""
    Categorical(p)

Categorical distribution over `1:length(p)` with probability vector `p`.

**Customised batched implementations**: Yes
"""
struct Categorical{V<:AbstractVector{<:Number}} <: DiscreteUnivariateDist
    p::V
end

Base.eltype(::Type{Categorical{V}}) where {V} = float(eltype(V))

_distribution_measure(d::Categorical) =
    MB.asmeasure(Dist.Categorical(d.p; check_args=false))

function DensityInterface.logdensityof(d::Categorical, x::Number)
    if within_compile()
        mass = sum(ifelse.(eachindex(d.p) .== x, d.p, zero(eltype(d.p))))
        return log(masstype(d, x)(mass))
    end
    return MB.logdensityof(MB.asmeasure(d), x)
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
function MB.asmeasure(d::BatchedCategorical)
    if within_compile() || EnzymeCore.within_autodiff()
        # Keep the probability matrix in one differentiable field.
        return _family_logmeasure(d)
    end
    return MB.productmeasure(map(p -> MB.asmeasure(Categorical(p)), eachcol(d.P)))
end
function _draw_family(rng, ::Type{F}, d::BatchedCategorical) where {F}
    if within_compile()
        q = reshape(rand(rng, F, MB.StdUniform()^size(d)), 1, :)
        cuts = view(cumsum(d.P; dims=1), 1:(size(d.P, 1)-1), :)
        return vec(1 .+ sum(cuts .< q; dims=1))
    end
    return map(p -> Int(_draw_family(rng, F, Categorical(p))), eachcol(d.P))
end
function DensityInterface.logdensityof(d::BatchedCategorical, x)
    P = d.P
    T = float(promote_type(eltype(P), eltype(x)))
    length(x) == size(P, 2) || return T(-Inf)
    return if within_compile()
        selected = axes(P, 1) .== reshape(x, 1, :)
        masses = sum(ifelse.(selected, P, zero(eltype(P))); dims=1)
        sum(log.(T.(masses)))
    else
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
