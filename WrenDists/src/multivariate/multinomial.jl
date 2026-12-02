"""
    Multinomial(n, p)

Multinomial distribution for `n` trials with category probability vector `p`.

**Customised batched implementations**: Not yet (will fall back to a product of scalar
distributions)
"""
struct Multinomial{N<:Integer,V<:AbstractVector{<:Number}} <: DiscreteMultivariateDist
    n::N
    p::V
end

Base.size(d::Multinomial) = (length(d.p),)

function Base.eltype(::Type{Multinomial{N,V}}) where {N,V}
    return Vector{float(eltype(V))}
end

_distribution_measure(d::Multinomial) =
    MB.asmeasure(Dist.Multinomial(d.n, d.p; check_args=false))

function DensityInterface.logdensityof(d::Multinomial, x::AbstractVector{<:Number})
    if within_compile()
        # Distributions.Multinomial cannot store traced probabilities.
        return MB._multinomial_logpdf(d.n, d.p, x)
    end
    return MB.logdensityof(MB.asmeasure(d), x)
end

function _draw_family(rng, ::Type{F}, d::Multinomial) where {F}
    T = eltype(eltype(d))
    if within_compile() || !(T <: AbstractFloat)
        q = reshape(rand(rng, F, MB.StdUniform()^d.n), 1, :)
        labels = 1 .+ sum(_category_cutoffs(d.p) .< q; dims=1)
        return vec(sum(T.(eachindex(d.p) .== labels); dims=2))
    end
    # Counting trials directly saves a buffer for small draws.
    if d.n <= 32
        counts = zeros(T, length(d.p))
        for _ in 1:d.n
            k = _category_from_uniform(d.p, rand(rng, F, MB.StdUniform()))
            counts[k] += one(T)
        end
        return counts
    end
    return T.(rand(rng, F, MB.asmeasure(d)))
end
