const MvNormalScaleFactor = Union{AbstractMatrix{<:Number},UniformScaling{<:Number}}

"""
    MvNormalScale(μ, L)

Multivariate normal distribution with mean vector `μ` and scale factor `L`, where `L` can be
a lower-triangular matrix, a `Diagonal`, or a `UniformScaling`.

**Customised batched implementations**: Not yet (will fall back to a product of scalar
distributions)

!!! warning

    This differs from Distributions.jl which uses the covariance matrix `Σ` instead of the
    scale factor `L`. The relationship is `Σ = L * L'`. The intention of this is to avoid
    the need to compute the Cholesky factor of `Σ` inside the model when it is already
    known, which is often the case with standard deviations that are constant.

    In particular, if the covariance matrix is diagonal, then `L` is simply the vector of
    standard deviations (rather than variances, as in Distributions.jl).
"""
struct MvNormalScale{V<:AbstractVector{<:Number},F<:MvNormalScaleFactor} <: MultivariateDist
    μ::V
    L::F
    function MvNormalScale{V,F}(μ, L) where {V,F}
        check_scale_size(length(μ), L)
        return new{V,F}(μ, L)
    end
end
MvNormalScale(μ::V, L::F) where {V,F} = MvNormalScale{V,F}(μ, L)

check_scale_size(n, ::UniformScaling) = nothing
function check_scale_size(n, L::Diagonal)
    length(L.diag) == n || throw(
        DimensionMismatch(
            "scale factor must have $n diagonal entries, got $(length(L.diag))",
        ),
    )
    return nothing
end
function check_scale_size(n, L::AbstractMatrix)
    size(L) == (n, n) ||
        throw(DimensionMismatch("scale factor must have size ($n, $n), got $(size(L))"))
    return nothing
end

Base.size(d::MvNormalScale) = (length(d.μ),)

const DiagMvNormalScale = MvNormalScale{<:AbstractVector{<:Number},<:Diagonal}
const IsoMvNormalScale = MvNormalScale{<:AbstractVector{<:Number},<:UniformScaling}

function logdetfactor(d::MvNormalScale, ::Type{T}) where {T}
    R = float(T)
    return if within_compile()
        sum(x -> log(convert(R, x)), diag(d.L))
    else
        acc = zero(R)
        for i in 1:length(d.μ)
            acc += log(convert(R, d.L[i, i]))
        end
        acc
    end
end

function logdetfactor(d::DiagMvNormalScale, ::Type{T}) where {T}
    R = float(T)
    return if within_compile()
        sum(σ -> log(convert(R, σ)), d.L.diag)
    else
        acc = zero(R)
        for σ in d.L.diag
            acc += log(convert(R, σ))
        end
        acc
    end
end

function logdetfactor(d::IsoMvNormalScale, ::Type{T}) where {T}
    return length(d.μ) * log(convert(float(T), d.L.λ))
end

whiten(d::MvNormalScale, x::AbstractVector{<:Number}) = LowerTriangular(d.L) \ (x .- d.μ)

whiten(d::DiagMvNormalScale, x::AbstractVector{<:Number}) = (x .- d.μ) ./ d.L.diag
whiten(d::IsoMvNormalScale, x::AbstractVector{<:Number}) = (x .- d.μ) ./ d.L.λ

unwhiten(d::MvNormalScale, z::AbstractVector{<:Number}) = d.μ .+ LowerTriangular(d.L) * z

unwhiten(d::DiagMvNormalScale, z::AbstractVector{<:Number}) = d.μ .+ d.L.diag .* z
unwhiten(d::IsoMvNormalScale, z::AbstractVector{<:Number}) = d.μ .+ d.L.λ .* z

# Express the given scale factor directly as a change of variables from
# independent standard normals. Its inverse is the triangular solve above.
const MvWhiten = Base.Fix1{typeof(whiten),<:MvNormalScale}
const MvUnwhiten = Base.Fix1{typeof(unwhiten),<:MvNormalScale}
Plaice.inverse(f::MvWhiten) = Base.Fix1(unwhiten, f.x)
Plaice.inverse(f::MvUnwhiten) = Base.Fix1(whiten, f.x)
function Plaice.with_logabsdet_jacobian(f::MvWhiten, x)
    z = f(x)
    return z, -logdetfactor(f.x, eltype(z))
end
function Plaice.with_logabsdet_jacobian(f::MvUnwhiten, z)
    x = f(z)
    return x, logdetfactor(f.x, eltype(x))
end
MB.asmeasure(d::MvNormalScale) =
    MB.pushfwd(Base.Fix1(unwhiten, d), MB.StdNormal()^length(d.μ); varsize=size(d))

# Draw the base measure directly to avoid building the pushforward for every draw.
Base.rand(rng::AbstractRNG, d::MvNormalScale) =
    unwhiten(d, rand(rng, rngtype(d), MB.StdNormal()^length(d.μ)))

function DensityInterface.logdensityof(d::MvNormalScale, x::AbstractVector{<:Number})
    size(x) == size(d) ||
        throw(DimensionMismatch("expected size $(size(d)), got $(size(x))"))
    return MB.logdensityof(MB.asmeasure(d), x)
end

# --- Batched MvNormalScale ---

# Whiten all draws together. Reduce the diagonal to avoid scalar indexing in logdet.
_whiten_batch(L::UniformScaling, X::AbstractMatrix) = X ./ L.λ
_whiten_batch(::UniformScaling{Bool}, X::AbstractMatrix) = X
_whiten_batch(L::Diagonal, X::AbstractMatrix) = X ./ L.diag
_whiten_batch(L::AbstractMatrix, X::AbstractMatrix) = LowerTriangular(L) \ X
_logdet_factor_batch(L::UniformScaling, n, ::Type{T}) where {T} = n * log(T(L.λ))
_logdet_factor_batch(L::Diagonal, n, ::Type{T}) where {T} = sum(x -> log(T(x)), L.diag)
_logdet_factor_batch(L::AbstractMatrix, n, ::Type{T}) where {T} =
    sum(x -> log(T(x)), diag(L))
_centered_batch(X::AbstractMatrix, μ::AbstractVector) = X .- μ
function _iid_logdensityof(dist::MvNormalScale, x::AbstractArray)
    n = length(dist.μ)
    X = reshape(x, n, :)
    z2 = sum(abs2, _whiten_batch(dist.L, _centered_batch(X, dist.μ)))
    T = float(typeof(z2))
    lognorm = -(n * T(log2π)) / 2 - _logdet_factor_batch(dist.L, n, T)
    return size(X, 2) * lognorm - z2 / 2
end
