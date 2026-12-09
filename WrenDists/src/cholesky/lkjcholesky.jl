"""
    LKJCholesky(d, η, uplo='L')

LKJ distribution over Cholesky factors of `d × d` correlation matrices, with shape parameter
`η > 0`. If `L` is drawn from this distribution, then `L * L'` is distributed as an LKJ
correlation matrix with shape `η`.

Values are `LinearAlgebra.Cholesky` objects. `uplo` (`'L'` or `'U'`) selects which factor
`rand` stores; both factors can be read from any value with `x.L` and `x.U`.

`η = 1` gives a uniform density over correlation matrices, `η > 1` concentrates mass near the
identity, and `η < 1` favours strong correlations.

**Customised batched implementations**: Not applicable
"""
struct LKJCholesky{T<:Number} <: CholeskyDist
    d::Int
    η::T
    uplo::Char
    function LKJCholesky{T}(d::Integer, η::T, uplo::Char) where {T<:Number}
        d >= 1 || throw(ArgumentError("matrix dimension must be positive, got $d"))
        return new{T}(d, η, uplo)
    end
end
function LKJCholesky(d::Integer, η::T, uplo::Union{Char,Symbol}='L') where {T<:Number}
    return LKJCholesky{T}(d, η, _char_uplo(uplo))
end

function _char_uplo(uplo::Union{Char,Symbol})
    uplo in (:L, 'L') && return 'L'
    uplo in (:U, 'U') && return 'U'
    throw(ArgumentError("uplo must be 'L' (lower) or 'U' (upper), got $(repr(uplo))"))
end

Base.size(d::LKJCholesky) = (d.d, d.d)

Base.eltype(::Type{LKJCholesky{T}}) where {T} = Cholesky{float(T),Matrix{float(T)}}

# The size and storage fields are not parameters, so they must not set the noise type.
noisetype(d::LKJCholesky) = basefloat(typeof(d.η))

checkparams(d::LKJCholesky) = isfinite(d.η) & (d.η > zero(d.η))

# Rows of `L` (columns of `U`) have unit norm and the diagonal is positive. Only the stored
# triangle is read, as `Cholesky` itself ignores the other one.
function insupport(d::LKJCholesky, x::Cholesky)
    F = x.factors
    n = d.d
    size(F) == (n, n) || return false
    T = float(eltype(F))
    tol = sqrt(eps(basefloat(T)))
    lower = x.uplo == 'L'
    ok = true
    for i in 1:n
        normsq = zero(T)
        for j in 1:i
            normsq += abs2(lower ? F[i, j] : F[j, i])
        end
        ok &= isfinite(normsq) & (abs(normsq - one(T)) <= tol) & (F[i, i] > zero(T))
    end
    return ok
end

#=
  Log of the normalising constant, from equation (17) of Lewandowski, Kurowicka and Joe
  (2009), "Generating random correlation matrices based on vines and extended onion method".
  Distributions.jl switches to a closed form when `η == 1`, but the general expression is
  also valid there, and branching on a parameter value would get in the way of AD.
=#
function lkj_logc0(n::Int, η::T) where {T}
    n > 1 || return zero(T)
    α = η + convert(T, n) / 2 - one(T)
    logbeta_αα = if within_compile()
        2 * loggamma(α) - loggamma(2 * α)
    else
        _logbeta(α, α)
    end
    loginvconst =
        (2 * η + (n - 3)) * convert(T, logtwo) +
        (n * (n - 1) - 2) * convert(T, logπ) / 4 +
        logbeta_αα - (n - 2) * loggamma(η + convert(T, n - 1) / 2)
    for k in 2:(n-1)
        loginvconst += loggamma(η + convert(T, n - 1 - k) / 2)
    end
    return -loginvconst
end

# The density of the factor includes the Jacobian from the correlation matrix, which gives
# the diagonal exponents `n - i + 2(η - 1)`. The first diagonal entry is always one.
function _lkj_logdensity(d::LKJCholesky, F::AbstractMatrix, ::Type{T}) where {T}
    n = d.d
    η = convert(T, d.η)
    c = n + 2 * (η - one(T))
    acc = zero(T)
    for i in 2:n
        acc += (c - i) * log(convert(T, F[i, i]))
    end
    return acc + lkj_logc0(n, η)
end

function DensityInterface.logdensityof(d::LKJCholesky, x::Cholesky)
    T = float(promote_type(typeof(d.η), eltype(x.factors)))
    # Evaluate lazily: `log` and `loggamma` throw outside the support and parameter space.
    return select(
        checkparams(d) & insupport(d, x),
        () -> _lkj_logdensity(d, x.factors, T),
        () -> convert(T, -Inf),
    )
end

#=
  Onion method (section 3.2 of Lewandowski, Kurowicka and Joe 2009), building the Cholesky
  factor one row at a time as in their section 5. Row `k + 1` is a uniformly random direction
  scaled to squared length `y ~ Beta(k/2, β)`, with diagonal entry `sqrt(1 - y)`.
=#
function Base.rand(rng::AbstractRNG, d::LKJCholesky)
    T = float(typeof(d.η))
    n = d.d
    L = zeros(T, n, n)
    if checkparams(d)
        L[1, 1] = one(T)
        if n > 1
            β = convert(T, d.η) + convert(T, n - 2) / 2
            w = 2 * rand(rng, Beta(β, β)) - one(T)
            L[2, 1] = w
            L[2, 2] = sqrt(one(T) - w^2)
            for k in 2:(n-1)
                β -= one(T) / 2
                y = rand(rng, Beta(convert(T, k) / 2, β))
                z = randn(rng, rngtype(d), k)
                scale = sqrt(y) / sqrt(sum(abs2, z))
                for j in 1:k
                    L[k+1, j] = scale * z[j]
                end
                L[k+1, k+1] = sqrt(one(T) - y)
            end
        end
    else
        fill!(L, convert(T, NaN))
    end
    factors = d.uplo == 'L' ? L : permutedims(L)
    return Cholesky(factors, d.uplo, 0)
end
