# Plaice interface for distributions over Cholesky factors.

# Stored triangle of an `n × n` factor, column by column, as Plaice's `CholeskyVec` reads it.
function _cholesky_indices(n::Int, uplo::Char)
    return if uplo == 'U'
        [(i, j) for j in 1:n for i in 1:j]
    else
        [(i, j) for j in 1:n for i in j:n]
    end
end

Plaice.from_vec(d::LKJCholesky) = Plaice.CholeskyUnVec(d.d, d.uplo)
Plaice.to_vec(d::LKJCholesky) = Plaice.CholeskyVec(d.d, d.uplo)
Plaice.vec_length(d::LKJCholesky) = div(d.d * (d.d + 1), 2)
function Plaice.optic_vec(d::LKJCholesky)
    sym = Symbol(d.uplo)
    return [VarNames.@opticof(_.$sym[i, j]) for (i, j) in _cholesky_indices(d.d, d.uplo)]
end

Plaice.from_unconstrained_vec(d::LKJCholesky) = Plaice.inverse(Plaice.CorrCholesky(d.uplo))
Plaice.to_unconstrained_vec(d::LKJCholesky) = Plaice.CorrCholesky(d.uplo)
Plaice.unconstrained_vec_length(d::LKJCholesky) = div(d.d * (d.d - 1), 2)
function Plaice.unconstrained_optic_vec(d::LKJCholesky)
    return fill(nothing, Plaice.unconstrained_vec_length(d))
end
