# PosteriorDB: iohmm_reg_simulated-iohmm_reg
#
# An input-output hidden Markov model with K states: the transition probabilities and the
# emission means are linear regressions on the input `u[t, :]`. The likelihood is computed
# with the forward algorithm, marginalising over the hidden states.
#
# The forward step in the Stan source uses the transition probability `logA[t][i]` of the
# *previous* state `i`, whichever state `j` comes next:
#
#     accumulator[i] = logalpha[t - 1, i] + logA[t][i] + logoblik[t][j];
#
# We follow the Stan source as written.
#
# Deviations: the generated quantities (forward-backward smoothing, Viterbi decoding and
# posterior predictive draws) are not included.
module IOHMMReg

using PosteriorDB
using LogExpFunctions: logsumexp
using WrenCore: @wren, logdensityof
using WrenDists: WrenDists as WD

const data = let
    pdb = PosteriorDB.database()
    PosteriorDB.load(
        PosteriorDB.dataset(PosteriorDB.posterior(pdb, "iohmm_reg_simulated-iohmm_reg")),
    )
end

@wren function iohmm_reg_model(y, u, K, M)
    pi1 ~ WD.Dirichlet(ones(K))
    # w[:, k] and b[:, k] are the regression coefficients of state k
    @iid w ~ WD.Normal(0.0, 5.0) size=(M, K)
    @iid b ~ WD.Normal(0.0, 5.0) size=(M, K)
    @iid sigma ~ WD.HalfNormal(0.0, 3.0) size=K
    # logA[t, k] is the log-probability of a transition out of state k at time t
    unA = u * w
    logA = unA .- logsumexp(unA; dims=2)
    # logoblik[t, k] is the log-likelihood of y[t] in state k
    logoblik = logdensityof.(WD.Normal.(u * b, sigma'), y)
    logalpha = log.(pi1) .+ logoblik[1, :]
    for t in 2:length(y)
        logalpha = logsumexp(logalpha .+ logA[t, :]) .+ logoblik[t, :]
    end
    @addloglikelihood logsumexp(logalpha)
    return nothing
end

const model = iohmm_reg_model(data["y"], data["u"], data["K"], data["M"])

end
