# PosteriorDB: Survey_data-Survey_model
#
# Each of the `m` surveys was returned by `k[i]` of the `n` people, where `n` is unknown
# and uniform on `1:nmax`. The likelihood marginalises over `n`.
module Survey

using PosteriorDB
using LogExpFunctions: logsumexp, softmax
using WrenCore: @wren, logdensityof
using WrenDists: WrenDists as WD

const data = let
    pdb = PosteriorDB.database()
    PosteriorDB.load(
        PosteriorDB.dataset(PosteriorDB.posterior(pdb, "Survey_data-Survey_model")),
    )
end

@wren function survey_model(k, nmax)
    theta ~ WD.Uniform(0.0, 1.0)
    # lp_parts[n] is the log-probability of n people and the observed returns k. It is -Inf
    # for n < maximum(k).
    lp_returns = logdensityof.(WD.Binomial.((1:nmax)', theta), k)
    @track lp_parts = log(1 / nmax) .+ vec(sum(lp_returns; dims=1))
    @addloglikelihood logsumexp(lp_parts)
    @track prob_n = softmax(lp_parts)
    return nothing
end

const model = survey_model(data["k"], data["nmax"])

end
