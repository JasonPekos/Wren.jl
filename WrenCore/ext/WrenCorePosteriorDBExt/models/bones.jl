# PosteriorDB: bones_data-bones_model
#
# Deviations: Stan skips missing grades (`grade[i, j] == -1`) inside its loop. We drop them
# at model construction time, and observe each remaining grade as `Categorical`, with the
# category probabilities computed in a numerically stable way. The log-density is the same.
module Bones

using PosteriorDB
using LogExpFunctions: logistic
using WrenCore: @wren
using WrenDists: WrenDists as WD

const data = let
    pdb = PosteriorDB.database()
    PosteriorDB.load(
        PosteriorDB.dataset(PosteriorDB.posterior(pdb, "bones_data-bones_model")),
    )
end

@wren function bones_model(grade, child, ind, gamma, delta, ncat, nChild)
    @iid theta ~ WD.Normal(0.0, 36.0) size=nChild
    for n in eachindex(grade)
        j = ind[n]
        # Q[k] = logistic(eta[k]) is the probability that the grade is greater than k, so the
        # probability of grade k is Q[k - 1] - Q[k]. In the middle categories we compute
        # this as logistic(eta[k - 1]) * logistic(-eta[k]) * (1 - exp(eta[k] - eta[k - 1])),
        # because the subtraction loses all precision when both are close to 1.
        eta = delta[j] .* (theta[child[n]] .- gamma[j, 1:(ncat[j]-1)])
        Q = logistic.(eta)
        Q_complement = logistic.(.-eta)
        middle = Q[1:(end-1)] .* Q_complement[2:end] .* .-expm1.(diff(eta))
        @observe grade[n] ~ WD.Categorical([Q_complement[1]; middle; Q[end]])
    end
    return nothing
end

const model = let
    grade = data["grade"]
    observed = findall(!=(-1), grade)
    bones_model(
        grade[observed],
        [I[1] for I in observed],
        [I[2] for I in observed],
        data["gamma"],
        data["delta"],
        data["ncat"],
        data["nChild"],
    )
end

end
