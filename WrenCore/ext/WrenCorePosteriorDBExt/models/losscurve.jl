# PosteriorDB: loss_curves-losscurve_sislob
# Of the generated quantities, only `mu_LR_exp` is tracked.
module LossCurve

using PosteriorDB
using WrenCore: @wren
using WrenDists: WrenDists as WD

const data = let
    pdb = PosteriorDB.database()
    PosteriorDB.load(
        PosteriorDB.dataset(PosteriorDB.posterior(pdb, "loss_curves-losscurve_sislob")),
    )
end

growth_factor_weibull(t, omega, theta) = 1 - exp(-(t / theta)^omega)
growth_factor_loglogistic(t, omega, theta) = t^omega / (t^omega + theta^omega)

@wren function losscurve_sislob(loss, cohort_id, t_idx, t_value, premium, growth_factor)
    mu_LR ~ WD.Normal(0.0, 0.5)
    sd_LR ~ WD.LogNormal(0.0, 0.5)
    @iid LR ~ WD.LogNormal(mu_LR, sd_LR) size=length(premium)
    loss_sd ~ WD.LogNormal(0.0, 0.7)
    omega ~ WD.LogNormal(0.0, 0.5)
    theta ~ WD.LogNormal(0.0, 0.5)
    @track gf = growth_factor.(t_value, omega, theta)
    @track lm = LR[cohort_id] .* premium[cohort_id] .* gf[t_idx]
    @track mu_LR_exp = exp(mu_LR)
    sigma = loss_sd .* premium[cohort_id]
    @batch for i in eachindex(loss)
        @observe loss[i] ~ WD.Normal(lm[i], sigma[i])
    end
    return nothing
end

const model = losscurve_sislob(
    data["loss"],
    data["cohort_id"],
    data["t_idx"],
    data["t_value"],
    data["premium"],
    data["growthmodel_id"] == 1 ? growth_factor_weibull : growth_factor_loglogistic,
)

end
