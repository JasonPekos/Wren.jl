using WrenCore, WrenDists


@wren function stochastic_volatility(returns)
    sigma ~ Exponential(0.02)
    nu ~ Exponential(10.0)
    @iid steps ~ Normal(0.0, 1.0) size=length(returns)
    volatility = cumsum(exp.(sigma .* steps))
    @batch for t in eachindex(returns)
        @observe returns[t] ~ TDist(nu, 0.0, volatility[t])
    end
end
