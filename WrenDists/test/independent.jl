using WrenDists
using WrenDists: logdensityof
using .FamilyTests: test_dist, ADTestCase
import DifferentiationInterface as DI
using Distributions
using ForwardDiff
using ReverseDiff
using Mooncake
using Enzyme
using Plaice
using Test


# Independent
test_dist(
    "Independent single type",
    FamilyTests.Independent([
        WrenDists.Normal(1.0, 2.0),
        WrenDists.Normal(0.0, 1.0),
        WrenDists.Normal(3.0, 0.5),
    ]),
    Distributions.product_distribution([
        Distributions.Normal(1.0, 2.0),
        Distributions.Normal(0.0, 1.0),
        Distributions.Normal(3.0, 0.5),
    ]);
    test_reactant=false, # array-of-struct problem
    other_ad_testcases=(
        let
            f(x) = logdensityof(
                FamilyTests.Independent([
                    WrenDists.Normal(x[1], x[2]),
                    WrenDists.Normal(x[3], x[4]),
                    WrenDists.Normal(x[5], x[6]),
                ]),
                [0.5, 0.5, 0.5],
            )
            ADTestCase(f, [1.0, 2.0, 0.0, 1.0, 3.0, 0.5], (), ())
        end,
    ),
)
