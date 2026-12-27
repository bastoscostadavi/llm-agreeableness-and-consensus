# Do Luna and the model update at different rates?

**[Full-history rate estimate](../trust_rate/README.md).** The analysis below fits the first nine rounds and tests the next 48. Fitting a continuous rate to all 57 rounds instead gives a mean of 0.0020 and a one-sided 95% upper limit of 0.0059 under the original uniform population.

**The same number of reports can produce very different amounts of trust learning.** The original projection gave each agent exactly the reports scheduled for Luna and used unit update rates. A slower common rate still predicts too few mixed groups. Allowing trust to change much more slowly than opinions improves predictions. The data through round 57 leave open whether trust changes slowly or stays fixed.

This is an exploratory reanalysis of the [12 continued groups](../README.md). We knew their outcomes when we designed these checks. No additional LLM responses were collected. All parameter fits below use only rounds 0–9. The comparisons use the 1,728 subsequent reports and are temporal tests on the same participants.

## What is a round?

In the [large theoretical sweep](../../neutral/THEORY.md), one microscopic step changes one listener. Time is reported as steps divided by population size, with checkpoints up to 2,000 or 8,000 updates per agent. A Luna round instead gives each of three listeners one opportunity to update, using pre-round votes. One report per listener was withheld in the first three rounds. Round 57 therefore means 56 visible reports per agent, 28 per peer. The directly matched [theory comparison](../METHODS.md) used the same three agents per group, three orthogonal questions, synchronous schedule and 56 exposures. Only the separate large-population sweep used thousands of updates.

For each report we multiply both increments to the opinion mean and covariance by $\eta_w$ and both increments to the distrust mean and variance by $\eta_\mu$. Each increment uses the pre-message state. For example, $\mu^+=\mu+\eta_\mu V F_\mu/\sqrt{1+V}$. The original Bayesian update has both rates equal to one. A rate of 1/16 scales an increment at the current state. Sixteen such updates generally differ from a single full update because the dynamics are nonlinear.

## How much do forecasts move?

The original [Student fit](../../joint/README.md) with a free uniform population predicted a mean absolute change of 2.67 percentage points per report over rounds 10–57. Luna moved **4.62** points. Adding independent forecast noise to the model raised the prediction to 4.29. Even with noise, only 8.35 changes of vote were predicted on average over the last 18 rounds, compared with 66 observed. A large move can be reversed on the next report. Across all issues and agents, absolute net displacement from round 9 to 57 was just 26.6% of total absolute movement for Luna, versus 77.5% for the deterministic model and 46.6% with noise.

## What happens if the initial population is fixed at the theoretical target?

We imposed $\mu(0)\sim U[-1,1]$ and refit the agreement shift, residual scale and 72 directed starting values at every candidate pair of rates. This fixes the population mean at zero as a model assumption. It does not require the 72 realized relationships to average to zero or prove the prompts achieved neutrality.

| Fit to rounds 0–9 | $\eta_w$ | $\eta_\mu$ | Mean $a$ [95% interval] | Mixed groups at 57 without noise | With noise [95% range] | Late vote changes with noise |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rates | 1 | 1 | 0.069 [−0.049, 0.195] | 0.25 | 0.77 [0, 3] | 8.1 |
| Best shared rate | 0.75 | 0.75 | 0.146 [−0.038, 0.342] | 0.47 | 1.76 [0, 4] | 13.2 |
| Best separate rates | 1 | 0.0625 | 0.518 [0.239, 0.779] | 2.62 | 5.95 [3, 9] | 28.7 |
| Luna | — | — | — | 9 observed | 9 observed | 66 |

Counts are over 12 groups. The shift intervals condition on the chosen rates and the population constraint. A larger fitted $a$ at slow trust learning is compatible with a direct effect on opinions. In fact, the fixed-trust fit also gives $a=0.518$, even though its trust cannot change. These conditional intervals do not establish a causal mechanism for consensus.

When the population center and half-width are free, the selected rates are 1 for opinions and 0 for trust. With noise, that fit predicts 8.34 mixed groups and 35 late vote changes. It estimates $b=-0.379$ and $d=2.082$, with appreciable mass close to the upper width bound of 2.4. It would change our inference about whether the starting population was near neutral. The direct comparison above keeps the population assumption constant.

## Can the extra observations identify trust learning?

At full opinion gain under the original uniform population, three small trust rates have almost identical early marginal likelihoods. We compared their subsequent one-step predictions using each listener's observed previous opinion and each speaker's actual vote. This differs from an autonomous projection, where every later vote is generated by the model.

| Trust rate | Early log evidence | Log score on 1,728 later reports | RMSE in points | Predicted consensus groups at 201 with noise |
| ---: | ---: | ---: | ---: | ---: |
| 1 | −919.43 | −5,636.9 | 7.62 | 6.29 |
| 1/8 | −911.62 | −5,374.3 | 7.15 | 8.99 |
| 1/16 | −911.54 | −5,306.8 | 6.94 | 8.07 |
| 0 | −911.73 | −5,292.5 | 6.79 | 2.74 |

Higher log scores are better. The 1/16 model beats the unit-rate model in 11 groups, gaining 330.1 ± 92.0 nats in total. Fixed trust beats 1/16 in six groups, gaining 14.2 ± 20.0 nats. The ± values are one approximate standard error of the sum of paired group differences. The accuracy cues repeated on each report may keep agents anchored to the original assessments. We cannot separate that effect from intrinsically slow learning here.

![Projected consensus under two similarly supported rates, with and without continuing noise](horizon.png)

**Round 201 is a useful point to distinguish these models experimentally.** No Luna data extend beyond round 57. We project from round 9, using the actual scheduled speakers through round 57 and fresh balanced six-round blocks thereafter. With continuing noise, the central 95% ranges at round 201 are 5–10 consensus groups for 1/16 and roughly 1–5 for fixed trust. The longer projections depend strongly on how residuals enter the dynamics. Adding the same size of random shock after every forecast can eventually undo agreement even in the model.

## Reproduction and limits

The [calibration scan](calibration.csv) ranks 56 rate pairs by the marginal likelihood of the same early responses. We used opinion rates 1/16, 1/8, 1/4, 3/8, 1/2, 3/4 and 1. Trust rates also include zero. This grid tests slowdowns only. A best value at either boundary should be interpreted accordingly. We integrated over the [earlier priors](../../joint/METHODS.md) with Student $t_4$ residuals. The scan used spacing 0.1 and 31 log-scale nodes. We recomputed selected fits with spacing 0.05 and 61 scale nodes. Rates are grid choices, not posterior means. Near-ties, discrete forecasts, limited groups and prior sensitivity preclude a precise speed estimate.

The [forecast means](forecast.csv) and [intervals](intervals.csv) use 4,096 draws. Only matched reports after round 9 contribute to the movement statistics. The [longer projections](horizons.csv) use 512 draws per scenario and fresh random numbers, so their round-57 counts differ slightly. All projected counts are snapshots. Noise is an illustrative dynamical assumption that adds Student residuals and clips probabilities to [0,1]. The [one-step scores](one_step.csv) instead average the untruncated Student densities over 4,096 equally weighted early draws. Hidden states evolve along the observed history, while the mixture weights stay fixed. These are sums of one-step log scores rather than a joint log likelihood of the extension. For inverse probits we clip the input to $[10^{-6},1-10^{-6}]$.

Run from the repository root with a C++17 compiler and the project dependencies.

```sh
python3 -m consensus.update_rates
python3 -m consensus.rate_horizon
python3 -m pytest -q
```
