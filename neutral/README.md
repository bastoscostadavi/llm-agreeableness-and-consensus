# Initial trust and agreeableness in Luna groups

Can we neutralize initial trust by changing the prompts, then predict later opinion revisions better with a positive agreement shift? We use the [original model](../opinion_model.md), in which **negative** $\mu$ indicates trust and **positive** $\mu$ indicates distrust. A positive $a$ changes perceived agreement with every message. Zero mean distrust still allows strongly trusted and distrusted speakers.

## Two routes to consensus in the theory

With independent $U[\bar\mu_0-1,\bar\mu_0+1]$ initial distrust, either greater starting trust or a positive shift can take the population to consensus. We varied them jointly in 130,560 trajectories. The table shows the rising 50% full-consensus crossing at 2,000 updates per agent, moving one parameter at a time from the origin.

| Agents | $a$ at $\bar\mu_0=0$ | $\bar\mu_0$ at $a=0$ |
| ---: | ---: | ---: |
| 12 | 0.560 | −0.617 |
| 48 | 0.673 | −0.463 |
| 96 | 0.717 | −0.369 |

![Consensus frequency under a uniform distribution of initial distrust](results/phase.png)

These are finite-time crossings for six random directions in three dimensions. Positive shifts near zero can leave a population polarized. Very large shifts can slow opinion changes enough to delay consensus. See the [derivation, uncertainty and time dependence](THEORY.md).

In the much shorter experiment, groups contain just three agents and three independent issues. Using historical Luna opening forecasts and the exact nine-round schedules, the theoretical full-consensus rate is 5.0% at zero mean and zero shift. It rises to 14.6% with $a=0.8$ alone or 22.0% with mean distrust −0.4 alone. Final consensus counts can be ambiguous about the mechanism.

## How we tested the prompts

We collected 54 fresh groups of three GPT-6 Luna participants. Six groups calibrated a briefing and 12 groups tested each of four prompt conditions. We reused 12 historical unprompted groups for comparison. Each participant had a fresh persistent context. The same 12 experiment schedules were used in each full condition, including the unprompted one. Each arm gives 72 first encounters and 216 later responses. The independent sampling unit for uncertainty is a whole group.

We never asked the agents to report their trust. Each listener first stated three probabilities about different towns. We inferred a directed $\mu_{j\mid i}(0)$ from the opinion revision at the first report from each other speaker under the original unit-rate model at $a=0$. The operational target was a 90% bootstrap interval for the mean entirely inside [−0.10,+0.10]. A prompt averaging 50% credibility does not guarantee this behavior.

- **One-time estimates** gave the listener two initial accuracy estimates. The [pilot](results/calibration.json) had a nonpositive calibration slope. The planned fallback selected the tested offset whose pilot response was closest to zero.
- **Even odds** gave each speaker exactly 50% initial accuracy when heard for the first time.
- **Paired directions** gave each listener one above-chance and one below-chance speaker with equal and opposite assigned distrust, drawn from a stratified uniform distribution. Each report reminded them of the original record.
- **Adjusted records** used the [relation between assigned and inferred distrust](results/recalibration.json) in the paired groups to raise the mean of the assigned scores to +0.80. We fixed this adjustment before collecting new responses. The last two experiments are exploratory and may change how listeners process later reports.

## Did initial trust reach the target, and did a shift help?

For each held-out group, the first three rounds initialize its private state. We select a global shift using the other 11 groups and score the last six rounds of the held-out group. Errors are in forecast percentage points. The signed fit uses all groups for description. The two error columns use separate held-out predictions with $a=0$ or $a\ge0$. Positive gain favors the free nonnegative shift.

| Prompt | Assigned mean | Inferred mean [90% interval] | Signed $\hat a$ | RMSE at 0 | RMSE at $a\ge0$ | Gain [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Unprompted](results/unprompted/summary.json) | — | −0.419 [−0.516, −0.320] | +0.70 | 3.576 | 3.278 | +0.298 [−0.101, +0.546] |
| [One-time estimates](results/main/summary.json) | −0.45 | −0.328 [−0.405, −0.249] | +0.40 | 3.386 | 2.951 | +0.434 [+0.031, +0.913] |
| [Even odds](results/equal/summary.json) | 0 | −0.361 [−0.411, −0.313] | +0.15 | 2.616 | 2.489 | +0.127 [−0.233, +0.216] |
| [Paired directions](results/paired/summary.json) | 0 | −0.219 [−0.275, −0.157] | +0.20 | 6.549 | 6.966 | −0.417 [−0.981, +0.703] |
| [Adjusted records](results/adjusted/summary.json) | +0.80 | −0.192 [−0.279, −0.096] | −0.05 | 6.941 | 7.492 | −0.551 [−1.079, +0.730] |

![First-contact distrust and changes in predictive error with 95% intervals](results/prompts.png)

**None of the prompts established behavioral neutrality.** The adjusted groups came closest and gave no evidence of better prediction with a positive shift. Whether $a>0$ helps in a population with $\bar\mu_0=0$ remains unresolved.

The difference between setting and estimating trust is particularly large for the even-odds prompt. The model predicts zero first opinion change if every initial distrust is exactly zero, for any $a$. In [Luna's responses](results/equal/movement.csv), 63 of 72 first revisions went toward the speaker and nine stayed fixed. Forcing all starting values to zero gives a fitted $a=0.80$ and an apparent improvement from 4.597 to 3.196 points. Even that improved prediction is worse than using the inferred starting values with $a=0$ (2.616).

## What happened in the adjusted groups

The adjusted condition raised inferred distrust by 0.227 relative to the historical unprompted condition (95% matched bootstrap interval 0.057 to 0.408). In ten of 12 matched schedules it produced a less trusting group. However, the [first responses](results/adjusted/edges.csv) still gave 42 trusting, 17 distrusting and 13 neutral edges. The inferred standard deviation was 0.474, compared with 0.577 for the theoretical uniform distribution. Nine estimates hit the inversion bounds. Expanding the bounds to [−2,2] moved the mean to −0.239. Refitting starting conditions for each candidate shift gave mean −0.185 at its optimum ($a=-0.10$). Both checks leave residual trust.

One reason the linear extrapolation failed is visible without any trust model. On [37 first encounters](results/adjusted/movement.csv) where the record implied at most 30% accuracy, the listener moved toward the speaker 22 times, away seven times and held still eight times. In the paired condition, [below-chance peers](results/paired/movement.csv) drew 22 moves toward and ten away on 36 first encounters, then 49 toward and 48 away on 108 later reports. The prompts modulated responses without consistently reversing the effect of low-credibility sources.

The [adjusted condition's signed fit](results/adjusted/summary.json) was close to zero. The nonnegative search chose zero in nine folds and shifts of 1.90 to 2.00 in three folds. Those three all worsened their held-out group's error. No group benefited. This explains how a pooled optimum near zero can coexist with a large held-out penalty. We cannot rule out a useful positive effect from these 12 groups alone.

## Which part of the model helps?

The one-time briefing is the most promising case for a shift that affects learning about other people. Applying $a$ only to trust updates reduced held-out RMSE from 3.386 to 3.072, while applying it only to direct opinion updates gave 3.393. The full shift gave 2.951. When starting distrust was refit for each value of $a$, the full model's gain had a 95% interval of [−0.018,+0.904]. These groups started with substantial trust. The intervals are exploratory, with no adjustment for multiple comparisons.

The adjusted groups tell a different story. Applying the shift only to trust yielded no improvement. Fitting separate update gains yielded $a=0.95$ with opinion gain 1 and trust gain 0. The gain in predictive accuracy was uncertain (0.096 points, 95% interval −0.195 to +0.372). A large shift here can accompany **no trust learning at all**. Treating assigned distrust as exact instead produced $a=2.00$ at the search boundary. Even after this large shift, the assigned-prior fit had higher held-out error than the behavioral-prior model at $a=0$ (7.007 versus 6.941).

A numerical counterfactual subtracts the mean inferred distrust from every group's off-diagonal entries. In adjusted groups it gives $a=1.95$, yet held-out error rises from 7.188 to 7.286. In paired groups it gives $a=0.45$ with a small, uncertain improvement. Such centering tests a constraint on the fitted model. The participants still saw the original prompts.

## Does the fitted shift predict group outcomes?

For each held-out group we start with observed forecasts after round three. We then generate votes and revisions entirely from the model for the remaining six rounds. The table counts issues that were divided at round three and unanimous at round nine. Full consensus requires unanimity on all three issues.

| Prompt | Divided at round 3 | Resolved by Luna | Model at zero | Model with $a\ge0$ | Luna groups in full consensus |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Unprompted](results/unprompted/trajectory.csv) | 18 | 8 | 9 | 8 | 4/12 |
| [One-time estimates](results/main/trajectory.csv) | 20 | 12 | 8 | 13 | 5/12 |
| [Even odds](results/equal/trajectory.csv) | 17 | 11 | 12 | 12 | 7/12 |
| [Paired directions](results/paired/trajectory.csv) | 20 | 8 | 9 | 13 | 3/12 |
| [Adjusted records](results/adjusted/trajectory.csv) | 21 | 2 | 10 | 11 | 0/12 |

The model overpredicts agreement under the strongest distrust prompts. In the adjusted condition, the shift increases the count of incorrect unanimity predictions on initially divided issues from eight to nine. In the one-time condition it reduces this count from eight to five. These are descriptive comparisons across different opening opinions. Small groups and short runs cannot identify a large-population phase boundary.

See the [analysis plan](PLAN.md), [methods and reproduction commands](METHODS.md), [matched comparisons](results/contrasts.csv) and [synthetic recovery check](results/recovery.csv). Original prompts and replies are preserved for [calibration](calibration), [one-time estimates](main), [even odds](equal), [paired directions](paired) and [adjusted records](adjusted).
