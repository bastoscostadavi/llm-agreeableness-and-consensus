# Do Luna groups reach consensus near zero mean initial distrust?

**[Follow-up on update rates and longer horizons](rates/README.md).** All projections below use unit rates. Reducing the trust rate while maintaining full opinion updates gives a closer match. Slow and fixed trust predict different outcomes beyond round 57, where we have no LLM observations yet.

**After 57 rounds, 9 of the 12 groups were mixed, 2 had reached lasting consensus within the experiment and 1 was polarized.** No group stayed polarized throughout the final 18 rounds. Many agents grew more confident in different answers without forming the same two camps across all questions.

We resumed all 36 Luna participants in the [adjusted-record experiment](../neutral/METHODS.md) for 48 additional rounds. Each heard 28 binary forecasts from each peer over the full run. The [plan](PLAN.md) fixed the horizon and stability check before the extension. The 1,728 additional probability judgments are [actual participant responses](groups). We continued every group even after it reached consensus or polarization.

![Outcomes through round 57, counts of unanimous issues and mean differences between agents](results/overview.png)

## Which outcomes persisted?

An agent's vote is the side it predicts will win. Full consensus requires all three agents to agree on all three questions. Full polarization requires the same two camps to oppose each other on **every** question. Every other configuration is mixed.

| Outcome | Round 9 | Ever in rounds 9–57 | Round 57 | Same nine votes from round 39 through 57 |
| --- | ---: | ---: | ---: | ---: |
| Consensus | 0 | 3 | 2 | 2 |
| Polarization | 1 | 5 | 1 | 0 |
| Mixed | 11 | 12 | 9 | 2 |

The last column counts groups whose entire voting pattern stayed fixed for 18 further reports per agent. Six groups stayed mixed throughout that interval, but only two of those kept all nine votes unchanged. Across the 648 forecasts in the interval, agents changed sides 66 times. Eight groups changed at least one vote in the last three rounds. The data cannot tell us whether the groups eventually settle if interactions continue indefinitely.

- G05 and G06 reached consensus at rounds 17 and 12 and held it. G08 entered consensus four times and left each time.
- G10 was polarized at round 9 and lost that split at round 13. G09 was polarized in rounds 14–34, 44–46 and 56–57. Even a run of 21 polarized snapshots ended in a reversal.
- G02 illustrates stable disagreement across issues. Its three agents ended with vote vectors (−,−,−), (−,−,+) and (+,+,−). The first two questions have one dissenter and the last has a different dissenter. Their mean absolute probability gap reached 60 points.

See the [individual trajectories](results/paths.png) and [all ratings in common option order](results/ratings.csv).

## Did disagreement grow?

Unanimity rose from 8 to 11 of 36 group–question pairs. Seven became unanimous while four lost unanimity. Meanwhile, the mean absolute difference between agents' probabilities **grew from 13.6 to 25.2 percentage points**. It increased in 10 of 12 groups. The paired change was +11.6 points with a descriptive 95% group bootstrap interval of [+4.5,+19.1]. Four questions ended with one agent at or below 25% and another at or above 75%, up from zero at round 9.

At round 57, five groups contained a pair that disagreed on all three issues. Only G09's third agent consistently sided with one of the two. This distinction matters for interpreting polarization in a multi-issue model.

Neither of the two exact 50% ratings affects the endpoint classification, regardless of how ties are resolved. If every rating within two points of 50% can vote either way, 2–3 groups could be unanimous, 1–4 polarized and 5–9 mixed. With a five-point tolerance, at most four groups could be unanimous. These [sensitivity checks](results/ambiguity.csv) change the final labels only.

## How close to zero was initial distrust?

The [earlier Student $t$ fit](../joint/README.md) estimates the population center at $b=+0.020$ with 95% credible interval $[-0.173,+0.240]$. The actual 72 directed relationships have estimated average $-0.102$. Negative values mean **more trust**. This was the closest prompt condition to neutrality. The uncertainty and repeated reminders of the original accuracy assessments limit a causal interpretation.

The following exploratory comparison uses only the first nine rounds to estimate the six initial relationships in each group. The intervals refer to the average of those six latent values. The gap column is in percentage points at round 57.

| Group | Initial mean distrust [95% interval] | Final outcome | Last vote change | Unanimous issues | Mean gap |
| --- | ---: | --- | ---: | ---: | ---: |
| G01 | −0.124 [−0.308, +0.058] | Mixed | 55 | 0/3 | 40.4 |
| G02 | +0.212 [−0.058, +0.500] | Mixed | 28 | 0/3 | 60.0 |
| G03 | −0.005 [−0.183, +0.175] | Mixed | 55 | 1/3 | 12.2 |
| G04 | −0.228 [−0.408, −0.050] | Mixed | 32 | 1/3 | 25.8 |
| G05 | −0.295 [−0.489, −0.092] | Consensus | 17 | 3/3 | 18.4 |
| G06 | −0.399 [−0.592, −0.208] | Consensus | 12 | 3/3 | 11.1 |
| G07 | −0.233 [−0.417, −0.042] | Mixed | 56 | 1/3 | 29.6 |
| G08 | −0.311 [−0.475, −0.125] | Mixed | 56 | 1/3 | 28.9 |
| G09 | −0.058 [−0.225, +0.108] | Polarized | 56 | 0/3 | 33.6 |
| G10 | +0.154 [−0.075, +0.375] | Mixed | 55 | 0/3 | 19.8 |
| G11 | +0.253 [+0.033, +0.475] | Mixed | 56 | 1/3 | 12.9 |
| G12 | −0.186 [−0.358, −0.008] | Mixed | 57 | 0/3 | 10.0 |

The three groups with the most trusting point estimates were the only ones to visit consensus in rounds 9–57. The two closest to zero, G03 and G09, ended mixed and polarized respectively. We examined these rankings after seeing some outcomes. The estimates depend on the likelihood and have wide intervals. The [group data](results/groups.csv) include the Gaussian estimates as well.

## What did the fitted theory predict?

We used each group's real round-9 opinions, its inferred trust state and its subsequent speaker schedule. The model then generated its own votes. We used 4,096 joint posterior draws per likelihood, retaining the uncertainty in the agreement shift and directed trust matrices. None of the new replies entered the fit.

![Observed counts compared with the Student t fit projected forward from round 9](results/comparison.png)

| Round 57, groups out of 12 | Consensus | Polarized | Mixed | Central 95% range for mixed |
| --- | ---: | ---: | ---: | ---: |
| Luna observations | 2 | 1 | 9 | — |
| Student $t$ fit | 6.32 | 5.44 | 0.24 | 0–1 |
| Student $t$ fit with noise | 6.29 | 4.90 | 0.82 | 0–3 |
| Gaussian fit | 3.36 | 8.19 | 0.44 | 0–2 |
| Gaussian fit with noise | 3.21 | 7.25 | 1.54 | 0–5 |

The model rows give mean counts. The shaded area in the figure gives pointwise intervals for deterministic dynamics under the Student fit. Adding noise feeds estimated forecast residuals into later decisions. Neither Student projection produced nine mixed groups in any draw. This discrepancy already appears by round 33, when eight groups were mixed and the corresponding predictive ranges were 0–4 and 1–7.

The model predicts that the same alliances form across issues much more often than they did in the Luna experiment. The earlier signed estimate $a=+0.069$ had a 95% interval of $[-0.058,+0.199]$. These longer runs give no basis for attributing collective consensus to a positive shift near neutrality. They also cannot isolate the role of repeated reminders, learning rates or other differences between the agents and the model.

[Methods and reproduction](METHODS.md) · [Summary](results/summary.json) · [Round-by-round results](results/trajectory.csv) · [Forecast means and intervals](results/model_summary.csv) · [Predictive count distributions](results/model_counts.csv) · [Group predictions](results/model_groups.csv)
