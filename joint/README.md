# Inferring initial trust and agreeableness together

**The strongest prompt brought the estimated population mean close to zero. Evidence for a positive agreement shift in that condition is weak.** The data are consistent with a small positive effect, but the fitted shifts are well below the shift associated with frequent consensus in the larger theoretical populations.

We reanalyzed [five Luna cohorts](../neutral/README.md) using all four responses to each peer. We inferred the complete directed initial matrices, the population center and half-width, the agreement shift and the noise scale together. Each fit covers 12 groups, 72 directed relationships and 288 visible revisions. All trust measurements come from opinions. The earlier first-response estimates and the hypothetical accuracy records in the prompts did not supply initial values.

![Posterior intervals for initial distrust and agreement shift under both error distributions](results/comparison.png)

## How close did the prompts get to neutrality?

We fit $\mu_{j\mid i}(0)\sim U[b-d,b+d]$. Negative $b$ means more trust. The original population has $b=0,d=1$. The primary analysis used Gaussian errors in revised probability ratings. Student $t$ errors allow occasional large jumps and scored better on held-out log predictive density in all five cohorts. We therefore give both analyses and feature the Student results below. This comparison was exploratory and used the same data as the original experiment.

| Prompt | Population center $b$ [95% interval] | Half-width $d$ | Signed shift $a$ [95% interval] | $P(a>0)$ |
| --- | ---: | ---: | ---: | ---: |
| [Unprompted](results/student/unprompted/summary.json) | −0.446 [−0.543, −0.354] | 0.516 | +0.079 [−0.017, +0.183] | 96.2% |
| [One-time estimates](results/student/main/summary.json) | −0.352 [−0.480, −0.225] | 0.535 | +0.288 [+0.131, +0.593] | >99.9% |
| [Even odds](results/student/equal/summary.json) | −0.399 [−0.489, −0.311] | 0.493 | +0.035 [−0.043, +0.099] | 83.1% |
| [Paired directions](results/student/paired/summary.json) | −0.154 [−0.296, −0.001] | 0.692 | +0.106 [−0.023, +0.243] | 95.7% |
| [Adjusted records](results/student/adjusted/summary.json) | +0.020 [−0.173, +0.240] | 0.868 | +0.069 [−0.058, +0.199] | 86.2% |

These are posterior means and central credible intervals. The strongest prompt gave considerable variation between speakers. Its half-width interval [0.605, 1.167] includes the theoretical value of one. The population center has 67.7% probability of lying in the earlier target band [−0.10,+0.10]. The central 90% interval [−0.142,+0.198] extends outside the band. The probability that both the center and half-width are within 0.10 of their theoretical targets is 20.1%.

The actual 72 edges can have a different mean than the distribution they came from. Their [inferred average](results/student/adjusted/edges.csv) is −0.102 [−0.189, −0.015], with 49.0% posterior probability of falling in the target band. This is the quantity most directly comparable to the earlier first-report estimate of −0.192. Joint estimation uses later behavior as well, so a prompt that affects subsequent revisions can also change our inference about starting trust.

## Is a positive shift necessary near zero mean distrust?

In the adjusted groups the answer depends little on which neutrality constraint we choose. Here we show the Student fit and use the original learning rates throughout.

| Assumption about starting distrust | Signed $a$ [95% interval] | Held-out log score gain for positive versus zero |
| --- | ---: | ---: |
| Estimate center and width | +0.069 [−0.058, +0.199] | +1.76 ± 0.96 |
| Condition on $-0.10\leq b\leq0.10$ | +0.066 [−0.050, +0.193] | — |
| Fix center to zero, estimate width | +0.066 [−0.048, +0.191] | −1.42 ± 2.63 |
| Fix the full $U[-1,1]$ population | +0.069 [−0.049, +0.195] | −0.35 ± 1.78 |

Log scores sum over 12 held-out groups in nats. The ± values are approximate standard errors of paired differences. The band row describes a conditional posterior only. Fixing the population at its theoretical values tests a model assumption. It does not force the listeners to have experienced neutral priors.

The positive-shift model with free center and width won on log score in eight of 12 groups, though its RMSE increased from 7.024 to 7.053 percentage points. Under the original uniform distribution, the positive shift lost its small log-score advantage. The analogous [Gaussian fit](results/adjusted/summary.json) gave $b=-0.075$, $d=0.816$, and $a=-0.044$ [−0.239, +0.150] with a log-score change of −0.23 ± 0.60. These signs are sensitive to the likelihood.

A high probability of a positive sign is compatible with support for the point null. The signed model continuously distributes all mass across positive and negative values. An exact-zero model makes a more specific prediction. In the adjusted Student fit, the zero versus positive Bayes factor is 4.99 with a unit-scale half-normal prior on the positive shift. Narrowing its scale to 0.25 gives 1.35 and to 0.10 gives 0.74. Evidence against a **small** positive shift is weak.

The [separate theoretical sweep](../neutral/THEORY.md) reached 50% consensus at $a\simeq0.56$ for 12 agents at zero mean and 2,000 interactions per agent. Even the upper 95% limit for the adjusted groups under the original uniform population is below 0.20. The theory and the observations differ in population size, issue geometry and duration. This comparison assumes the shift transfers across those differences. It does not establish a phase boundary for three-agent Luna groups.

## What remains uncertain?

- The [unprompted Gaussian fit](results/unprompted/summary.json) gives $b=-1.103$ and $a=0.930$. Their posterior correlation is −0.70. With heavier tails, both absolute estimates fall sharply while held-out log density improves by 23.0 nats. The size of the apparent unprompted shift is fragile.
- The one-time briefing shows the clearest positive shift under both likelihoods. Its Student fit gives a held-out log-score gain of 9.74 ± 7.53 and RMSE falls from 3.479 to 3.278. These listeners still show substantial initial trust.
- [Changing the trust rate](results/sensitivity.csv) also changes the interpretation. Freezing trust in the adjusted Gaussian fit gives $a=1.17$ and $b=-0.54$. That shift can only affect direct opinion responses. This variant scores better than the original Gaussian dynamics, but worse than the Student fit with unit rates. These comparisons do not identify the true learning rates.
- The [posterior predictive checks](results/predictive_check.csv) show too few unchanged opinions. In the adjusted groups 32 of 216 later revisions were zero. Gaussian errors predict about 12 and Student errors about 15. Both likelihoods miss a tendency to keep the previous rating.
- Prompt conditions share schedules, but contexts were fresh and serving time was not randomized. Repeated accuracy reminders can affect later decisions directly. The 12 groups within a condition limit generalization.

## Validation and artifacts

We generated [144 datasets](results/recovery_summary.csv) with known dynamics, feeding noisy opinions back into later messages. Under $U[-1,1]$ with six points of Gaussian noise, the posterior mean shift averaged +0.003 at a true zero and +0.582 at a true +0.6. A rule requiring $P(a>0)>0.95$ triggered in one of 24 null datasets and all 24 positive datasets. The simulations check the estimator when its modeling assumptions hold. They do not validate those assumptions for Luna.

The [methods](METHODS.md) give reconstruction commands, priors, likelihoods, limitations and an example for loading joint matrix draws. See the [analysis plan](PLAN.md), [comparison table](results/comparison.csv), [Gaussian fits](results), [Student fits](results/student), [kernel](../consensus/joint.cpp), [posterior integration](../consensus/joint.py), [held-out scoring](../consensus/joint_fit.py) and [tests](../tests/test_joint.py).
