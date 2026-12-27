# Where does unprompted Luna fall on the phase diagram?

**Luna starts on the trusting side in both fits. The size of the inferred agreeableness shift depends strongly on the starting distribution.** Keeping the original uniform spread puts the fitted point well inside the theoretical consensus region. Estimating the spread puts it close to the 50% contour at 12 agents. Allowing a shift does not reliably improve predictions of later opinion revisions in either fit.

![Two phase diagrams comparing the original and fitted uniform half-widths. The smaller half-width moves Luna's fitted position close to the 50% consensus line.](results/phase.png)

## What varies when we estimate the spread?

Each directed relationship has an initial mean distrust. Negative values indicate trust. The population model is

$$
\mu_{j\mid i}(0) \sim \mathrm{Uniform}[\bar\mu_0-d,\bar\mu_0+d].
$$

The horizontal axis $\bar\mu_0$ moves the center. The **half-width** $d$ controls how different the relationships can be at the start. For example, hold the center fixed at −0.45. With $d=1$, starting values range from −1.45 to +0.55. With $d=0.52$, they range from −0.97 to +0.07. The population standard deviation is $d/\sqrt{3}$. Each listener's uncertainty about a given peer starts at $V_0=1$ in both fits. The half-width is constant through time.

The original two-parameter diagram fixes $d=1$ and estimates both $\bar\mu_0$ and $a$. The second panel adds a third parameter. Its background uses $d=0.516$, the fitted mean, and its outline averages over the posterior uncertainty in $d$. It is a different slice of the theoretical model. The observed opinions are identical in the two fits.

| Fit | Half-width $d$ | Mean distrust $\bar\mu_0$ | Agreeableness $a$ | Uniform support at fitted means |
| --- | ---: | ---: | ---: | ---: |
| Original spread | 1 fixed | −0.849 [−1.104, −0.628] | +0.889 [0.748, 1.031] | [−1.849, +0.151] |
| Estimated spread | 0.516 [0.405, 0.636] | −0.446 [−0.543, −0.354] | +0.079 [−0.017, 0.183] | [−0.962, +0.070] |

Estimates are posterior means with central 95% credible intervals. The last column gives endpoints for a hypothetical population. Actual relationships may occupy only part of that range. Under the second fit, the posterior probability of a positive shift is 96.2%. Its magnitude is small, and the 95% interval includes zero. Wider starting distributions allow more extreme responses to peers. The model can partly compensate by shifting both average distrust and perceived agreement. This sensitivity limits what a large fitted $a$ alone can establish.

## Is the trust equation independently supported?

The [12 unprompted groups](../initial_trust/groups) contain 36 persistent Luna agents, three orthogonal binary issues, and nine synchronous rounds. No peer credibility records or ratings enter the fit. Each listener saw each peer's vote four times, giving 72 directed relationships and 288 visible revisions. We excluded every prompted arm, including the [stopped pilot](../initial_only/PLAN.md).

We infer the starting values from opinions. Given those values, the observed history and the parameters, the [model equations](../opinion_model.md) generate every subsequent trust value and variance. A reconstructed trajectory follows these equations by construction. The independent observations available to test them are later opinions.

For each group we fit on the other eleven groups and six first contacts in the target group. We then predict the 18 remaining ratings in rounds 4–9, giving 216 predictions. Each prediction uses the actual prior opinion and the speaker's vote. We keep the opinion gain at one and compare a unit trust gain with zero trust gain. The zero-gain model holds both distrust and its variance fixed. It can refit its starting population, shift and residual scale. Both models still update opinion uncertainty.

| Initial spread | Trust updates | Same fit, freeze trust | Refit with fixed trust | Log score gain from updating vs refit | Groups favoring updates |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 3.29 | 3.40 | 3.27 | −14.17 ± 13.17 | 5/12 |
| Estimated | 3.41 | 3.43 | 3.29 | −0.88 ± 6.16 | 5/12 |

The first three numbers are held-out RMSE in percentage points, lower is better. Freezing the same fitted draws shows that the equation contributes within that fit. Allowing the fixed-trust alternative to fit its own parameters removes that advantage. These data give no clear predictive evidence for the specified trust update with $a$ free. This comparison cannot rule out slower or different trust dynamics.

The joint log scores use the integrated predictive density for each group's later sequence. Higher is better. The ± values are descriptive standard errors of summed paired differences over 12 groups. Overlap of training sets limits this approximation.

- Allowing signed $a$ versus refitting with $a=0$ under evolving trust gives −11.98 ± 16.30 nats at the original spread and −0.66 ± 3.74 at estimated spread.
- Estimating the spread versus fixing it at one gives +12.20 ± 13.49 nats with evolving trust and signed $a$ (7/12 groups). Neither spread has a decisive predictive advantage.
- If we impose $a=0$ on both models, updating trust improves the score by +8.59 ± 3.36 and +5.59 ± 2.85 nats respectively (9/12 groups each). The conclusion about trust dynamics depends on which other parameters can adjust.

See [posterior summaries](results/updating.json), [fixed-trust fits](results/fixed.json), [fold scores](results/folds.csv), [predictions](results/predictions.csv) and [comparisons](results/comparison.json).

## Observed behavior and theoretical projections

**Observed at round nine.** Four of the twelve Luna triads agreed on all three signs, eight were mixed, and none split into two exactly opposing camps. Across all groups, 26 of the 36 group–issue combinations were unanimous. Sign consensus allows different probability ratings.

**Matched simulations.** Starting from the recorded opening opinions and schedules, we simulated autonomous votes and opinions for nine rounds with fresh draws of directed distrust. Averaging 4,096 replicates of the twelve groups, the original spread predicts 5.52 groups in consensus, the estimated spread predicts 4.47, and the original spread refitted at zero shift predicts 3.94. This [descriptive check](results/short.csv) uses the same data for fitting and comparison and omits reporting noise.

**Longer simulations.** The following are [theoretical consensus frequencies](results/transfer.csv) at 2,000 interactions per agent on average. Each cell uses 512 new societies with six random issue directions in three dimensions, independent Gaussian opinion vectors, uniform directed starting distrust and asynchronous random pairings. Each replicate draws the population parameters jointly from the indicated fit. We reuse random schedules and initial random offsets across the four rows at each size.

| Parameter choice | 12 agents | 48 agents | 96 agents |
| --- | ---: | ---: | ---: |
| Original spread, fitted shift and center | 100% | 100% | 100% |
| Same draws, set only $a$ to zero | 78.5% | 99.8% | 100% |
| Original spread, refit at $a=0$ | 38.7% | 71.7% | 86.7% |
| Estimated spread, fitted shift and center | 38.9% | 71.5% | 96.9% |

The second row isolates the effect of removing agreeableness in the fitted theoretical societies. The third asks what the data imply if we start with a zero-shift model. In that fit, mean distrust changes from −0.849 to −0.565. Positive starting trust alone can drive consensus. The projected fractions depend on population size, issue geometry and observation time. A value of 100% means 512 successes in this run. We have no corresponding long-run unprompted Luna observations.

## Reproduce

We use the [existing likelihood and priors](../joint/METHODS.md) with Student $t_4$ errors, signed $a$, $C_0=I$ and unit opinion and trust gains for the phase fit. We integrate over the latent relationships and reporting scale. The training folds use 4,096 draws for prediction means and quadrature for joint log scores. The original-width [joint posterior](results/joint.csv) omits cells with mass at most $10^{-12}$. The estimated-width posterior uses the [archived joint fit](../joint/results/student/unprompted) to preserve the correlation among all three parameters.

The [original surface](results/surface.csv) extends the [existing scan](../neutral/results/surface_12.npz) toward greater trust with the same 256 seeds. The overlap is checked seed by seed. The [second surface](results/narrow.csv) uses the first 128 of those seeds. Colors and the 50% contour interpolate the simulated grid. White outlines approximate 95% highest posterior density regions on the joint grid. The transfer table uses independent seeds 85000–85511 and direct simulations, including uncertainty in the width when estimated.

Run from the repository root with Python 3.10+, a C++17 compiler, [dependencies](../requirements.txt) and the checked-in results. These commands need no LLM calls.

```sh
python3 -m consensus.phase_fit
python3 -m consensus.map_surface
python3 -m consensus.phase_transfer
python3 -m consensus.phase_plot
python3 -m pytest -q
```
