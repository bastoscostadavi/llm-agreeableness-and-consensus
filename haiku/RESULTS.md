# Nine-round Haiku triads

These results use only the [twelve Haiku 5.5 triads](groups) on the same twelve designs as [Luna](../initial_trust/groups). The [relay](../consensus/triads.py) replays each prompt from the log. We compare seeds, items, option flips, question orders and interaction schedules after dropping the model tag. We infer trust from visible opinion revisions. No agent reported trust.

## What changed?

| Matched measurement | Luna | Haiku |
|---|---:|---:|
| First encounters toward the peer | 59/72 | 14/72 |
| All visible votes toward / unchanged / away | 231 / 52 / 5 | 57 / 231 / 0 |
| Changed ratings after withheld votes | 4/36 | 0/36 |
| Unanimous issues at opening and round nine | 10 → 26 of 36 | 10 → 16 of 36 |
| Unanimous groups at round nine | 4/12 | 0/12 |
| Mean vote overlap at opening and round nine | .037 → .630 | .037 → .259 |

For each issue take the mean product of the two votes over distinct agent pairs. A split triad contributes −1/3 and a unanimous one contributes 1. Average across issues and groups. The difference in changes between populations is .370 [.074, .667] over 50,000 bootstrap resamples of the twelve paired designs. See [response directions](results/directions.csv) and [vote overlap](results/vote_overlap.csv).

## What the phase diagram measures

![Matched populations and simulated profiles](../phase_fit/results/phase.png)

The [phase map](../phase_fit/results/placement.pdf) uses full model vectors before any projection. We adapt the pairwise quantities in [Caticha et al., Eqs. 9–10](https://arxiv.org/pdf/2610.22701). There are no class labels in this task. For each unordered pair, compute the cosine ρ between their opinion directions. Convert each directed distrust belief to signed trust η = 1 − 2Φ(μ/√(1 + V)), then average both directions to get η̄. We average within each society before averaging across seeds.

- **Mean opinion overlap** C_w = ⟨ρ⟩ measures the extent to which opinions point in a common direction. The lower bound is −1/(N−1).
- **Mean trust** T = ⟨η̄⟩ distinguishes general trust from a mix of trust and distrust.
- **Opinion–trust overlap** R_w,μ = ⟨ρ η̄⟩ measures whether trust aligns with similarity. It can be high for both polarized camps and consensus. The appendix displays this measure alongside mean opinion overlap and mean trust.

The [three maps](../phase_fit/results/orders.pdf) show 728 cells over initial distrust from −1.5 to 1. The saved grid retains all 980 cells from −2.4 through 1, with 256 common seeds (50000–50255) per cell. Each twelve-agent society receives 24,000 random ordered pair updates across six directions in three dimensions. The [grid](results/surface.csv) includes means and Monte Carlo standard errors, exact vote outcomes, squared cosines, the length of the mean unit opinion vector and the within-society covariance R_w,μ − C_w T. The [portraits](../phase_fit/results/profiles.json) project two separate matched 48-agent simulations.

## Conditional estimates

We use the [same likelihood and unit gains as Luna](../phase_fit/README.md), with uniform half-width one and Student t errors with four degrees of freedom. The [primary fit](results/updating.json) fixes the same priors for both populations. Each row below uses all nine rounds. Brackets give central 95% credible intervals conditional on the model.

| Range of a | Minimum noise scale (points) | a | Initial distrust | Twelve-agent unanimity at 2,000 updates per agent |
|---|---:|---:|---:|---:|
| ±2.5 | 1 | 2.45 [2.32, 2.50] | −0.86 [−1.81, −0.25] | 316/512 |
| ±4.5 | 1 | 2.57 [2.36, 2.84] | −1.04 [−2.13, −0.26] | 174/512 |
| ±4.5 | .5 | 2.91 [2.70, 3.36] | −0.89 [−2.07, 0.02] | 11/512 |
| ±4.5 | .25 | 2.75 [−3.92, 3.95] | −0.61 [−1.98, 0.75] | 0/512 |

The prior cutoff is computational. In the original fit, 30.4% of the quadrature mass lies at a = 2.5 and 96.8% at the lower scale endpoint. The [wider fits](results/bounds.json) also refine quadrature near the original scale floor. At the lowest floor the [marginal posterior](results/shift_marginals.csv) develops two modes, near 3.25 and −3.70. The model treats ratings as continuous. Exact repeats, rounding and inertia can all affect the fitted shift.

In the [paired theoretical projections](results/horizon.csv), the symmetric origin and Haiku fit illustrate the distinction between polarization and slow alignment. At 2,000 updates per agent they have (C_w, T, R_w,μ) of (.002, .002, .958) and (.917, .988, .906), respectively. By 20,000 updates every symmetric run polarizes and every primary Haiku projection is unanimous. We keep the original seeds 85000–85511 and append fresh schedules. These projections do not establish an asymptotic phase or a measured long-run outcome for the LLMs.

## Prediction

- The [retrospective forecasts](results/time_summary.csv) from rounds three and six predict zero and one unanimous Haiku group, respectively. Both had zero observed. Holding ratings fixed correctly predicts zero from either origin. The rating fit and collective scores answer different questions.
- The [round-57 prediction](results/forecast57.csv) and [group probabilities](results/forecast57_groups.csv) were [committed separately](https://github.com/bastoscostadavi/llm-agreeableness-and-consensus/commit/d39de8c02bffd25cf3b1014c54335b5196287fa4) during collection. The script uses the original nine rounds and regenerates the balanced schedule from its seeds. It never reads extension replies. With 4,096 posterior draws, the predicted count is 4.77 [4, 6] without innovation feedback and 3.56 [1, 7] with feedback. The intervals span the central 95% of simulations. The continuation protocol replays each participant's history in a fresh context, which may affect the comparison.

## Reproduction

Run from the repository root after installing the [dependencies](../requirements.txt). The C++ kernels require a C++17 compiler. No LLM calls are made. The map step is the longest. Omit `--simulate` to reuse the checked-in grid.

```sh
python3 -m consensus.phase_fit --groups haiku/groups --out haiku/results
python3 -m consensus.phase_time --groups haiku/groups --out haiku/results
python3 -m consensus.phase_report --groups haiku/groups --out haiku/results
python3 -m consensus.phase_transfer --groups haiku/groups --out haiku/results
python3 -m consensus.haiku_bounds
python3 -m consensus.haiku_forecast
python3 -m consensus.high_shift
python3 -m consensus.phase_populations --simulate
python3 -m consensus.phase_plot
python3 -m pytest -q
```
