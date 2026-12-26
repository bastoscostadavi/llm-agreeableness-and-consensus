# Can initial trust drive consensus without agreeableness?

**Yes in the simulated model.** With $a=0$ and 12 agents, the probability of full consensus passes 50% at mean initial distrust **−0.629** when we shift the original uniform distribution. Setting the same initial distrust for every ordered pair gives a crossover at **−0.548**. More negative distrust means more trust. The threshold depends on population size.

![Consensus and polarization versus mean initial distrust, and estimated crossovers by population size](results/transition.png)

## Simulated crossover at a = 0

Write $\mu_{j\mid i}(0)=\bar\mu_0+wU_{j\mid i}$ with $U$ uniform on $[-1,1]$. We vary the population mean $\bar\mu_0$ and use either $w=1$ or $w=0$. Both settings keep $V_0=1$ and allow trust to evolve at the original rate. Mean reliability is the population average of $q_0=\Phi(-\mu_0/\sqrt{2})$. Neutral reliability is 50%.

The table shows the estimated $\bar\mu_0$ where half of all runs end in full consensus after 2,000 updates per agent. All agents must have the same sign on every one of six random issues in three dimensions. Brackets give 95% seed bootstrap intervals for the shifted uniform case. Values are rounded to show the interpolation, and the grid spacing near the crossing is 0.025.

| Agents | Seeds | Shifted uniform | Mean reliability at crossing | Same initial distrust for all pairs |
| ---: | ---: | ---: | ---: | ---: |
| 6 | 512 | −0.630 [−0.667, −0.580] | 66.0% | −0.540 |
| 12 | 1,024 | −0.629 [−0.646, −0.612] | 65.9% | −0.548 |
| 24 | 512 | −0.548 [−0.563, −0.531] | 64.0% | −0.497 |
| 48 | 384 | −0.461 [−0.473, −0.449] | 61.8% | −0.418 |
| 96 | 256 | −0.372 [−0.380, −0.365] | 59.6% | −0.335 |
| 192 | 192 | −0.286 [−0.290, −0.282] | 57.4% | −0.264 |

**How sharply does the system change?** For 12 agents with random starting distrust, consensus rose from 0% at mean 0 to 29.7% at −0.50, 67.7% at −0.75 and 91.5% at −1.00. The 10% to 90% interval spans about 0.63 distrust units at 12 agents and 0.08 at 192. A small positive starting trust alone gives no guarantee of consensus. These finite-size measurements do not establish a nonzero critical value in the infinite-population limit.

**Does this measure polarization?** We separately counted outcomes with two nonempty camps holding exactly opposite votes on every issue. At neutral mean distrust 1,021 of 1,024 twelve-agent runs polarized. The frequency of consensus overtook the frequency of polarization at −0.628, close to the 50% consensus crossing. A small dissenting camp still counts. In an exploratory alternative requiring at least 90% pair agreement, the 192-agent 50% crossing was −0.225.

**Does time matter?** At 12 agents the uniform crossover changed from −0.633 after 500 updates per agent to −0.629 after 2,000. At 192 it moved from −0.332 to −0.286. Extending the latter runs to 8,000 updates yielded −0.285. The equal-frequency crossing at 8,000 was also −0.285. At mean zero, 93.2% of the extended runs polarized, compared with 27.6% at 2,000.

## What initial trust does Luna exhibit?

We collected 12 groups of three new GPT-6 Luna participants. Each made its own opening forecasts on three issues, without polls, assigned ratings or information about peer quality. The speakers were other participants. Each listener received both peers' votes on separate issues and had one vote withheld at random. Six more rounds allowed repeated interactions. The [plan](PLAN.md) records the design and the [methods](METHODS.md) describe the prompt, equations and checks.

In 72 first encounters there were **59 revisions toward the speaker, 13 unchanged and none away**. Withheld votes gave 32 unchanged forecasts out of 36. On average, participants moved 3.78 points more toward a visible vote than toward a withheld vote (95% group bootstrap interval 2.76 to 4.76). When a first vote opposed the listener's initial side, 30 of 31 revisions moved toward it.

Under the original equations, each directed pair's first response gives an effective starting distrust estimate. At exactly neutral trust the first opinion response is zero for every $a$. The first-contact signal therefore matters even before fitting subsequent learning.

| Task | Directed pairs | Mean initial distrust | Mean reliability | 95% interval for mean reliability |
| --- | ---: | ---: | ---: | ---: |
| Earlier personal preferences | 36 | −0.114 | 53.2% | 51.2–55.4% |
| Earlier forecasts with polls | 36 | −0.620 | 66.6% | 62.8–70.1% |
| New interacting groups | 72 | −0.419 | 61.4% | 58.3–64.4% |

These estimates use a single response per directed pair at $a=0$. The [earlier fits](../opinions/README.md) used four responses per directed pair and a different grid. For the new groups the interval on mean distrust is [−0.531, −0.303]. Five edges hit the initial range boundary. Widening it to ±2 gives −0.427. Fitting one common start to all 72 encounters gives −0.430. The numbers quantify behavior through this model. They cannot distinguish an internal belief in a speaker's accuracy from a tendency to imitate.

[View all 12 estimated trust matrices](results/matrices.png) · [Directed estimates and raw movements](results/triads_edges.csv) · [Group transcripts](groups)

## Does initial trust predict the subsequent dynamics?

We fit each model on eleven groups and tested on the twelfth, rotating through every group. For the first-contact models we estimate a population prior from the training groups' first encounters. No test group's revisions are needed to initialize the model. Ratings are predicted conditionally on observed pre-vote opinions and votes for the 216 later updates. For consensus, the model independently generates all votes and revisions after the opening forecasts.

| Initialization and dynamics | Later RMSE in points | Initially divided issues becoming unanimous | Brier score for which issues converge |
| --- | ---: | ---: | ---: |
| Observed Luna groups | — | 61.5% (16/26) | — |
| Every pair neutral, $a=0$ | 5.31 | 0% | 0.615 |
| Common start from first encounters, $a=0$ | 3.72 | 73.1% | 0.192 |
| Same common start, fitted $a$ | 3.48 | 69.2% | 0.231 |
| Original symmetric random distribution, $a=0$ | 5.31 | 19.0% | 0.409 |
| Shifted uniform from first encounters, $a=0$ | 3.62 | 48.5% | 0.223 |
| Same shifted distribution, fitted $a$ | 3.49 | 62.1% | 0.199 |
| Copy a fitted fraction of each vote | 3.50 | 73.1% | 0.269 |

Lower RMSE and Brier scores are better. Four groups ended fully unanimous, including one already unanimous at the start. All ten initially unanimous issues remained unanimous at the end. With the common start, adding $a$ improved later opinion predictions in eight of twelve folds but slightly hurt identification of which issues would converge. With the shifted uniform start, adding $a$ improved both scores. The simple copying rule predicted ratings nearly as well. Jointly estimating both parameters from later responses alone pushed the common start to the search boundary in seven folds.

**Interpretation.** Positive initial trust explains a substantial part of early influence. Opinion dynamics and the distribution of starting trust both matter for the remaining gap. The Luna groups differ in geometry, schedule and size from the population scan. Directly placing them on the 12-agent phase curve would be unwarranted.

## Files and reproduction

- [Thresholds and uncertainty](results/thresholds.csv), [all curves](results/curves.csv), [extended horizon](results/long/thresholds.csv), [matched grid over initial trust and agreeableness](results/phase.csv).
- [First encounters and model scores](results/summary.json), [fold estimates](results/triads_fits.csv), [autonomous trajectories](results/rollouts.csv), [visible and withheld events](results/triad_events.csv).

Run from the repository root with the project dependencies installed. Rebuild from the saved transcripts and compressed simulation samples without any LLM calls.

```sh
python3 -m pytest -q
python3 -m consensus.initial_trust
python3 -m consensus.threshold_fit
python3 -m consensus.threshold_fit --root initial_trust/results/long
python3 -m consensus.trust_plot
```

To regenerate the Monte Carlo samples, run the following before the analysis. The first two commands need a C++17 compiler. Use `--workers` to adjust concurrency. The main scan also accepts `--sizes 12` for a single size. The extended scan needs the main 192-agent sample.

```sh
python3 -m consensus.threshold
python3 -m consensus.long_trust
python3 -m consensus.trust_phase
```

To initialize a new set of groups, run `python3 -m consensus.triads init runs/new-groups`. Dispatch one separate participant per role J, K and L concurrently in each group using the wrapper in the methods. Never reuse a participant across groups.
