# Can early opinion changes predict later consensus?

[ICML working draft](../paper/main.pdf) · [Forecast figure](results/forecast.pdf) · [All forecast scores](results/time_summary.csv) · [Group probabilities](results/time_groups.csv)

The [unprompted experiment](../initial_trust/groups) used 12 groups of three persistent GPT-6 Luna agents. Each agent estimated majority outcomes for three hypothetical towns. A peer could share only a binary vote. No participant supplied trust ratings or received a credibility cue in this cohort. We inferred the six directed relationships in each triad from opinion revisions.

## Predicting the rest of each session

Stop every group at the same round. Fit the population and its 72 initial relationships using only visible revisions so far. Carry the resulting latent states forward and simulate the remaining rounds using the known schedule. The model generates **both votes and opinions** after the cutoff. Each of 4,096 draws shares population parameters across groups. Only the schedule, issue identities, visibility and tie rules are known in advance.

| Rounds used | Later ratings | Mean initial distrust | Agreeableness | Predicted unanimous groups at round 9 (95% simulation interval) | Observed | Predicted / observed newly unanimous issues |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–3 | 216 | −1.183 | 0.996 | 4.17 (3–6) | 4 | 8.07 / 8 of 18 |
| 1–6 | 108 | −0.905 | 0.894 | 2.44 (2–3) | 4 | 2.59 / 5 of 15 |

Consensus means all three agents vote for the same side of each of the three issues. The last column considers only group–issue pairs divided at the cutoff. The intervals describe simulations under the fitted model. We designed this analysis after seeing the outcomes. Repeating the fits with transcripts physically truncated at each cutoff produced identical parameter summaries and predictions.

**Which groups?** Groups 1 and 2 already agreed at round three. The model ranked groups 5 (99.5%) and 3 (50.5%) highest among the ten remaining groups. Both ended in voting consensus. The next group, 8 (44.1%), stayed divided.

**Why the cutoff matters.** A 50% forecast votes for the speaker's locally displayed A, independently randomized in advance for each question. In group 5, one agent stayed at 50% on all three issues. At round six another agent tied on the group's remaining disputed issue and voted the opposite way. None of the 4,096 continuations from that point predicted consensus for group 5. Requiring strict agreement excludes that group from the observed endpoint. The two model forecasts remain 4.17 and 2.44, compared with **three** observed. This changes which forecast is closer. We keep the original votes in the history for both definitions.

| Model fitted through round 3 | Expected groups | Group Brier | Strict group Brier | Rating RMSE (points) |
| --- | ---: | ---: | ---: | ---: |
| Keep opinions fixed | 2.00 | .167 | .083 | 6.81 |
| Copy a fitted fraction of the vote | 3.00 | .083 | .167 | 4.63 |
| Symmetric population | 3.56 | .050 | .024 | 4.73 |
| Initial trust only | 3.73 | .045 | .025 | 4.79 |
| Agreeableness only | 2.31 | .102 | .072 | 5.37 |
| Both | 4.17 | .041 | .123 | 4.40 |
| Both, freeze trust | 3.69 | .024 | .088 | 4.39 |

Lower error scores are better. A symmetric population still permits individual relationships inferred from first responses. The joint fit improves group Brier over initial trust alone by 0.005, with a descriptive 95% paired bootstrap interval of [−0.063, 0.087]. We resample groups, holding predictions fixed. These data give limited evidence for a predictive advantage of adding agreeableness. The same limitation applies to evolving trust. Until round three, each listener encounters each peer exactly once, so fixed and evolving trust give identical likelihoods. Their subsequent predictions differ.

The main simulation treats rating errors as measurement noise. Rows ending in `_noise` feed Student t innovations back into subsequent votes. For the joint fit this gives expected final counts of 4.03 and 3.03. See [parameter intervals](results/time_fit.json), [round-by-round paths](results/time_trajectory.csv), [group–issue probabilities](results/time_issues.csv) and [rating predictions](results/time_ratings.csv).

## Where does Luna fall on the phase diagram?

![Phase diagram with paired opinion and signed trust projections for polarization and consensus.](results/phase.png)

We use the [model equations](../opinion_model.md) with unit opinion and trust gains, initial opinion covariance $C_0=I$ and initial distrust variance $V_0=1$. Each directed initial mean is drawn independently from $\mathrm{Uniform}[\bar\mu_0-1,\bar\mu_0+1]$. The half-width is fixed at $d=1$. Negative $\bar\mu_0$ means more initial trust. The shift $a$ acts on perceived agreement in each exchange. Both signs are allowed.

We fit Student $t_4$ errors in rating points, with the [joint likelihood](../joint/METHODS.md) restricted to this fixed distribution. Integrating over the two relationships per listener and the residual scale, the [nine-round fit](results/updating.json) gives $\bar\mu_0=-0.849$ [−1.104, −0.628] and $a=0.889$ [0.748, 1.031]. Brackets give central 95% credible intervals conditional on these assumptions. The posterior correlation is −0.62. Trust trajectories follow the equations by construction. The time tests above evaluate the consequences for later opinions.

- **Figure 1** maps [mean opinion overlap](../haiku/results/surface.csv) over initial distrust from −1.5 to 1, with 256 seeds per grid point, 12 agents, six random directions and 2,000 interactions per agent on average. The [map](results/placement.pdf) marks the posterior means of the separate nine-round Luna and Haiku fits. Table 2 gives their 95% credible intervals. See the [component maps](results/orders.pdf) and [measurements and definitions](../haiku/RESULTS.md).
- **Each ray represents one simulated agent.** The [paired examples](results/profiles.json) use 48 agents for legibility. They share seed 50012, chosen for visual clarity, and use symmetric parameters in I and the full Luna fit in II. The upper plots use the simulated opinion weights. The lower plots use signed reliability $2q_{ij}-1$ with the diagonal set to zero. We normalize the rows and project onto each matrix's first two right singular vectors without centering. The dashed circles show the unit radius. There is no jitter or angular rescaling.
- **Long theoretical simulations** use 512 additional seeds at each size. At 12 agents the [consensus fraction](results/transfer.csv) is 100% with both fitted parameters, 78.5% when setting only $a=0$, 87.1% when setting only $\bar\mu_0=0$, and 0% when setting both to zero. The symmetric setting polarizes 509 times. This is an extrapolation to another geometry and duration.
- **Nine-round simulations from the opening** match the actual triads' initial opinions and schedules and draw fresh relationships. The [symmetric model](results/short.csv) predicts 0.64 groups in consensus and 1.99 polarized. Luna produced four and zero. Under the full fit, setting only $a=0$ changes the expected consensus count from 5.52 to 5.44. Setting only $\bar\mu_0=0$ reduces it to 1.76. These are descriptive checks on the data used to fit the parameters.
- **Refitting a restriction** allows the remaining coordinate to adjust. For example, fitting with $a=0$ gives $\bar\mu_0=-0.565$. The resulting theoretical consensus rates differ from setting one coordinate to zero after fitting. The [prompt conditions](results/prompts.csv) are separate populations. None were pooled into the main analysis.

A separate [group cross-validation](results/comparison.json) uses eleven complete groups and the target group's first cycle. Its [conditional ratings](results/predictions.csv) use the actual later incoming votes and prior opinions. Its [collective predictions](results/collective.csv) generate future votes autonomously. This check has access to later rounds in the other groups and answers a different question. The [earlier exploratory analyses](https://github.com/bastoscostadavi/llm-agreeableness-and-consensus/tree/e65f7bbef2422b8667991e05c0c7ae5bf8efc94d/phase_fit) document how assumptions about starting relationships affect inference.

## Reproduce from recorded responses

Use Python 3.10 or later, a C++17 compiler and [these dependencies](../requirements.txt). Run from the repository root. These commands make no model calls.

```sh
python3 -m consensus.phase_time
python3 -m consensus.phase_report
python3 -m consensus.phase_fit
python3 -m consensus.phase_prompts
python3 -m consensus.map_surface
python3 -m consensus.phase_transfer
python3 -m consensus.phase_profiles
python3 -m consensus.phase_populations --simulate
python3 -m consensus.phase_plot
python3 -m pytest -q
```

The plot uses the saved [Haiku results](../haiku/RESULTS.md). The simulation step rebuilds the extended map from the original random seeds. The older [unanimity grid](results/surface.csv) provides an independent check of the overlapping cells.

## Replicate with another language model

Give each population a fresh directory. Record the actual model and settings in the source tag. The tag labels the data. The [relay](../consensus/triads.py) supplies the same questions, schedules and seeds as the Luna experiment. Supply three independent persistent model contexts per group following the [participant protocol](../initial_trust/METHODS.md#luna-groups). The relay does not call an inference provider.

```sh
run=runs/model-id
python3 -m consensus.triads init "$run/groups" --source 'protocol:model-id:settings'
```

Pause every group immediately after the three round-3 responses, before entering any round-4 response. Save the first forecast. Resume the same participants through round 6 and repeat with a fresh output folder. Each command requires transcripts ending exactly at its cutoff and refuses to overwrite an existing directory.

```sh
python3 -m consensus.phase_time --groups "$run/groups" --forecast-only 3 --out "$run/forecast3"
# Resume through round 6 before running the next command.
python3 -m consensus.phase_time --groups "$run/groups" --forecast-only 6 --out "$run/forecast6"
```

After round 9, score the two splits and fit that population separately. Compare the saved forecast columns with their counterparts in the scored files. Keep the original forecasts for the prospective analysis.

```sh
python3 -m consensus.phase_time --groups "$run/groups" --out "$run/results"
python3 -m consensus.phase_report --groups "$run/groups" --out "$run/results"
python3 -m consensus.phase_fit --groups "$run/groups" --out "$run/results"
python3 -m consensus.phase_transfer --groups "$run/groups" --out "$run/results"
```
