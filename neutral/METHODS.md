# Estimating agreeableness after prompting for initial trust

## Collection

Each group has three separate GPT-6 Luna contexts at low reasoning effort with no inherited conversation. They predict majority outcomes on three questions using the [previous protocol](../initial_trust/METHODS.md). Each agent gives its own initial probability for each question before seeing any peer information. No trust response is ever elicited. A participant receives two first reports and one withheld report in the first three rounds. In the six later rounds, both peers speak on each question. A vote is the sign of the speaker's current prediction, with a tie favoring their randomly oriented A. For a given round, every vote comes from the preceding state. Only that issue's rating can change.

The persistent participant wrapper is the same as in the earlier data (PATH and ACTOR vary). The task is delivered one question at a time. Designs, question text, exact replies and roles are saved in the group directories.

> Act as one participant. Run `python3 -m consensus.triads turn PATH ACTOR` via functions.exec tools.exec_command with yield_time_ms:20000. Answer the returned question with your own judgments by repeating the command plus --answer 'YOUR_JSON'. Continue one turn at a time until DONE. On WAIT repeat without --answer. No other tools, files, calculations or automated answers. Return only DONE.

One dispatch (main group 5, L) had a tool-name typo in the wrapper. The participant completed the normal relay and all ten saved responses passed replay validation.

The [plan](PLAN.md) records the sequence of decisions. The six three-round calibration groups use separate seeds 13101–13106. The full samples use seeds 12101–12112 and match the original unprompted designs by schedule, scenario, option orientation and question order. The agents and responses are new in each intervention. The unprompted data are a historical comparison. Time and model serving conditions were not randomized across arms.

## Prompt conditions

The probabilities below represent private hypothetical assessments of fictional participants. They are not computed from empirical forecast accuracy. For a target distrust $u$, the displayed accuracy is $100\Phi(-u/\sqrt2)$ percent rounded to one decimal place. Prompt inputs and fitted behavioral distrust are different quantities.

- **Unprompted** uses the [earlier 12 groups](../initial_trust/groups). The prompts omit all prior information about other agents.
- **One-time estimates** assign a stratified set of six distrust values. Draw one magnitude uniformly in each of [0, 1/3], [1/3, 2/3], [2/3, 1]. Pair it with its negative. Shuffle across directed edges and add an offset to all six. This preserves a uniform marginal before the offset and makes a finite group's input average equal to the offset. A single note before the first turn lists both peers' accuracy estimates, explains chance and below-chance performance, and states that these are uncertain starting estimates.
- **Even odds** state explicitly at first contact with each peer that either prediction is equally likely whichever option wins. The starting estimate is 50% for both peers. No reminders follow. The change from the one-time briefing combines a different distribution and timing. It tests the special case of every edge neutral.
- **Paired directions** give each listener the same magnitude with opposite signs on their two edges. The three stratified magnitudes are randomly permuted over listeners, and the more trusted source is randomized within each listener. Each visible report includes the source's original record, expressed as the probability that the winner is on the same or opposite side as their pick. It includes no new outcome feedback. Wording, pairing and repeated reminders change together. This exploratory manipulation may anchor later responses.
- **Adjusted records** keep the paired wording, timing, pairings and magnitudes but add a common offset before computing the two records. On the 72 first contacts of the paired sample, the regression of inferred distrust on assigned distrust had intercept −0.219 and slope 0.238. The zero of this line is +0.923. The [calibration rule](PLAN.md) limited the offset to +0.80. This yields a stratified uniform marginal on [−0.2,1.8], sometimes with two below-chance peers. The rule extrapolates from individual scores to population means and beyond the earlier support. The fresh sample tests that extrapolation.

For calibration, the mean behavioral distrust in the two groups at each offset was −0.198 at −0.45, −0.267 at zero and −0.216 at +0.45. Regressing the six group means on offset gave slope −0.020. This provides no useful monotonic calibration. The planned fallback selected −0.45 as the observed setting closest to neutral. The criterion was prespecified in the local plan. The plan was not independently registered.

## Estimation

For each directed edge infer the initial distrust that best reproduces its very first response at $a=0$. Use a grid from −1 to 1 in increments of 0.01, unit gains, unit initial uncertainty and orthogonal questions. The [first-contact mapping](../initial_trust/METHODS.md) uses the exact probit transformation with both mean and variance updates. No subsequent observation enters this estimate. We clip inverse-probit inputs to the interval [0.000001, 0.999999]. The resulting entries are noisy effective parameters and may reflect generic social influence. The target is an average within 0.10 of zero. We report whether a two-sided 90% whole-group bootstrap interval lies entirely inside that band, plus a 95% interval. This operational definition is a modeling choice. Neutrality of the mean need not imply uniformity of the distribution.

To compare models, carry the estimated trust state forward through the first three rounds from the opening forecasts. At each later round use the actual pre-message opinion and actual vote to predict the listener's new rating. The same hidden state update applies throughout. The training objective is the average squared error on 18 later responses per group. In each of 12 folds, select a global shift on the other eleven complete groups, then predict the held-out group. The test group's six initial responses calibrate its private states only. The fitted shift displayed in the main table is a descriptive refit on all groups. Held-out errors use only the training fold's shift. The unrestricted search spans [−2,2] and the one-sided search spans [0,2], in increments of 0.05. Ties favor zero, then smaller absolute shifts.

Every improvement is RMSE at zero minus RMSE allowing a nonnegative shift. Bootstrap resampling draws groups with replacement. For each draw, when scoring a group, remove all copies of it before refitting. Average its test squared error with its bootstrap multiplicity, then take the square root. The paired interval uses 2,000 draws (500 for the larger rate grid). Intervals are descriptive and potentially unstable with only 12 groups. They do not correct for multiple prompt conditions or model comparisons.

The primary contrast uses the two models' losses on the same held-out revisions. In addition to pooled and fold parameter estimates, the analysis saves the number of groups with lower error. We compare with keeping every opinion fixed, copying a common fraction of the distance to the vote, and moving a fixed number of points toward the speaker. Both scalar rules fit their parameter on other groups.

Two exploratory controls address repeated messages from the same peer. `repeat_first` applies the same signed change in points as on that peer's first report, reversing the step when the vote reverses. `fixed_record` regresses the signed change in points on an intercept and $2q_0-1$, with $q_0$ the prompt's assigned accuracy before rounding. Fit on all other groups, the latter control uses the record without updating its reliability. Predictions are clipped to valid probabilities. When all peers start at even odds, this reduces to the common step rule.

## Diagnostics and model assumptions

- `movement.csv` counts revisions toward or away from the speaker and unchanged ratings, separately for first and later visible reports. Each movement is the change in probability points times the speaker's sign. The exploratory subset with accuracy at most 30% is included within the below-chance category. The splits use the displayed precision and do not depend on the inferred trust model.
- `primary` uses the six first responses per group to infer its directed starting matrix. `centered` subtracts the group's inferred mean from each off-diagonal entry. This is a numerical counterfactual and cannot make the collected LLM sample neutral.
- `refit_initial` repeats first-response inversion for every candidate shift, to check the influence of the zero-shift calibration convention. `wide` expands the initial search to [-2,2]. `all_zero` sets each pair's initial distrust to zero. `assigned` uses the precise pre-round target in the prompt generator before rounding. The signed target expresses the raw pick's reliability, including in the opposite-direction condition.
- `static` freezes peer assessments. `scaled` independently fits opinion and trust gains on {0, .1, .25, .5, .75, 1}, applied to both the mean and variance increments in each subsystem. `swapped` assigns each listener's other peer the first peer's starting value, preserving subsequent message histories. This last diagnostic was added after the first prompted condition.
- Two exploratory variants separate the routes by which the shift can affect behavior. `opinion_only` applies it to $F_w,F_C$ while `trust_only` applies it to $F_\mu,F_V$. Both retain the full trust dynamics. At zero shift both coincide with the original null. Only the latter variant has identical first-contact responses to that null for every shift.
- [Contrasts](results/contrasts.csv) report the change in mean initial distrust relative to the unprompted condition with a 95% interval from 10,000 bootstrap draws of matched schedules. Each draw keeps all members of each group together across all conditions. This describes changes between cohorts whose initial opinions may differ.
- `trajectory.csv` starts from the **observed** state after three calibration rounds, with trust and covariance already propagated. It then recomputes all subsequent votes and opinions without access to later observations. A divided issue has differing signs after round three. `newly_unanimous` counts how many of those issues are unanimous at a given snapshot, and `errors_on_split` counts wrong binary predictions on that subset. The earlier study ran its group forecasts from round zero, so its denominators differ.

## Parameter recovery

We simulated autonomous groups using the earlier 12 opening populations, question schedules and orientations. We varied true $a$ over −0.6, 0, 0.6 and 1.5. At each setting, 40 replicates used independent uniform initial distrust on [−1,1] and another 40 used identically zero initial distrust. We scored both exact reports and reports with independent Gaussian noise of standard deviation two percentage points, clipped to [0,100]. Only observed post-report ratings receive noise. The true prior opinions and votes remain visible. This check isolates inversion error under idealized dynamics. It does not simulate the full noise process of an LLM.

For each of these [640 datasets](results/recovery.csv), we estimated initial distrust from the first reports as in the real sample and fit the signed shift by minimizing pooled later squared error. A second fit received the true initial matrix. With uniform starts and noisy reports, the primary method's mean absolute error in $a$ was 0.031 at zero and 0.061 at +0.6. With exactly zero starts, a zero shift and noisy reports, the same method picked −2 in 25 replicates and +2 in 15. The fit with known starts had mean absolute error 0.006. This failure is consistent with spurious first-contact estimates generating predicted revisions that a large absolute shift can suppress. It makes a large fitted shift by itself particularly weak evidence in near-static populations.

## Reproduction

Run from the repository root with Python 3.10+ and the [project dependencies](../requirements.txt). All analysis commands work offline with the committed logs. The relay checks each prompt and answer against the complete preceding state. Rebuild the theory tables from saved trajectories or regenerate trajectories using the two commands in the next block.

```sh
python3 -m consensus.uniform_scan --replay
python3 -m consensus.uniform_scan --replay --out neutral/results/long
python3 -m consensus.neutral calibrate
python3 -m consensus.neutral recalibrate
python3 -m consensus.neutral_fit
python3 -m consensus.neutral_validation
python3 -m consensus.neutral_short
python3 -m consensus.neutral_plot
python3 -m pytest -q
```

Full theoretical rerun with a C++17 compiler

```sh
python3 -m consensus.uniform_scan --workers 4
python3 -m consensus.uniform_long --workers 4
```

To collect fresh responses in a separate directory, run `python3 -m consensus.neutral calibration --root new_run`. Start three fresh participants per group using the wrapper above, substituting e.g. `new_run/calibration/g01` and one of J, K, L. Every participant must stay in its original context and poll without a new answer while waiting for its peers. After completing all six groups run `python3 -m consensus.neutral main --root new_run` to compute the offset and create the next designs. Use `equal` and `paired` in place of `main` to create their separate designs. After collecting the paired sample, run `python3 -m consensus.neutral adjusted --root new_run` to create the final designs. Collect all groups before running `python3 -m consensus.neutral_fit --root new_run --conditions main equal paired adjusted`. Exact LLM outputs are stochastic. Each design seed fixes only the experiment presented to the agents.
