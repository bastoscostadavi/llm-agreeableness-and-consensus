# Does positive agreeableness help when trust is latent?

**We found no consistent predictive advantage for $a>0$.** A small shift improved forecasts at the original update rates. The benefit disappeared when the rates were estimated. In both tasks the best predictor used only a listener's own average movement toward a vote, ignoring who cast it.

## Experiment

We collected 576 decisions from 36 fresh GPT-6 Luna subagents. Each listener first rated 16 unrelated choices, then saw one binary vote per choice and could revise that rating. Nobody was asked to rate a speaker. Two scripted peers differed in their early agreement with the listener (three of four vs. one of four). Each matched the listener on two of the four later choices by design. Ties used a random side.

- **Personal preferences** measured support for one of two options. Twelve of 18 listeners never revised a rating. Of 288 responses, 83 moved toward the peer and 205 stayed unchanged.
- **Majority forecasts** measured the estimated probability of a local referendum outcome given a hypothetical poll. All 288 forecasts moved, 286 toward the peer. We added this task after the first three preference listeners made no revisions. It changes both the objective and available evidence. The polls and peer forecasts were scripted, so we score reproduction of the listener's response, not poll accuracy.

Per task we used nine listeners for model selection and nine for testing. Each listener's first four updates per peer calibrated starting distrust $\mu_0$ at initial variance $V_0=1$. For the test listeners, we then predicted eight later opinions each, advancing hidden trust using only the model, pre-vote ratings and votes. The global parameters were fixed from training. Each choice occupies a separate, orthogonal model dimension.

![Test errors and the difference in later movement toward peers who agreed more or less often](results/overview.png)

## Held-out predictions

RMSE is in points on the 0–100 scale, over 72 later responses per task. Lower is better. The shift search allows zero. An unrestricted signed search selected the same values in both tasks. The rates $(g_o,g_t)$ multiply the opinion and trust updates, respectively.

| Predictor | Preference RMSE | Forecast RMSE |
| --- | ---: | ---: |
| Original rates, $a=0$ | 1.803 | 3.552 |
| Original rates, fitted $a$ | 1.803 ($a=0$) | 3.308 ($a=0.05$) |
| Fitted rates, $a=0$ | 0.463 (1, 0.10) | 2.321 (1, 0.25) |
| Fitted rates and $a$ | 0.385 (1, 0 with $a=0.20$) | 2.489 (1, 0.50 with $a=0.10$) |
| Fixed inferred trust, $a=0$, $g_o=1$ | 0.435 | 2.127 |
| No change | 1.559 | 6.264 |
| Common fraction of distance to vote | 1.597 | 3.238 |
| Listener-specific fraction | 0.381 | 1.978 |
| Listener's mean early step toward a vote | **0.333** | **1.906** |

For each comparison below, improvement is RMSE at zero minus RMSE allowing a shift. Intervals are descriptive 95% percentiles from 2,000 listener bootstrap samples, repeating selection on resampled training listeners and scoring on resampled test listeners.

| Improvement from allowing $a\geq 0$ | Personal preferences | Majority forecasts |
| --- | ---: | ---: |
| Original rates | 0.000 [−0.188, 0.613] | +0.245 [−0.564, 0.714] |
| Fitted rates | +0.078 [−0.173, 0.200] | −0.168 [−0.487, 0.839] |

## Does past agreement earn influence?

Across all 18 listeners per task, the earlier, more aligned peer elicited **0.11 points less** movement on preferences (paired 95% bootstrap interval −0.38 to +0.08) and **0.10 less** on forecasts (−0.50 to +0.38). Both intervals include zero.

In an exploratory check on held-out listeners, the fitted original-rate model predicted **+1.90** points of extra movement on preferences and **+2.51** on forecasts. The observed differences were **+0.03** and **−0.58**. The forecast contrast was +0.39 on training listeners, so the negative test contrast did not replicate across splits. Exchanging the two peers' estimated starts and early histories improved test error from 1.803 to 1.710 and from 3.308 to 2.639. The correct histories gave no predictive advantage here.

Estimated trust depends on the dynamics we impose. For test listeners, mean implied reliability under the fitted original-rate model went from 0.525 to 0.514 on preferences and from 0.642 to 0.670 on forecasts. These values are inferences from behavior. They do not measure internal beliefs directly. In the preference fit with adjustable rates, $g_t=0$ freezes trust. Its positive $a$ can only change the direct opinion response.

## Robustness and scope

- Imposing equal starting trust in both peers per listener changed the original-rate preference estimate from 0 to 1.75. Its RMSE of 1.558 was almost identical to keeping every rating unchanged (1.559). A large fitted shift can largely suppress updating.
- A finer initial distrust grid changed the fitted-rate forecast comparison from a loss of 0.168 to a gain of 0.061 points. Widening the initial range changed the fitted-rate forecast shift from 0.10 to 0.60. The small improvements are sensitive to how starting trust is inferred.
- Synthetic data generated by the unit-rate model recovered $a=-0.5,0,+0.5$ exactly in all 30 noise-free runs per setting and task. With two points of Gaussian reporting noise, mean absolute error ranged from 0.013 to 0.060. This is a check of the estimator under its own assumptions.
- The experiment tests one-way influence over a short horizon, with one model family and a shared question bank. Seven of nine preference test listeners never revised a rating. There is limited power to distinguish small shifts. The experiment does not test feedback or consensus in an interacting population.

See the [plan and timing of extensions](PLAN.md), [equations and protocol](METHODS.md), [preference results](results/preferences/summary.json) and [forecast results](results/forecast/summary.json). Each results folder contains event data, per-listener errors, peer estimates, hidden trajectories, fit profiles and synthetic recovery draws. The raw designs and replies are in [luna](luna) and [forecast](forecast).

## Reproduce offline

From the repository root with the project dependencies installed, run

```sh
python3 -m pytest -q
python3 -m consensus.opinion_report --out runs/opinion-replay
```

The replay checks saved prompts against each listener's history and regenerates both analyses and the figure. It makes no LLM calls.

## Collect a new sample

The recorded study used a persistent Luna subagent for each listener through the [turn protocol](METHODS.md). The batch alternative below reconstructs the history for each new call. This changes the context and requires a CLI with access to the selected model.

```sh
python3 -m consensus.opinions init runs/prefs --n 18 --source codex:gpt-6-luna
python3 -m consensus.opinions run runs/prefs --backend codex --model gpt-6-luna --dry-run
```

Remove `--dry-run` to collect up to 306 responses. Use a fresh directory and add `--condition forecast` at initialization for the second task. For a chat completions endpoint, initialize with `--source http:MODEL`, run with `--backend http --model MODEL --endpoint URL`, and use `CONSENSUS_API_KEY` for authentication when required. Fit a completed sample with

```sh
python3 -m consensus.opinion_fit runs/prefs --out runs/prefs-fit
```
