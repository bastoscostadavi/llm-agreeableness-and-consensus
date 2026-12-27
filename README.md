# From LLM Agreeableness to Multi-Agent Consensus

What distinguishes consensus from two polarized camps? Both can show strong alignment between whom agents trust and whom they agree with. We measure that alignment together with the overlap of opinion vectors, then use a [Bayesian model](opinion_model.md) to interpret matched binary forecasts from 12 [Luna](initial_trust/groups) and 12 [Haiku](haiku) triads.

**[New ten-agent ballot experiments](ten/calibration/README.md)** compare private polls, self-generated openings and repeated speakers. The panels revised 1, 19 and 8 times in 40 exchanges. Across all three, every listener repeated their first decision to revise or keep their forecast on every later turn. We [recorded a forecast](ten/calibration/design.md) before testing this pattern on the repeated-speaker panel. The short ballots do not identify the trust update rate or give a robust sign for the agreement shift.

The [N=10 protocol](ten/README.md) uses one directed update per exchange and six binary questions derived from one three-dimensional state. Its [planning study](ten/results/horizon.pdf) sets a provisional budget of 8,192 sweeps, or 81,920 exchanges per society. The long runs so far are theoretical. The draft below reports the earlier triads.

**[Read the ICML working draft](paper/main.pdf)** · [LaTeX source](paper/main.tex) · [Analysis, results and replication instructions](phase_fit/README.md) · [Forecast figure](phase_fit/results/forecast.pdf)

![Opinion overlap and opinion–trust alignment with Luna and Haiku fits, plus simulated opinion and trust profiles.](phase_fit/results/phase.png)

**[Where the populations fall](phase_fit/results/placement.pdf).** At fixed uniform half-width one and unit gains, the nine-round posterior means are $(a,\bar\mu_0)=(0.889,-0.849)$ for Luna and $(2.446,-0.857)$ for Haiku. Negative initial distrust means net trust. Haiku changed 57 of 288 visible ratings, always toward its peer. Its fit is sensitive to the prior bounds and how unchanged ratings are modeled. See the [sensitivity checks](haiku/RESULTS.md).

**[Why measure collective order?](phase_fit/results/orders.pdf)** After 2,000 updates per agent in twelve-agent simulations, the symmetric model and Luna fit have similar opinion–trust overlap (0.958 and 0.973). Their mean opinion overlaps are 0.002 and 0.984. In the same simulations at the Haiku fit, alignment is already high (0.917) while 196 of 512 societies still lack consensus. All 196 reach it by 12,000 updates. These theoretical projections differ from the observed nine-round endpoints of four unanimous Luna groups and zero unanimous Haiku groups.

**Predicting later Luna votes.** Fitting rounds 1–3 of every group and generating all subsequent interactions predicts 4.17 groups in consensus. Fitting rounds 1–6 predicts 2.44. Under a stricter definition that excludes 50% answers, only three groups agree. A model with unchanging trust remains competitive. These retrospective results motivate testing new model populations with forecasts recorded in advance.

## Earlier experiments

The studies below use different prompts, datasets, fitting assumptions or forecast targets. They document the development of the current analysis.

**[Continuous trust-rate fit to all 57 rounds](persistence/trust_rate/README.md).** The estimated trust update rate is 0.0020 relative to the original unit increment under the theoretical uniform population. Allowing the population center and width to vary gives 0.0017. The prompts targeted zero mean initial distrust, but the fitted average over 72 directed relationships remains slightly trusting.

**[Longer interactions near zero mean distrust](persistence/README.md).** We continued the same 12 Luna groups for 48 additional rounds. At round 57, nine groups were mixed, two had sustained consensus and one was polarized. No group remained polarized throughout the final 18 rounds. The mean gap between agents' forecasts rose from 13.6 to 25.2 percentage points. The model fitted to the first nine rounds predicted far fewer mixed groups. [Compare the observed and predicted trajectories](persistence/results/comparison.png).

**[Joint Bayesian inference of initial trust and agreeableness](joint/README.md).** Using all four responses per peer, the strongest distrust prompt gave a population center near zero. The Student $t$ fit estimates $b=+0.020$ and $a=+0.069$ with a 95% credible interval of [−0.058,+0.199] for $a$. The Gaussian fit gives $b=-0.075$ and $a=-0.044$. Neither establishes neutrality. Under the original uniform population, adding a positive shift did not improve held-out log scores in these groups. [Compare the posterior intervals](joint/results/comparison.png).

**[Uniform initial distrust and prompted Luna groups](neutral/README.md).** At zero mean initial distrust, the theoretical 50% consensus crossing at 2,000 updates per agent occurs at $a=0.56$ for 12 agents and $a=0.72$ for 96. Four prompt conditions tested whether Luna groups could be brought to zero mean distrust. The closest condition moved the inferred mean from −0.419 to −0.192, outside the target band. Its signed fit was $a=-0.05$. Allowing a nonnegative shift increased held-out error. Whether a positive shift helps at behavioral neutrality remains open. See the [phase diagram](neutral/results/phase.png) and [prompt comparison](neutral/results/prompts.png).

**[Initial trust and the consensus threshold](initial_trust/README.md).** With $a=0$ and 12 agents, half the model societies reach consensus at mean initial distrust −0.629 when shifting the original uniform distribution, or −0.548 with a common starting value. The threshold depends on population size. In 12 new interacting Luna groups with no assigned trust or polls, first contacts imply mean distrust −0.419. Starting trust improves held-out predictions at $a=0$. Adding $a$ further improves opinion predictions, with mixed effects on collective outcomes.

**[Opinion-only experiment with latent trust](opinions/README.md).** In 576 decisions by 36 fresh Luna listeners, we inferred each peer's starting trust from early opinion revisions alone. At the original rates, fitting $a$ left personal preference predictions unchanged and improved majority forecast RMSE from 3.55 to 3.31 points. That improvement reversed when the update rates were fitted. In both tasks, each listener's average early movement toward a vote predicted later opinions better than the fitted model. The speakers were scripted to control prior agreement.

**Pilot finding.** In 192 exchanges across eight three-agent Luna societies, fitting a signed shift $a$ did not improve held-out prediction within either issue geometry. The mathematical model frequently reached consensus at intermediate positive shifts in longer runs. These results leave the proposed connection between LLM agreeableness and consensus open.

![Training and held-out errors for Luna and simulated consensus rates across agreement shifts](pilot/results/overview.png)

## Follow-up on the four response functions

[One-report experiment, data and heatmaps](probes/README.md) measure opinion and distrust means and variances separately. In single-case prompts, correlations between the original model and the 25 cell means were 0.84 and 0.77 for the two mean responses, compared with −0.07 and 0.35 for the variance responses. The fitted shift of +0.11 gave nearly identical held-out error to zero. These controlled judgments are separate from the multi-agent pilot.

## What the pilot shows

Each geometry has two training and two test societies, with 24 reports each. The table gives joint held-out RMSE in percentage points across the receiver's reported probability of YES and its trust in the speaker. Lower is better. All parameters were chosen on training societies.

| Predictor | Three independent tests | Six random directions in 3D |
| --- | ---: | ---: |
| Original, $a=0$ | 5.53 | 5.29 |
| Fitted $a$ | 5.72 ($-0.10$) | 5.34 ($-0.20$) |
| Shift perceived trust instead | 5.80 | 4.92 |
| Keep both estimates unchanged | 3.56 | 3.41 |
| Copy a fraction of the vote | **2.86** | 3.22 |
| Separate update gains, $a=0$ | 3.52 | **2.79** |
| Separate update gains, fitted $a$ | 3.55 ($+1.15$) | 2.87 ($+0.40$) |

The fitted sign changed when opinion and reliability updates could be damped separately. On independent tests, the fitted opinion gain was zero. On random directions, the fitted reliability gain was only 0.04. In both cases the extra shift increased held-out error relative to the model with the same gains refitted at zero. An exploratory transfer of the independent-test shift to the random-direction test societies reduced error slightly, from 5.29 to 5.28 points.

**A specific mismatch.** On random directions, keeping unmentioned estimates fixed yielded an RMSE of 0.09 points, compared with 2.10 for the fitted shared-vector model. Luna changed almost exclusively the test mentioned by the speaker. This motivates testing whether the prompt elicits a common latent representation across issues before attributing the mismatch to agreeableness.

**Collective behavior.** None of the eight LLM societies ended in full consensus. In the held-out random-direction societies, the mean absolute error of the autonomous pair agreement trajectory was 6.48 percentage points at $a=0$ and 6.94 at the fitted shift. On independent tests, the observed pair agreement stayed constant throughout both held-out runs, so persistence and both theoretical forecasts tied.

**Model-only simulations.** At 12 agents, three dimensions, six random directions and 6,000 exchanges, full consensus occurred in 0 of 128 runs at $a=0$, 1 at $a=0.1$, 118 at $a=1$, 124 at $a=1.5$, and 0 at $a=3$. For large positive $h$, the factor $g(h)$ in the opinion update can become very small. A positive shift alone does not guarantee fast convergence. These finite-horizon measurements do not determine the asymptotic phase boundary.

The small sample, assigned priors, explicit reliability questions, short horizon and reuse of the same three subagent contexts within each geometry constrain inference. The 192 exchanges are dependent observations. The results describe a controlled protocol with one model family.

See [methods and interpretation](METHODS.md), [participant instructions and data](pilot/README.md), [axis results](pilot/results/axes_fit/summary.json), [random-direction results](pilot/results/sphere_fit/summary.json), [transfer results](pilot/results/transfer/summary.json) and the [12-agent simulation table](pilot/results/sphere.csv).

## Reproduce offline

Use Python 3.10 or newer on macOS or Linux. The recorded run used Python 3.13.5, NumPy 2.5.2, SciPy 1.18.0 and Matplotlib 3.11.1. Run from the repository root.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m pytest -q
python3 -m consensus.reproduce --out runs/reproduction
```

This verifies and replays the saved transcripts, refits the models, simulates three population settings and draws the figure. No model account or network is needed after dependencies are installed. To refit using the checked-in Monte Carlo tables, run `python3 -m consensus.reproduce --reuse-phase`. See [synthetic recovery](validation/README.md) for a known-parameter check.

## Run a new experiment

Use the [N=10 runner and analysis](ten/README.md#replication) for new societies. The following commands reproduce earlier protocols.

### Legacy experiments

A society transmits one speaker's binary vote at a time. One LLM response updates the receiver's ledger. The ledger persists between turns. The [subagent relay](pilot/README.md) preserves each actor's conversational context and was used for the recorded Luna pilot. For larger experiments, the batch runner below uses a fresh context for each receiver call. Treat those protocols as distinct conditions.

### Fresh contexts via Codex

```sh
python3 -m consensus.run runs/luna --backend codex --model gpt-6-luna \
    --first-seed 501 --runs 4 --n 3 --k 3 --p 6 --geometry sphere --steps 24 --dry-run
```

Remove `--dry-run` to launch up to 96 model calls. This requires an authenticated Codex CLI with access to the requested model ID. Model names available to subagents can differ from CLI access. The runner does not substitute another model. Codex runs in a temporary directory with a read-only sandbox and an instruction to answer without tools.

### Chat completions endpoint

```sh
python3 -m consensus.run runs/server --backend http \
    --endpoint http://localhost:8000/v1/chat/completions --model YOUR_MODEL \
    --first-seed 501 --runs 4 --n 3 --k 3 --p 6 --geometry sphere --steps 24 --workers 2
```

Set `CONSENSUS_API_KEY` only for a trusted endpoint that needs it. Optional `--temperature` is sent only when supplied. Workers parallelize societies while preserving sequential exchanges inside each one. Resubmit the same command after an interruption to resume from the last valid response. Rejected outputs go to `rejected.jsonl` and stop that run. Use separate roots for different providers, settings and experimental conditions. Live calls may consume credits.

### Fit, test and scan

```sh
python3 -m consensus.fit --train runs/luna/501 runs/luna/502 \
    --test runs/luna/503 runs/luna/504 --out runs/luna-fit
python3 -m consensus.phase --n 12 --k 3 --p 6 --geometry sphere \
    --steps 6000 --checkpoints 96 600 1200 3000 --replicates 128 \
    --grid -1 -.5 -.2 0 .1 .25 .5 1 1.5 2 3 --out runs/phase.csv
```

For the HTTP example, replace `runs/luna` with `runs/server` in the fit paths. Choose disjoint seeds before collection and include the training estimate in the phase scan. Compare settings matched to the LLM horizon as well as longer theoretical runs. The estimator allows negative, zero and positive shifts and rejects overlap between training and test seeds.
