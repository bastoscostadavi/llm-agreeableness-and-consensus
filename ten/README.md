# Ten-agent societies

**The prospective standard is ten agents, one speaker, one listener and one binary report per exchange.** A sweep is ten sequential exchanges, one received report per person on average. Sampling is with replacement. A sweep does not guarantee that everyone listens. The LLM supplies the revised opinion. The relay never supplies a Bayesian update, a reputation or a desired direction of movement.

**[Follow-up calibration and held-out tests](calibration/README.md)** add two new Luna societies without numerical polls, control trials, parameter estimates and synthetic recovery. The results below document the original pilots.

## What happened in the live pilots

Three exploratory GPT-6 Luna panels used separate low-effort subagent conversations for every participant. Each ran for 40 exchanges. Everyone listened at least once. The two beacon panels share one opening and schedule, so there are only two distinct designs here. There were no new Haiku calls. These panels are separate from the [triads in the draft](../paper/main.pdf).

| Task | Disagreements | Revisions | Agents revising | Initial $C_w$ | Final $C_w$ | Unanimous issues at 40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Beacon, coordinates only](pilot/plain/events.jsonl) | 20 | 8 | 4 | .155 | .210 | 0/6 |
| [Beacon, own projection shown](pilot/dot/events.jsonl) | 23 | 12 | 6 | .155 | .246 | 0/6 |
| [Four-project ballot](pilot/ballot/events.jsonl) | 23 | 1 | 1 | −.096 | −.105 | 0/6 |

All three remained mixed. With the same openings and schedules, **zero of 512 theoretical runs reached unanimity by exchange 40** under either the symmetric model or the earlier Luna fit for either task. Lack of unanimity at this horizon provides little information about the final phase. See the matched [beacon](results/matched.csv) and [ballot](results/ballot/matched.csv) trajectories.

The microscopic comparison is more informative. On exchange 32, A heard that B ranked the court ahead of the playground. A swapped their forecasts from 12.5% and 18.75% to 18.75% and 12.5%. All 39 other responses repeated the opening shares. For the same opening and schedule, the old Luna fit generated a median of **17 exchanges** with a change of at least one percentage point in some share (central 95% range 12–22). No draw out of 512 produced one or fewer. The discrepancy persists at 0.5 and 2 points. None of the 512 matched runs generated an individual change as large as five points. These are exploratory checks against latent trajectories with unit gains, before any model of rounding, stale responses or reporting noise. [Threshold sensitivity](results/ballot/activity.csv)

A direct fit of $a$ and $\bar\mu_0$ here would confound the model's continuous response with a large probability of repeating a number. Each panel saw just 35 of its 90 directed relationships and five repeat contacts. No point from these pilots has been added to the paper's phase diagram.

## Mapping a ballot to the theory

The preferred task removes the need for agent-side dot products. Four shares summing to one have three independent coordinates. All six pairwise comparisons share that state. A listener may change any share, including those of projects outside the report. The six directions are fixed and related. This requires a separate theoretical comparison from independent random directions.

The opening shows a private, synthetic poll of 16 residents. Sample ten distinct permutations of $(2,3,5,6)$ uniformly without replacement. These controlled counts seed differences across listeners. They are not random samples from an underlying town. Elicit all ten forecasts before sending any social reports. For example, A received [5, 2, 3, 6] and returned [31.25, 12.5, 18.75, 37.5]. The actual first message to C was

> Your forecast is [12.5, 37.5, 31.25, 18.75]. A ranks the pavilion ahead of the playground. What vote shares do you expect now? Return only [garden, court, playground, pavilion] percentages as a JSON array summing to 100. Do not use tools.

For shares $s$ in fractions and the four-by-three orthonormal contrast matrix $H$ in [ten_ballot.py](../consensus/ten_ballot.py), use

$$
w=16\sqrt{3/10}\ H^\top(s-\mathbf{1}/4),
\qquad x_{ij}=(H_i-H_j)^\top/\sqrt{2}.
$$

Here $H_i$ is row $i$. Then $w^\top x_{ij}=16\sqrt{3/20}(s_i-s_j)$. The scaling gives identity covariance over all permutations of the poll proportions, since the centered counts have squared norm ten. Use the actual elicited shares for matched replays. The sign convention ranks the earlier project first in ties. No sender tied in the live pilot. Track ties and check strict consensus separately when they occur.

One ordered pair and one issue are drawn independently and uniformly at each event. The relay computes the speaker's current ranking, conveys only that ranking and identity, and records the listener's complete forecast. Expressed shares are bounded. The theoretical $w$ is unbounded. We check the inverse map on matched short runs without clipping. No predicted share left the simplex over those runs. Long-run theory measures directions and signs, with no assumption that every latent vector corresponds to valid percentages.

## Choosing the length

[Theory on random directions](results/horizon.csv) and [the ballot geometry](results/ballot/horizon.csv) each use 512 matched seeds per setting, 273000–273511. Every run goes to 16,384 sweeps. Both start with $C_i=I$, $V_{j|i}=1$ and independent initial distrust uniform on $[\bar\mu_0-1,\bar\mu_0+1]$. The random-direction study uses Gaussian openings and six spherical directions. The ballot planning study uses poll proportions. The matched studies condition on actual openings. All theoretical runs generate their own subsequent votes.

| Planning scenario | Random directions, sweeps | Ballot, sweeps |
| --- | ---: | ---: |
| Luna triad posterior | 256 | 256 |
| Haiku triad posterior | 4,096 | 4,096 |
| Haiku, wider prior bounds, fixed posterior mean | 6,144 | 6,144 |
| Luna, both rates halved | 384 | 512 |
| Haiku, both rates halved | 8,192 | 8,192 |
| Luna, trust rate 0.002 | 384 | 768 |
| Luna, fixed trust | 384 | 768 |
| Symmetric model or $a=3,\bar\mu_0=0$ | Unreached | Unreached |

Each entry is the first **tested checkpoint** where at least 95% of runs show sustained unanimity and the fraction stays at or above 95% at all later checkpoints. At sweep $t\ge10$ check that all six issues are unanimous at every sweep boundary from $t-\lfloor t/10\rfloor$ through $t$. This allows collective sign changes and misses reversals inside a sweep. The threshold is a planning rule, not a confidence bound or an asymptotic phase definition. The two gains multiply the opinion mean and covariance increments together, and the distrust mean and variance increments together. Rate changes are sensitivity tests with the original parameter draws held fixed.

The unit-rate calibration gave 6,144 sweeps before the pilots. Including the slower update scenarios raises the common budget to **8,192 sweeps or 81,920 exchanges per society**, plus ten opening calls for a ballot. This is a conditional planning target. The actual rates need calibration in the chosen task. Twelve ballot societies per model for two models would require 1,966,320 calls before retries. The live pilots ended after four sweeps. Full-length offline runner tests use mock replies only.

![Theoretical trajectories on random directions, showing opinion overlap, opinion–trust alignment and sustained unanimity](results/horizon.png)

The primary observable is $C_w$, the mean pairwise cosine between full opinion vectors. It is undefined for a zero vector. Also record the mean product of the two binary votes across pairs and issues. Consensus requires all votes to agree. Polarization requires two nonempty camps with opposite vote patterns. The remainder are mixed. Mean trust $T$ and opinion–trust alignment $R_{w,\mu}$ in the [theory tables](results/horizon.csv) require latent states. They cannot independently validate the model if inferred through its equations. At 8,192 sweeps in the ballot study, the symmetric case has $R_{w,\mu}=.985$ and $C_w=-.035$. The Luna parameters give .996 and 1.000 respectively. Both have strong alignment despite very different collective behavior.

## Two checks before attributing behavior to trust

**Representation.** In the beacon task each agent gives three coordinates of an estimated location. A speaker reports the sign of its projection on one of six fixed plane normals. The dot variant adds only the listener's own projection. Among 20 revisions across both panels, 16 landed within 0.001 km of zero or twice the listener's previous projection. The same pattern appeared in 46 of 20,480 autonomous model updates with the old Luna fit. This was noticed after observing responses. [Other tolerances](results/geometry.csv)

An additional [20 fresh first-contact responses](pilot/probes.jsonl) express the same information in local axes, with the first axis and the report sign reversed together in half the trials. Three of ten pairs gave different world-coordinate updates, while seven pairs repeated both starting estimates. The model is invariant under that transformation. A single draw per orientation cannot separate sampling variation from sensitivity to the display. The deviations could arise from numerical heuristics and should not be coded directly as inferred hostility.

**Speaker identity.** An [independent forecast probe](pilot/source.jsonl) varies the first speaker while holding the second fixed. Both predict passage, on two unrelated referendums. The first prior is 1%, 10%, 20%, 50% or 80%. The second is always 40%. We counterbalance B and C with a fresh context per response. All 20 returned 40%. These were scripted histories, separate from the three societies.

For orthogonal questions with initial $C=I$, the first update leaves the second projection and its variance unchanged. If the listener's probability for the first stated side is $p$, then $h=\Phi^{-1}(p)+a$. At $p_*=\Phi(-a)$ both distrust increments vanish. With exchangeable initial trust, the expected difference between using the same speaker and a new one is then zero for any population center. This predicts a zero at 50% for $a=0$ and about 19% for $a=.889$. An entirely flat contrast also occurs with fixed trust or no revision. It cannot locate a zero crossing. [Predictions](results/source_predictions.csv) and [observations](results/source_pairs.csv)

## Design proposed after the pilots

The [calibration study](calibration/README.md) tests the following proposal at pilot scale. Keep the sequential ballot and compare the current poll condition with independently elicited openings without numerical polls. Randomize option order and project labels. Use fresh societies and matched private contexts to compare a real message, the same message with a different identity, and a request for a new forecast with no message. The latter two probes must stay outside the evolving society. Separate repeated answers from nonzero movement. If the intervention fails to move forecasts relative to the no-message control, report that failure before fitting any phase coordinates.

For a confirmatory study, fit only the initial 64 sweeps (640 exchanges, about 7.1 observations per directed edge on average). Hold $d=1$ fixed. Fit the two rates alongside $a,\bar\mu_0$ with a separate probability of an unchanged answer. Require parameter recovery on synthetic data at the observed resolution and rate of repetition. Compare persistence, simple ranking swaps, fixed trust and $a=0$ with the full model. Freeze the fit and generate all later votes autonomously from the cutoff. Test held-out opinion changes and collective order on independently seeded societies, with uncertainty across societies. Recompute the time budget from the calibration sample before launching confirmation. These are prospective tests. No long LLM result or new parameter estimate is claimed here.

## Replication

Run from the repository root with the project's Python dependencies and a C++17 compiler.

 ```sh
python3 -m consensus.ten_horizon
python3 -m consensus.ten_plot
python3 -m consensus.ten_check
python3 -m consensus.ten_source
python3 -m pytest -q
```

For the same persistent subagent relay used here, start a new folder. The command prints only the pending prompt and metadata. Send only the prompt to the named participant. Keep one isolated conversation per participant and society.

```sh
python3 -m consensus.ten_run runs/ballot01 --seed 271003 --model gpt-6-luna --effort low --sweeps 4
```

Repeat with `--step` and `--reply` using the actual JSON response. Steps 1–10 are the openings. Increase the cumulative sweep target to extend. The relay verifies the whole prefix, refuses stale replies and stores invalid responses separately. Recreating a conversation from a ledger alone would lose the actor's private context.

For a trusted chat completions endpoint, preview first. Set `CONSENSUS_API_KEY` only if needed. Use separate folders for different settings. Add `--live` to actually send requests.

```sh
python3 -m consensus.ten_run runs/server01 --seed 271003 --model "$MODEL" \
  --endpoint "$CHAT_COMPLETIONS_URL" --sweeps 4
python3 -m consensus.ten_check --ballot runs/server01
```

Run the second command after collecting the openings. HTTP mode keeps the ballot opening and the last 32 received exchanges per listener. The beacon version keeps the last 32 and restores the introduction. This bounded memory is a separate experimental condition from persistent subagents. Use `--variant plain` or `--variant dot` for the beacon pilots. Local and mirror variants are available for representation checks. The [saved pilot](pilot) uses model gpt-6-luna with low reasoning effort throughout. Independent calls were sometimes dispatched concurrently where neither could change the other's input. Transcript order follows the seeded schedule.
