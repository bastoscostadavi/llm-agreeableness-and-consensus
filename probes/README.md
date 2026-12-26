# Does a single agreement shift explain how Luna updates?

**The largest discrepancy was in uncertainty.** In fresh, one-case contexts, the original model tracked the direction and relative size of opinion and distrust updates across the grid much better than it tracked variance updates. The fitted shift was positive in that format, but setting it to zero predicted the held-out cases just as well.

![Four response surfaces for theory, batched judgments and single-case judgments](results/surfaces.png)

The middle row shows held-out responses from the batch experiment. The bottom row uses the entire exploratory single-case replication. Each colored cell averages two mirrored cases. A positive opinion response moves toward the speaker. A positive distrust response lowers trust. Negative variance responses indicate reduced uncertainty.

## The four measurements

Use a single unit direction with $x=1$, prior opinion mean $w$, prior distrust mean $\mu$, and $C=V=1$. The assigned level $L$ represents $W$ along the issue. The observer's assigned skill $S$ represents $-M$, so a larger skill means greater reliability. A noisy threshold determines the test result and a second independent noisy threshold determines whether the speaker reports it correctly. The respondent receives this description and the prior distributions. The prompt contains no update equation, target parameter or consensus objective.

Vary the prior agreement field $h_w=\sigma w/\sqrt{2}$ over five values from approximately −0.99 to 0.99 and distrust $h_\mu=\mu/\sqrt{2}$ over five values from approximately −0.71 to 0.71. Mirror each vote by reversing $\sigma$ and $w$ together. If the two fields suffice, the response should be unchanged after this transformation.

Luna reports a new mean and standard deviation for each quantity. Write these as $\ell,s_L,u,s_S$ for level mean, level SD, skill mean and skill SD. Invert the update equations separately.

$$
\widehat F_w=\sqrt{2}\,\sigma(\ell-w),\qquad
\widehat F_\mu=-\sqrt{2}(u+\mu),\qquad
\widehat F_C=2(s_L^2-1),\qquad
\widehat F_V=2(s_S^2-1).
$$

The two variance responses come directly from reported uncertainties. We never impose the theoretical relation between first and second derivatives to calculate them. This measures **elicited** Gaussian moments under a specific task description. It does not recover hidden neural states, establish that respondents store Gaussians, or measure an entire multidimensional covariance matrix. Four estimates in a single answer may be correlated.

## Results

### Do the shapes match?

These are Pearson correlations between the original model at $a=0$ and the 25 empirical cell means. They describe shape and can be high even when the magnitudes are wrong.

| Response | Held-out batches | One case per context | Predicted increases out of 50 | Observed increases, one case per context |
| --- | ---: | ---: | ---: | ---: |
| Opinion mean, toward speaker ($F_w$) | 0.55 | 0.84 | 20 | 24 |
| Distrust mean ($F_\mu$) | 0.34 | 0.77 | 20 | 11 |
| Opinion variance ($F_C$) | −0.03 | −0.07 | 16 | 1 |
| Distrust variance ($F_V$) | 0.04 | 0.35 | 12 | 1 |

For example, with a trusted source ($h_\mu=-0.71$) and strong disagreement ($h_w=-0.99$), the original model predicts $F_C=+0.23$. The single-case average was $-0.12$. A surprising report can raise uncertainty in the model, whereas Luna almost always reported unchanged or lower uncertainty.

### Does the shift predict new responses?

Fit on training data by minimizing mean squared error over all four response terms. Report joint root mean square error in response units on the indicated test set. Lower is better. Gains multiply each of the four predicted increments independently, constrained to $[0,1]$ and fitted only on training data. These gains differ from the earlier society pilot's two gains on predicted percentages.

| Predictor | Held-out batches (50) | Batch fit transferred to single cases (50) | Single-case mirror test (25) |
| --- | ---: | ---: | ---: |
| No change | 0.31860 | 0.23916 | 0.25830 |
| Original, $a=0$ | 0.36210 | 0.23239 | 0.23517 |
| Shared fitted $a$ | 0.36288 | 0.23483 | 0.23520 |
| Four gains, $a=0$ | **0.31300** | **0.22542** | 0.21253 |
| Four gains and fitted $a$ | 0.31831 | 0.23524 | **0.21193** |
| One shift per response | 0.36127 | 0.23889 | 0.24265 |

The shared estimate was **−0.07 in batches** and **+0.11 in single cases**. With gains it was −2.00 and +0.17. The batch estimate with gains hit the lower search limit. Fitting each channel alone yielded shifts of $(2.00,-0.10,0.38,0.49)$ and $(2.00,0.08,0.63,0.10)$ in table order. Both $F_w$ estimates hit the upper limit. Boundary values are unresolved. A very large positive shift can suppress the opinion response and mimic inertia.

The last column uses a randomized vote direction for each cell as training data and reserves the opposite direction for testing. It reuses the cases in the transfer column. In a post-hoc sensitivity analysis over 2,000 random mirror splits, the unscaled shift reduced test error on 46.35% of splits. Its median improvement was −0.00009. The 5th, median and 95th percentiles of fitted $a$ were −0.05, +0.08 and +0.21. These quantify sensitivity to the choice of split, not sampling uncertainty.

### Two identifying checks

- **Neutral agreement.** At $h_w=0$, any positive $a$ predicts increased mean skill. In ten single-case responses, skill rose twice, fell once and stayed unchanged seven times. The average change was −0.037. In the ten held-out batch cases it was +0.022.
- **Chance-level source.** At $h_\mu=0$, $F_w=F_C=0$ for every $a$. Opinion variance fell in nine of ten held-out batch cases and two of ten single cases. Mean opinion moved in six and two cases, respectively. The five single-case no-report controls left the level mean and variance unchanged. This format dependence warrants independent replication.

### Probability-only cross-check

Separate Luna respondents saw prior predictive percentages and reported the probability of YES on a fresh test and future source reliability. The prompt used a simpler description of the noise. The comparison therefore mixes response format with information about the task. The probability training fit selected $a=0.00$. On 50 held-out cases, joint RMSE was 7.70 percentage points for the original model, 7.70 for the transferred shift of −0.07, and 6.82 for no change. The original model improved YES prediction over no change (8.64 vs 9.22) but worsened reliability prediction (6.63 vs 2.86). Mapping the separate moment responses through the Gaussian predictive link yielded 6.86 points.

## Design, provenance and limitations

- The [primary plan](PLAN.md) was written before collection. The two arms each used twelve fresh GPT-6 Luna subagents at low reasoning effort. Each answered ten independent hypothetical items in a single response. The first six packets per arm were used for fitting. The other six were used for testing. Each pass included 50 reports plus ten no-information controls. Each matched pair of packets used the same cases in the same order but different subagents. Mirrored votes were assigned to different packets.
- The [exploratory follow-up](FOLLOWUP.md) used 15 single-item contexts at zero skill, including five no-report controls. After seeing that result, we completed the grid with another 40 single-item contexts. This gives 295 recorded judgments in 79 completed contexts, including 45 no-report controls. One additional attempt on s53 declined the task. A fresh Luna subagent answered that same item after the dispatch instruction clarified that the lab was hypothetical. The case prompt stayed identical. No numerical replies were discarded or corrected.
- One held-out no-report control (m10, row 1) changed skill from 1 to 0. A different case (m07, row 3) returned zero level SD. We kept both. Omitting any one held-out batch still left the shared-shift model slightly worse than the original. The largest probability drift on a held-out no-report item was 0.184 percentage points.
- Samples share one model family. Rows within a packet share context. There are only two observations per field cell in each displayed empirical panel. The follow-up was motivated by the first results. Treat the contrasts as descriptive, with no claim that batching caused them. A one-step fit cannot establish long-run consensus.

## Reproduce or extend

From the repository root, install the dependencies in the [main instructions](../README.md). Replay all saved replies, refit, redraw the figure and run tests without any model calls.

```sh
python3 -m consensus.replication --out runs/probe-replay
python3 -m pytest -q
```

The raw [paired surveys](luna), [zero-skill check](single) and [remaining single cases](solo) each contain a design file with exact prompts, plus replies named by packet. Results include [batch predictions and controls](results/luna/summary.json), [single-case controls](results/single/summary.json), [single-case scores](results/solo/summary.json), [batch surfaces](results/luna/surfaces.csv) and [single-case surfaces](results/solo/surfaces.csv). In the two surface tables the shifted column uses the original batch fit for comparability. The raw field table uses $h_w$ before the shift. No-report rows have blank response terms.

For a new manual run, initialize a new directory. Give each subagent only one packet via `show`, then pass its JSON array unchanged to `reply` on standard input. Assign a new context to each packet and omit parent history. The generator fixes the stimuli, not the model outputs. Subagent instructions only requested the assigned survey, judgments without calculation tools, and submission through the local relay.

```sh
python3 -m consensus.probes init runs/probes/luna --seed 7231
python3 -m consensus.probes init runs/probes/single --seed 8342 --single
python3 -m consensus.probes init runs/probes/solo --seed 8343 --extension
python3 -m consensus.probes show runs/probes/luna m01
python3 -m consensus.probes reply runs/probes/luna m01 < answer.json
```

For automatic collection use an authenticated Codex CLI or a trusted chat completions endpoint. The following command sequence previews 24 fresh calls to run the main experiment. Remove `--dry-run` to collect, then analyze that run. Requests may consume credits. The CLI must expose the requested model. The recorded data came from Luna subagents.

```sh
python3 -m consensus.probes init runs/batch --source codex:gpt-6-luna
python3 -m consensus.probes run runs/batch --backend codex --model gpt-6-luna --dry-run
python3 -m consensus.response runs/batch
```

Use `--source http:MODEL` at initialization and `--backend http --model MODEL --endpoint URL` for the HTTP backend. Use a separate directory per model, endpoint and configuration. Both backends skip completed packets, reject invalid arrays and never overwrite valid replies. To re-run the entire protocol, give all three directories the same source and run `python3 -m consensus.replication --root runs/probes` after collection.
