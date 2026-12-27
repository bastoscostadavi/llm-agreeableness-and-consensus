# Which Luna agents revise their forecasts?

In three ten-person ballots, **all 90 decisions after a listener's first report matched that listener's first choice to revise or repeat**. This concerns whether the shares changed. The size and direction of the change were free to vary. All 28 changes increased the speaker's preferred margin. These two observations are distinct from the sign of the fitted agreement shift $a$.

![Each row shows a listener's successive responses in a separate panel. Every row contains only revisions or only repeats.](results/listeners.png)

The letters are local to a society. Each participant was a fresh GPT-6 Luna subagent with low reasoning effort and a private conversation. Each row includes the responses to social messages only. The original poll run contributed 10 openings and 40 exchanges. We added two more runs of that size plus 30 isolated control trials. No messages from the controls entered any society. The tests below are exploratory, with one society per design.

## What changed without a poll?

| Panel | Revisions | Revisers | Strict disagreements received | Tied speaker reports | Vote overlap at 0 → 40 |
|---|---:|---:|---:|---:|---:|
| [Private poll](../pilot/ballot/events.jsonl) | 1/40 | 1/10 | 23 | 0 | −.089 → −.096 |
| [No poll](free/events.jsonl) | 19/40 | 5/10 | 3 | 6 | .433 → .678 |
| [No poll, repeated speaker](repeat/events.jsonl) | 8/40 | 2/10 | 1 | 11 | .296 → .393 |

The first two panels used the same project order, identities, agenda and question format. The no-poll opening asked for a townwide estimate without supplying private counts. The agents already tended to rank the same projects highly. Private polls produced dispersed initial opinions. Subsequent votes arose from each panel's own forecasts, so both the received information and the initial state differed. The comparison cannot attribute the entire change in activity to the presence of a poll.

In [six controlled cases](controls.jsonl), each starting forecast was held fixed while the presence of its implied poll and the current report varied. We shuffled option order and varied the comparison. Five of six fresh contexts revised on hearing a contrary ranking, whether or not the poll was displayed. The same five also revised with a different speaker label. Zero of twelve revised in the absence of a report. These are one-shot probes with assigned current shares and no prior interaction history. The two labels can also differ in how naturally the prompt reads. This test does not establish identity invariance or the causal effect of having generated one's own forecast. [Control outcomes](results/controls.csv)

The first no-poll panel produced 15 of its 19 revisions on messages that already agreed with the listener. Of the 19 revisions, 17 followed a strict speaker ranking. Ranking ties in the live relay follow list order, the same convention used in the original poll experiment. For evaluation, the signed pair overlap is the average product of two agents' signs across all pairs and issues, with a tie contributing zero. No panel reached full agreement, even when ties were broken. The [trajectory](results/trajectory.csv) also includes the mean cosine $C_w$. A uniform forecast maps to a zero vector. We leave $C_w$ undefined whenever this happens and provide a separate cosine over nonzero vectors with its sample size.

## Two predictions recorded before the outcomes

**A. Can the first 20 reports predict the next 20?** We [committed the predictions](https://github.com/bastoscostadavi/llm-agreeableness-and-consensus/commit/e324cea8a84db7bea14a8eafc6db8b945db7920f) after observing only the first 20 no-poll exchanges. The same analysis on the earlier poll panel is retrospective. We reveal the future schedule, generate future reports from each simulation's own states and never condition a forecast on the future LLM votes. No rounding or new observation noise enters the forecast of latent means.

| Forecast at exchange 40 | Final share RMSE in percentage points | Predicted overlap |
|---|---:|---:|
| Persist from exchange 20 | 1.732 | .719 |
| Zero initial mean distrust | 1.688 | .690 |
| Zero shift | 1.326 | .706 |
| Full model | 1.205 | .674 |
| Fixed trust | 1.201 | .674 |
| **Observed** | | **.678** |

We predicted 8.12 revisions (central 95% range 3–14) and observed 11. The full model improved on persistence. Fixed trust performed just as well. The fitted probability of a change was common to all listeners. After seeing the outcomes, we tried keeping each known listener's first decision fixed. That predicted 11.37 changes but increased share RMSE to 1.702. Capturing who responds and predicting the size of their response are separate problems. [Frozen predictions](forecast.json) · [Scores](results/scores.csv)

**B. Will the all-or-none response pattern recur?** We [recorded this forecast](https://github.com/bastoscostadavi/llm-agreeableness-and-consensus/commit/b103475c06e3dca903f171c682bc99e7ffaa78c7) before any social exchange in a fresh panel. We reversed project order and assigned a directed cycle. Each agent heard four reports from the same peer, alternating two complementary comparisons $x,y,x,y$. Their directions in the ballot geometry are orthogonal. In the theory the first report can change trust without directly changing the other comparison's projection. Speakers still use their own evolving forecasts.

A listener-specific decision to revise predicted zero listeners doing both. Independent revision decisions predicted 8.72 of ten doing both. **Zero did both.** The two revisers were F and H. The other eight never changed. Under independent, exchangeable decisions conditional on exactly eight changes among forty, the probability of this pattern is $\binom{10}{2}/\binom{40}{8}=5.85\times10^{-7}$. This is a check of that narrow null. Dependence within a conversation can result from context, repeated output conventions, identity or private judgments. It is not evidence of a permanent trait of an LLM.

The transferred model overpredicted the number of changes (19.91 versus 8) and the final overlap (.442 versus .393). Share RMSE was 1.89 points, compared with 1.50 for simple persistence, 2.11 for fixed trust and 1.76 for unit trust updates. A correct prediction about the response pattern did not ensure a better forecast of opinion levels. [Transfer predictions](repeat_forecast.json) · [Listener histories](results/listeners.csv)

## Microscopic estimates

The entries below are posterior means with central 95% intervals using all 40 exchanges per panel. These describe the model **conditional on revision**. The two no-poll panels use different schedules and distinct opening orders. We estimate each separately.

| Parameter | Random schedule without polls | Repeated speaker without polls |
|---|---:|---:|
| Agreement shift $a$ | −.91 [−1.35, −.45] | −.07 [−1.29, .73] |
| Mean initial distrust $\bar\mu_0$ | −1.27 [−1.48, −.93] | −1.00 [−1.48, −.15] |
| Opinion gain $\lambda_w$ | .80 [.58, .98] | .71 [.37, .98] |
| Trust gain $\eta_\mu$ | .50 [.03, .98] | .46 [.03, .97] |
| Informative repeat contacts | 2 | 6 |

Negative initial distrust means trust. In the [theory](../../opinion_model.md), the sign of the opinion response is determined by the listener's distrust. The shift $a$ changes the perceived agreement and therefore the response size and subsequent trust. A trusting listener can move toward an already matching vote. A negative shift can make a matching report seem more surprising and increase that movement. The no-poll fit assigns negative $a$ in part to accommodate strong reinforcement. This does not establish a negative behavioral trait.

**The data do not support a robust claim of positive or negative $a$.** The random-schedule interval includes zero when omitting listener B [−1.50, .56] or raising the response scale floor to two percentage points [−1.57, .12]. Dropping updates from tied senders gives a mean of −.94. Widening the joint parameter range gives −1.18 for $a$ and −1.64 for $\bar\mu_0$. Absolute trust is sensitive to the lower prior bound. The one-revision poll panel gives a broad interval [−1.80, 2.76] for $a$. It cannot anchor a point in the phase diagram. [Sensitivity table](results/sensitivity.csv)

**The trust rate remains unresolved.** The prior is uniform from zero to one. A posterior near .50 with almost the entire interval remaining plausible has little information about the rate. During the first 20 no-poll reports no directed pair revised twice. In that prefix the main likelihood is exactly independent of the trust rate. Even in the repeated panel only two people generate nonzero changes. Fits that allow silent updates on unchanged answers or score all answers continuously are included in the sensitivity table.

### Estimation and recovery

Use the [ballot map](../README.md#mapping-a-ballot-to-the-theory) to represent four reported shares in the three-dimensional space orthogonal to the all-ones vector. At every accepted revision, compute all four Bayesian increments from the observed pre-state and the current hidden state. Multiply the opinion mean and covariance increments by $\lambda_w$ and the distrust mean and variance increments by $\eta_\mu$. Exact repeats have a separate probability. The primary specification skips all four increments on repeats. Compare the observed three-dimensional change in percentage points with the predicted change using an isotropic Student $t_4$ density. Trust is never asked for or scored as an independent observation.

Initial directed distrusts are independent uniforms centered at $\bar\mu_0$ with fixed half-width one. Within each listener the same draws persist across encounters. Scrambled Sobol integration marginalizes over the incoming relationships. Outer integration covers the two fields, gains and noise scale, with importance sampling when the weights concentrate. See the [analysis choices](design.md). Three numerical scrambles for the primary random panel put the mean $a$ between −.913 and −.901. These scrambles quantify integration sensitivity only. Population uncertainty requires more independent societies.

We also generated [128 conditional recovery datasets](results/recovery.csv) with $a=\pm .89$, $\bar\mu_0=-.85$, opinion gain .8, trust gain zero or one and response scale one point. We held pre-states, incoming votes and the observed pattern of changes fixed, then sampled initial relationships and changes from the likelihood. This tests identification under the assumed response model, without simulating a new society. In the random design, means of the inferred trust rate ranged from .47 to .51 across all four settings, even though the truth was always zero or one. At true $a=+.89$, the fitted sign was positive in 30 of 32 random-design datasets but no positive interval excluded zero. These small panels cannot establish the four parameters jointly.

## Reproduce

Run the following from the repository root. The committed forecasts are inputs to scoring. The two commands that regenerate them use new output paths or refuse to overwrite an existing file.

 ```sh
python3 -m consensus.ballot_controls
python3 -m consensus.ballot_sensitivity
python3 -m consensus.ballot_recovery
python3 -m consensus.ballot_report
python3 -m consensus.ballot_plot
python3 -m pytest -q
```

To recompute the first prediction separately, run `python3 -m consensus.ballot_fit ten/calibration/free /tmp/luna_check.json`. To reproduce the transfer forecast in memory, call `consensus.ballot_transfer.transfer()`. The test suite checks the transfer against the saved forecast. Use the [same relay](../README.md#replication) with `--variant free` or `--variant repeat` for a new folder. The repeated-speaker arm is a diagnostic, with a different graph from the random-interaction theory. The previous 8,192-sweep horizon remains a planning calculation. These short tests give no reliable replacement horizon.
