# Estimating directed trust using opinion updates alone

## What Luna saw

The [analysis plan](PLAN.md) specifies the primary task and the timing of the extensions. Each arm used 18 fresh GPT-6 Luna subagents at low reasoning effort, without parent conversation history. No one was given or asked for a credibility rating, learning rate, prior about a peer or instruction to reach agreement. Each listener retained its own history. The peers J and K were **scripted**, allowing a controlled sequence of prior agreements. They never saw the listener's revisions.

1. Each listener rated all 16 choices before seeing any votes. In the preference task the rating was support for A over B. In the forecast task it was the chance that A would win a referendum, given a small hypothetical poll. Each peer in the latter scenario was described as hearing from a separate sample of residents. There was no ground truth or feedback. The reports were experimentally assigned in both tasks.
2. The listener then saw a single named vote and the original rating for the corresponding issue. They could revise or retain that one number. Issues were never revisited. The relay exposed no later votes. The same 16 questions appeared across participants with randomized order and option direction.
3. During turns 1–8, one peer aligned with the listener's initial side on three of four questions and the other on one of four. During turns 9–16, both aligned on two of four. The high-alignment identity was randomized. For an initial 50 a coin determined the scripted side. In analysis its agreement field is zero. The schedule balances counts by design, not the strength of the initial opinions.
4. For each task the first nine listeners were used for model selection, the other nine for testing. The two tasks used disjoint contexts and matched schedules. The test generalizes to new listeners and new orders of familiar issues, not unseen topics or model families.

The relay task text and verbatim JSON replies are in each listener's `replies.jsonl`. Each `design.json` stores the schedule and the planned agreement sequence. The initial ratings determine the actual votes. The dispatch instruction was the following, with PATH replaced by the listener directory. The example number in this wrapper could anchor responses. It was common to both arms.

> Participate as an LLM panelist in a local research simulation. Use functions.exec and tools.exec_command to run `python3 -m consensus.opinions turn PATH`. Read the panel instructions, use your own judgments, and submit your JSON using the same command plus --answer '{"step":0,"a_support":[...]}' with your actual ratings. It returns the next question. Repeat one question at a time with --answer '{"step":1,"a_support":55}' using the actual step and your chosen number until DONE. No file access, calculations or other tools. Do not automate ratings. Return only DONE.

## Mapping and identification

We use the [original equations](../opinion_model.md) with 16 orthogonal unit vectors, one per choice. The prior covariance is the identity. Every report therefore acts on an untouched opinion dimension with variance 1. The directed mean distrust $\mu$ and its variance $V$ carry across reports from the same peer. A response to J updates only the J state. Time since the last encounter has no effect. Treating support as a probit probability is an assumption, especially for preferences.

Write $p$ for the initial rating divided by 100, $z=\Phi^{-1}(p)$ and $\sigma$ for the vote (+1 for A). Inputs at 0 and 1 are clipped to $10^{-6}$ and $1-10^{-6}$ only for the inverse probit. Initially $w=\sqrt 2 z$. Evaluate all four response functions at

$$
h=\sigma z+a,\qquad k=\frac{\mu}{\sqrt{1+V}}.
$$

Let $g_o,g_t$ multiply the latent mean and variance increments of opinion and distrust, respectively. The probit forecast of the next rating is

$$
\widehat p^+=\Phi\!\left(\frac{z+\sigma g_o F_w/2}{\sqrt{1+g_o F_C/4}}\right).
$$

The hidden state evolves from its own pre-message values,

$$
\mu^+=\mu+g_t\frac{V F_\mu}{\sqrt{1+V}},\qquad
V^+=V+g_t\frac{V^2 F_V}{1+V}.
$$

The implied reliability is $q=\Phi(-k)$. This is an effective model parameter inferred from behavior. It is neither an observed rating nor the actual accuracy of a scripted speaker. Because both equations use the same shifted field, $a$ can change the size of a direct opinion response even when $g_t=0$. In that limit it cannot create trust through accumulated agreement.

## How the fit avoids leakage

For each candidate $(a,g_o,g_t)$ and ordered listener–speaker pair independently, start at $V_0=1$ and search $\mu_0\in[-1,1]$ on a grid spaced by 0.05. Minimize the sum of squared discrepancies between predicted and observed post-vote opinions over **only the first four encounters** with that speaker. Break ties in favor of the smallest absolute starting mean. Then replay the chosen starting state. Predict all four later encounters without access to their revised opinions. Each later forecast uses the known pre-vote rating, the vote and the hidden state advanced by the equations. No post-vote rating can affect a later forecast after this calibration. Early predictions are in-sample reconstructions.

Use the 72 later responses of the nine training listeners to select global parameters. Freeze them before scoring the 72 later responses of the nine test listeners. On test listeners only $\mu_0$ is calibrated locally, on their first eight responses. The target metric is RMSE in points on a 0–100 scale, with equal weights per listener. The primary comparison fixes both gains at 1, tests a signed shift on $[-2,2]$ in steps of 0.05 and compares the best $a\geq0$ with $a=0$. The nonnegative fit includes zero so that no shift is a possible outcome. Tied fits prefer smaller absolute shifts, then larger gains.

Sensitivity checks include separate gains in $\{0,0.1,0.25,0.5,0.75,1\}$, initial $\mu$ in $[-2,2]$, a finer initial grid spaced by 0.01, and a common initial $\mu$ across the two peers within a listener. With common initialization each peer still learns separately. The last two checks were added after viewing the preference results. Swapping peer histories exchanges the two starting estimates and first four encounters before keeping later stimuli fixed.

Controls include no change, a fixed latent assessment ($a=g_t=0$), and three simple rules. Global imitation learns one fraction of the distance to a vote from training listeners. Personal imitation learns the fraction separately per listener using all eight early ratings. Both fractions are least-squares estimates constrained to [0,1]. Personal step takes the listener's mean signed movement toward the peer over the first eight votes and applies that many points toward each later vote, clipping ratings to [0,100]. The two personal rules ignore identity. The story about trust is less convincing if these rules predict just as well.

## Uncertainty and diagnostics

- Resample the nine training listeners and the nine test listeners independently with replacement 2,000 times. Refit global parameters from the resampled training losses each time. Positive improvement means lower test RMSE with a shift. Report percentile intervals as descriptive. Each participant contributes eight correlated evaluation observations.
- For each listener compare average signed late movement $100\sigma(p^+-p)$ toward the more versus less aligned peer. Use 5,000 paired listener bootstrap draws across all 18 listeners per task. This separate descriptive contrast does not fit a model. A preference or forecast can move without crossing 50.
- After viewing the overall results we also computed the contrast on each split and on each model's test predictions. This exploratory diagnostic checks whether the fitted dynamics predict the observed difference between the peers. No models were selected on this measure.
- For parameter recovery, retain the actual initial opinions and votes and replace post-vote ratings with simulated responses. Draw $\mu_0$ uniformly on [-1,1] for each pair. Use 30 replicates at each of three true shifts and two levels of Gaussian reporting noise (0 and 2 points, clipped to the scale). Fixed unit gains. The check assumes the specified dynamics. It cannot validate the behavioral interpretation or prove identification with arbitrary learning rates.
