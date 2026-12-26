# Experimental protocol

## What a report means

A society estimates binary outcomes for a fictional material. The model's position on each outcome is the sign of a projection. We give the LLM a private ledger with predictive probabilities. Let the chance of YES for receiver $r$ on test $i$ be $p_{ri}$ and the assessed reliability of source $e$ be $q_{re}$.

$$
p_{ri}=\Phi\left(\frac{w_r^T x_i}{\sqrt{1+x_i^T C_r x_i}}\right),\qquad
q_{re}=\Phi\left(\frac{-\mu_{e\mid r}}{\sqrt{1+V_{e\mid r}}}\right).
$$

The elicited numbers are measurements under a modeling assumption. A respondent might interpret a reliability score as confidence, agreeability or social credibility. The experiment cannot read a neural network's internal beliefs.

1. Draw initial means and uncertainties as in [opinion_model.md](opinion_model.md). The `sphere` design also draws the unit directions as specified there. The `axes` control fixes the identity matrix so one report can affect another issue only via future source assessments.
2. Randomly select a speaker, distinct receiver and issue with replacement. Transmit YES for a speaker probability at least 50% and NO otherwise. The receiver sees the named vote and its own current ledger. The prompt gives no argument, confidence from the speaker, truth label, update formula or consensus incentive.
3. Ask for all of the receiver's outcome percentages and its updated reliability for that speaker. Store the reply as the receiver's next ledger. Other agents, and assessments of other speakers, are held fixed by design. A later speaker's vote comes from its actual ledger. No equation from the model determines an LLM's reply.
4. Log the exact task prompt, vote and reply. Prompts show percentages rounded to four decimals and directions to six. The simulator uses full precision. When scoring, reports at 0 or 100 percent are clipped to $[10^{-6},1-10^{-6}]$ on the probability scale for inverse probits only.

## Fitting without future information

For each observed exchange the pre-report fields are $h_w=\sigma_e\Phi^{-1}(p_{ri})$ and $k=-\Phi^{-1}(q_{re})$. Set $h=h_w+a$. All four derivatives use the shifted field, including the second derivatives and normalization. Variances and full covariance matrices start at the theoretical priors and evolve for each candidate using only previous votes and ledger states. The one-step forecast conditions on the observed focal probabilities and speaker vote. Forecast changes are measured on the probability scale after the covariance update. No future reply is used to estimate a pre-report field.

The primary estimate minimizes the mean squared errors of the next focal opinion and source reliability, with equal weights for both channels, then equal weights for each society. We search $[-2,2]$ at intervals of 0.05 including zero. A positive estimate alone does not establish that the shift matters. Compare the root mean square error (RMSE) on separate societies. The parameter is a behavioral fit under this reporting link, not a maximum-likelihood estimate of a latent trait.

| Predictor | What is fitted on training data |
| --- | --- |
| Original | Nothing, $a=0$ |
| Agreeableness | One signed shift $a$ on the agreement field |
| Trust shift | One signed shift $b$ on $k-b$, so positive values increase effective trust |
| Persistence | Nothing, keep both reports unchanged |
| Imitation | One fraction in $[0,1]$ of the distance to the peer's binary vote, with reliability fixed |
| Scaled original and scaled agreeableness | Two gains in $[0,1]$ multiplying the predicted changes in outcome and reliability reports separately, with $a$ fixed at zero or refitted |

The scaled models are sensitivity checks for a mismatch in how much people or models change their reported percentages. They keep the same internal covariance updates. The gains are fitted by least squares separately at each grid point. They do not define a unique latent society, so we exclude them from autonomous forecasts. A gain near zero can make the associated response poorly identified.

In `diagnostics.csv`, positive movement is $100\sigma_e(p^+-p)$. The below-chance and above-chance counts omit exact 50% reliability. Movements within 0.001 percentage points count as unchanged. The model fixes the direction of the update of the raw projection by the sign of $k$. Changes in the normalized reported probability also depend on covariance. Cross-issue forecasts use each unmentioned test's previous probability, invert its probit at its old uncertainty, apply the common $\Delta w$, and normalize at its new uncertainty. This avoids treating possibly inconsistent ledger entries as if all lay in one subspace. These errors are secondary and do not select $a$.

## Predicting a society

The autonomous forecast recovers starting means from the known initial ledgers, with $C=I$ and $V=1$. It uses the same issue directions and ordered schedule and computes its own speaker votes and updates from then on. It receives no LLM replies. A second set of simulations sweeps $a$ over new random initial conditions with the same draws within each seed. For a test with $n_+$ YES votes among $N$ agents, the probability that a random distinct pair agrees is

$$
1 - \frac{2n_+(N-n_+)}{N(N-1)}.
$$

We average this probability over tests, record the fraction of unanimous tests, and call a society in full consensus if all tests are unanimous at that checkpoint. Opposite answers on different tests are allowed. The autonomous error is the mean absolute difference in each metric from the observed trajectory over steps 1 through the horizon. Finite-time unanimity may be temporary. Changing $N,K,P$ or the time horizon can change the apparent consensus region. Phase-table standard errors summarize Monte Carlo variability over independent seeds. The paired differences subtract $a=0$ within seed.

## Reading the outputs

- `summary.json` contains the split, fitted parameters, errors, autonomous metrics and diagnostics.
- `conditional.csv` contains the two observed updates and predictions by model and event. Indices are zero-based except for the step number. Probabilities are fractions. Summary RMSE values are percentage points.
- `profile.csv` contains training mean squared error over the shift grid. The trust-shift column uses the same grid as $b$.
- `societies.csv` reports separate test errors for every model and society. `trajectories.csv` includes the observed and autonomously generated series from step zero.
- `bootstrap_95` resamples whole training societies and refits, then resamples whole test societies for paired comparisons. The bounds are the 2.5 and 97.5 percentiles of 1,000 draws by default. Positive improvement means the fitted shift reduced error. The few reused contexts in the pilot preclude reliable population intervals.

## A stronger test

Run many fresh societies across model families, with treatment and control paired by design seed. Separate trust from agreement by crossing peer reliability above and below 50% with votes that agree and disagree at matched initial confidence. Use longer autonomous trajectories and reserve new issue sets, prompt phrasings and sizes for testing. Compare the full update rule against inertia, imitation, trust bias and scaled changes. Test whether the fitted values predict consensus at the actual simulation size and horizon before generalizing to large populations. The reported data address prompted judgments with assigned priors. Generalizing to naturally occurring LLM beliefs requires an independent elicitation and calibration study.
