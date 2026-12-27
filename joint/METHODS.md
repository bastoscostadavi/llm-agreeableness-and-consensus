# Bayesian inference from repeated opinion revisions

## Observations

This reanalysis uses the [five existing nine-round cohorts](../neutral/METHODS.md). The earlier findings were available before this [analysis plan](PLAN.md). No new LLM responses were generated. We excluded the six short prompt-calibration groups. Each of the five arms has 12 groups of three persistent Luna contexts. Each person hears two peers, four times each. This gives 72 directed initial values and 288 visible revisions per arm. The three opinions occupy orthogonal axes. We condition on the opening probabilities and interaction schedule.

Each round gives the listener's previous probability $p$, the current speaker's binary vote $s$, and the revised probability $y$. All three listeners in a group hear votes based on the state before that round. When a vote is withheld we skip the trust and covariance updates, and take any change in the reported probability as given at the next encounter. We do not model the occurrence of a vote or add its probability a second time. The observations supply no direct trust measurements. Assigned records, previous first-contact trust estimates and treatment labels do not enter the likelihood. We fit each arm separately.

## Population model and priors

Write $b$ for the population mean initial **distrust**, $d$ for its half-width, and $a$ for the shift. Conditional on these parameters, each listener has two independent draws

$$
\mu_{j\mid i}(0)\sim U[b-d,b+d].
$$

The population variance of initial means is $d^2/3$. Within-agent uncertainty $V_0=1$ and $C_0=I$ are fixed. The original theoretical population has $b=0,d=1$. Setting $b=0$ alone retains a distribution of trusted and distrusted peers whenever $d>0$. The average of the 72 actual starting values can differ from $b$. This hierarchy treats directed pairs as exchangeable within an arm even when their hypothetical prompt records were paired.

We put independent unit-scale normal priors on $a$ and $b$ and a half-normal prior of unit scale on $d$. Integration bounds are [−2.5,2.5], [−2.4,2.4] and [0,2.4], respectively, with priors normalized on these domains. A single residual scale $\tau$ per arm has a log-uniform prior from 1 to 14 percentage points. These priors regularize difficult combinations of high trust and high shifts. Initial tests with a smaller support had appreciable posterior mass at the unprompted trust boundary, so we enlarged the domain and checked a wider one. The analysis is exploratory. The primary specification uses the original unit update rates. Additional fits vary the trust learning rate.

## Conditional likelihood

We use the [model's four response functions](../opinion_model.md) and the same observed-opinion convention as the earlier experiment. For the current issue let $c$ be the diagonal variance before the exchange, $f=c/(1+c)$ and $z=\Phi^{-1}(p)$, clipping probabilities to $[10^{-6},1-10^{-6}]$ for the inverse. Set $h=sz+a$ and $k=\mu/\sqrt{1+V}$. The model's probability forecast, on the 0 to 100 scale, is

$$
m=100\Phi\left(\frac{z+s fF_w(h,k)}{\sqrt{1+f^2 F_C(h,k)}}\right).
$$

Use $c^+=c+c fF_C$ and update $\mu,V$ for that speaker from the same pre-exchange state. Carry these latent states forward. On the next turn use the listener's actual prior rating for the relevant issue. The residual in points is $100y-m$. The primary likelihood uses independent zero-mean Gaussian innovations with standard deviation $\tau$. A second likelihood uses independent Student $t$ innovations with four degrees of freedom and scale $\tau$ (standard deviation $\sqrt{2}\tau$). We added full-resolution Student fits across arms after the sensitivity check showed substantial predictive differences. Both are continuous approximations to discrete reports. All observed visible revisions are interior. Neither likelihood explicitly generates excess repetition or rounding.

For one listener with initial entries $u,v$, let $L_i(u,v;a,\tau)$ be the product of the eight transition densities with latent states propagated through the actual sequence. Even with orthogonal issues, the two edges share the evolving issue variances. The marginal contribution is

$$
I_i(a,b,d,\tau) = \frac{1}{(2d)^2}
\int_{b-d}^{b+d}\int_{b-d}^{b+d} L_i(u,v;a,\tau)\,du\,dv.
$$

At $d=0$ use $L_i(b,b;a,\tau)$. The joint hyperparameter posterior is proportional to the prior times $\prod_i I_i$. Conditional on a hyperparameter draw, sample both of each listener's entries together with weights proportional to $L_i$ on the uniform support. This computes a joint posterior for the complete directed matrices and the shift. It is conditional on the model for visible revisions and the recorded history. It does not integrate out latent versions of every stated opinion.

## Numerical method

The [C++ kernel](../consensus/joint.cpp) computes the residuals once for a given shift and edge pair. For fixed recorded probabilities, the trust path for a given source only needs its own initial value. The opinion variance still uses the full sequence across both peers. A recurrence adds nonnegative boundary cells to integrate the joint likelihood over every square support with product trapezoid weights. The scale-free integral for a listener has a floor of $10^{-300}$ for underflow in extreme tails. Exact log density normalization constants are added after integration.

The [Python driver](../consensus/joint.py) uses step 0.05 for $a,b,d$ and both edge values, and 61 equally spaced nodes in log scale. It integrates the signed shift on both sides of zero, splitting the zero node equally for sign probabilities. Point-null models instead restrict a parameter to a single value and renormalize the remaining priors. Central intervals interpolate the midpoints of cumulative quadrature masses. All posterior summaries of population parameters use quadrature. The 4,096 stratified hyperparameter draws per fit are for matrix summaries and posterior predictive checks. They are sorted by shift for efficiency. A row represents a joint draw. Equal row numbers in different conditions have no pairing interpretation.

The [checks](results/sensitivity.csv) include coarser step 0.10 on the location, width and edges, step 0.05 on the shift and 45 scale nodes. On this grid we vary the residual law, halve or freeze trust learning, and extend the unprompted location and width bounds to 3. Local refinements around the paired and adjusted modes use spacing 0.025 on [−0.60,0.60] for $a$, [−0.75,0.75] for $b$, [0,1.70] for $d$ and 37 log-scale nodes on [3.6,9]. The narrow even-odds mode uses spacing 0.0125 and ranges [−0.125,0.35], [−0.60,0.60], [0,0.80] and [1.32,2.8]. These are local numerical checks only. We also reweight the primary grid to a narrower normal prior on $a$ (scale 0.5) or flat priors on $a,b,d$ within the bounds.

## Prediction and model comparisons

For group $g$, the training integral uses all eight reports per listener from the other eleven groups and only the two first reports per listener from $g$. In code we subtract the full log marginal for that group and restore the first-contact log marginal, saving the difference in single precision. This refits the posterior for every fold. The six first reports update both the private states and shared hyperparameters under the hierarchy. The 18 later revisions have no role in that fit.

The joint conditional log predictive score in nats is $\log Z_{\rm all}-\log Z_{\rm train+first}$, with $Z$ here the integrated likelihood of the data. This scores the remaining sequence jointly, allowing recorded opinions and votes to enter in time order. We add the scores across groups. A gain is the score with a shift minus the score at zero. Its descriptive standard error is $\sqrt{12}$ times the sample standard deviation of the 12 paired differences. Overlap between training folds limits this approximation.

We separately predict individual next ratings using 4,096 posterior draws per fold. The held-out listener's two initial states are drawn conditional on the first reports, which occur on distinct fresh issues. We propagate latent states forward using observed pre-opinions and votes, keeping the posterior weights fixed throughout the six scored rounds. RMSE uses the resulting mean predictions. A model can improve the distributional score and have slightly worse RMSE.

We compare an exact zero shift, the unrestricted signed prior, and the positive half of that prior. We repeat these comparisons at $b=0$, at $d=1$, and under both constraints. A Bayes factor for zero versus positive is the ratio of the two normalized integrated likelihoods, including the prior-volume penalty. Its value depends on the chosen positive prior. The posterior probability of a positive sign in the signed model answers a different question. A continuous signed prior puts no discrete probability on exactly zero.

The practical neutrality check uses the earlier ±0.10 band. We report its posterior mass and check whether the central 90% credible interval is contained in it. The earlier intervals were bootstrap intervals from a different estimator. Conditioning on the band integrates the joint distribution of $a,b$ inside it. This calculation is meaningful only if the band has appreciable posterior support. We also show a descriptive joint match probability for $|b|\le0.10$ and $|d-1|\le0.10$.

## Diagnostics and reproduction

The [response checks](results/predictive_check.csv) integrate the fitted probability of moving away, staying fixed and moving by at least ten points after rounding to integer percentage points. They condition on recorded histories and use all data. They are model checks, separate from predictive scores. The recovery experiments use historical openings, assigned schedules and new simulated opinions with Gaussian innovations. Each revised rating feeds back into the next vote and future estimates. All six settings reuse the same underlying random draws within each replicate. The [144 simulations](results/recovery.csv) use spacing 0.10, bounds ±1.5 for the population center and 0 to 1.5 for its half-width, and 35 scale nodes. Two simulated observations across the entire check were clipped to the probability bounds. The continuous likelihood approximates their censoring. Recovery is an internal validation under known dynamics.

From the repository root use Python 3.10+, a C++17 compiler and [the project dependencies](../requirements.txt). All computations use local data.

```sh
python3 -m consensus.joint_fit
python3 -m consensus.joint_fit --student
python3 -m consensus.joint_checks
python3 -m consensus.joint_validation
python3 -m consensus.joint_report
python3 -m pytest -q
```

Each fit uses several GB of working memory, one cohort at a time. The default output is `joint/results`. Use `--conditions adjusted` to fit just the strongest distrust condition. The reporting command expects completed fits for all five conditions and both error laws.

Each condition directory contains `summary.json`, `edges.csv`, `folds.csv`, `predictions.csv`, `marginals.npz` and `draws.npz`. In the JSON files quantiles are ordered 2.5%, 5%, 50%, 95%, 97.5%. To inspect the initial matrix for the first group, use

```python
import numpy as np
with np.load("joint/results/student/adjusted/draws.npz") as fit:
    mu = fit["step"] * fit["mu_index"]  # draw, group, listener, speaker
    shift = fit["a"]
    print(mu[:, 0].mean(axis=0))  # J, K, L in both dimensions
```

Diagonal zeros are placeholders. Only the off-diagonal entries are parameters. Negative entries indicate trust. The per-edge reliability column averages $\Phi(-\mu/\sqrt{2})$ over draws.
