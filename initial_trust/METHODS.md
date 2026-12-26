# Testing positive initial trust

## Model-only experiment

We use the [original model](../opinion_model.md) at unit update rates. At initialization, the mean distrust for each directed pair is

$$
\mu_{j\mid i}(0)=-d+w U_{j\mid i},\quad U_{j\mid i}\sim\mathrm{Uniform}[-1,1],\quad V_{j\mid i}(0)=1.
$$

Here $d$ is a location parameter. The population mean of the initial distrust distribution is $\bar\mu_0=-d$. With $w=1$ each finite draw fluctuates around this mean. The distribution may extend outside the original interval and is never clipped. With $w=0$ every pair starts with the same mean distrust. Both cases have the same within-agent variance $V=1$. Trust is allowed to evolve after initialization in both cases. The shift $d$ is applied only at time zero. The optional agreeableness shift $a$ acts on each incoming message. The main scan fixes $a=0$.

Each agent starts with a three-dimensional standard normal opinion vector and identity covariance. Six independent random unit directions are shared within a society. Each step samples an ordered pair of distinct agents and an issue uniformly. Full consensus means identical six-bit opinion vectors for all agents. Polarization means exactly two nonempty camps whose six-bit vectors are complements. Other configurations count separately. These are snapshot classifications. Counts in one camp need not equal those in the other.

### Sampling and estimation

- [Matched pilot scan](results/phase.csv) uses the original 128 sphere seeds, six values of $a$, nine values of $d$ and both spreads. It uses the reference Python implementation. The centered, unshifted run reproduces the earlier pilot's pair agreement and consensus rate.
- The finer scan uses fresh seeds starting at 30000 per size and a size-specific random stream. Each seed fixes directions, initial opinions, all pair offsets and the schedule across 38 locations and both spreads. This yields 2,880 independent seed–size draws and 218,880 trajectories. The grid spacing is 0.025 near the crossings. We sample snapshots after 0, 100, 250, 500, 1,000 and 2,000 updates per agent on average. Equal time per agent gives fewer encounters per pair in larger populations.
- The K=3 C++ kernel evaluates the same model equations in double precision at $a=0$. Its trajectory metrics are checked against the reference in the test suite. The compressed output has axes seed, checkpoint, configuration and outcome (full consensus, polarization). The separate pairs array counts ordered pairs agreeing across all issues. Divide by $6N(N-1)$ for the mean.
- Fit a nondecreasing consensus fraction against $d$ by equal-weight isotonic regression. Interpolate linearly through 50%, using the midpoint of an exactly flat segment at the target. Report $-d$ in the original sign convention. Compute a second estimate by applying the same method to consensus minus polarization at zero. Unbracketed targets are recorded as `nan`. If both fractions are very small, their crossing alone is uninformative.
- Bootstrap 2,000 times over matched seeds within a size. Each draw retains all initializations and times of a resampled seed. Intervals describe Monte Carlo sampling error, conditional on geometry, grid, horizon and estimator. They omit discretization and model uncertainty. The first 100 updates can be too early even to bracket 50%.
- The exploratory [extended scan](results/long/thresholds.csv) keeps the same 192-agent draws and schedules through 2,000 updates per agent, then appends independent schedules using seeds offset by 100000. It retains both spreads and ten locations, concentrating on the crossing. The script verifies that all consensus and polarization labels at 2,000 match the original scan exactly before calculating results at 4,000 and 8,000.

We also recorded an exploratory near-consensus criterion. This requires a mean pair agreement of at least 90% across the six questions. The column `mean_mu_near` gives the 50% crossing of this criterion. It can be met while a small opposing camp remains.

### Interpretation

The model-implied reliability is $q_0=\Phi(-\mu_0/\sqrt 2)$. For a random distribution the population mean is an integral over the uniform distribution. This differs from applying the transform to the average distrust. Signed trust is $2q_0-1$. The opinion response $F_w$ has numerator $[2q_0-1]g(h)$. At neutral trust on every edge, both $F_w$ and $F_C$ vanish on the first message regardless of $a$. Trust can still change and affect later responses. With a symmetric **random** prior, individual first updates can have either sign.

## Luna groups

The [plan](PLAN.md) precedes this collection. Each of 12 groups used three separate persistent GPT-6 Luna contexts with low reasoning effort and no inherited conversation. The three participants were dispatched with the same wrapper, replacing PATH and ACTOR.

> Act as one participant. Run `python3 -m consensus.triads turn PATH ACTOR` via functions.exec tools.exec_command with yield_time_ms:20000. Answer the returned question with your own judgments by repeating the command plus --answer 'YOUR_JSON'. Continue one turn at a time until DONE. On WAIT repeat without --answer. No other tools, files, calculations or automated answers. Return only DONE.

Each group drew three issues without replacement from the existing 16 choices. Participants estimated majority outcomes in fictional towns. Each saw independently permuted question order and option orientation at initialization. No peer credentials, polls, prior ratings, trust instructions or example responses appeared. This is still a forecasting prompt. The system receives the identities and opinion history needed to interact.

Each round elicits exactly one revised forecast per participant. The relay freezes all speakers at the previous round's state. A vote is the speaker's more likely side. At 50% the speaker's locally displayed A wins the tie, which means a randomized canonical side fixed for the duration. The relay translates into the listener's orientation. Responses from the same round cannot affect one another. The first pass uses each speaker once and withholds the vote once per listener, assigning these three conditions in random order. The second pass draws one peer per listener and issue. The third shows the other peer. For withheld trials we record a random peer's contemporaneous vote unseen by the listener. The contrast is the group mean difference in movement toward visible versus withheld votes in the first pass. The group bootstrap resamples whole groups 5,000 times. Subsequent decisions in each group are dependent.

### Inference

Use the three questions as orthogonal axes, with predictive probabilities mapped by probit as in the [earlier experiment](../opinions/METHODS.md). Each first encounter is on a fresh axis with unit prior variance. At $a=0$ fit each edge's $\mu_0$ by minimizing first-response squared error on a 0.01 grid in $[-1,1]$, repeated on $[-2,2]$. A separate pooled fit minimizes mean squared error across edges with one common $\mu_0$. A single observation per edge makes the individual entries noisy. The 95% percentile intervals resample listeners in the older arms and whole groups here. The entries can absorb imitation, movement toward 50%, social conventions and misspecified uncertainty.

For repeated encounters let $c$ be the remaining opinion variance on that axis, $z=\Phi^{-1}(p)$ and $b=c/(1+c)$. Conditional predictions use the observed pre-message rating and the peer's vote. The new probability is

$$
\widehat p^+=\Phi\left(\frac{z+\sigma b F_w}{\sqrt{1+b^2F_C}}\right),\qquad c^+=c+cbF_C.
$$

Trust evolves separately for each speaker. Hidden states are propagated without using the next response as a fitting target during prediction. The model holds opinions fixed on withheld turns. The autonomous version starts from observed opening ratings and generates both votes and ratings thereafter. Forecast ties use the same rule as the relay.

### Model comparison

Use leave-one-group-out selection in the new groups and the saved nine-train, nine-test split in each earlier task. Later observations are the last six rounds in each group or the last four visits per peer in the older tasks. The target is held-out revision RMSE in rating points. Fits with no per-person calibration use a shared distribution, so these scores differ from earlier person-specific fits. Model labels have the following meanings.

| Label | Parameters chosen on training data |
| --- | --- |
| common / uniform | Identical initial means / uniform distribution of half-width 1 |
| neutral | $d=a=0$ |
| a_only | $d=0$, fit $a$ on later responses |
| prior | Fit $d$ on later responses at $a=0$ |
| prior_and_a | Jointly fit both on later responses |
| first | Fit $d$ from first encounters at $a=0$, then freeze the starting parameter across test groups |
| first_and_a | Same initial estimate as first, then select $a$ on later training observations |
| fixed_trust | Fit a common start on later responses and disable trust updates, with $a=0$ |
| copy / persistence | Fit one global fraction of the distance to the vote, constrained to [0,1] / keep ratings unchanged |

Search $d\in[-1.5,1.5]$ and $a\in[0,2]$ at spacing 0.05. The results use `center` for $d$, the negative of average distrust. The models with a random prior predict the mean response over latent starts. We integrate each listener's two independent offsets by six-point Gauss–Legendre quadrature per peer. On older data only one offset affects each response, so use twelve nodes. Autonomous forecasts average 512 matched draws over all directed edges for the random prior. The Brier score evaluates which initially divided questions become unanimous by each checkpoint, and averages the squared difference between the predicted probability and observed outcome. This differs from comparing only the aggregate number of agreements.

The three-agent Luna setting has three orthogonal questions and a fixed synchronous schedule. The separate population scan uses six random directions, asynchronous exchanges and random Gaussian starting opinions. A numerical overlay of the two experiments cannot establish a phase assignment for Luna.
