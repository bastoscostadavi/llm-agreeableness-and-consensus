# Uniform initial distrust and perceived agreement

We use the [original equations](../opinion_model.md). Every directed pair begins with

$$
\mu_{j\mid i}(0) = \bar\mu_0 + U_{j\mid i}, \qquad U_{j\mid i}\sim\mathrm{Uniform}[-1,1],\quad V_0=1.
$$

Each offset is independent. The population mean is exactly the specified location, but a finite sample of edges can have a different mean. We vary the location without clipping. Opinion weights retain their original Gaussian initialization. The speaker sends its actual sign. For every report, the listener uses $h=\sigma z+a$ and $k=\mu/\sqrt{1+V}$ in **all four** response functions. Thus $\bar\mu_0$ determines an initial condition and $a$ acts repeatedly.

## Why first encounters are informative

Reliability is $q=\Phi(-k)$. The factor $2q-1$ determines the sign of the direct opinion response. With exactly neutral starting trust on an edge, $k=0$ and

$$
F_w=F_C=0,\qquad F_\mu=-2[2\Phi(h)-1]g(0).
$$

The first message can change trust even when the opinion is unchanged. For $V_0=1$, the mean distrust after that message is

$$
\mu_1=-\frac{2\Phi(\sigma z+a)-1}{\sqrt{\pi}}.
$$

Positive $a$ raises the expected trust increment for a symmetric distribution of signed initial opinions. The next encounter with that peer tests whether the changed trust matters. If only the **mean** is zero, the first response can already move either way, and its magnitude depends on $a$. Inference from a single response then depends on assumptions about the shift and gain.

## Paired sweep

Six unit issue directions are sampled in three dimensions. A step picks a uniformly random ordered pair of distinct agents and one random issue. Each seed reuses all directions, initial weights, uniform offsets and the full interaction schedule for all 272 settings, crossing 17 locations from −0.8 to 0.8 with 16 shifts from −0.25 to 3. We used 256, 128 and 96 seeds for 12, 48 and 96 agents, respectively. This yields 130,560 trajectories. The design shares equations and metrics with the [initial trust scan](../initial_trust/METHODS.md) and uses new seeds beginning at 50000.

Full consensus requires identical binary positions on every issue. Polarization requires two nonempty camps holding opposite positions on every issue. Intermediate configurations count separately. A snapshot at a given time does not imply the state is absorbing.

The [surface](results/surface.csv) records 100, 500, 1,000 and 2,000 updates per agent on average. The [longer runs](results/long/surface.csv) continue every zero-mean trajectory to 8,000, using a fresh schedule after 2,000 and checking every consensus and polarization indicator at the join. Each .npz file contains per-seed outcomes, configuration triples (half-width, negative mean distrust, shift), checkpoints and ordered pair counts. The first two columns of the last outcomes axis are full consensus and polarization.

## What the sweep shows

We estimate the 50% crossing by linear interpolation after isotonic regression on the rising branch from $a=0$ to $1.5$ at zero mean distrust. The interval resamples whole matched seeds 2,000 times. Conditional on this grid and geometry, these are finite-time crossover estimates. The location axis uses $-\bar\mu_0$, so positive entries for the second axis in the CSV denote initial trust.

| Agents | Shift at 2,000 updates per agent | 95% bootstrap interval | Shift at 8,000 |
| ---: | ---: | ---: | ---: |
| 12 | 0.560 | 0.532–0.589 | 0.559 |
| 48 | 0.673 | 0.642–0.706 | 0.666 |
| 96 | 0.717 | 0.680–0.768 | 0.702 |

At $a=0.5$ and 12 agents, the 2,000-update consensus frequency is 2.3% at $\bar\mu_0=+0.4$, 38.3% at zero and 89.8% at −0.4. Both effects contribute. Their size dependence differs. A larger population needs less starting trust at $a=0$ in this range, but a larger shift at zero starting mean. The data span three sizes, with fewer meetings per directed pair as population size grows at fixed updates per agent.

![Probability of consensus under uniform initial distrust](results/phase.png)

For very positive $h$ the normal density in $F_w$ can become small and slow the response. At $a=2.5$ with zero mean distrust, none of the 96-agent populations reached consensus by 2,000 updates per agent, yet 90.6% did by 8,000. Treat the upper contour as sensitive to run duration. No asymptotic phase boundary follows from this experiment.

## What nine rounds can show

The [short simulations](results/short.csv) use the actual openings and schedules of the 12 historical Luna groups. They have three agents, three orthogonal issues, synchronous rounds and eight visible peer reports per agent. We used 1,024 independent uniform matrices per group, reusing those draws at all 45 combinations of mean and shift. The model generates all post-opening reports autonomously. Of 36 initial group-issue combinations, 26 were divided. The table reports the probability of unanimity at round nine, allowing intermediate sign changes.

| Mean initial distrust | Shift | Initially divided issues ending unanimous | Groups ending fully unanimous |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 19.1% | 5.0% |
| 0 | 0.8 | 40.4% | 14.6% |
| −0.4 | 0 | 45.0% | 22.0% |

Even a shift that usually generates consensus in the long-run experiment leaves most groups short of full agreement in the actual task. Both mechanisms can yield similar rates of resolution. The empirical analysis therefore tests separate opinion updates and collective trajectories, with a separate baseline after three rounds of calibration.
