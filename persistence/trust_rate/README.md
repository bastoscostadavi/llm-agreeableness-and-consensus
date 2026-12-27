# Estimating the trust update rate from 57 rounds of Luna forecasts

**The full-history estimate is close to frozen trust.** For a uniform starting population on $[-1,1]$, full opinion updates and Student $t_4$ errors, the posterior mean trust rate is **0.0020**, the median is **0.0014** and the one-sided 95% upper limit is **0.0059**. Under the continuous rate prior, 99.3% of posterior mass lies below 0.01.

This analysis uses all 2,016 visible reports in the [12 adjusted groups](../README.md). All 36 agents heard each of their two peers 28 times. The [previous rate comparison](../rates/README.md) used the first 288 reports to fit parameters and reserved the remaining 1,728 for prediction. Its best positive grid point was 1/16 under the original population, with almost equal support for zero. Here we estimate a continuous rate over the whole run. This is an exploratory fit with no held-out observations.

## Did we set the mean to zero?

The [prompt intervention](../../neutral/METHODS.md) **targeted** zero average initial distrust by counteracting the tendency to follow peers. We varied private records describing how often each peer would pick the winner. The assigned inputs had mean +0.8 on the model's distrust scale. We never asked participants to state their trust. Each visible report repeated the initial record and supplied no new accuracy feedback. That repetition could itself suppress apparent learning.

There are three distinct means in this experiment.

| Quantity | How to interpret it |
| --- | --- |
| Assigned input, +0.8 | Chosen by the experimenter to calibrate the prompt. |
| Population center $b$ | Fixed to 0 in the original theory. When estimated jointly with the rate, $b=+0.311$ with 95% interval [−0.204, +0.644]. |
| Mean over the 72 directed initial values | Estimated at −0.115 [−0.157, −0.071] in the free fit. Under the imposed $U[-1,1]$ population it is −0.152 [−0.178, −0.126]. Negative means more trusting. |

A finite draw from a centered population can have a nonzero average. The uniform distribution's inferred center also depends on which support covers the most extreme relationships. The free half-width is 2.084 [1.759, 2.382], considerably larger than the theoretical value 1. The inferred population center has 2.7% posterior probability in the target band of ±0.1 and the sample average has 23.8%. The [earlier estimate of +0.020](../../joint/README.md) used nine rounds and fixed the trust rate at one. It cannot be taken as independent evidence of neutrality when the learning rule changes.

## Rate estimates and sensitivity

The same gain $\eta_\mu$ scales the model's updates to both distrust moments. For example, with $k=\mu/\sqrt{1+V}$ and $h=\sigma z+a$,

$$
\mu^+=\mu+\eta_\mu\frac{V}{\sqrt{1+V}}F_\mu(h,k),
\qquad
V^+=V+\eta_\mu\frac{V^2}{1+V}F_V(h,k).
$$

Thus 0.002 means 0.2% of the increment the original model would make from the same state. It does not mean trust itself changes by 0.2% each round. The rate is shared across all edges and times. Opinion gain is one unless specified.

| Population and model | Mean $\eta_\mu$ | 95% upper limit | Mean $a$ |
| --- | ---: | ---: | ---: |
| Original $U[-1,1]$ | 0.00201 | 0.00588 | −0.220 |
| Zero center, fit width | 0.00189 | 0.00557 | −0.275 |
| Fit center and width | 0.00170 | 0.00505 | −0.294 |
| Original, fit opinion gain | 0.00195 | 0.00585 | −0.222 |
| Fit population and opinion gain | 0.00171 | 0.00509 | −0.297 |
| Original, Gaussian errors | 0.00408 | 0.01225 | +0.203 |
| Free population, wider parameter bounds | 0.00176 | 0.00512 | −0.294 |
| Original, require $a\geq0$ | 0.00577 | 0.01669 | +0.010 |

With the original population and both rates free, the opinion gain averages 0.995 [0.980, 1.000] on the allowed interval [0,1]. The small trust rate holds across these choices. The sign of agreeableness changes with the error model. The signed Student fit gives −0.220 [−0.303, −0.136], while Gaussian errors give +0.203 [+0.060, +0.333]. The data do not establish a robust positive shift. Prompt anchoring, serial dependence, rounding and differences among agents limit a psychological interpretation. There were 380 unchanged ratings, which neither continuous likelihood explicitly models.

## Can the rate be exactly zero?

Yes. A continuous prior assigns zero mass to the exact value 0, so a positive posterior mean cannot answer this question. We separately compare a frozen model with a model that allows updates. For the primary fit, the Bayes factor for frozen trust is approximately **488** against a uniform rate on [0,1] and **4.9** against a uniform rate on [0,0.01]. The broad prior puts most of its mass on implausibly fast updates. The narrower comparison better illustrates the remaining uncertainty between frozen and very slow trust.

To compute the point comparison, write $L(r,\theta)$ for the conditional likelihood at rate $r$ and all other parameters $\theta$. With the same nuisance priors and a continuous $U[0,1]$ rate prior, averaging

$$
\frac{\mathbf 1(r\leq h)}{h}\frac{L(0,\theta)}{L(r,\theta)}
$$

over the joint posterior yields the ratio of marginal likelihoods. This follows by cancellation of the denominator inside the posterior integral. At $h=0.00025,0.0005,0.001$ the estimates were 483, 483 and 488. For an alternative uniform on $[0,c]$ multiply by $c/P(r\le c\mid\text{data})$.

## Inference and checks

We condition on each pre-report probability and actual vote. The same [transition likelihood and priors](../../joint/METHODS.md) apply to all 56 visible reports per listener. Missing reports are skipped. Endpoint probabilities are clipped to $[10^{-6},1-10^{-6}]$ for the inverse probit. The two starting values per listener are modeled as independent draws from $U[b-d,b+d]$ conditional on the population, even though the prompts paired the assigned records. The empirical mean is computed for every draw before taking intervals. Central intervals are 95% unless a one-sided upper limit is indicated.

We sample the joint posterior using four chains with separate starts, a uniform prior on each fitted gain in [0,1], reflected Metropolis proposals for the shared parameters and directed edges, and conditional draws for the population center and width. The width conditional includes the factor $d^{-72}$. Each chain has 10,000 warmup sweeps and 30,000 subsequent sweeps, retaining every fifth. The wider-bound check expands the population limits from 2.4 to 4 and uses 40,000 warmup sweeps because one preliminary chain mixed slowly. All reported rank-normalized split and folded R-hat values for parameters and edges are below 1.01. The primary rate has a bulk effective sample size of about 5,886. These diagnostics assess sampling under the model, not whether its assumptions hold.

The [checks](validation.csv) reproduce the early estimate of $a$ at rate 1/16 (0.519 compared with 0.518 from quadrature). With the recorded pre-opinions and votes held fixed, one synthetic response panel generated at 1/16 gave a mean of 0.0556 [0.0379, 0.0732]. Another generated at zero gave a mean of 0.0039. These checks use the same latent draws and errors across rates. They are conditional recovery examples, not an assessment of repeated-sample coverage. The tests also compare per-listener likelihoods to the existing Python dynamics.

From the repository root, with C++17 and the project dependencies installed, run

```sh
python3 -m consensus.trust_rate
python3 -m consensus.trust_rate_check
python3 -m pytest -q
```

[Posterior summaries](summary.json) · [Rate distributions](rates.csv) · [Directed initial estimates](edges.csv) · [Validation](validation.csv)
