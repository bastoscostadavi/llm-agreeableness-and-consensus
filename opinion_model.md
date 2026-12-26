# A Bayesian model of opinions and trust

Each agent maintains a belief about the issues under discussion and a separate assessment of each other agent as a source of information. A single message gives the listener evidence about both the issue and the speaker.

## 1. Issues and agent beliefs

There are $N$ agents and $P$ issues. Each issue $p$ has a fixed unit vector $\mathbf x_p \in \mathbb R^K$, shared by all agents. The two possible positions on an issue are $+1$ and $-1$.

Agent $i$ represents its uncertainty about two kinds of latent variables.

- **Opinion weights** $\mathbf W_i \in \mathbb R^K$ determine how the agent evaluates issues. The agent's belief about $\mathbf W_i$ has mean $\mathbf w_i$ and covariance $C_i \in \mathbb R^{K \times K}$.
- **Distrust** $M_{j\mid i} \in \mathbb R$ describes how likely agent $i$ thinks speaker $j$ is to reverse the correct answer. Its mean is $\mu_{j\mid i}$ and its variance is $V_{j\mid i}$. The index $j\mid i$ means that $i$ evaluates $j$.

The agent stores a product of Gaussian distributions,

$$
Q_i =
\mathcal N(\mathbf W_i \mid \mathbf w_i,C_i)
\prod_{j\ne i}
\mathcal N(M_{j\mid i}\mid\mu_{j\mid i},V_{j\mid i}).
$$

The same opinion vector governs all issues. The same assessment of a given speaker applies across all issues. Assessments are directed, so $i$ and $j$ can have different levels of trust in each other.

## 2. Initialization and interaction

Draw the issue vectors independently and uniformly from the unit sphere in $\mathbb R^K$ and keep them fixed. The symmetric initialization draws the means independently for each agent and each ordered pair of distinct agents,

$$
\mathbf w_i \sim \mathcal N(\mathbf 0,I_K),
\qquad C_i=I_K,
\qquad
\mu_{j\mid i}\sim\mathrm{Uniform}[-1,1],
\qquad V_{j\mid i}=1.
$$

The draws specify how the initial means vary across the population. The covariances and variances specify each agent's own uncertainty around those means.

At each step, sample an ordered pair of distinct agents uniformly and an issue uniformly, independently of previous steps. Write $e$ for the speaker, $r$ for the receiver and $\mathbf x$ for the selected issue. The speaker sends its current position,

$$
\sigma_e=\operatorname{sign}(\mathbf w_e^\top\mathbf x),
\qquad \operatorname{sign}(0)=+1.
$$

The receiver observes the speaker's identity, the issue and this binary position. Only the receiver updates its state.

## 3. How the receiver interprets a message

For one exchange, abbreviate the receiver's latent variables by $\mathbf W=\mathbf W_r$ and $M=M_{e\mid r}$. Write their current means and uncertainties as $\mathbf w,C,\mu,V$.

Let $g$ and $\Phi$ denote the standard normal density and cumulative distribution function,

$$
g(u)=\frac{e^{-u^2/2}}{\sqrt{2\pi}},
\qquad
\Phi(u)=\int_{-\infty}^{u}g(v)\,dv.
$$

The receiver models the correct side as a latent binary variable

$$
Y=\operatorname{sign}(\mathbf W^\top\mathbf x+\xi),
\qquad \xi\sim\mathcal N(0,1),
$$

with independent noise $\xi$. Given $M$, the receiver believes that the speaker reports $Y$ with probability $1-\Phi(M)$ and $-Y$ with probability $\Phi(M)$. This is the receiver's model of the message. The speaker itself simply reports the sign of its own mean projection.

Summing over the two possible values of $Y$ gives the likelihood

$$
L(\sigma_e\mid\mathbf W,M,\mathbf x)
=
[1-\Phi(M)]\Phi(\sigma_e\mathbf W^\top\mathbf x)
+\Phi(M)\Phi(-\sigma_e\mathbf W^\top\mathbf x).
$$

Define the uncertainty scales and normalized fields

$$
\gamma_C=\sqrt{1+\mathbf x^\top C\mathbf x},
\qquad
\gamma_V=\sqrt{1+V},
$$

$$
h_w=\frac{\sigma_e\mathbf w^\top\mathbf x}{\gamma_C},
\qquad
h_\mu=\frac{\mu}{\gamma_V}.
$$

Before observing the report, the receiver assigns probability $\Phi(h_w)$ to the stated side being correct and probability $\Phi(h_\mu)$ to the speaker reversing the correct side. Thus $h_\mu<0$ indicates trust, $h_\mu=0$ an uninformative speaker, and $h_\mu>0$ a speaker expected to be systematically misleading.

Averaging the likelihood over the two prior Gaussians gives the probability of the observed message, $Z(h_w,h_\mu)$, where

$$
Z(h,k)=\Phi(h)[1-\Phi(k)]+[1-\Phi(h)]\Phi(k).
$$

## 4. Updating opinions and trust

The joint posterior for the two variables involved in the exchange is

$$
p^+(\mathbf W,M)=
\frac{
L(\sigma_e\mid\mathbf W,M,\mathbf x)
\mathcal N(\mathbf W\mid\mathbf w,C)
\mathcal N(M\mid\mu,V)
}{Z(h_w,h_\mu)}.
$$

The likelihood couples $\mathbf W$ and $M$. To keep the same representation for the next exchange, the receiver replaces this posterior with a product of two Gaussians. Each factor matches the mean and covariance of its posterior marginal. This preserves the full covariance among opinion weights and discards the cross-covariance between opinion weights and distrust.

For the original model, set $h=h_w$ and $k=h_\mu$. The first derivatives of the log evidence determine the changes in the means,

$$
\begin{aligned}
F_w &= \partial_h\log Z(h,k)
     = \frac{[1-2\Phi(k)]g(h)}{Z(h,k)},\\
F_\mu &= \partial_k\log Z(h,k)
       = \frac{[1-2\Phi(h)]g(k)}{Z(h,k)}.
\end{aligned}
$$

The second derivatives determine the changes in uncertainty,

$$
\begin{aligned}
F_C &= \partial_h^2\log Z(h,k)=-F_w(F_w+h),\\
F_V &= \partial_k^2\log Z(h,k)=-F_\mu(F_\mu+k).
\end{aligned}
$$

Compute all four updates from the **same pre-exchange state**. With $\mathbf u=C\mathbf x$, the receiver's new opinion mean and covariance are

$$
\begin{aligned}
\mathbf w_r^+ &= \mathbf w+\frac{\sigma_e F_w}{\gamma_C}\mathbf u,\\
C_r^+ &= C+\frac{F_C}{\gamma_C^2}\mathbf u\mathbf u^\top.
\end{aligned}
$$

Its new distrust mean and variance for this speaker are

$$
\begin{aligned}
\mu_{e\mid r}^+ &= \mu+\frac{V}{\gamma_V}F_\mu,\\
V_{e\mid r}^+ &= V+\frac{V^2}{\gamma_V^2}F_V.
\end{aligned}
$$

All other assessments remain unchanged. The updated quantities become the prior for the next exchange.

The sign of $k$ determines the direction of the opinion update. For $k<0$ the receiver moves toward the speaker's position on the current issue. For $k>0$ it moves away. At $k=0$ the opinion mean stays fixed. The size of the change on any issue $p$ follows from the shared weight vector,

$$
\Delta(\mathbf w_r^\top\mathbf x_p)
=\frac{\sigma_e F_w}{\gamma_C}\mathbf x_p^\top C\mathbf x.
$$

The sign of $h$ determines the direction of the distrust update. For $h>0$ the receiver lowers its mean distrust of the speaker. For $h<0$ it raises it. At $h=0$ the distrust mean stays fixed.

## 5. Optional agreeableness parameter

A scalar $a$ shifts the receiver's perceived agreement with the speaker. The same value applies to every agent, speaker and issue. Evaluate **all four** response functions using

$$
h=h_w+a,\qquad k=h_\mu.
$$

A positive $a$ raises perceived agreement and a negative $a$ lowers it. The shift leaves the speaker's expressed position and the receiver's stored opinion weights unchanged before the update. It enters only through the response functions, including their common denominator $Z(h,k)$.

Setting $a=0$ recovers the Bayesian update derived above. A nonzero $a$ is a behavioral modification of that update rule.
