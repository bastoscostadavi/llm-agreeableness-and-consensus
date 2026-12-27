# Continuing the near-neutral Luna experiment

## Which population?

The [plan](PLAN.md) selected the entire [adjusted-record cohort](../neutral/adjusted) before the extension. The original nine rounds were already known. The plan is local and was not independently registered. No groups were selected by outcome, initial opinions or fitted individual trust.

The [earlier joint fit](../joint/README.md) infers a population distribution $\mu_{j\mid i}(0)\sim U[b-d,b+d]$ from the opinion changes. Positive $\mu$ denotes distrust. In the Student $t$ fit, $b=+0.020$ with a 95% credible interval of $[-0.173,+0.240]$ and $d=0.868$. The mean of the 72 latent directed relationships in this finite sample is estimated at $-0.102$. A Gaussian fit gives $b=-0.075$. Neither fit establishes exact neutrality. Individual relationships can have substantial positive or negative distrust.

Each agent sees the same private hypothetical record as in the [first nine rounds](../neutral/METHODS.md). The record uses a prompt input distribution with a +0.8 offset, chosen to counter the default tendency to follow peers. This number describes the input to the prompt. Only behavior is used to estimate $b$. Agents give no trust ratings. We measure the outcome of this prompting regime, which repeatedly reminds listeners of the original record and supplies no feedback about actual accuracy. The reminders may influence learning throughout.

## Interaction protocol

We resumed the original GPT-6 Luna (low effort) participant threads. A group has three agents J, K and L. Each agent forecasts the majority choice in three hypothetical towns. The private order of the alternatives stays fixed. The agent sees its own preceding probability for the current question, the named peer's binary prediction and the original accuracy cue. It can keep or revise its forecast. It never sees the peer's numerical probability. The same [prompt generator](../consensus/triads.py) runs throughout.

Every round updates one issue per agent, cycling through the same three issues. Peer votes are computed from a frozen snapshot before the round. The relay only advances after all three agents have answered. In each six-round block, the first speaker for each listener and issue is selected at random and the second is the other peer. This balances exposure in every block. The extension uses independent Python random streams seeded with 740000 plus the original group seed. We collect eight additional blocks regardless of the observed state.

| Period | Rounds | Reports seen per listener | Reports per directed pair |
| --- | --- | ---: | ---: |
| Initial calibration | 1–3 | 2 | 1 |
| Original interaction block | 4–9 | 6 | 3 |
| Extension | 10–57 | 48 | 24 |
| Total | 1–57 | 56 | 28 |

Round 0 contains three initial probabilities per agent. Each listener had one withheld report during calibration and all later reports were visible. There are 36 agents and 1,728 new responses. In the thread wrapper, the group and role vary. A representative instruction follows.

> Continue as the same forecaster in your session. Run `python3 -m consensus.continuation turn g07 J` via functions.exec tools.exec_command with yield_time_ms:20000. Answer each returned question with your own judgment by repeating the command plus --answer 'YOUR_JSON'. Continue one turn at a time through step 57. On WAIT repeat without --answer. No other files, calculations or automated answers. Return only DONE after the tool confirms DONE.

When a participant returned early, we asked the same thread to resume at the pending turn. Where necessary we clarified that these are fictional predictions. Previously submitted forecasts were retained. The relay validates the step, forecast range, identity and uniqueness of the reply within the round. The [extension logs](groups) store all submitted forecasts and question text. They do not record orchestration messages, internal reasoning or thread state. Replay verifies the submitted responses and the resulting history. A fresh LLM run may produce different responses.

## Outcomes

We map each forecast back to the common option order before comparing participants. Above 50% is a positive vote for the canonical first option. At exactly 50% the vote favors the agent's originally randomized local A. The resulting signs form a three-agent by three-issue matrix.

- **Consensus** requires three identical rows. Probabilities may differ even when signs match.
- **Polarization** requires exactly two distinct rows that are negatives of each other. The same outsider must oppose both other agents on every issue.
- **Mixed** covers all other matrices. Even three contested issues can give a mixed group if the identity of the dissenter changes across issues.

These are the [theoretical criteria](../neutral/THEORY.md) evaluated at each round. Visits include the starting snapshot at round 9 and every snapshot through round 57. A continuous class stays the same throughout rounds 39–57. A stable configuration additionally requires **all nine signs** to be identical at all 19 snapshots. This spans 18 updates per listener and nine contacts with each peer. Neither criterion implies an absorbing state. The exact binomial intervals for final fractions assume independent exchangeable groups. Shared prompts, model and serving conditions limit that interpretation.

We also count unanimous issues out of 36 group–issue pairs. The mean gap in percentage points averages absolute differences over all three unordered pairs on each question, then over questions and groups. The margin averages absolute distance from 50%. Late revisions count only the forecast eligible for revision in each turn. The endpoint sensitivity analysis permits either vote for ratings within 0, 2 or 5 points of 50%, enumerates every permitted configuration and records which classes are possible or certain. It holds the actual interaction history fixed.

Exploratory diagnostics include the number of groups with at least one fully opposed pair, the number with all issues contested and the number of questions with one probability at or below 25% and another at or above 75%. These describe disagreement that can fall outside the definition of polarization. To assess how sensitive the change in gaps is to individual groups, we resample 12 whole groups with replacement 10,000 times and take the central 95% of mean within-group changes from round 9 to 57. This interval is descriptive.

We also report an exploratory breakdown by starting distrust. For each group we average its six off-diagonal entries within each joint posterior draw from rounds 0–9. We report the posterior mean, central 95% interval and fraction of draws in $[-0.1,+0.1]$ for that average. This preserves dependence among the inferred edges. We added this breakdown after viewing the first six endpoints. It has no effect on cohort membership or the definitions of success.

## Forecasts from the theory

We project the [nine-round joint posterior](../joint/METHODS.md) without estimating any parameters from the additional replies. For each of 4,096 draws per likelihood, start from the sampled directed initial distrust matrix, shared signed shift $a$ and unit learning rates. Replay the original nine rounds with observed opinions and messages to propagate uncertainty and distrust. Starting at the actual round-9 opinions, apply the full response functions on three orthogonal questions. Each subsequent round uses the projected votes and the actual scheduled speakers. The projection uses no future LLM ratings.

The first projection uses the deterministic dynamics conditional on each draw. The second also adds independent Gaussian or Student $t_4$ innovations with the fitted probability error scale and clips ratings to [0,1] before the next round. Feeding residuals back into decisions is a sensitivity check. Observation error need not represent dynamical noise. We summarize the distribution of counts across draws, retaining the dependence between groups induced by common parameter draws. A forecast interval describes the fitted model's predictions for these groups. It is distinct from an interval estimating a population frequency from 12 observations.

## Reproduction

Run from the project root with the repository dependencies installed. The first command checks the saved schedules, reconstructs the original and extended prompts, and verifies all turns before writing any metrics.

```sh
python3 -m consensus.persistence
python3 -m consensus.persistence_model
python3 -m consensus.persistence_plot
python3 -m pytest -q
```

The original data stay under [neutral/adjusted](../neutral/adjusted). The [relay](../consensus/continuation.py) reads those histories and appends only new turns to a separate directory. The initialization command `python3 -m consensus.continuation init` was used once before collection. It refuses to overwrite the archive. No LLM calls are needed to reproduce the analysis.
