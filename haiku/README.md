# Haiku triads (raw transcripts)

These are 12 groups of three persistent Claude Haiku 5.5 agents (`claude-haiku-5-5`, default settings), run with the same unprompted relay as the [Luna groups](../initial_trust/groups) (`consensus.triads`). They use the same seeds, 12101–12112, so each group has the same issues, orderings, flips and schedule as its Luna counterpart.

Collection, 2026-12-27:

- Groups were initialized with `python3 -m consensus.triads init haiku/groups --source 'subagent:claude-haiku-5-5:default'`.
- Each participant was a separate Haiku subagent with a fresh context. It used the same wrapper instruction as Luna (see [METHODS](../initial_trust/METHODS.md#luna-groups)), with the shell tool in place of `functions.exec`.
- All nine rounds ran without pausing, so there are no prospective round-3 or round-6 forecasts.
- g01 ran first as a test. The remaining groups ran in parallel batches. No responses were rejected or edited.

Each `groups/gXX/` holds `design.json` and `replies.jsonl`, in the same format as the Luna data. `consensus.triads.load` replays every group without errors, and `consensus.phase_fit.population` accepts the folder. The [analysis](RESULTS.md) fits these nine rounds separately from Luna.

Descriptive notes:

- Agents changed their estimate in 57 of 324 post-opening reports.
- Most opening estimates fall between 40 and 60.
- No group was unanimous across all three issues at round 9.
