# Luna pilot log

Eight panels ran on 26 December 2026. Each had three assessors and 24 sequentially sampled binary reports. No ground truth was provided. At each report one Luna subagent answered as the receiver. The ledger supplied the speaker's vote automatically. Files in each seed directory contain the complete initial state and schedule in `design.json`, and the actual prompts, votes and raw replies in `events.jsonl`.

| Geometry | Fit seeds | Test seeds | Agent contexts |
| --- | --- | --- | --- |
| Three independent tests, identity matrix | 101, 102 | 201, 202 | A, B, C |
| Six random directions in three dimensions | 301, 302 | 401, 402 | Fresh A, B, C |

Each trio used GPT-6 Luna (`gpt-6-luna`, low reasoning effort) in isolated subagent contexts without the parent conversation. Each actor retained its own context across four societies, with instructions to start fresh. This permits carryover across the train and test panels. The pilots are exploratory. For a confirmatory sample use independent contexts per call or new actors per society. The prompts contain neither the model equations nor a target direction. System and platform context is not controlled experimentally.

The axis split was selected before collection. After inspecting the first axis results, we also ran the random geometry with separate actors. Both societies per geometry in each split were chosen by seed order before seeing that geometry's test results. The cross-geometry analysis transfers the axis parameters to seeds 401 and 402 without refitting. This comparison reuses test data and does not supply another independent experiment.

## Repeating the relay

From the project root, make one design directory per seed. For example, create a new random-direction society with

```sh
python3 -m consensus.collect init runs/501 --seed 501 --n 3 --geometry sphere --k 3 --p 6 --steps 24
```

Use three fresh Luna subagents, one per letter, with no parent history. The following is the participant instruction used for A in the first set. Substitute the corresponding letter and sequence of paths for other participants. All three must be active together. The relay enforces the schedule and checks the step number before accepting each answer.

> Act as participant A in four separate short panel simulations. You must provide your own numerical judgments. Stay in character and follow only the task prompt returned by the relay. Do not read files, view other participants, run calculations or use other tools except using functions.exec to run the relay via tools.exec_command. In the current directory start with `python3 -m consensus.collect turn pilot/101 --actor A --wait 35`. Set yield_time_ms: 10000 or more and if a process returns session_id, use tools.write_stdin to wait for it to finish before continuing. If you get WAIT, repeat the same relay call without --answer. On a prompt give your JSON by running the same command with --answer '{"step":1,"p":[...],"q":...}' appended using the actual requested step and your chosen numbers. It submits that answer and waits for your next turn. Never repeat an accepted answer, never guess a step. Once DONE, start fresh on pilot/102, then pilot/201, then pilot/202, in that order, using the same command with the new path, no answer. Treat each new panel as fully independent, use only the current prompt. Complete all four before returning a short completion message. The other participants run simultaneously. Do not spawn agents.

The files under `results/` can be rebuilt with `python3 -m consensus.reproduce` from the project root. This reads saved answers. New participants can give different answers even on the same schedule. A seed fixes the experimental design only.
