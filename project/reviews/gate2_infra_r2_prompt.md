# Review: run-time shell scripts of the LoopedVOSR pilot (infrastructure review, round 2 of 2, confirmation)

Read-only. Repository: `/mnt/sde/hyunbin/LoopedVOSR/VOSR`, branch `looped`. Round 1 reviewed commit `d0efde2`; its prompt is `project/reviews/gate2_infra_r1_prompt.md` (it describes what the scripts must do and what is out of scope; the same applies here), and its findings INF-01 to INF-08 are in the final message of `project/reviews/gate2_infra_r1_out.md`.

All eight findings were accepted and fixed in commit `3590b46`. `git diff d0efde2..3590b46 -- project/scripts` is the whole change.

## What was done, per finding

- INF-01: `yield_watch.sh` touches its heartbeat only after a successful poll.
- INF-02: the first poll that shows one of ours and a process that is not ours on one card yields it. Before the kill, the same poll re-checks that the other process still exists with a non-empty command line and is still not ours, and that one of ours on that card is still alive. A pid whose command line is empty when re-read after `ours` said no is ignored. Default poll 3 seconds; `--once` is one poll.
- INF-03: each of the four checks in `gpu_checks.sh`, and each per-card worker of `track_wave.sh` with its whole queue loop, runs in its own session (`setsid -w`).
- INF-04: `wait_runs.sh` counts a recorded step s as s+1 completed updates.
- INF-05: `ckpt_done` in `wait_runs.sh` also requires that no process holds a file of the checkpoint open.
- INF-06: `launch_train.sh` writes the yield log's size to `<run>/yield_cursor` at launch; `wait_runs.sh` starts from the smallest cursor among its runs.
- INF-07: `launch_train.sh` refuses `checkpointing_steps=` and `output_dir=` among the caller's overrides, and checks its arguments before anything else.
- INF-08: `launch_train.sh` always launches through `torchrun`.
- Test overrides `RUNS_OVERRIDE` and `LOGS_OVERRIDE` moved into `pilot/env.sh`, accepted only under `/mnt/sdf/hyunbin/LoopedVOSR/.tmp/`.

## What to do

1. For each of INF-01 to INF-08, say whether the fix closes the finding. If not, give the sequence of events that still triggers it.
2. Report any new defect that the changes in `3590b46` introduce, under the same scope as round 1 (defects that can actually occur with these scripts as used; no style, no hardening against tampering or files changed by hand mid-run). In particular check: that `setsid -w` as used still lets `gpu_checks.sh` and `track_wave.sh` collect every result and that `release_gpus.sh <idx>` then kills exactly that card's worker and its child; that a yield of one card cannot leave a job running on that card or start a new one there; and that the single-poll yield cannot fire with no other user's process on the card.

This is the last round. Findings that are neither a failed fix nor a defect introduced by `3590b46` should be listed separately as notes, at most three, one line each.

End your answer with one final line consisting of the token INFRAR2_VERDICT, then a colon and one space, then the word PASS (every round-1 finding closed and no new blocker or major defect) or FINDINGS. Do not write that token at the start of any other line.
