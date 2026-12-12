# Review: run-time shell scripts of the LoopedVOSR pilot (infrastructure review, round 1 of at most 2)

You are reviewing bash scripts, read-only. Repository: `/mnt/sde/hyunbin/LoopedVOSR/VOSR`, branch `looped`, commit `d0efde2`. The scripts under review are everything in `project/scripts/` except the folder `tryrun_20261211/`:

- `project/scripts/prune_ckpts.sh` (checkpoint cleaner)
- `project/scripts/ours.sh`, `project/scripts/release_gpus.sh`, `project/scripts/yield_watch.sh` (yielding GPUs)
- `project/scripts/pilot/env.sh`, `gpu_checks.sh`, `launch_train.sh`, `track_eval.sh`, `track_wave.sh`, `wait_runs.sh`, `gpu_job.sh` (wrappers around already reviewed Python commands)
- `project/scripts/tests/` (CPU tests of the cleaner and the yield watcher, with a fake nvidia-smi)

`git diff 6645601..d0efde2 -- project/scripts` shows everything that is new. The Python code these scripts call (`train_vosr_distill.py`, `eval_looped.py`, `tests/gpu_*.py`, `stage0/assert_equivalence.py`) has been reviewed before and is NOT under review here; read it only where a script's correctness depends on it. `project/HANDOFF.md` describes the project and its standing rules.

## What the scripts must do

**Checkpoint policy (user rulings).** Training saves a resumable checkpoint every 500 steps under `/mnt/sdf/hyunbin/LoopedVOSR/runs/<run>/ldit_distill_*/checkpoints/checkpoint-NNNNNNNN/`. A complete checkpoint holds `clean_weights/{ema_model,model}.safetensors` (what evaluation reads) and the resume state (`optimizer.bin`, `custom_checkpoint_0.pkl`, `model.safetensors`, `model_1.safetensors`, `scheduler.bin`, `random_states_<rank>.pkl`). The training script writes the resume state first (accelerate `save_state`, synchronous) and `clean_weights/` last, from a background thread (`train_vosr_distill.py`, around lines 1009-1041). Policy: a run keeps its latest complete checkpoint in full; every older checkpoint whose step is not a multiple of 1000 is deleted; every older 1000-step checkpoint keeps only `clean_weights/`. Deletion is by explicit file name and `rmdir` only. Runs named `smoke_*` or `upstream_*` are never touched.

**Borrowed GPUs (user ruling).** The machine is shared, all users run under one unix account, and our jobs have no priority. If a process that is not ours appears on a GPU that one of our jobs holds, our job on that card must be killed within seconds (the whole run, because a multi-GPU run dies as one), the other process must never be signalled, and the run is never restarted. Because a killed run is never restarted, a false alarm costs a run of several hours for good. `yield_watch.sh` runs detached for the whole pilot and does this; `wait_runs.sh` wakes the operator when it has happened. A process counts as ours by the rules in `ours.sh`; the pilot scripts that start GPU jobs export `LOOPEDVOSR_JOB=1`, which the OCR spotter subprocesses (other conda environments) inherit.

**Wrappers.** `launch_train.sh` starts one training run detached with `torchrun`, always with `checkpointing_steps=500`, with the output folder overridden when the run name differs from the config name, and with any further `key=value` overrides. `track_eval.sh` runs the fixed tracking evaluation of one checkpoint; `track_wave.sh` spreads a job list over cards; `wait_runs.sh` blocks until runs reach a step, stall, a yield happens, or the watcher dies.

## What to look for

Report only defects that can actually occur with these scripts as they will be used, with the concrete sequence of events:

1. **Cleaner:** any way it deletes or slims something the policy keeps: the latest complete checkpoint, a checkpoint still being written, any `clean_weights/` of a 1000-step checkpoint, or anything outside the runs root. Any way a checkpoint that is still being written is taken as the latest complete one. Any way the policy is not carried out (state left behind forever) in normal operation.
2. **Yield watcher and release:** any way a process that is not ours on one of our cards is missed or acted on late; any way a process that is not ours is signalled; any way one of our own processes is classified as not ours, or a run is killed with no other user's process on its card; any way the kill leaves part of a multi-GPU run alive on the card. Check the session logic of `release_gpus.sh` against how `launch_train.sh` (setsid nohup torchrun), `gpu_checks.sh` and `track_wave.sh` start their processes.
3. **Wrappers:** any way `launch_train.sh` starts a run whose configuration differs from what its arguments say; any way `track_eval.sh` evaluates a different checkpoint, weights file or setting than its arguments say; any way `wait_runs.sh` reports REACHED too early, or never.
4. **Tests:** a test that cannot fail, or that would signal or delete something it did not create.

Out of scope, do not report: style; hardening against deliberate tampering or against files changed by hand in the middle of a run; behaviour under a different directory layout than the one described; the Python code.

## How to answer

For each finding: an identifier (INF-01, ...), severity (blocker, major, minor), the file and lines, the sequence of events that triggers it, and the smallest fix. Say explicitly which of the four areas you checked and found sound.

End your answer with one final line consisting of the token INFRAR1_VERDICT, then a colon and one space, then the word PASS (no blocker or major finding) or FINDINGS. Do not write that token at the start of any other line.
