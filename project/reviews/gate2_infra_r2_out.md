OpenAI Codex v0.175.0
--------
workdir: /mnt/sde/hyunbin/LoopedVOSR
model: gpt-5.6-sol
provider: openai
approval: on-request
sandbox: read-only
reasoning effort: xhigh
reasoning summaries: none
session id: 01a26986-477b-7ab3-a842-70bc1954764f
--------
user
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

warning: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.
codex
I’ll compare the round-1 requirements and findings against the exact `project/scripts` diff, then trace the process/session and yield races called out in the prompt. I’ll keep the review read-only and report only failed fixes or newly introduced defects as findings.
exec
/bin/bash -lc 'git status --short --branch && git rev-parse --verify d0efde2''^{commit} && git rev-parse --verify 3590b46''^{commit} && sed -n '"'1,260p' project/reviews/gate2_infra_r1_prompt.md && sed -n '1,320p' project/reviews/gate2_infra_r1_out.md && git diff --stat d0efde2..3590b46 -- project/scripts && git diff --find-renames --find-copies --no-ext-diff d0efde2..3590b46 -- project/scripts" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
## looped...origin/main [ahead 4]
 M project/HANDOFF.md
?? project/reviews/gate2_infra_r1_out.md
?? project/reviews/gate2_infra_r1_prompt.md
?? project/reviews/gate2_infra_r2_out.md
?? project/reviews/gate2_infra_r2_prompt.md
d0efde239d31e20bab20c797bb74926faa183c79
3590b4641a9d856e2b85ebcba19c56add8bb532c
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
OpenAI Codex v0.175.0
--------
workdir: /mnt/sde/hyunbin/LoopedVOSR
model: gpt-5.6-sol
provider: openai
approval: on-request
sandbox: read-only
reasoning effort: xhigh
reasoning summaries: none
session id: 01a26976-a861-7000-bc27-e127e27f0a57
--------
user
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

warning: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.
codex
I’ll inspect the script-only diff, the standing rules, and the exact process/checkpoint interfaces they depend on. I’ll keep the review read-only and report only concrete, in-scope failure sequences.
exec
/bin/bash -lc "git status --short --branch && git rev-parse --verify HEAD && git branch --show-current && git diff --stat 6645601..d0efde2 -- project/scripts && git diff --name-status 6645601..d0efde2 -- project/scripts && find project/scripts -path 'project/scripts/tryrun_20261211' -prune -o -type f -print | sort" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
## looped...origin/main [ahead 3]
?? project/reviews/gate2_infra_r1_out.md
?? project/reviews/gate2_infra_r1_prompt.md
d0efde239d31e20bab20c797bb74926faa183c79
looped
 project/scripts/ours.sh                  |  20 ++++++
 project/scripts/pilot/env.sh             |  20 ++++++
 project/scripts/pilot/gpu_checks.sh      |  22 ++++++
 project/scripts/pilot/gpu_job.sh         |  17 +++++
 project/scripts/pilot/launch_train.sh    |  33 +++++++++
 project/scripts/pilot/track_eval.sh      |  29 ++++++++
 project/scripts/pilot/track_wave.sh      |  28 ++++++++
 project/scripts/pilot/wait_runs.sh       |  56 ++++++++++++++++
 project/scripts/prune_ckpts.sh           | 112 ++++++++++++++++++++++---------
 project/scripts/release_gpus.sh          |  46 ++++++-------
 project/scripts/tests/fake_nvidia_smi.sh |  10 +++
 project/scripts/tests/test_prune.sh      |  94 ++++++++++++++++++++++++++
 project/scripts/tests/test_yield.sh      |  96 ++++++++++++++++++++++++++
 project/scripts/yield_watch.sh           |  74 ++++++++++++++++++++
 14 files changed, 598 insertions(+), 59 deletions(-)
A	project/scripts/ours.sh
A	project/scripts/pilot/env.sh
A	project/scripts/pilot/gpu_checks.sh
A	project/scripts/pilot/gpu_job.sh
A	project/scripts/pilot/launch_train.sh
A	project/scripts/pilot/track_eval.sh
A	project/scripts/pilot/track_wave.sh
A	project/scripts/pilot/wait_runs.sh
M	project/scripts/prune_ckpts.sh
M	project/scripts/release_gpus.sh
A	project/scripts/tests/fake_nvidia_smi.sh
A	project/scripts/tests/test_prune.sh
A	project/scripts/tests/test_yield.sh
A	project/scripts/yield_watch.sh
project/scripts/ours.sh
project/scripts/pilot/env.sh
project/scripts/pilot/gpu_checks.sh
project/scripts/pilot/gpu_job.sh
project/scripts/pilot/launch_train.sh
project/scripts/pilot/track_eval.sh
project/scripts/pilot/track_wave.sh
project/scripts/pilot/wait_runs.sh
project/scripts/prune_ckpts.sh
project/scripts/release_gpus.sh
project/scripts/tests/fake_nvidia_smi.sh
project/scripts/tests/test_prune.sh
project/scripts/tests/test_yield.sh
project/scripts/yield_watch.sh

exec
/bin/bash -lc "(rg --files -g 'AGENTS.md' -g '"'!project/scripts/tryrun_20261211/**'"' . .. 2>/dev/null || true) && nl -ba project/HANDOFF.md && git diff --find-renames --find-copies --unified=80 6645601..d0efde2 -- project/scripts" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	# Looped VOSR — handoff
     2	
     3	Read this first. Then `project/plan.md` section 11 (11.11 onward for results, 11.13 for the gradient bug, 11.16–11.17 for the current design and protocol). The newest block here is the authoritative current state; older blocks go below it.
     4	
     5	---
     6	
     7	## State at Sat 2026-12-12 17:50 KST
     8	
     9	**Nothing of ours is running on any GPU, and nothing may start until the `lipforcing` session sends its all-clear.** Its reply of Sat 2026-12-12 17:15 KST to the new session: run at iteration 412 of 600, healthy; ends about Sun 2026-12-13 01:30–02:00 KST; its evaluation then uses GPUs 0–5 for about 30 minutes; all-clear around **02:30–03:00 KST Sunday**. Until then all 8 GPUs stay with it. The current session kept the name `looped_sr`, so the all-clear reaches it; a session with another name must message lipforcing. Lipforcing agreed to the plan (one card for checks, then all eight) and knows of no further GPU job of its own after its evaluation. The code is complete, reviewed and pushed. No valid result about looping exists yet.
    10	
    11	Found by the session that picked this up (2026-12-12 17:15–17:50 KST, CPU only):
    12	
    13	- **CPU tests:** 471 passed (all five files).
    14	- **Lipforcing's cap after the all-clear: add nothing to `/mnt/sde`** (about 65 GiB will be free there). The pilot scripts therefore use `TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp`.
    15	- **Pilot wrapper scripts** in `project/scripts/pilot/` (`env.sh`, `gpu_checks.sh`, `launch_train.sh`, `track_eval.sh`, `track_wave.sh`, `wait_runs.sh`). They only call the reviewed commands below with the options written here; they were not sent to Codex. After each launch, compare the run's `args.json` with its config.
    16	- **Tracking evaluations cannot share a card with training:** set A at 4 images per card peaks at 40 GB of 48 GB. With two 4-card runs per wave no card is free, so the 1000-step tracking evaluations of a wave run in the gap after it, spread over all 8 cards (`track_wave.sh`). During a wave, watch the training loss by pass count in `step_log.jsonl`. Wave 4 runs `A_loop_rms_bp2` alone; its 4 free cards take the step-5000 evaluations. `A_loop_rms_lr3` runs only if cards would otherwise idle.
    17	- **Disk budget on `/mnt/sdf` (539 GB free):** one checkpoint is 12 GB (8.1 GB resume state, 3.9 GB clean weights), so a finished 5,000-step run holds 60 GB. Set A's seven runs need 420 GB; sets B and C another 240 GB, which does not fit. Asked the user (2026-12-12 17:50) whether the resume state of the 1000–4000 checkpoints of a finished run may be deleted once its step-5000 checkpoint is complete (27.6 GB per run instead of 60). **No answer yet; do not delete without one.**
    18	
    19	### What is established
    20	
    21	- The released student `VOSR_0.5B_os` reproduces the paper on RealSR and ScreenSR with **AdaIN colour fix, light decoder, PSNR/SSIM on Y of BT.601 YCbCr**. These settings are locked for every evaluation (plan 11.7).
    22	- Fine-tuning alone (loss set A on SA-Text) moves the released student from PSNR 22.95 / LPIPS 0.254 to about 24.8 / 0.21 on 300 SA-Text lv2 images within 500–1,500 steps. This is the control `A_c1` and it is valid.
    23	- The two looped try-runs of 2026-12-11 are **invalid** (feedback layer trained only on 2-pass steps, plan 11.13). Their checkpoints are deleted; logs and evaluations are kept under `*_tryrun_gradbug` names.
    24	- Stage 0 on the released student: output forms in the last 4–5 of 28 blocks; student within 0.3–0.6 dB of its 25-step teacher (little headroom for set B); more sampling steps make it worse.
    25	
    26	### What exists on disk
    27	
    28	| Thing | Where |
    29	|---|---|
    30	| Repository (this tree) | `/mnt/sde/hyunbin/LoopedVOSR/VOSR`, branch `looped`, pushed to `main` and `wip` of `git@github.com-paulcho:paulcho98/LoopedVOSR.git` (private), all at `03ed324` plus this file |
    31	| Pristine upstream checkout | `/mnt/sde/hyunbin/LoopedVOSR/VOSR_upstream` (worktree at `upstream-base`, VOSR `516f292`) |
    32	| Python environment | `/mnt/sde/hyunbin/LoopedVOSR/env/bin/python` (uv venv, VOSR's pinned requirements, basicsr import patched) |
    33	| Model weights | `VOSR/preset/ckpts/` (student, teacher, SD2.1 VAE, light decoder, DINOv2, pyiqa and VGG weights) |
    34	| Training data | `/mnt/nvme1n1/unit_dataset/satext/train` (105,328 images); list at `/mnt/sde/hyunbin/LoopedVOSR/data/satext_train_list.txt` |
    35	| Benchmarks | plan 11.1 (SA-Text lv1–3, Real-Text, RealSR, ScreenSR) |
    36	| Run outputs | `/mnt/sdf/hyunbin/LoopedVOSR/runs/` — `A_c1` (control, stopped at step 1936, checkpoints 1000 and 1500, 2-GPU layout, resumed twice, unpaired) |
    37	| Evaluation outputs | `/mnt/sdf/hyunbin/LoopedVOSR/eval/` (try-run results are legacy units without manifests) |
    38	| TAIR OCR setup (the user's, do not modify) | `/mnt/nvme1n1/hyunbin/TAIR_eval` (also reachable as `/mnt/dataset1/hyunbin/TAIR_eval` through a symlink created 2026-12-12); envs `TESTR_tair`, `abcnet_tair` |
    39	| Review prompts and outputs | `project/reviews/` |
    40	| Still running | `prune_ckpts.sh watch 120` (PID 3372497, CPU only): deletes a step-ending-in-500 checkpoint once the next 1000-step one is complete. Harmless; `kill 3372497` stops it; restart with `setsid nohup ./prune_ckpts.sh watch 120 >> logs/prune.log 2>&1 &` from `/mnt/sde/hyunbin/LoopedVOSR` |
    41	
    42	The old paths `/mnt/sde/hyunbin/LoopedVOSR/{plan.md,reviews,release_gpus.sh,prune_ckpts.sh}` are symlinks into `VOSR/project/`.
    43	
    44	### Standing rules (all from the user)
    45	
    46	1. **`lipforcing` has full priority on GPUs and storage, always.** It is another Claude session of the same user (`ListAgents`, then `SendMessage` to `lipforcing`). Before any GPU launch: confirm the cards are empty, tell it which cards you take and for how long. When it asks for a card: `/mnt/sde/hyunbin/LoopedVOSR/release_gpus.sh <indices|all>`, check `nvidia-smi`, and reply with a one-line confirmation that those cards show no processes; it launches only after that. On first contact after this handoff, tell it this session's name, since it will address its all-clear to `looped_sr`.
    47	2. **GPUs:** when lipforcing does not need them, use all eight. Give one run several GPUs to finish it faster in preference to many runs in parallel. Never put a job on a card that has someone else's process.
    48	3. **Disk:** `/mnt/sde` is nearly full; keep LoopedVOSR there under 35 GB (now 21 GB) and write only code and small logs. All run outputs, checkpoints and evaluation outputs go to `/mnt/sdf/hyunbin/LoopedVOSR/`. The root disk, `/tmp` and home are 100% full: always export `TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp`, and keep caches under `/mnt/sde/hyunbin/LoopedVOSR`. Host RAM: stay under about 100 GB while lipforcing trains.
    49	4. **Checkpoints:** save every 500 steps (`--set checkpointing_steps=500`), keep only the 1000-step ones (the pruner does this). Evaluate only 1000-step checkpoints.
    50	5. **Deleting:** recursive `rm` is blocked by the user's settings. Delete by explicit file name and `rmdir`, after listing the targets, and ask first for anything not already covered by rule 4.
    51	6. **Git:** repo-local identity `paulcho98`; push through the SSH alias `github.com-paulcho`. The machine's global git identity and `gh` logins belong to other people: never use `gh`, and fetch public repos with `-c credential.helper= -c credential.https://github.com.helper=`. No attribution trailers. Commit each reviewed change as its own commit; `main` holds reviewed work, `wip` backs up everything.
    52	7. **Process (from `~/.claude` profile D):** this session (Fable) plans and arbitrates; nontrivial code goes to an Opus subagent; Codex reviews before the code runs. What worked here: one commit per piece, a review prompt file under `project/reviews/` naming that commit, dispatched with `setsid nohup env CODEX_HOME=/mnt/nvme1n1/hyunbin/codex_hb codex exec -m gpt-5.6-sol -c model_reasoning_effort="xhigh" -s read-only --skip-git-repo-check - < PROMPT > OUT 2>&1 &` from `/mnt/sde/hyunbin/LoopedVOSR`, plus a background waiter that greps OUT for a line starting with a verdict token unique to that round. Write prompt files with the file-writing tool, not a shell heredoc: a shell hook rejects commands whose text contains words such as "truncate". Treat findings as evidence: verify, fix real ones, rebut wrong ones. Do not spend rounds on hardening against tampering or files changing mid-run (user feedback).
    53	8. **Reporting:** the user asked for a report after the pilot, or earlier if a stop rule fires (plan 8, as amended in 11.4). Mark anything from an unreviewed or interrupted run as such.
    54	
    55	### Decisions already made by the user (do not re-ask)
    56	
    57	- Training data: SA-Text train with VOSR's own on-the-fly degradation.
    58	- Deciding benchmarks: SA-Text lv1–3 and Real-Text; RealSR and ScreenSR secondary; seven image metrics; three noise seeds.
    59	- OCR: secondary analysis only, outside the decision rule. Spotting with the TAIR protocol (TESTR and ABCNet v2), headline end-to-end F without lexicon plus detection F; for TESTR on Real-Text report the protocol's number (headline) and the one restricted to the 847 images. Recognition inside ground-truth regions with ABCNet v2's recogniser.
    60	- The design changes from the external review (plan 11.16): frozen-control-plus-feedback is the central experiment; two-pass gradient is an ablation; HQ − LQ residual feedback, feedback shuffling and the observation-consistency analysis are deferred.
    61	
    62	### Next steps, in order, once lipforcing gives the all-clear
    63	
    64	All commands run from `/mnt/sde/hyunbin/LoopedVOSR/VOSR` with (this is what `project/scripts/pilot/env.sh` sets):
    65	
    66	```bash
    67	export PYTHONPATH=. TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
    68	       TORCH_HOME=$PWD/preset/ckpts/torch_cache HF_HOME=/mnt/sde/hyunbin/LoopedVOSR/.hf_cache WANDB_MODE=disabled
    69	PY=/mnt/sde/hyunbin/LoopedVOSR/env/bin
    70	```
    71	
    72	The wrappers in `project/scripts/pilot/` run the steps below: `gpu_checks.sh g g g g` (step 2, the four scripts in parallel), `launch_train.sh <config> <run> <cards> <port> [key=value ...]` (step 3), `wait_runs.sh <log|ckpt> <step> <runs...>` (one line when the runs reach a step, stall, or a foreign process appears on a GPU), `track_eval.sh` and `track_wave.sh <jobs-file> <gpus...>` (step 4).
    73	
    74	1. **Coordinate.** Confirm all cards are empty, message `lipforcing` (rule 1).
    75	2. **GPU checks, one card, about 10 minutes. All must pass before any looped run.** None of these has ever run on a GPU.
    76	   - `CUDA_VISIBLE_DEVICES=<g> $PY/python tests/gpu_feedback_grad_check.py` (gradient fix on CUDA with compile on; looped modes and the un-looped control; sets A, B, C)
    77	   - `CUDA_VISIBLE_DEVICES=<g> $PY/python tests/gpu_zero_fuse_equiv.py` (zero-feedback equivalence in every mode)
    78	   - `CUDA_VISIBLE_DEVICES=<g> $PY/python stage0/assert_equivalence.py --loop_feedback hq` and again with `both`
    79	   - a few steps of `A_loop_hq` and of `A_loop_rms_bp2` on one card with `TORCH_LOGS=recompiles` (`--set max_train_steps=20 train_batch_size=<per-card> gradient_accumulation_steps=<32/per-card> output_dir=/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_<name>`): no recompile-limit hit; note step time and peak memory (set A fits 4 images per card with one gradient pass; the two-pass config uses 2).
    80	3. **Set A stage.** Four cards per run, same seed, uninterrupted, so each looped arm is paired with the fresh control (a resumed run loses pairing; `resume_events.jsonl` records resumes). Launch:
    81	   `CUDA_VISIBLE_DEVICES=a,b,c,d setsid nohup $PY/torchrun --nproc_per_node=4 --master_port <unique, not 29500> train_vosr_distill.py --config configs/looped/<name>.yml --set checkpointing_steps=500 > /mnt/sdf/hyunbin/LoopedVOSR/runs/<name>/launch.log 2>&1 &`
    82	   Do not trust `$!` after `setsid`; find the rank PIDs with `nvidia-smi`. To resume, rerun the identical command.
    83	   - Wave 1: `A_c1` into a NEW output folder (`--set output_dir=/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1_pilot`; the existing `runs/A_c1` is the unpaired try-run) and `A_loop_rms`.
    84	   - Wave 2: `A_loop_hq` and `A_loop` (plain).
    85	   - Wave 3, after the fresh control reaches step 5000: `A_fb_rms_frozen` and `A_fb_hq_frozen`, each with `--set pretrained_ckpt=<A_c1_pilot run dir>/checkpoints/checkpoint-00005000/clean_weights/ema_model.safetensors`.
    86	   - Wave 4: `A_loop_rms_bp2`; `A_loop_rms_lr3` if cards are free.
    87	   About 3.5 hours per pair at 5,000 steps (measured: about 2.4–2.7 s per step on four cards for set A).
    88	4. **Tracking at each 1000-step checkpoint** (300 SA-Text lv2 images, both raw and EMA weights):
    89	   `CUDA_VISIBLE_DEVICES=<g> $PY/python eval_looped.py --ckpt <run>/ldit_distill_* --step <N> --weights raw --datasets satext_lv2 --seeds 0 --n_steps 1 --n_loops 1 2 4 8 16 --color_fix adain --out_dir /mnt/sdf/hyunbin/LoopedVOSR/eval --nr_extra_seed -1 --limit 300 --diagnostics`
    90	   (`--ckpt` is the inner `ldit_distill_*` folder that holds `args.json`; controls take `--n_loops 1` and no `--diagnostics`; frozen runs add `--assert_same_backbone <control ckpt dir> --backbone_step 5000 --backbone_weights ema`.) Then `python -m looped_eval.analyze --tag <tag> [--control <control tag>] --datasets satext_lv2 --seeds 0`. Watch three things: the per-interval gains (1→2, 2→4, 4→8, 8→16), the correction diagnostics `r`, `a`, `G`, and the feedback magnitude `rho`. Extend a pair beyond 5,000 steps only if these are still rising.
    91	5. **At step 5000:** the locked full protocol (four deciding sets, seeds 0 1 2, defaults of `eval_looped.py`), then `--export_images` for seed 0 at 1, 2, 4, 8 passes and the OCR runners:
    92	   - spotting: `python -m looped_eval.ocr_tair` for `testr` and `abcnet` (never two jobs of one spotter in the same output folder);
    93	   - **first** run the region recogniser's agreement gate on a full SA-Text level and on Real-Text: `python -m looped_eval.ocr_abcnet --images <unit>_export --dataset <ds> --gpu <g> --out <dir> --agreement_with <abcnet spotting result.json>`; it exits non-zero if agreement on matched instances is below 0.80 or the region reader is right on fewer than 0.90 of the instances the protocol read correctly. Use no region number before it passes;
    94	   - `python -m looped_eval.ocr_analyze --a <1-pass result> --b <K-pass result>`.
    95	   This will be the first end-to-end run of both OCR runners; check `--help` of each for exact options.
    96	6. **Choose the feedback variant** for loss sets B and C from the set A stage, then `B_c1`, `B_loop`, `C_c1`, `C_loop` (per card: B 8 images, C 2 with accumulation; step times in plan 11.8 and the implementer's table in `reviews/`).
    97	7. **Redo with reviewed code before quoting:** `stage0/teacher_gap.py` (default weak strength is now 0.1), `stage0/block_probe.py` (with adain), and the released student on Real-Text and SA-Text lv3 (`--accept_legacy` for the units already written).
    98	8. **Report to the user** after the pilot.
    99	
   100	### Tests (CPU, no GPU needed)
   101	
   102	```bash
   103	cd /mnt/sde/hyunbin/LoopedVOSR/VOSR
   104	CUDA_VISIBLE_DEVICES="" TORCHDYNAMO_DISABLE=1 OMP_NUM_THREADS=8 PYTHONPATH=. ../env/bin/python -m pytest -q -p no:cacheprovider \
   105	  tests/test_looped.py tests/test_eval_core.py tests/test_eval_mech.py tests/test_eval_ocr.py tests/test_eval_abcnet.py
   106	```
   107	
   108	Last results (2026-12-12 17:35 KST): 471 passed in 5 minutes (all five files together).
   109	
   110	### Things a new session should know that are easy to miss
   111	
   112	- The Opus implementer threads of the previous session do not survive; brief new ones from the code, the tests and this file.
   113	- `train_batch_size` in the configs is the GLOBAL batch per micro-step (divided by the number of processes). The global batch of 32 comes from per-card batch × cards × accumulation.
   114	- `torch.compile` must stay on: with it disabled the looped set B runs out of memory at 8 per card.
   115	- Correction diagnostics are valid for one-step sampling only (`--diagnostics` refuses anything else).
   116	- ABCNet v2 region reads on CPU are smoke tests only (its CPU sampling code omits a half-pixel shift the CUDA path applies).
   117	- A looped model clears the autocast cache at the start of each gradient call and before its first gradient-carrying pass; the un-looped control never does and is bit-identical to upstream. Any new parametrised module used inside the loop must be covered by the autocast gradient tests.
   118	- Before making the repository public: add change notices to the three modified upstream files (Apache-2.0) and remove server paths and scheduling notes from `plan.md` and the review transcripts. The repository was briefly public on 2026-12-12.
diff --git a/project/scripts/ours.sh b/project/scripts/ours.sh
new file mode 100644
index 0000000..7698a4b
--- /dev/null
+++ b/project/scripts/ours.sh
@@ -0,0 +1,20 @@
+# Sourced by release_gpus.sh and yield_watch.sh: the one definition of "a LoopedVOSR process".
+# ours <pid>: true if the process is one of our jobs, i.e.
+#   - its environment carries LOOPEDVOSR_JOB=1 (exported by the pilot scripts that start GPU jobs,
+#     inherited by everything they start: torchrun ranks, dataloader workers, OCR spotters), or
+#   - its command line contains the project's Python env path or the queue scripts, or
+#   - its working directory is under the project root and it runs python/torchrun/eval/train
+#     (jobs launched as ../env/bin/python from inside the project).
+OURS_ENV_TAG="/mnt/sde/hyunbin/LoopedVOSR/env/bin/"
+ours() {
+  local cmd cwd
+  tr '\0' '\n' 2>/dev/null < "/proc/$1/environ" | grep -qx 'LOOPEDVOSR_JOB=1' && return 0
+  cmd=$(tr '\0' ' ' 2>/dev/null < "/proc/$1/cmdline") || return 1
+  [ -z "$cmd" ] && return 1
+  case "$cmd" in *"$OURS_ENV_TAG"*|*LoopedVOSR/logs/eval_queue*) return 0 ;; esac
+  cwd=$(readlink "/proc/$1/cwd" 2>/dev/null)
+  case "$cwd" in /mnt/sde/hyunbin/LoopedVOSR*)
+    case "$cmd" in *env/bin/python*|*torchrun*|*eval_looped.py*|*train_vosr_distill.py*|*stage0/*) return 0 ;; esac ;;
+  esac
+  return 1
+}
diff --git a/project/scripts/pilot/env.sh b/project/scripts/pilot/env.sh
new file mode 100644
index 0000000..a903868
--- /dev/null
+++ b/project/scripts/pilot/env.sh
@@ -0,0 +1,20 @@
+# Sourced by the pilot scripts. Environment of HANDOFF.md "Next steps", with one change:
+# TMPDIR is on /mnt/sdf, because lipforcing asked (2026-12-12) that nothing more be added to /mnt/sde.
+cd /mnt/sde/hyunbin/LoopedVOSR/VOSR || exit 1
+RUNS=/mnt/sdf/hyunbin/LoopedVOSR/runs
+EVAL=/mnt/sdf/hyunbin/LoopedVOSR/eval
+LOGS=/mnt/sdf/hyunbin/LoopedVOSR/logs
+mkdir -p /mnt/sdf/hyunbin/LoopedVOSR/.tmp "$LOGS"
+export PYTHONPATH=. TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
+       TORCH_HOME=$PWD/preset/ckpts/torch_cache HF_HOME=/mnt/sde/hyunbin/LoopedVOSR/.hf_cache \
+       WANDB_MODE=disabled PYTHONUNBUFFERED=1
+PY=/mnt/sde/hyunbin/LoopedVOSR/env/bin
+kst() { TZ=Asia/Seoul date '+%m-%d %H:%M:%S'; }
+run_dir() {  # run_dir <run-name>: the inner ldit_distill_* folder that holds args.json
+  local d; d=$(ls -d "$RUNS/$1"/ldit_distill_*/ 2>/dev/null | head -1); echo "${d%/}"
+}
+require_watcher() {  # borrowed-GPU rule: a GPU job starts only while yield_watch.sh is alive
+  local hb=$LOGS/yield_watch.heartbeat
+  [ -e "$hb" ] && [ $(( $(date +%s) - $(stat -c %Y "$hb") )) -le 30 ] && return 0
+  echo "yield_watch.sh is not running (no fresh $hb); start it before any GPU job"; exit 3
+}
diff --git a/project/scripts/pilot/gpu_checks.sh b/project/scripts/pilot/gpu_checks.sh
new file mode 100755
index 0000000..1408653
--- /dev/null
+++ b/project/scripts/pilot/gpu_checks.sh
@@ -0,0 +1,22 @@
+#!/usr/bin/env bash
+# The four GPU checks of HANDOFF.md step 2, one per card, in parallel. All must pass before any looped run.
+# usage: gpu_checks.sh <gpu> <gpu> <gpu> <gpu>
+# Prints one "name exit=N" line per check and ends with CHECKS_ALL_PASS or CHECKS_FAILED.
+set -u
+. "$(dirname "$(readlink -f "$0")")/env.sh"
+export LOOPEDVOSR_JOB=1   # marks this job and its children as ours (project/scripts/ours.sh)
+require_watcher
+[ $# -eq 4 ] || { echo "usage: $0 g g g g"; exit 2; }
+D=$LOGS/gpu_checks_$(TZ=Asia/Seoul date +%m%d_%H%M); mkdir -p "$D"
+run() {  # run <name> <gpu> <command...>
+  local name=$1 gpu=$2; shift 2
+  ( CUDA_VISIBLE_DEVICES=$gpu "$@" > "$D/$name.log" 2>&1; echo "$name exit=$?" >> "$D/status.txt" ) &
+}
+run grad_check "$1" $PY/python tests/gpu_feedback_grad_check.py
+run zero_fuse  "$2" $PY/python tests/gpu_zero_fuse_equiv.py
+run equiv_hq   "$3" $PY/python stage0/assert_equivalence.py --loop_feedback hq
+run equiv_both "$4" $PY/python stage0/assert_equivalence.py --loop_feedback both
+wait
+echo "logs: $D"
+sort "$D/status.txt"
+if [ "$(grep -c 'exit=0$' "$D/status.txt")" -eq 4 ]; then echo CHECKS_ALL_PASS; else echo CHECKS_FAILED; exit 1; fi
diff --git a/project/scripts/pilot/gpu_job.sh b/project/scripts/pilot/gpu_job.sh
new file mode 100755
index 0000000..4471fe8
--- /dev/null
+++ b/project/scripts/pilot/gpu_job.sh
@@ -0,0 +1,17 @@
+#!/usr/bin/env bash
+# Run one ad-hoc GPU command (full evaluation, OCR runner, stage 0 rerun) as a LoopedVOSR job:
+# marked as ours for yield_watch.sh / release_gpus.sh, and only while the yield watcher is alive.
+# usage: gpu_job.sh <gpu> <log-file> <command...>     (runs from the VOSR dir)
+# Prints "JOB exit=N sec=S <log-file>" when the command ends.
+set -u
+. "$(dirname "$(readlink -f "$0")")/env.sh"
+export LOOPEDVOSR_JOB=1   # marks this job and its children as ours (project/scripts/ours.sh)
+require_watcher
+[ $# -ge 3 ] || { echo "usage: $0 <gpu> <log-file> <command...>"; exit 2; }
 project/scripts/pilot/env.sh          |  7 ++-
 project/scripts/pilot/gpu_checks.sh   |  4 +-
 project/scripts/pilot/launch_train.sh | 22 ++++----
 project/scripts/pilot/track_wave.sh   | 33 +++++++-----
 project/scripts/pilot/wait_runs.sh    | 44 ++++++++++------
 project/scripts/tests/test_yield.sh   | 99 +++++++++++++++++++++++++++--------
 project/scripts/yield_watch.sh        | 57 +++++++++++---------
 7 files changed, 177 insertions(+), 89 deletions(-)
diff --git a/project/scripts/pilot/env.sh b/project/scripts/pilot/env.sh
index a903868..3236880 100644
--- a/project/scripts/pilot/env.sh
+++ b/project/scripts/pilot/env.sh
@@ -1,9 +1,12 @@
 # Sourced by the pilot scripts. Environment of HANDOFF.md "Next steps", with one change:
 # TMPDIR is on /mnt/sdf, because lipforcing asked (2026-12-12) that nothing more be added to /mnt/sde.
 cd /mnt/sde/hyunbin/LoopedVOSR/VOSR || exit 1
-RUNS=/mnt/sdf/hyunbin/LoopedVOSR/runs
+RUNS=${RUNS_OVERRIDE:-/mnt/sdf/hyunbin/LoopedVOSR/runs}   # *_OVERRIDE: tests only, under .tmp/
 EVAL=/mnt/sdf/hyunbin/LoopedVOSR/eval
-LOGS=/mnt/sdf/hyunbin/LoopedVOSR/logs
+LOGS=${LOGS_OVERRIDE:-/mnt/sdf/hyunbin/LoopedVOSR/logs}
+for _o in "${RUNS_OVERRIDE:-}" "${LOGS_OVERRIDE:-}"; do
+  case "$_o" in ""|/mnt/sdf/hyunbin/LoopedVOSR/.tmp/?*) ;; *) echo "refusing override $_o (tests only, under .tmp/)"; exit 2 ;; esac
+done
 mkdir -p /mnt/sdf/hyunbin/LoopedVOSR/.tmp "$LOGS"
 export PYTHONPATH=. TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
        TORCH_HOME=$PWD/preset/ckpts/torch_cache HF_HOME=/mnt/sde/hyunbin/LoopedVOSR/.hf_cache \
diff --git a/project/scripts/pilot/gpu_checks.sh b/project/scripts/pilot/gpu_checks.sh
index 1408653..f991a9d 100755
--- a/project/scripts/pilot/gpu_checks.sh
+++ b/project/scripts/pilot/gpu_checks.sh
@@ -8,9 +8,9 @@ export LOOPEDVOSR_JOB=1   # marks this job and its children as ours (project/scr
 require_watcher
 [ $# -eq 4 ] || { echo "usage: $0 g g g g"; exit 2; }
 D=$LOGS/gpu_checks_$(TZ=Asia/Seoul date +%m%d_%H%M); mkdir -p "$D"
-run() {  # run <name> <gpu> <command...>
+run() {  # run <name> <gpu> <command...>; each check in its own session, so yielding one card kills only it
   local name=$1 gpu=$2; shift 2
-  ( CUDA_VISIBLE_DEVICES=$gpu "$@" > "$D/$name.log" 2>&1; echo "$name exit=$?" >> "$D/status.txt" ) &
+  ( CUDA_VISIBLE_DEVICES=$gpu setsid -w "$@" > "$D/$name.log" 2>&1; echo "$name exit=$?" >> "$D/status.txt" ) &
 }
 run grad_check "$1" $PY/python tests/gpu_feedback_grad_check.py
 run zero_fuse  "$2" $PY/python tests/gpu_zero_fuse_equiv.py
diff --git a/project/scripts/pilot/launch_train.sh b/project/scripts/pilot/launch_train.sh
index ae4f2ca..e58d42e 100755
--- a/project/scripts/pilot/launch_train.sh
+++ b/project/scripts/pilot/launch_train.sh
@@ -1,21 +1,28 @@
 #!/usr/bin/env bash
-# Launch (or resume: rerun the identical command) one training run, detached.
+# Launch (or resume: rerun the identical command) one training run, detached, always through torchrun.
 # usage: launch_train.sh <config-name> <run-name> <cards, e.g. 0,1,2,3> <master_port> [key=value ...]
 #   config-name: configs/looped/<config-name>.yml
 #   run-name:    output folder under runs/. When it differs from the config name, output_dir is overridden.
-#   key=value:   further --set overrides (e.g. pretrained_ckpt=..., max_train_steps=20)
+#   key=value:   further --set overrides (e.g. pretrained_ckpt=..., max_train_steps=20);
+#                checkpointing_steps= and output_dir= are refused (the wrapper sets them).
 # checkpointing_steps=500 is always set (user ruling; the pruner keeps the 1000-step ones).
+# Writes the current size of $LOGS/yield_events.log to <run>/yield_cursor, so wait_runs.sh also sees a
+# yield that happens before it starts.
 set -u
 . "$(dirname "$(readlink -f "$0")")/env.sh"
 export LOOPEDVOSR_JOB=1   # marks this job and its children as ours (project/scripts/ours.sh)
-require_watcher
 [ $# -ge 4 ] || { echo "usage: $0 <config> <run> <cards> <port> [key=value ...]"; exit 2; }
 CFG=$1; RUN=$2; CARDS=$3; PORT=$4; shift 4
 [ -f "configs/looped/$CFG.yml" ] || { echo "no config configs/looped/$CFG.yml"; exit 2; }
 [ "$PORT" != 29500 ] || { echo "pick a master port other than 29500"; exit 2; }
+for kv in "$@"; do
+  case "$kv" in checkpointing_steps=*|output_dir=*) echo "refusing override $kv (set by this wrapper)"; exit 2 ;; esac
+done
+require_watcher
 NP=$(echo "$CARDS" | tr ',' '\n' | grep -c .)
 OUT=$RUNS/$RUN
 mkdir -p "$OUT"
+stat -c %s "$LOGS/yield_events.log" 2>/dev/null > "$OUT/yield_cursor" || echo 0 > "$OUT/yield_cursor"
 SET=(checkpointing_steps=500)
 [ "$RUN" = "$CFG" ] || SET+=("output_dir=$OUT")
 SET+=("$@")
@@ -23,11 +30,6 @@ SET+=("$@")
   echo "[$(kst) KST] cards=$CARDS nproc=$NP port=$PORT commit=$(git rev-parse HEAD) set: ${SET[*]}"
   git status --short | grep -v '^??' | sed 's/^/  uncommitted: /'
 } >> "$OUT/launch_info.txt"
-if [ "$NP" -eq 1 ]; then
-  CUDA_VISIBLE_DEVICES=$CARDS setsid nohup $PY/python train_vosr_distill.py \
-    --config "configs/looped/$CFG.yml" --set "${SET[@]}" >> "$OUT/launch.log" 2>&1 &
-else
-  CUDA_VISIBLE_DEVICES=$CARDS setsid nohup $PY/torchrun --nproc_per_node="$NP" --master_port "$PORT" train_vosr_distill.py \
-    --config "configs/looped/$CFG.yml" --set "${SET[@]}" >> "$OUT/launch.log" 2>&1 &
-fi
+CUDA_VISIBLE_DEVICES=$CARDS setsid nohup $PY/torchrun --nproc_per_node="$NP" --master_port "$PORT" train_vosr_distill.py \
+  --config "configs/looped/$CFG.yml" --set "${SET[@]}" >> "$OUT/launch.log" 2>&1 &
 echo "launched $RUN on cards $CARDS (log $OUT/launch.log)"
diff --git a/project/scripts/pilot/track_wave.sh b/project/scripts/pilot/track_wave.sh
index 3dfbaa9..00d904c 100755
--- a/project/scripts/pilot/track_wave.sh
+++ b/project/scripts/pilot/track_wave.sh
@@ -4,25 +4,34 @@
 # usage: track_wave.sh <jobs-file> <gpu> [<gpu> ...]
 #   jobs-file lines: <run-name> <step> <raw|ema> <looped|control|frozen> [control-run-name]
 # Prints each job's TRACK line and ends with TRACK_WAVE_DONE ok=<n> failed=<n>.
+# Each per-card worker (its queue loop included) runs in its own session (internal: --worker <gpu> <queue>),
+# so yielding one card kills only that card's worker and nothing new starts on that card.
 set -u
 HERE=$(dirname "$(readlink -f "$0")")
 . "$HERE/env.sh"
 export LOOPEDVOSR_JOB=1   # marks this job and its children as ours (project/scripts/ours.sh)
-require_watcher
-[ $# -ge 2 ] || { echo "usage: $0 <jobs-file> <gpu> [<gpu> ...]"; exit 2; }
-JOBS=$1; shift
-Q=$LOGS/track/queue_$(TZ=Asia/Seoul date +%m%d_%H%M%S).txt; mkdir -p "$LOGS/track"
-grep -v '^\s*\(#\|$\)' "$JOBS" > "$Q"
-RES=$Q.results; : > "$RES"
-worker() {
-  local gpu=$1 line
+if [ "${1:-}" = --worker ]; then
+  gpu=$2; Q=$3
   while true; do
     line=$(flock "$Q.lock" sh -c 'head -n 1 "$0"; sed -i 1d "$0"' "$Q")
     [ -n "$line" ] || break
     # shellcheck disable=SC2086
-    "$HERE/track_eval.sh" "$gpu" $line | tee -a "$RES"
+    "$HERE/track_eval.sh" "$gpu" $line | tee -a "$Q.results"
   done
-}
-for g in "$@"; do worker "$g" & done
-wait
+  exit 0
+fi
+[ $# -ge 2 ] || { echo "usage: $0 <jobs-file> <gpu> [<gpu> ...]"; exit 2; }
+require_watcher
+JOBS=$1; shift
+Q=$LOGS/track/queue_$(TZ=Asia/Seoul date +%m%d_%H%M%S).txt; mkdir -p "$LOGS/track"
+grep -v '^\s*\(#\|$\)' "$JOBS" > "$Q"
+RES=$Q.results; : > "$RES"
+pids=()
+for g in "$@"; do setsid -w "$HERE/track_wave.sh" --worker "$g" "$Q" & pids+=($!); done
+i=0
+for g in "$@"; do
+  wait "${pids[$i]}"; rc=$?
+  [ $rc -eq 0 ] || echo "TRACK_WORKER gpu=$g exit=$rc (worker killed, e.g. by a yield; its card took no further jobs)" | tee -a "$RES"
+  i=$((i + 1))
+done
 echo "TRACK_WAVE_DONE ok=$(grep -c 'exit=0 ' "$RES") failed=$(grep -vc 'exit=0 ' "$RES")"
diff --git a/project/scripts/pilot/wait_runs.sh b/project/scripts/pilot/wait_runs.sh
index 46c2b17..aa2c387 100755
--- a/project/scripts/pilot/wait_runs.sh
+++ b/project/scripts/pilot/wait_runs.sh
@@ -1,49 +1,61 @@
 #!/usr/bin/env bash
 # Block until the named runs reach a step, or something needs attention. Prints ONE line and exits.
-# usage: wait_runs.sh <log|ckpt> <step> <run-name> [<run-name> ...]
-#   log  N: every run's step_log.jsonl has reached step N
-#   ckpt N: every run's checkpoint-N is completely written (sizes stable)
+# usage: wait_runs.sh <log|ckpt> <N> <run-name> [<run-name> ...]
+#   log  N: every run has completed N updates. step_log.jsonl records the step index before it is
+#           incremented (a 5,000-update run ends with "step": 4999), so a record s means s+1 updates.
+#   ckpt N: every run's checkpoint-N clean_weights/ is completely written (sizes stable, no file open)
 # Lines printed:
-#   REACHED <mode> <N>: <run>=<last step> ...
-#   STALLED <run> last_step=<n> (no step logged for 15 minutes; crash or hang)
-#   YIELD_EVENT <newest YIELD line of $LOGS/yield_events.log>   (yield_watch.sh killed one of our jobs)
+#   REACHED <mode> <N>: <run>=<completed updates> ...
+#   STALLED <run> updates=<n> (no step logged for 15 minutes; crash or hang)
+#   YIELD_EVENT <newest YIELD line of $LOGS/yield_events.log>   (yield_watch.sh killed one of our jobs;
+#               counted from the smallest <run>/yield_cursor written at launch, else from now)
 #   WATCHER_DEAD   (yield_watch.sh's heartbeat is older than 90 seconds)
 # Exit codes: REACHED 0, STALLED 1, YIELD_EVENT 4, WATCHER_DEAD 5. Polls every 30 seconds.
+# tests: LOGS_OVERRIDE, RUNS_OVERRIDE (pilot/env.sh)
 set -u
 . "$(dirname "$(readlink -f "$0")")/env.sh"
-LOGS=${LOGS_OVERRIDE:-$LOGS}   # tests
 MODE=$1; N=$2; shift 2
 EV=$LOGS/yield_events.log
 ev_size() { stat -c %s "$EV" 2>/dev/null || echo 0; }
 EV0=$(ev_size)
-last_step() {  # last step in a run's step log, or -1
-  local f; f=$(run_dir "$1")/step_log.jsonl
-  [ -s "$f" ] && tail -n 1 "$f" | sed -n 's/.*"step": *\([0-9]*\).*/\1/p' || echo -1
+for r in "$@"; do
+  c=$(cat "$RUNS/$r/yield_cursor" 2>/dev/null)
+  [[ "$c" =~ ^[0-9]+$ ]] && [ "$c" -lt "$EV0" ] && EV0=$c
+done
+updates() {  # completed updates of a run (last logged step + 1), or 0
+  local f s; f=$(run_dir "$1")/step_log.jsonl
+  s=$([ -s "$f" ] && tail -n 1 "$f" | sed -n 's/.*"step": *\([0-9]*\).*/\1/p')
+  echo $(( ${s:--1} + 1 ))
 }
 log_age() {  # seconds since the step log (or, before it exists, the launch log) was written
   local f; f=$(run_dir "$1")/step_log.jsonl; [ -e "$f" ] || f=$RUNS/$1/launch.log
   [ -e "$f" ] && echo $(( $(date +%s) - $(stat -c %Y "$f") )) || echo 0
 }
+in_use() {  # is any process holding a file of folder $1 open? (as in prune_ckpts.sh)
+  local p
+  for p in /proc/[0-9]*; do ls -l "$p/fd" 2>/dev/null | grep -qF -- "$1/" && return 0; done
+  return 1
+}
 ckpt_done() {  # clean_weights/ is the last thing a checkpoint writes; the pruner may already have removed the resume state
   local d s1 s2; d=$(run_dir "$1")/checkpoints/checkpoint-$(printf %08d "$N")
   [ -s "$d/clean_weights/ema_model.safetensors" ] && [ -s "$d/clean_weights/model.safetensors" ] || return 1
   s1=$(stat -c %s "$d/clean_weights/ema_model.safetensors" "$d/clean_weights/model.safetensors" | tr '\n' ' ')
   sleep 20
   s2=$(stat -c %s "$d/clean_weights/ema_model.safetensors" "$d/clean_weights/model.safetensors" | tr '\n' ' ')
-  [ "$s1" = "$s2" ]
+  [ "$s1" = "$s2" ] && ! in_use "$d"
 }
 while true; do
   all=1; summary=""
   for r in "$@"; do
-    s=$(last_step "$r"); s=${s:--1}; summary="$summary $r=$s"
-    if [ "$MODE" = ckpt ]; then ckpt_done "$r" || all=0; else [ "$s" -ge "$N" ] || all=0; fi
+    u=$(updates "$r"); summary="$summary $r=$u"
+    if [ "$MODE" = ckpt ]; then ckpt_done "$r" || all=0; else [ "$u" -ge "$N" ] || all=0; fi
   done
   [ $all -eq 1 ] && { echo "REACHED $MODE $N:$summary"; exit 0; }
   for r in "$@"; do
-    s=$(last_step "$r"); s=${s:--1}
+    u=$(updates "$r")
     if [ "$MODE" = ckpt ] && ckpt_done "$r"; then continue; fi
-    if [ "$MODE" = log ] && [ "$s" -ge "$N" ]; then continue; fi
-    [ "$(log_age "$r")" -gt 900 ] && { echo "STALLED $r last_step=$s"; exit 1; }
+    if [ "$MODE" = log ] && [ "$u" -ge "$N" ]; then continue; fi
+    [ "$(log_age "$r")" -gt 900 ] && { echo "STALLED $r updates=$u"; exit 1; }
   done
   if [ "$(ev_size)" -gt "$EV0" ]; then
     echo "YIELD_EVENT $(grep 'YIELD gpu=' "$EV" | tail -n 1 | cut -c1-400)"; exit 4
diff --git a/project/scripts/tests/test_yield.sh b/project/scripts/tests/test_yield.sh
index 5dc7b32..d82a7b7 100755
--- a/project/scripts/tests/test_yield.sh
+++ b/project/scripts/tests/test_yield.sh
@@ -1,32 +1,42 @@
 #!/usr/bin/env bash
-# CPU-only test of yield_watch.sh (+ release_gpus.sh, ours.sh) and of wait_runs.sh's YIELD_EVENT exit.
-# A fake nvidia-smi (NVSMI) lists sleep processes: "our" runs carry LOOPEDVOSR_JOB=1, each in its own
-# session (one run of two sleeps on fake GPU 3, one on fake GPU 5); an unmarked sleep is another user.
-# Only processes this test started are ever signalled. Prints one PASS/FAIL line per case.
+# CPU-only test of yield_watch.sh (+ release_gpus.sh, ours.sh), wait_runs.sh and launch_train.sh's
+# argument checks. A fake nvidia-smi (NVSMI) lists sleep processes: "our" runs carry LOOPEDVOSR_JOB=1,
+# each in its own session (one run of two sleeps on fake GPU 3, one on fake GPU 5); an unmarked sleep
+# is another user. Only processes this test started are ever signalled; nothing is launched on a GPU.
+# Prints one PASS/FAIL line per case.
 set -u
 export LC_ALL=C TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp
-unset DRY_RUN LOOPEDVOSR_JOB LOGS_OVERRIDE
+unset DRY_RUN LOOPEDVOSR_JOB LOGS_OVERRIDE RUNS_OVERRIDE
 S=$(dirname "$(dirname "$(readlink -f "$0")")")   # project/scripts
 T=$TMPDIR/yield_test_$$
 export NVSMI=$S/tests/fake_nvidia_smi.sh FAKE_SMI_DIR=$T
-CASES="foreign_elsewhere ours_alone ghost dry smi_fail yield wait"
-fails=0; ALL=""; APPENDER=""
+CASES="foreign_elsewhere ours_alone ghost zombie dry smi_fail yield wait wr cursor launch"
+CK=$T/runs/fck/ldit_distill_t/checkpoints/checkpoint-00001000
+fails=0; ALL=""; APPENDER=""; HOLDER=""
 check() { if eval "$2"; then echo "PASS $1"; else echo "FAIL $1"; fails=$((fails + 1)); fi; }
 alive() { local s; s=$(ps -o stat= -p "$1" 2>/dev/null); [ -n "$s" ] && [ "${s:0:1}" != Z ]; }
 all_alive() { local p; for p in "$@"; do alive "$p" || return 1; done; }
 none_alive() { local p; for p in "$@"; do alive "$p" && return 1; done; return 0; }
 apps() { local r; : > "$T/apps.csv"; for r in "$@"; do echo "$r" >> "$T/apps.csv"; done; }
-watch_once() { LOGS_OVERRIDE=$T/logs_$1 "$S/yield_watch.sh" --once 1; }   # watch_once <case>
+watch_once() { LOGS_OVERRIDE=$T/logs_$1 "$S/yield_watch.sh" --once; }   # watch_once <case>: a single poll
 nyield() { grep -c "^\[.*\] YIELD gpu=" "$T/logs_$1/yield_events.log" 2>/dev/null; }
+waiter() {  # waiter <logs-case> <timeout> <args...>: run wait_runs.sh against the test folders
+  local c=$1 t=$2; shift 2
+  LOGS_OVERRIDE=$T/logs_$c RUNS_OVERRIDE=$T/runs timeout "$t" "$S/pilot/wait_runs.sh" "$@" > "$T/wr.out" 2>&1
+}
 
 cleanup() {  # stop our own test processes by pid; delete files by name, folders with rmdir
   local p c f
-  for p in $ALL $APPENDER; do alive "$p" && kill "$p" 2>/dev/null; done
+  for p in $ALL $APPENDER $HOLDER; do alive "$p" && kill "$p" 2>/dev/null; done
   for c in $CASES; do
     for f in yield_events.log yield_watch.log yield_watch.heartbeat; do rm -f -- "$T/logs_$c/$f"; done
     [ -d "$T/logs_$c" ] && rmdir "$T/logs_$c"
   done
-  for f in gpus.csv apps.csv fail r3sh r3a r3b r5sh r5a fsh wr.out; do rm -f -- "$T/$f"; done
+  for f in gpus.csv apps.csv fail r3sh r3a r3b r5sh r5a fsh zp zc wr.out job.log; do rm -f -- "$T/$f"; done
+  rm -f -- "$T/runs/flog/ldit_distill_t/step_log.jsonl" "$CK/clean_weights/ema_model.safetensors" \
+           "$CK/clean_weights/model.safetensors" "$T/runs/fy/yield_cursor"
+  rmdir "$CK/clean_weights" "$CK" "$T/runs/fck/ldit_distill_t/checkpoints" "$T/runs/fck/ldit_distill_t" "$T/runs/fck" \
+        "$T/runs/flog/ldit_distill_t" "$T/runs/flog" "$T/runs/fy" "$T/runs" 2>/dev/null
   rmdir "$T" || echo "NOTE: $T not empty after cleanup"
 }
 trap cleanup EXIT
@@ -34,13 +44,17 @@ mkdir -p "$T"; for c in $CASES; do mkdir -p "$T/logs_$c"; done
 for i in 0 1 2 3 4 5 6 7; do echo "$i, GPU-fake-$i"; done > "$T/gpus.csv"
 apps
 
-# Start the stand-ins, double-forked so they are not this shell's children (no zombies when killed).
+# Stand-ins, double-forked so they are not this shell's children (no zombies when killed). ZP is one
+# of ours whose child ZC has exited and is never reaped: ZC stays a zombie (a process of ours that just exited).
 ( env LOOPEDVOSR_JOB=1 setsid sh -c 'echo $$ > "$0/r3sh"; sleep 3001 & echo $! > "$0/r3a"; sleep 3002 & echo $! > "$0/r3b"; wait' "$T" 2>/dev/null & )
 ( env LOOPEDVOSR_JOB=1 setsid sh -c 'echo $$ > "$0/r5sh"; sleep 3005 & echo $! > "$0/r5a"; wait' "$T" 2>/dev/null & )
 ( cd "$T" || exit; sh -c 'echo $$ > "$0/fsh"; exec sleep 3009' "$T" 2>/dev/null & )
-for i in $(seq 50); do [ -s "$T/r3b" ] && [ -s "$T/r5a" ] && [ -s "$T/fsh" ] && break; sleep 0.1; done
+( env LOOPEDVOSR_JOB=1 setsid sh -c 'sleep 0.2 & echo $! > "$0/zc"; echo $$ > "$0/zp"; exec sleep 3011' "$T" 2>/dev/null & )
+for i in $(seq 50); do [ -s "$T/r3b" ] && [ -s "$T/r5a" ] && [ -s "$T/fsh" ] && [ -s "$T/zp" ] && break; sleep 0.1; done
+sleep 0.5
 R3SH=$(cat "$T/r3sh"); R3A=$(cat "$T/r3a"); R3B=$(cat "$T/r3b"); R5SH=$(cat "$T/r5sh"); R5A=$(cat "$T/r5a"); F=$(cat "$T/fsh")
-ALL="$R3SH $R3A $R3B $R5SH $R5A $F"
+ZP=$(cat "$T/zp"); ZC=$(cat "$T/zc")
+ALL="$R3SH $R3A $R3B $R5SH $R5A $F $ZP"
 # Safety: each of our runs must be in its own session, not in this shell's.
 MYSID=$(ps -o sid= -p $$ | tr -d ' ')
 if [ "$(ps -o sid= -p "$R3A" | tr -d ' ')" != "$R3SH" ] || [ "$(ps -o sid= -p "$R5A" | tr -d ' ')" != "$R5SH" ] \
@@ -61,6 +75,11 @@ apps "GPU-fake-3, $R3A" "GPU-fake-3, $R3B" "GPU-fake-3, $GHOST"
 watch_once ghost
 check "listed pid with no /proc entry ignored" 'all_alive $ALL && [ ! -s "$T/logs_ghost/yield_events.log" ]'
 
+apps "GPU-fake-3, $R3A" "GPU-fake-3, $R3B" "GPU-fake-3, $ZC"
+watch_once zombie
+check "listed pid of ours that has just exited (zombie) not taken for a foreign process" \
+  '[ "$(ps -o stat= -p "$ZC" | cut -c1)" = Z ] && all_alive $ALL && [ ! -s "$T/logs_zombie/yield_events.log" ]'
+
 apps "GPU-fake-3, $R3A" "GPU-fake-3, $R3B" "GPU-fake-3, $F" "GPU-fake-5, $R5A"
 DRY_RUN=1 watch_once dry
 want=$(echo $R3SH $R3A $R3B | tr ' ' '\n' | sort -u | tr '\n' ' ')
@@ -68,29 +87,65 @@ check "DRY_RUN=1: nothing killed, DRY YIELD logged, targets exactly our GPU-3 se
   'all_alive $ALL && grep -q "DRY YIELD gpu=3 foreign_pid=$F " "$T/logs_dry/yield_events.log" && [ "$(nyield dry)" = 0 ] && grep -qx "DRY RUN would TERM: $want" "$T/logs_dry/yield_events.log"'
 [ $fails -eq 0 ] || { echo "aborting before the case that kills"; exit 1; }
 
+touch -d '2026-01-01 00:00:00' "$T/logs_smi_fail/yield_watch.heartbeat"; old=$(stat -c %Y "$T/logs_smi_fail/yield_watch.heartbeat")
 touch "$T/fail"
-watch_once smi_fail
+LOGS_OVERRIDE=$T/logs_smi_fail timeout 3.5 "$S/yield_watch.sh" 1   # about four failing polls in one streak
 rm -f -- "$T/fail"
-check "nvidia-smi failure: poll skipped, logged once, heartbeat touched" \
-  'all_alive $ALL && [ "$(grep -c "nvidia-smi failed" "$T/logs_smi_fail/yield_watch.log")" = 1 ] && [ -e "$T/logs_smi_fail/yield_watch.heartbeat" ] && [ ! -s "$T/logs_smi_fail/yield_events.log" ]'
+check "nvidia-smi failure: logged once per streak, heartbeat NOT touched" \
+  'all_alive $ALL && [ "$(grep -c "nvidia-smi failed" "$T/logs_smi_fail/yield_watch.log")" = 1 ] && [ "$(stat -c %Y "$T/logs_smi_fail/yield_watch.heartbeat")" = "$old" ] && [ ! -s "$T/logs_smi_fail/yield_events.log" ]'
+LOGS_OVERRIDE=$T/logs_smi_fail "$S/pilot/gpu_job.sh" 0 "$T/job.log" true > /dev/null 2>&1; rc=$?
+check "stale heartbeat: require_watcher refuses a new job (exit 3)" '[ $rc = 3 ] && [ ! -e "$T/job.log" ]'
+waiter smi_fail 60 log 999999 no_such_run_yield_test; rc=$?
+check "stale heartbeat: wait_runs.sh reports WATCHER_DEAD (exit 5)" '[ $rc = 5 ] && grep -q "^WATCHER_DEAD" "$T/wr.out"'
 
 apps "GPU-fake-3, $R3A" "GPU-fake-3, $R3B" "GPU-fake-3, $F" "GPU-fake-5, $R5A"
 watch_once yield
-check "co-located on GPU 3: our GPU-3 session dead, GPU-5 run and foreign process alive, one YIELD line" \
-  'none_alive $R3SH $R3A $R3B && all_alive $R5SH $R5A $F && [ "$(nyield yield)" = 1 ] && grep -q "YIELD gpu=3 foreign_pid=$F foreign_cmd=sleep 3009 foreign_cwd=$T ours=$R3A:sleep 3001; $R3B:sleep 3002$" "$T/logs_yield/yield_events.log"'
+check "a single poll yields GPU 3: our GPU-3 session dead, the GPU-5 run (own session) and the foreign process alive, one YIELD line" \
+  'none_alive $R3SH $R3A $R3B && all_alive $R5SH $R5A $F && [ "$(nyield yield)" = 1 ] && grep -q "YIELD gpu=3 foreign_pid=$F foreign_cmd=sleep 3009 foreign_cwd=$T ours=$R3A:sleep 3001; $R3B:sleep 3002$" "$T/logs_yield/yield_events.log" && [ -e "$T/logs_yield/yield_watch.heartbeat" ]'
 sed 's/^/    | /' "$T/logs_yield/yield_events.log"
 
-touch "$T/logs_wait/yield_watch.heartbeat"   # wait_runs.sh needs a live watcher (fresh heartbeat)
+# --- wait_runs.sh (RUNS_OVERRIDE / LOGS_OVERRIDE point at the test folders)
+for c in wait wr cursor; do touch "$T/logs_$c/yield_watch.heartbeat"; done   # a live watcher
+mkdir -p "$T/runs/flog/ldit_distill_t" "$CK/clean_weights" "$T/runs/fy"
+printf '{"step": 4998, "loss": 1}\n{"step": 4999, "loss": 1}\n' > "$T/runs/flog/ldit_distill_t/step_log.jsonl"
+waiter wr 60 log 5000 flog; rc=$?
+check "wait_runs.sh log 5000: REACHED on a step log ending at 4999" '[ $rc = 0 ] && [ "$(cat "$T/wr.out")" = "REACHED log 5000: flog=5000" ]'
+
+printf x > "$CK/clean_weights/ema_model.safetensors"; printf x > "$CK/clean_weights/model.safetensors"
+sleep 300 < "$CK/clean_weights/ema_model.safetensors" & HOLDER=$!
+sleep 0.5
+waiter wr 30 ckpt 1000 fck; rc=$?
+kill "$HOLDER"; wait "$HOLDER" 2>/dev/null; HOLDER=""
+touch "$T/logs_wr/yield_watch.heartbeat"
+waiter wr 60 ckpt 1000 fck; rc2=$?
+check "wait_runs.sh ckpt: refuses a checkpoint with a file held open, REACHED once it is closed" \
+  '[ $rc = 124 ] && [ $rc2 = 0 ] && [ "$(cat "$T/wr.out")" = "REACHED ckpt 1000: fck=0" ]'
+
+echo 0 > "$T/runs/fy/yield_cursor"   # what launch_train.sh writes while the yield log is still empty
+echo "[12-12 00:00:01 KST] YIELD gpu=2 foreign_pid=2 before the waiter" >> "$T/logs_cursor/yield_events.log"
+waiter cursor 60 log 999999 fy; rc=$?
+check "wait_runs.sh reports a YIELD_EVENT logged between the launch's cursor and its own start" \
+  '[ $rc = 4 ] && [ "$(cat "$T/wr.out")" = "YIELD_EVENT [12-12 00:00:01 KST] YIELD gpu=2 foreign_pid=2 before the waiter" ]'
+
 ( sleep 3; echo "[12-12 00:00:00 KST] YIELD gpu=9 foreign_pid=1 test line" >> "$T/logs_wait/yield_events.log" ) & APPENDER=$!
-LOGS_OVERRIDE=$T/logs_wait timeout 60 "$S/pilot/wait_runs.sh" log 999999 no_such_run_yield_test > "$T/wr.out" 2>&1; rc=$?
+waiter wait 60 log 999999 no_such_run_yield_test; rc=$?
 wait "$APPENDER"; APPENDER=""
-check "wait_runs.sh exits 4 with YIELD_EVENT when the yield log grows" \
+check "wait_runs.sh exits 4 with YIELD_EVENT when the yield log grows (run without cursor)" \
   '[ $rc = 4 ] && [ "$(cat "$T/wr.out")" = "YIELD_EVENT [12-12 00:00:00 KST] YIELD gpu=9 foreign_pid=1 test line" ]'
 
 rm -f -- "$T/logs_wait/yield_watch.heartbeat"
-LOGS_OVERRIDE=$T/logs_wait timeout 60 "$S/pilot/wait_runs.sh" log 999999 no_such_run_yield_test > "$T/wr.out" 2>&1; rc=$?
+waiter wait 60 log 999999 no_such_run_yield_test; rc=$?
 check "wait_runs.sh exits 5 with WATCHER_DEAD when the watcher's heartbeat is missing" \
   '[ $rc = 5 ] && grep -q "^WATCHER_DEAD" "$T/wr.out"'
 
+# --- launch_train.sh refuses the wrapper's own settings. Guard: logs_launch has no heartbeat, so even
+# a broken check would stop at require_watcher (exit 3) before anything starts.
+[ ! -e "$T/logs_launch/yield_watch.heartbeat" ] || { echo "FAIL guard: heartbeat in logs_launch"; exit 1; }
+for kv in output_dir=/mnt/sdf/hyunbin/LoopedVOSR/.tmp/x checkpointing_steps=1000; do
+  out=$(LOGS_OVERRIDE=$T/logs_launch RUNS_OVERRIDE=$T/runs "$S/pilot/launch_train.sh" A_c1 launch_test_run 0 29999 "$kv" 2>&1); rc=$?
+  check "launch_train.sh exits 2 on ${kv%%=*}= without starting anything" \
+    '[ $rc = 2 ] && [[ "$out" == "refusing override $kv"* ]] && [ ! -e "$T/runs/launch_test_run" ]'
+done
+
 [ $fails -eq 0 ] && echo "ALL PASS" || echo "$fails FAILED"
 [ $fails -eq 0 ]
diff --git a/project/scripts/yield_watch.sh b/project/scripts/yield_watch.sh
index 2b76ac9..431863d 100755
--- a/project/scripts/yield_watch.sh
+++ b/project/scripts/yield_watch.sh
@@ -5,70 +5,77 @@
 # never restarted. The other process is never signalled.
 #
 # Each poll lists the compute processes per GPU index; a pid with no /proc entry (or a zombie) is
-# ignored. A GPU index holding at least one of our processes and at least one that is not ours on
-# two consecutive polls is yielded. Events go to $LOGS/yield_events.log (one YIELD line, then the
-# output of release_gpus.sh); the watcher's own messages to $LOGS/yield_watch.log; every poll
-# touches $LOGS/yield_watch.heartbeat.
+# ignored. The first poll that shows a GPU index holding at least one of our processes and at least
+# one that is not ours yields that index, after re-checking just before the kill that the other
+# process is still there and still not ours, and that one of ours is still alive. Events go to
+# $LOGS/yield_events.log (one YIELD line, then the output of release_gpus.sh); the watcher's own
+# messages to $LOGS/yield_watch.log. $LOGS/yield_watch.heartbeat is touched after every successful
+# poll only, so a failing nvidia-smi makes the watcher look dead (require_watcher, wait_runs.sh).
 #
-# usage: setsid nohup yield_watch.sh [poll-seconds, default 5] > /dev/null 2>&1 &   # forever
-#        yield_watch.sh --once [poll-seconds]   # one decision: two polls, poll-seconds apart
-#        DRY_RUN=1 yield_watch.sh ...           # log "DRY YIELD" lines, kill nothing
-# tests: NVSMI overrides the nvidia-smi command, LOGS_OVERRIDE the log folder.
+# usage: setsid nohup yield_watch.sh [poll-seconds, default 3] > /dev/null 2>&1 &   # forever
+#        yield_watch.sh --once     # a single poll
+#        DRY_RUN=1 yield_watch.sh ...   # log "DRY YIELD" lines, kill nothing
+# tests: NVSMI overrides the nvidia-smi command, LOGS_OVERRIDE the log folder (pilot/env.sh).
 set -u
 HERE=$(dirname "$(readlink -f "$0")")
 . "$HERE/pilot/env.sh"   # $LOGS, kst; this watcher is not a job, so no LOOPEDVOSR_JOB here
 . "$HERE/ours.sh"
-LOGS=${LOGS_OVERRIDE:-$LOGS}; mkdir -p "$LOGS"
 NVSMI=${NVSMI:-nvidia-smi}
 ONCE=0; [ "${1:-}" = --once ] && { ONCE=1; shift; }
-POLL=${1:-5}
+POLL=${1:-3}
 DRY=${DRY_RUN:-0}
 EV=$LOGS/yield_events.log
 say() { echo "[$(kst) KST] $*" >> "$LOGS/yield_watch.log"; }
 cmdline() { local c; c=$(tr '\0' ' ' 2>/dev/null < "/proc/$1/cmdline"); echo "${c% }"; }
+live() { [ -n "$(cmdline "$1")" ]; }   # has a /proc entry and is not a zombie
 
 poll() {  # print "<idx> <pid> ours|foreign" per live GPU process; fail if nvidia-smi fails
   local map apps uuid pid idx
   map=$("$NVSMI" --query-gpu=index,uuid --format=csv,noheader 2>/dev/null) || return 1
   apps=$("$NVSMI" --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null) || return 1
   while IFS=', ' read -r uuid pid; do
-    [ -n "$pid" ] && [ -n "$(cmdline "$pid")" ] || continue   # no /proc entry (or a zombie): ignore
+    [ -n "$pid" ] && live "$pid" || continue   # no /proc entry (or a zombie): ignore
     idx=$(awk -F', ' -v u="$uuid" '$2==u{print $1}' <<< "$map")
-    if ours "$pid"; then echo "${idx:-?} $pid ours"; else echo "${idx:-?} $pid foreign"; fi
+    if ours "$pid"; then echo "${idx:-?} $pid ours"
+    elif live "$pid"; then echo "${idx:-?} $pid foreign"   # re-read: one of ours exiting meanwhile is ignored
+    fi
   done <<< "$apps"
   return 0
 }
 
 dry_done=" "
 yield() {  # yield GPU $1; $2 = this poll's rows
-  local idx=$1 f o="" p tag=YIELD c
-  f=$(awk -v i="$idx" '$1==i && $3=="foreign"{print $2; exit}' <<< "$2")
-  if [ "$DRY" = 1 ]; then   # a dry run logs each (card, foreign pid) once instead of every two polls
+  local idx=$1 f="" o="" p tag=YIELD c alive=0
+  for p in $(awk -v i="$idx" '$1==i && $3=="foreign"{print $2}' <<< "$2"); do   # re-validate now
+    live "$p" && ! ours "$p" && { f=$p; break; }
+  done
+  for p in $(awk -v i="$idx" '$1==i && $3=="ours"{print $2}' <<< "$2"); do
+    c=$(cmdline "$p"); [ -n "$c" ] && { alive=1; o="$o$p:${c:0:200}; "; }
+  done
+  [ -n "$f" ] && [ $alive = 1 ] || { say "gpu $idx: conflict gone before the yield (foreign=${f:-none} ours_alive=$alive)"; return; }
+  if [ "$DRY" = 1 ]; then   # a dry run logs each (card, foreign pid) once instead of every poll
     case "$dry_done" in *" $idx:$f "*) return ;; esac
     dry_done="$dry_done$idx:$f "; tag="DRY YIELD"
   fi
-  for p in $(awk -v i="$idx" '$1==i && $3=="ours"{print $2}' <<< "$2"); do c=$(cmdline "$p"); o="$o$p:${c:0:200}; "; done
   c=$(cmdline "$f")
   echo "[$(kst) KST] $tag gpu=$idx foreign_pid=$f foreign_cmd=${c:0:160} foreign_cwd=$(readlink "/proc/$f/cwd" 2>/dev/null || echo '?') ours=${o%; }" >> "$EV"
   DRY_RUN=$DRY "$HERE/release_gpus.sh" "$idx" >> "$EV" 2>&1
 }
 
 say "start (poll ${POLL}s, once=$ONCE, dry=$DRY, pid $$)"
-prev=" "; failing=0; n=0
+failing=0
 while true; do
-  touch "$LOGS/yield_watch.heartbeat"
   if rows=$(poll); then
+    touch "$LOGS/yield_watch.heartbeat"
     [ $failing = 1 ] && say "nvidia-smi answers again"
-    failing=0; cur=" "
+    failing=0
     for idx in $(awk '{print $1}' <<< "$rows" | sort -u); do
-      grep -q "^$idx .* ours$" <<< "$rows" && grep -q "^$idx .* foreign$" <<< "$rows" || continue
-      case "$prev" in *" $idx "*) yield "$idx" "$rows" ;; *) cur="$cur$idx " ;; esac
+      grep -q "^$idx .* ours$" <<< "$rows" && grep -q "^$idx .* foreign$" <<< "$rows" && yield "$idx" "$rows"
     done
-    prev=$cur
   else
-    [ $failing = 0 ] && say "nvidia-smi failed; skipping polls until it answers again"
-    failing=1; prev=" "
+    [ $failing = 0 ] && say "nvidia-smi failed; heartbeat not touched until it answers again"
+    failing=1
   fi
-  n=$((n + 1)); [ $ONCE = 1 ] && [ $n -ge 2 ] && break
+  [ $ONCE = 1 ] && break
   sleep "$POLL"
 done

codex
The worktree has unrelated review artifacts and a modified handoff, so I’m anchoring all code conclusions to commit `3590b46` rather than the working tree. The first combined output was truncated; I’m narrowing the inspection to the eight original findings and each changed script with numbered lines.
exec
/bin/bash -lc 'git rev-parse HEAD && tail -n 220 project/reviews/gate2_infra_r1_out.md && git diff --name-status d0efde2..3590b46 -- project/scripts && git diff --numstat d0efde2..3590b46 -- project/scripts' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
3590b4641a9d856e2b85ebcba19c56add8bb532c

Sequence:

1. A poll sees both one of our processes and a live foreign process on a card.
2. The watcher merely records the card in `prev`.
3. The foreign job finishes before the next five-second poll.
4. The second poll has no mixed ownership, so the watcher never calls `release_gpus.sh`, even though it directly observed the policy-triggering event.

A process beginning just after a poll also waits almost ten seconds before the first signal.

Smallest fix: yield on the first successful poll containing a live mixed-ownership card. The existing `/proc` check already rejects stale PIDs.

### INF-03 — major — Independent per-card jobs share a session and are killed together

Files: [release_gpus.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/release_gpus.sh:35), lines 35–42; [gpu_checks.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/gpu_checks.sh:11), lines 11–19; [track_wave.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/track_wave.sh:17), lines 17–27.

Sequence:

1. `gpu_checks.sh` starts four background checks, or `track_wave.sh` starts one worker per card.
2. Background jobs receive distinct process groups but remain in the wrapper’s single session.
3. A foreign process appears on one card.
4. `release_gpus.sh` takes the GPU process’s session ID and selects every marked process in that session.
5. All four checks, or every active tracking evaluation and worker, are signalled—including jobs on uncontested cards.

The detached `setsid` training launches do not have this problem: each training run has its own session.

Smallest fix: give each logical per-card worker its own session. For `track_wave.sh`, the whole worker—including its sequential queue loop—must own the session, so killing it also prevents another evaluation from starting on the now-taken card.

### INF-04 — major — `wait_runs.sh log 5000` can never report completion

File: [wait_runs.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/wait_runs.sh:19), lines 19–21 and 37–46.

Sequence:

1. Training records `"step": global_step` before incrementing `global_step`.
2. A 5,000-update run therefore ends with log step `4999`, immediately before creating checkpoint 5000.
3. `wait_runs.sh log 5000 ...` requires the recorded value to be at least 5000.
4. No more records are written, so it eventually reports `STALLED` rather than `REACHED`.

The existing run data confirms that logging starts at step 0.

Smallest fix: interpret a recorded step `s` as `s + 1` completed updates, or compare the raw record against `N - 1`.

### INF-05 — major — Checkpoint mode can report `REACHED` while weights remain open for writing

File: [wait_runs.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/wait_runs.sh:27), lines 27–33 and 39–41.

Sequence:

1. The background checkpoint thread creates `ema_model.safetensors` and begins writing it.
2. The writer is descheduled or storage I/O stalls for at least 20 seconds.
3. Both sampled file sizes are unchanged even though the file remains open and incomplete.
4. `ckpt_done` returns success and can immediately print `REACHED`; evaluation then receives a partial safetensors file.

The cleaner avoids this exact condition by checking open file descriptors after its size-settle check.

Smallest fix: reuse the cleaner’s `in_use` check and require that no process has any file in the checkpoint open after the size comparison.

### INF-06 — major — A yield immediately before the waiter starts is permanently missed

File: [wait_runs.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/wait_runs.sh:16), lines 16–18 and 48–50.

Sequence:

1. `launch_train.sh` returns after detaching a run.
2. Before the operator starts `wait_runs.sh`, the watcher detects a collision, kills the run, and appends a yield event.
3. `wait_runs.sh` initializes `EV0` to the already-enlarged file size.
4. That event can never satisfy `ev_size > EV0`; the operator gets `STALLED` roughly fifteen minutes later instead of an immediate `YIELD_EVENT`.

Smallest fix: record the yield-log cursor when each run is launched and have `wait_runs.sh` start from the oldest requested run’s cursor, rather than from its own invocation time.

### INF-07 — major — Caller overrides can defeat the wrapper’s mandatory settings

File: [launch_train.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/launch_train.sh:19), lines 19–21 and 27–31.

Sequence:

1. The wrapper puts `checkpointing_steps=500` and its calculated `output_dir` into `SET`.
2. It then appends caller overrides afterward.
3. The Python override parser processes them in order, so a later `checkpointing_steps=2500` or `output_dir=...` wins.
4. The launched run can omit required 500-step checkpoints or write outside the directory named by `<run-name>`.

Smallest fix: reject `checkpointing_steps` and `output_dir` in caller overrides, or append the mandatory values after all caller-provided values.

### INF-08 — minor — Single-card training does not use `torchrun`

File: [launch_train.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/launch_train.sh:26), lines 26–31.

For one card, the wrapper runs `python train_vosr_distill.py` directly and ignores the supplied master port. Thus the one-card smoke runs do not exercise the same torchrun/distributed initialization path promised by the wrapper and used by pilot training.

Smallest fix: always invoke `torchrun`, using `--nproc_per_node=1` for a single card.

## Areas found sound

- Cleaner: sound. It confines real operation to the runs root, skips `smoke_*`/`upstream_*`, preserves the latest complete checkpoint, checks that its files are stable and no longer open, preserves all 1000-step clean weights, and deletes only explicitly named files plus empty directories.
- Yield/release: `ours.sh` correctly recognizes the exported marker, including inherited OCR subprocesses. A still-visible rank from a detached `setsid torchrun` launch leads to the whole training session being selected, while foreign processes are filtered out.
- Wrappers: `track_eval.sh` resolves the requested run, step, raw/EMA file, control/looped/frozen settings, and frozen control checkpoint correctly for the described one-inner-directory layout.
- Tests: the tests’ assertions are capable of failing, and under their normal PID-specific temporary setup they signal or delete only resources they create. I reviewed them statically and ran read-only shell syntax checks; I did not execute their intentional signal/delete operations.

INFRAR1_VERDICT: FINDINGS
tokens used
116,568
## Findings

### INF-01 — major — A failing GPU query still produces a healthy heartbeat

Files: [yield_watch.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/yield_watch.sh:58), lines 58–70; [env.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/env.sh:16), lines 16–19; [wait_runs.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/wait_runs.sh:51), lines 51–53.

Sequence:

1. `nvidia-smi` begins returning errors.
2. The watcher touches its heartbeat before the failed query and continues doing so every poll.
3. `require_watcher` accepts the fresh heartbeat, and `wait_runs.sh` does not report `WATCHER_DEAD`.
4. GPU jobs can therefore start and continue while the watcher is unable to see a foreign process. This condition can persist indefinitely.

Smallest fix: update the heartbeat only after a successful complete poll, or maintain a separate “last successful poll” timestamp and use that in `require_watcher` and `wait_runs.sh`.

### INF-02 — major — An observed foreign process is ignored unless it survives two polls

File: [yield_watch.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/yield_watch.sh:57), lines 57–67.

Sequence:

1. A poll sees both one of our processes and a live foreign process on a card.
2. The watcher merely records the card in `prev`.
3. The foreign job finishes before the next five-second poll.
4. The second poll has no mixed ownership, so the watcher never calls `release_gpus.sh`, even though it directly observed the policy-triggering event.

A process beginning just after a poll also waits almost ten seconds before the first signal.

Smallest fix: yield on the first successful poll containing a live mixed-ownership card. The existing `/proc` check already rejects stale PIDs.

### INF-03 — major — Independent per-card jobs share a session and are killed together

Files: [release_gpus.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/release_gpus.sh:35), lines 35–42; [gpu_checks.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/gpu_checks.sh:11), lines 11–19; [track_wave.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/track_wave.sh:17), lines 17–27.

Sequence:

1. `gpu_checks.sh` starts four background checks, or `track_wave.sh` starts one worker per card.
2. Background jobs receive distinct process groups but remain in the wrapper’s single session.
3. A foreign process appears on one card.
4. `release_gpus.sh` takes the GPU process’s session ID and selects every marked process in that session.
5. All four checks, or every active tracking evaluation and worker, are signalled—including jobs on uncontested cards.

The detached `setsid` training launches do not have this problem: each training run has its own session.

Smallest fix: give each logical per-card worker its own session. For `track_wave.sh`, the whole worker—including its sequential queue loop—must own the session, so killing it also prevents another evaluation from starting on the now-taken card.

### INF-04 — major — `wait_runs.sh log 5000` can never report completion

File: [wait_runs.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/wait_runs.sh:19), lines 19–21 and 37–46.

Sequence:

1. Training records `"step": global_step` before incrementing `global_step`.
2. A 5,000-update run therefore ends with log step `4999`, immediately before creating checkpoint 5000.
3. `wait_runs.sh log 5000 ...` requires the recorded value to be at least 5000.
4. No more records are written, so it eventually reports `STALLED` rather than `REACHED`.

The existing run data confirms that logging starts at step 0.

Smallest fix: interpret a recorded step `s` as `s + 1` completed updates, or compare the raw record against `N - 1`.

### INF-05 — major — Checkpoint mode can report `REACHED` while weights remain open for writing

File: [wait_runs.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/wait_runs.sh:27), lines 27–33 and 39–41.

Sequence:

1. The background checkpoint thread creates `ema_model.safetensors` and begins writing it.
2. The writer is descheduled or storage I/O stalls for at least 20 seconds.
3. Both sampled file sizes are unchanged even though the file remains open and incomplete.
4. `ckpt_done` returns success and can immediately print `REACHED`; evaluation then receives a partial safetensors file.

The cleaner avoids this exact condition by checking open file descriptors after its size-settle check.

Smallest fix: reuse the cleaner’s `in_use` check and require that no process has any file in the checkpoint open after the size comparison.

### INF-06 — major — A yield immediately before the waiter starts is permanently missed

File: [wait_runs.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/wait_runs.sh:16), lines 16–18 and 48–50.

Sequence:

1. `launch_train.sh` returns after detaching a run.
2. Before the operator starts `wait_runs.sh`, the watcher detects a collision, kills the run, and appends a yield event.
3. `wait_runs.sh` initializes `EV0` to the already-enlarged file size.
4. That event can never satisfy `ev_size > EV0`; the operator gets `STALLED` roughly fifteen minutes later instead of an immediate `YIELD_EVENT`.

Smallest fix: record the yield-log cursor when each run is launched and have `wait_runs.sh` start from the oldest requested run’s cursor, rather than from its own invocation time.

### INF-07 — major — Caller overrides can defeat the wrapper’s mandatory settings

File: [launch_train.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/launch_train.sh:19), lines 19–21 and 27–31.

Sequence:

1. The wrapper puts `checkpointing_steps=500` and its calculated `output_dir` into `SET`.
2. It then appends caller overrides afterward.
3. The Python override parser processes them in order, so a later `checkpointing_steps=2500` or `output_dir=...` wins.
4. The launched run can omit required 500-step checkpoints or write outside the directory named by `<run-name>`.

Smallest fix: reject `checkpointing_steps` and `output_dir` in caller overrides, or append the mandatory values after all caller-provided values.

### INF-08 — minor — Single-card training does not use `torchrun`

File: [launch_train.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/launch_train.sh:26), lines 26–31.

For one card, the wrapper runs `python train_vosr_distill.py` directly and ignores the supplied master port. Thus the one-card smoke runs do not exercise the same torchrun/distributed initialization path promised by the wrapper and used by pilot training.

Smallest fix: always invoke `torchrun`, using `--nproc_per_node=1` for a single card.

## Areas found sound

- Cleaner: sound. It confines real operation to the runs root, skips `smoke_*`/`upstream_*`, preserves the latest complete checkpoint, checks that its files are stable and no longer open, preserves all 1000-step clean weights, and deletes only explicitly named files plus empty directories.
- Yield/release: `ours.sh` correctly recognizes the exported marker, including inherited OCR subprocesses. A still-visible rank from a detached `setsid torchrun` launch leads to the whole training session being selected, while foreign processes are filtered out.
- Wrappers: `track_eval.sh` resolves the requested run, step, raw/EMA file, control/looped/frozen settings, and frozen control checkpoint correctly for the described one-inner-directory layout.
- Tests: the tests’ assertions are capable of failing, and under their normal PID-specific temporary setup they signal or delete only resources they create. I reviewed them statically and ran read-only shell syntax checks; I did not execute their intentional signal/delete operations.

INFRAR1_VERDICT: FINDINGS
M	project/scripts/pilot/env.sh
M	project/scripts/pilot/gpu_checks.sh
M	project/scripts/pilot/launch_train.sh
M	project/scripts/pilot/track_wave.sh
M	project/scripts/pilot/wait_runs.sh
M	project/scripts/tests/test_yield.sh
M	project/scripts/yield_watch.sh
5	2	project/scripts/pilot/env.sh
2	2	project/scripts/pilot/gpu_checks.sh
12	10	project/scripts/pilot/launch_train.sh
21	12	project/scripts/pilot/track_wave.sh
28	16	project/scripts/pilot/wait_runs.sh
77	22	project/scripts/tests/test_yield.sh
32	25	project/scripts/yield_watch.sh

exec
/bin/bash -lc 'for f in project/scripts/yield_watch.sh project/scripts/release_gpus.sh project/scripts/ours.sh project/scripts/pilot/env.sh project/scripts/pilot/gpu_checks.sh project/scripts/pilot/gpu_job.sh project/scripts/pilot/launch_train.sh project/scripts/pilot/track_eval.sh project/scripts/pilot/track_wave.sh project/scripts/pilot/wait_runs.sh; do echo "===== $f @3590b46 ====="; git show 3590b46:"$f" | nl -ba; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
===== project/scripts/yield_watch.sh @3590b46 =====
     1	#!/usr/bin/env bash
     2	# Borrowed-GPU rule (user, 2026-12-12): our jobs have no priority. If a process that is not ours
     3	# (ours.sh) appears on a GPU that one of our jobs holds, we yield that GPU at once: our job on that
     4	# card is killed (release_gpus.sh <idx>: its whole session, since a multi-GPU run dies as one) and is
     5	# never restarted. The other process is never signalled.
     6	#
     7	# Each poll lists the compute processes per GPU index; a pid with no /proc entry (or a zombie) is
     8	# ignored. The first poll that shows a GPU index holding at least one of our processes and at least
     9	# one that is not ours yields that index, after re-checking just before the kill that the other
    10	# process is still there and still not ours, and that one of ours is still alive. Events go to
    11	# $LOGS/yield_events.log (one YIELD line, then the output of release_gpus.sh); the watcher's own
    12	# messages to $LOGS/yield_watch.log. $LOGS/yield_watch.heartbeat is touched after every successful
    13	# poll only, so a failing nvidia-smi makes the watcher look dead (require_watcher, wait_runs.sh).
    14	#
    15	# usage: setsid nohup yield_watch.sh [poll-seconds, default 3] > /dev/null 2>&1 &   # forever
    16	#        yield_watch.sh --once     # a single poll
    17	#        DRY_RUN=1 yield_watch.sh ...   # log "DRY YIELD" lines, kill nothing
    18	# tests: NVSMI overrides the nvidia-smi command, LOGS_OVERRIDE the log folder (pilot/env.sh).
    19	set -u
    20	HERE=$(dirname "$(readlink -f "$0")")
    21	. "$HERE/pilot/env.sh"   # $LOGS, kst; this watcher is not a job, so no LOOPEDVOSR_JOB here
    22	. "$HERE/ours.sh"
    23	NVSMI=${NVSMI:-nvidia-smi}
    24	ONCE=0; [ "${1:-}" = --once ] && { ONCE=1; shift; }
    25	POLL=${1:-3}
    26	DRY=${DRY_RUN:-0}
    27	EV=$LOGS/yield_events.log
    28	say() { echo "[$(kst) KST] $*" >> "$LOGS/yield_watch.log"; }
    29	cmdline() { local c; c=$(tr '\0' ' ' 2>/dev/null < "/proc/$1/cmdline"); echo "${c% }"; }
    30	live() { [ -n "$(cmdline "$1")" ]; }   # has a /proc entry and is not a zombie
    31	
    32	poll() {  # print "<idx> <pid> ours|foreign" per live GPU process; fail if nvidia-smi fails
    33	  local map apps uuid pid idx
    34	  map=$("$NVSMI" --query-gpu=index,uuid --format=csv,noheader 2>/dev/null) || return 1
    35	  apps=$("$NVSMI" --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null) || return 1
    36	  while IFS=', ' read -r uuid pid; do
    37	    [ -n "$pid" ] && live "$pid" || continue   # no /proc entry (or a zombie): ignore
    38	    idx=$(awk -F', ' -v u="$uuid" '$2==u{print $1}' <<< "$map")
    39	    if ours "$pid"; then echo "${idx:-?} $pid ours"
    40	    elif live "$pid"; then echo "${idx:-?} $pid foreign"   # re-read: one of ours exiting meanwhile is ignored
    41	    fi
    42	  done <<< "$apps"
    43	  return 0
    44	}
    45	
    46	dry_done=" "
    47	yield() {  # yield GPU $1; $2 = this poll's rows
    48	  local idx=$1 f="" o="" p tag=YIELD c alive=0
    49	  for p in $(awk -v i="$idx" '$1==i && $3=="foreign"{print $2}' <<< "$2"); do   # re-validate now
    50	    live "$p" && ! ours "$p" && { f=$p; break; }
    51	  done
    52	  for p in $(awk -v i="$idx" '$1==i && $3=="ours"{print $2}' <<< "$2"); do
    53	    c=$(cmdline "$p"); [ -n "$c" ] && { alive=1; o="$o$p:${c:0:200}; "; }
    54	  done
    55	  [ -n "$f" ] && [ $alive = 1 ] || { say "gpu $idx: conflict gone before the yield (foreign=${f:-none} ours_alive=$alive)"; return; }
    56	  if [ "$DRY" = 1 ]; then   # a dry run logs each (card, foreign pid) once instead of every poll
    57	    case "$dry_done" in *" $idx:$f "*) return ;; esac
    58	    dry_done="$dry_done$idx:$f "; tag="DRY YIELD"
    59	  fi
    60	  c=$(cmdline "$f")
    61	  echo "[$(kst) KST] $tag gpu=$idx foreign_pid=$f foreign_cmd=${c:0:160} foreign_cwd=$(readlink "/proc/$f/cwd" 2>/dev/null || echo '?') ours=${o%; }" >> "$EV"
    62	  DRY_RUN=$DRY "$HERE/release_gpus.sh" "$idx" >> "$EV" 2>&1
    63	}
    64	
    65	say "start (poll ${POLL}s, once=$ONCE, dry=$DRY, pid $$)"
    66	failing=0
    67	while true; do
    68	  if rows=$(poll); then
    69	    touch "$LOGS/yield_watch.heartbeat"
    70	    [ $failing = 1 ] && say "nvidia-smi answers again"
    71	    failing=0
    72	    for idx in $(awk '{print $1}' <<< "$rows" | sort -u); do
    73	      grep -q "^$idx .* ours$" <<< "$rows" && grep -q "^$idx .* foreign$" <<< "$rows" && yield "$idx" "$rows"
    74	    done
    75	  else
    76	    [ $failing = 0 ] && say "nvidia-smi failed; heartbeat not touched until it answers again"
    77	    failing=1
    78	  fi
    79	  [ $ONCE = 1 ] && break
    80	  sleep "$POLL"
    81	done
===== project/scripts/release_gpus.sh @3590b46 =====
     1	#!/usr/bin/env bash
     2	# Kill every LoopedVOSR process holding the given GPUs (or all LoopedVOSR GPU work with "all"),
     3	# then print what is left on the cards. Only touches our own jobs, as defined by ours.sh.
     4	#
     5	# usage: release_gpus.sh all        # everything of ours, every card
     6	#        release_gpus.sh 0 3        # only our processes that hold GPU 0 or GPU 3
     7	#        DRY_RUN=1 release_gpus.sh 3   # print the targets, signal nothing
     8	# NVSMI overrides the nvidia-smi command (tests).
     9	set -u
    10	. "$(dirname "$(readlink -f "$0")")/ours.sh"
    11	NVSMI=${NVSMI:-nvidia-smi}
    12	
    13	SELF_TREE=" $$ $PPID $(ps -o ppid= -p $PPID 2>/dev/null | tr -d ' ') "
    14	mine() {  # ours, but never this script or its caller
    15	  case "$SELF_TREE" in *" $1 "*) return 1 ;; esac
    16	  ours "$1"
    17	}
    18	
    19	pids_all() {  # every process of ours (launchers, ranks, dataloader workers)
    20	  for d in /proc/[0-9]*; do p=${d#/proc/}; mine "$p" && echo "$p"; done
    21	}
    22	
    23	pids_on_gpus() {  # our processes holding the listed GPU indices
    24	  local want=" $* " map
    25	  map=$("$NVSMI" --query-gpu=index,uuid --format=csv,noheader)
    26	  "$NVSMI" --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null | while IFS=', ' read -r uuid pid; do
    27	    idx=$(awk -F', ' -v u="$uuid" '$2==u{print $1}' <<< "$map")
    28	    case "$want" in *" $idx "*) mine "$pid" && echo "$pid" ;; esac
    29	  done
    30	}
    31	
    32	if [ "${1:-}" = "all" ]; then
    33	  targets=$(pids_all)
    34	else
    35	  seeds=$(pids_on_gpus "$@")
    36	  # a multi-GPU run must die as a whole: take the whole session of each seed PID
    37	  targets=""
    38	  for p in $seeds; do
    39	    sid=$(ps -o sid= -p "$p" 2>/dev/null | tr -d ' ')
    40	    [ -n "$sid" ] && for q in $(ps -o pid= -s "$sid" 2>/dev/null); do mine "$q" && targets="$targets $q"; done
    41	    targets="$targets $p"
    42	  done
    43	fi
    44	targets=$(echo $targets | tr ' ' '\n' | sort -u | tr '\n' ' ')
    45	
    46	if [ -z "${targets// }" ]; then
    47	  echo "nothing of ours to kill"
    48	elif [ "${DRY_RUN:-0}" = 1 ]; then
    49	  echo "DRY RUN would TERM: $targets"
    50	  for p in $targets; do echo "  $p $(tr '\0' ' ' 2>/dev/null < "/proc/$p/cmdline" | cut -c1-160)"; done
    51	else
    52	  echo "TERM: $targets"; kill -TERM $targets 2>/dev/null
    53	  for i in 1 2 3 4 5 6 7 8; do
    54	    sleep 1; alive=""; for p in $targets; do kill -0 "$p" 2>/dev/null && alive="$alive $p"; done
    55	    [ -z "$alive" ] && break
    56	  done
    57	  [ -n "${alive:-}" ] && { echo "KILL: $alive"; kill -KILL $alive 2>/dev/null; sleep 2; }
    58	fi
    59	echo "--- GPU state $(TZ=Asia/Seoul date '+%H:%M:%S KST')"
    60	"$NVSMI" --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ';'; echo
    61	"$NVSMI" --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader | cut -c1-140
===== project/scripts/ours.sh @3590b46 =====
     1	# Sourced by release_gpus.sh and yield_watch.sh: the one definition of "a LoopedVOSR process".
     2	# ours <pid>: true if the process is one of our jobs, i.e.
     3	#   - its environment carries LOOPEDVOSR_JOB=1 (exported by the pilot scripts that start GPU jobs,
     4	#     inherited by everything they start: torchrun ranks, dataloader workers, OCR spotters), or
     5	#   - its command line contains the project's Python env path or the queue scripts, or
     6	#   - its working directory is under the project root and it runs python/torchrun/eval/train
     7	#     (jobs launched as ../env/bin/python from inside the project).
     8	OURS_ENV_TAG="/mnt/sde/hyunbin/LoopedVOSR/env/bin/"
     9	ours() {
    10	  local cmd cwd
    11	  tr '\0' '\n' 2>/dev/null < "/proc/$1/environ" | grep -qx 'LOOPEDVOSR_JOB=1' && return 0
    12	  cmd=$(tr '\0' ' ' 2>/dev/null < "/proc/$1/cmdline") || return 1
    13	  [ -z "$cmd" ] && return 1
    14	  case "$cmd" in *"$OURS_ENV_TAG"*|*LoopedVOSR/logs/eval_queue*) return 0 ;; esac
    15	  cwd=$(readlink "/proc/$1/cwd" 2>/dev/null)
    16	  case "$cwd" in /mnt/sde/hyunbin/LoopedVOSR*)
    17	    case "$cmd" in *env/bin/python*|*torchrun*|*eval_looped.py*|*train_vosr_distill.py*|*stage0/*) return 0 ;; esac ;;
    18	  esac
    19	  return 1
    20	}
===== project/scripts/pilot/env.sh @3590b46 =====
     1	# Sourced by the pilot scripts. Environment of HANDOFF.md "Next steps", with one change:
     2	# TMPDIR is on /mnt/sdf, because lipforcing asked (2026-12-12) that nothing more be added to /mnt/sde.
     3	cd /mnt/sde/hyunbin/LoopedVOSR/VOSR || exit 1
     4	RUNS=${RUNS_OVERRIDE:-/mnt/sdf/hyunbin/LoopedVOSR/runs}   # *_OVERRIDE: tests only, under .tmp/
     5	EVAL=/mnt/sdf/hyunbin/LoopedVOSR/eval
     6	LOGS=${LOGS_OVERRIDE:-/mnt/sdf/hyunbin/LoopedVOSR/logs}
     7	for _o in "${RUNS_OVERRIDE:-}" "${LOGS_OVERRIDE:-}"; do
     8	  case "$_o" in ""|/mnt/sdf/hyunbin/LoopedVOSR/.tmp/?*) ;; *) echo "refusing override $_o (tests only, under .tmp/)"; exit 2 ;; esac
     9	done
    10	mkdir -p /mnt/sdf/hyunbin/LoopedVOSR/.tmp "$LOGS"
    11	export PYTHONPATH=. TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
    12	       TORCH_HOME=$PWD/preset/ckpts/torch_cache HF_HOME=/mnt/sde/hyunbin/LoopedVOSR/.hf_cache \
    13	       WANDB_MODE=disabled PYTHONUNBUFFERED=1
    14	PY=/mnt/sde/hyunbin/LoopedVOSR/env/bin
    15	kst() { TZ=Asia/Seoul date '+%m-%d %H:%M:%S'; }
    16	run_dir() {  # run_dir <run-name>: the inner ldit_distill_* folder that holds args.json
    17	  local d; d=$(ls -d "$RUNS/$1"/ldit_distill_*/ 2>/dev/null | head -1); echo "${d%/}"
    18	}
    19	require_watcher() {  # borrowed-GPU rule: a GPU job starts only while yield_watch.sh is alive
    20	  local hb=$LOGS/yield_watch.heartbeat
    21	  [ -e "$hb" ] && [ $(( $(date +%s) - $(stat -c %Y "$hb") )) -le 30 ] && return 0
    22	  echo "yield_watch.sh is not running (no fresh $hb); start it before any GPU job"; exit 3
    23	}
===== project/scripts/pilot/gpu_checks.sh @3590b46 =====
     1	#!/usr/bin/env bash
     2	# The four GPU checks of HANDOFF.md step 2, one per card, in parallel. All must pass before any looped run.
     3	# usage: gpu_checks.sh <gpu> <gpu> <gpu> <gpu>
     4	# Prints one "name exit=N" line per check and ends with CHECKS_ALL_PASS or CHECKS_FAILED.
     5	set -u
     6	. "$(dirname "$(readlink -f "$0")")/env.sh"
     7	export LOOPEDVOSR_JOB=1   # marks this job and its children as ours (project/scripts/ours.sh)
     8	require_watcher
     9	[ $# -eq 4 ] || { echo "usage: $0 g g g g"; exit 2; }
    10	D=$LOGS/gpu_checks_$(TZ=Asia/Seoul date +%m%d_%H%M); mkdir -p "$D"
    11	run() {  # run <name> <gpu> <command...>; each check in its own session, so yielding one card kills only it
    12	  local name=$1 gpu=$2; shift 2
    13	  ( CUDA_VISIBLE_DEVICES=$gpu setsid -w "$@" > "$D/$name.log" 2>&1; echo "$name exit=$?" >> "$D/status.txt" ) &
    14	}
    15	run grad_check "$1" $PY/python tests/gpu_feedback_grad_check.py
    16	run zero_fuse  "$2" $PY/python tests/gpu_zero_fuse_equiv.py
    17	run equiv_hq   "$3" $PY/python stage0/assert_equivalence.py --loop_feedback hq
    18	run equiv_both "$4" $PY/python stage0/assert_equivalence.py --loop_feedback both
    19	wait
    20	echo "logs: $D"
    21	sort "$D/status.txt"
    22	if [ "$(grep -c 'exit=0$' "$D/status.txt")" -eq 4 ]; then echo CHECKS_ALL_PASS; else echo CHECKS_FAILED; exit 1; fi
===== project/scripts/pilot/gpu_job.sh @3590b46 =====
     1	#!/usr/bin/env bash
     2	# Run one ad-hoc GPU command (full evaluation, OCR runner, stage 0 rerun) as a LoopedVOSR job:
     3	# marked as ours for yield_watch.sh / release_gpus.sh, and only while the yield watcher is alive.
     4	# usage: gpu_job.sh <gpu> <log-file> <command...>     (runs from the VOSR dir)
     5	# Prints "JOB exit=N sec=S <log-file>" when the command ends.
     6	set -u
     7	. "$(dirname "$(readlink -f "$0")")/env.sh"
     8	export LOOPEDVOSR_JOB=1   # marks this job and its children as ours (project/scripts/ours.sh)
     9	require_watcher
    10	[ $# -ge 3 ] || { echo "usage: $0 <gpu> <log-file> <command...>"; exit 2; }
    11	GPU=$1; LOG=$2; shift 2
    12	mkdir -p "$(dirname "$LOG")"
    13	t0=$(date +%s)
    14	CUDA_VISIBLE_DEVICES=$GPU "$@" >> "$LOG" 2>&1
    15	rc=$?
    16	echo "JOB exit=$rc sec=$(( $(date +%s) - t0 )) $LOG"
    17	exit $rc
===== project/scripts/pilot/launch_train.sh @3590b46 =====
     1	#!/usr/bin/env bash
     2	# Launch (or resume: rerun the identical command) one training run, detached, always through torchrun.
     3	# usage: launch_train.sh <config-name> <run-name> <cards, e.g. 0,1,2,3> <master_port> [key=value ...]
     4	#   config-name: configs/looped/<config-name>.yml
     5	#   run-name:    output folder under runs/. When it differs from the config name, output_dir is overridden.
     6	#   key=value:   further --set overrides (e.g. pretrained_ckpt=..., max_train_steps=20);
     7	#                checkpointing_steps= and output_dir= are refused (the wrapper sets them).
     8	# checkpointing_steps=500 is always set (user ruling; the pruner keeps the 1000-step ones).
     9	# Writes the current size of $LOGS/yield_events.log to <run>/yield_cursor, so wait_runs.sh also sees a
    10	# yield that happens before it starts.
    11	set -u
    12	. "$(dirname "$(readlink -f "$0")")/env.sh"
    13	export LOOPEDVOSR_JOB=1   # marks this job and its children as ours (project/scripts/ours.sh)
    14	[ $# -ge 4 ] || { echo "usage: $0 <config> <run> <cards> <port> [key=value ...]"; exit 2; }
    15	CFG=$1; RUN=$2; CARDS=$3; PORT=$4; shift 4
    16	[ -f "configs/looped/$CFG.yml" ] || { echo "no config configs/looped/$CFG.yml"; exit 2; }
    17	[ "$PORT" != 29500 ] || { echo "pick a master port other than 29500"; exit 2; }
    18	for kv in "$@"; do
    19	  case "$kv" in checkpointing_steps=*|output_dir=*) echo "refusing override $kv (set by this wrapper)"; exit 2 ;; esac
    20	done
    21	require_watcher
    22	NP=$(echo "$CARDS" | tr ',' '\n' | grep -c .)
    23	OUT=$RUNS/$RUN
    24	mkdir -p "$OUT"
    25	stat -c %s "$LOGS/yield_events.log" 2>/dev/null > "$OUT/yield_cursor" || echo 0 > "$OUT/yield_cursor"
    26	SET=(checkpointing_steps=500)
    27	[ "$RUN" = "$CFG" ] || SET+=("output_dir=$OUT")
    28	SET+=("$@")
    29	{
    30	  echo "[$(kst) KST] cards=$CARDS nproc=$NP port=$PORT commit=$(git rev-parse HEAD) set: ${SET[*]}"
    31	  git status --short | grep -v '^??' | sed 's/^/  uncommitted: /'
    32	} >> "$OUT/launch_info.txt"
    33	CUDA_VISIBLE_DEVICES=$CARDS setsid nohup $PY/torchrun --nproc_per_node="$NP" --master_port "$PORT" train_vosr_distill.py \
    34	  --config "configs/looped/$CFG.yml" --set "${SET[@]}" >> "$OUT/launch.log" 2>&1 &
    35	echo "launched $RUN on cards $CARDS (log $OUT/launch.log)"
===== project/scripts/pilot/track_eval.sh @3590b46 =====
     1	#!/usr/bin/env bash
     2	# Tracking evaluation of one 1000-step checkpoint (HANDOFF.md step 4): first 300 SA-Text lv2 images,
     3	# seed 0, one sampling step, adain. Looped runs: 1 2 4 8 16 passes with --diagnostics. Controls: 1 pass.
     4	# Frozen-backbone runs also assert that every non-feedback tensor equals the control's step-5000 EMA weights.
     5	# usage: track_eval.sh <gpu> <run-name> <step> <raw|ema> <looped|control|frozen> [control-run-name, for frozen]
     6	# Prints "TRACK <tag> exit=N sec=S" when done; the full output is in logs/track/<tag>.log.
     7	set -u
     8	. "$(dirname "$(readlink -f "$0")")/env.sh"
     9	export LOOPEDVOSR_JOB=1   # marks this job and its children as ours (project/scripts/ours.sh)
    10	require_watcher
    11	[ $# -ge 5 ] || { echo "usage: $0 <gpu> <run> <step> <raw|ema> <looped|control|frozen> [control-run]"; exit 2; }
    12	GPU=$1; RUN=$2; STEP=$3; W=$4; KIND=$5; CTRL=${6:-}
    13	D=$(run_dir "$RUN"); [ -n "$D" ] || { echo "TRACK ${RUN}_step${STEP}_${W} exit=no_run_dir"; exit 1; }
    14	TAG=${RUN}_step${STEP}_${W}   # eval_looped's default tag for a run directory
    15	mkdir -p "$LOGS/track"; LOG=$LOGS/track/$TAG.log
    16	case "$KIND" in
    17	  control) EXTRA=(--n_loops 1) ;;
    18	  looped)  EXTRA=(--n_loops 1 2 4 8 16 --diagnostics) ;;
    19	  frozen)  C=$(run_dir "$CTRL"); [ -n "$C" ] || { echo "TRACK $TAG exit=no_control_dir"; exit 1; }
    20	           EXTRA=(--n_loops 1 2 4 8 16 --diagnostics --assert_same_backbone "$C" --backbone_step 5000 --backbone_weights ema) ;;
    21	  *) echo "unknown kind $KIND"; exit 2 ;;
    22	esac
    23	t0=$(date +%s)
    24	CUDA_VISIBLE_DEVICES=$GPU $PY/python eval_looped.py --ckpt "$D" --step "$STEP" --weights "$W" \
    25	  --datasets satext_lv2 --seeds 0 --n_steps 1 "${EXTRA[@]}" --color_fix adain \
    26	  --out_dir "$EVAL" --nr_extra_seed -1 --limit 300 >> "$LOG" 2>&1
    27	rc=$?
    28	echo "TRACK $TAG exit=$rc sec=$(( $(date +%s) - t0 ))"
    29	exit $rc
===== project/scripts/pilot/track_wave.sh @3590b46 =====
     1	#!/usr/bin/env bash
     2	# Run a list of tracking evaluations over several cards: one worker per card, each taking the next job
     3	# from a shared queue. Put the long (looped) jobs first in the list.
     4	# usage: track_wave.sh <jobs-file> <gpu> [<gpu> ...]
     5	#   jobs-file lines: <run-name> <step> <raw|ema> <looped|control|frozen> [control-run-name]
     6	# Prints each job's TRACK line and ends with TRACK_WAVE_DONE ok=<n> failed=<n>.
     7	# Each per-card worker (its queue loop included) runs in its own session (internal: --worker <gpu> <queue>),
     8	# so yielding one card kills only that card's worker and nothing new starts on that card.
     9	set -u
    10	HERE=$(dirname "$(readlink -f "$0")")
    11	. "$HERE/env.sh"
    12	export LOOPEDVOSR_JOB=1   # marks this job and its children as ours (project/scripts/ours.sh)
    13	if [ "${1:-}" = --worker ]; then
    14	  gpu=$2; Q=$3
    15	  while true; do
    16	    line=$(flock "$Q.lock" sh -c 'head -n 1 "$0"; sed -i 1d "$0"' "$Q")
    17	    [ -n "$line" ] || break
    18	    # shellcheck disable=SC2086
    19	    "$HERE/track_eval.sh" "$gpu" $line | tee -a "$Q.results"
    20	  done
    21	  exit 0
    22	fi
    23	[ $# -ge 2 ] || { echo "usage: $0 <jobs-file> <gpu> [<gpu> ...]"; exit 2; }
    24	require_watcher
    25	JOBS=$1; shift
    26	Q=$LOGS/track/queue_$(TZ=Asia/Seoul date +%m%d_%H%M%S).txt; mkdir -p "$LOGS/track"
    27	grep -v '^\s*\(#\|$\)' "$JOBS" > "$Q"
    28	RES=$Q.results; : > "$RES"
    29	pids=()
    30	for g in "$@"; do setsid -w "$HERE/track_wave.sh" --worker "$g" "$Q" & pids+=($!); done
    31	i=0
    32	for g in "$@"; do
    33	  wait "${pids[$i]}"; rc=$?
    34	  [ $rc -eq 0 ] || echo "TRACK_WORKER gpu=$g exit=$rc (worker killed, e.g. by a yield; its card took no further jobs)" | tee -a "$RES"
    35	  i=$((i + 1))
    36	done
    37	echo "TRACK_WAVE_DONE ok=$(grep -c 'exit=0 ' "$RES") failed=$(grep -vc 'exit=0 ' "$RES")"
===== project/scripts/pilot/wait_runs.sh @3590b46 =====
     1	#!/usr/bin/env bash
     2	# Block until the named runs reach a step, or something needs attention. Prints ONE line and exits.
     3	# usage: wait_runs.sh <log|ckpt> <N> <run-name> [<run-name> ...]
     4	#   log  N: every run has completed N updates. step_log.jsonl records the step index before it is
     5	#           incremented (a 5,000-update run ends with "step": 4999), so a record s means s+1 updates.
     6	#   ckpt N: every run's checkpoint-N clean_weights/ is completely written (sizes stable, no file open)
     7	# Lines printed:
     8	#   REACHED <mode> <N>: <run>=<completed updates> ...
     9	#   STALLED <run> updates=<n> (no step logged for 15 minutes; crash or hang)
    10	#   YIELD_EVENT <newest YIELD line of $LOGS/yield_events.log>   (yield_watch.sh killed one of our jobs;
    11	#               counted from the smallest <run>/yield_cursor written at launch, else from now)
    12	#   WATCHER_DEAD   (yield_watch.sh's heartbeat is older than 90 seconds)
    13	# Exit codes: REACHED 0, STALLED 1, YIELD_EVENT 4, WATCHER_DEAD 5. Polls every 30 seconds.
    14	# tests: LOGS_OVERRIDE, RUNS_OVERRIDE (pilot/env.sh)
    15	set -u
    16	. "$(dirname "$(readlink -f "$0")")/env.sh"
    17	MODE=$1; N=$2; shift 2
    18	EV=$LOGS/yield_events.log
    19	ev_size() { stat -c %s "$EV" 2>/dev/null || echo 0; }
    20	EV0=$(ev_size)
    21	for r in "$@"; do
    22	  c=$(cat "$RUNS/$r/yield_cursor" 2>/dev/null)
    23	  [[ "$c" =~ ^[0-9]+$ ]] && [ "$c" -lt "$EV0" ] && EV0=$c
    24	done
    25	updates() {  # completed updates of a run (last logged step + 1), or 0
    26	  local f s; f=$(run_dir "$1")/step_log.jsonl
    27	  s=$([ -s "$f" ] && tail -n 1 "$f" | sed -n 's/.*"step": *\([0-9]*\).*/\1/p')
    28	  echo $(( ${s:--1} + 1 ))
    29	}
    30	log_age() {  # seconds since the step log (or, before it exists, the launch log) was written
    31	  local f; f=$(run_dir "$1")/step_log.jsonl; [ -e "$f" ] || f=$RUNS/$1/launch.log
    32	  [ -e "$f" ] && echo $(( $(date +%s) - $(stat -c %Y "$f") )) || echo 0
    33	}
    34	in_use() {  # is any process holding a file of folder $1 open? (as in prune_ckpts.sh)
    35	  local p
    36	  for p in /proc/[0-9]*; do ls -l "$p/fd" 2>/dev/null | grep -qF -- "$1/" && return 0; done
    37	  return 1
    38	}
    39	ckpt_done() {  # clean_weights/ is the last thing a checkpoint writes; the pruner may already have removed the resume state
    40	  local d s1 s2; d=$(run_dir "$1")/checkpoints/checkpoint-$(printf %08d "$N")
    41	  [ -s "$d/clean_weights/ema_model.safetensors" ] && [ -s "$d/clean_weights/model.safetensors" ] || return 1
    42	  s1=$(stat -c %s "$d/clean_weights/ema_model.safetensors" "$d/clean_weights/model.safetensors" | tr '\n' ' ')
    43	  sleep 20
    44	  s2=$(stat -c %s "$d/clean_weights/ema_model.safetensors" "$d/clean_weights/model.safetensors" | tr '\n' ' ')
    45	  [ "$s1" = "$s2" ] && ! in_use "$d"
    46	}
    47	while true; do
    48	  all=1; summary=""
    49	  for r in "$@"; do
    50	    u=$(updates "$r"); summary="$summary $r=$u"
    51	    if [ "$MODE" = ckpt ]; then ckpt_done "$r" || all=0; else [ "$u" -ge "$N" ] || all=0; fi
    52	  done
    53	  [ $all -eq 1 ] && { echo "REACHED $MODE $N:$summary"; exit 0; }
    54	  for r in "$@"; do
    55	    u=$(updates "$r")
    56	    if [ "$MODE" = ckpt ] && ckpt_done "$r"; then continue; fi
    57	    if [ "$MODE" = log ] && [ "$u" -ge "$N" ]; then continue; fi
    58	    [ "$(log_age "$r")" -gt 900 ] && { echo "STALLED $r updates=$u"; exit 1; }
    59	  done
    60	  if [ "$(ev_size)" -gt "$EV0" ]; then
    61	    echo "YIELD_EVENT $(grep 'YIELD gpu=' "$EV" | tail -n 1 | cut -c1-400)"; exit 4
    62	  fi
    63	  hb=$LOGS/yield_watch.heartbeat
    64	  if [ ! -e "$hb" ] || [ $(( $(date +%s) - $(stat -c %Y "$hb") )) -gt 90 ]; then
    65	    echo "WATCHER_DEAD (no fresh $hb): restart yield_watch.sh"; exit 5
    66	  fi
    67	  sleep 30
    68	done

codex
The nominal fixes for heartbeat timing, update counting, checkpoint-open detection, launch cursors, protected overrides, and always-`torchrun` are present. I’m now checking the two race-sensitive paths: PID revalidation immediately before release, and whether per-card worker sessions can spawn or retain a child during the release snapshot.
exec
/bin/bash -lc 'git diff --unified=100 d0efde2..3590b46 -- project/scripts/pilot/env.sh project/scripts/pilot/gpu_checks.sh project/scripts/pilot/launch_train.sh project/scripts/pilot/track_wave.sh project/scripts/pilot/wait_runs.sh project/scripts/yield_watch.sh && git show 3590b46:project/scripts/tests/test_yield.sh | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
diff --git a/project/scripts/pilot/env.sh b/project/scripts/pilot/env.sh
index a903868..3236880 100644
--- a/project/scripts/pilot/env.sh
+++ b/project/scripts/pilot/env.sh
@@ -1,20 +1,23 @@
 # Sourced by the pilot scripts. Environment of HANDOFF.md "Next steps", with one change:
 # TMPDIR is on /mnt/sdf, because lipforcing asked (2026-12-12) that nothing more be added to /mnt/sde.
 cd /mnt/sde/hyunbin/LoopedVOSR/VOSR || exit 1
-RUNS=/mnt/sdf/hyunbin/LoopedVOSR/runs
+RUNS=${RUNS_OVERRIDE:-/mnt/sdf/hyunbin/LoopedVOSR/runs}   # *_OVERRIDE: tests only, under .tmp/
 EVAL=/mnt/sdf/hyunbin/LoopedVOSR/eval
-LOGS=/mnt/sdf/hyunbin/LoopedVOSR/logs
+LOGS=${LOGS_OVERRIDE:-/mnt/sdf/hyunbin/LoopedVOSR/logs}
+for _o in "${RUNS_OVERRIDE:-}" "${LOGS_OVERRIDE:-}"; do
+  case "$_o" in ""|/mnt/sdf/hyunbin/LoopedVOSR/.tmp/?*) ;; *) echo "refusing override $_o (tests only, under .tmp/)"; exit 2 ;; esac
+done
 mkdir -p /mnt/sdf/hyunbin/LoopedVOSR/.tmp "$LOGS"
 export PYTHONPATH=. TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
        TORCH_HOME=$PWD/preset/ckpts/torch_cache HF_HOME=/mnt/sde/hyunbin/LoopedVOSR/.hf_cache \
        WANDB_MODE=disabled PYTHONUNBUFFERED=1
 PY=/mnt/sde/hyunbin/LoopedVOSR/env/bin
 kst() { TZ=Asia/Seoul date '+%m-%d %H:%M:%S'; }
 run_dir() {  # run_dir <run-name>: the inner ldit_distill_* folder that holds args.json
   local d; d=$(ls -d "$RUNS/$1"/ldit_distill_*/ 2>/dev/null | head -1); echo "${d%/}"
 }
 require_watcher() {  # borrowed-GPU rule: a GPU job starts only while yield_watch.sh is alive
   local hb=$LOGS/yield_watch.heartbeat
   [ -e "$hb" ] && [ $(( $(date +%s) - $(stat -c %Y "$hb") )) -le 30 ] && return 0
   echo "yield_watch.sh is not running (no fresh $hb); start it before any GPU job"; exit 3
 }
diff --git a/project/scripts/pilot/gpu_checks.sh b/project/scripts/pilot/gpu_checks.sh
index 1408653..f991a9d 100755
--- a/project/scripts/pilot/gpu_checks.sh
+++ b/project/scripts/pilot/gpu_checks.sh
@@ -1,22 +1,22 @@
 #!/usr/bin/env bash
 # The four GPU checks of HANDOFF.md step 2, one per card, in parallel. All must pass before any looped run.
 # usage: gpu_checks.sh <gpu> <gpu> <gpu> <gpu>
 # Prints one "name exit=N" line per check and ends with CHECKS_ALL_PASS or CHECKS_FAILED.
 set -u
 . "$(dirname "$(readlink -f "$0")")/env.sh"
 export LOOPEDVOSR_JOB=1   # marks this job and its children as ours (project/scripts/ours.sh)
 require_watcher
 [ $# -eq 4 ] || { echo "usage: $0 g g g g"; exit 2; }
 D=$LOGS/gpu_checks_$(TZ=Asia/Seoul date +%m%d_%H%M); mkdir -p "$D"
-run() {  # run <name> <gpu> <command...>
+run() {  # run <name> <gpu> <command...>; each check in its own session, so yielding one card kills only it
   local name=$1 gpu=$2; shift 2
-  ( CUDA_VISIBLE_DEVICES=$gpu "$@" > "$D/$name.log" 2>&1; echo "$name exit=$?" >> "$D/status.txt" ) &
+  ( CUDA_VISIBLE_DEVICES=$gpu setsid -w "$@" > "$D/$name.log" 2>&1; echo "$name exit=$?" >> "$D/status.txt" ) &
 }
 run grad_check "$1" $PY/python tests/gpu_feedback_grad_check.py
 run zero_fuse  "$2" $PY/python tests/gpu_zero_fuse_equiv.py
 run equiv_hq   "$3" $PY/python stage0/assert_equivalence.py --loop_feedback hq
 run equiv_both "$4" $PY/python stage0/assert_equivalence.py --loop_feedback both
 wait
 echo "logs: $D"
 sort "$D/status.txt"
 if [ "$(grep -c 'exit=0$' "$D/status.txt")" -eq 4 ]; then echo CHECKS_ALL_PASS; else echo CHECKS_FAILED; exit 1; fi
diff --git a/project/scripts/pilot/launch_train.sh b/project/scripts/pilot/launch_train.sh
index ae4f2ca..e58d42e 100755
--- a/project/scripts/pilot/launch_train.sh
+++ b/project/scripts/pilot/launch_train.sh
@@ -1,33 +1,35 @@
 #!/usr/bin/env bash
-# Launch (or resume: rerun the identical command) one training run, detached.
+# Launch (or resume: rerun the identical command) one training run, detached, always through torchrun.
 # usage: launch_train.sh <config-name> <run-name> <cards, e.g. 0,1,2,3> <master_port> [key=value ...]
 #   config-name: configs/looped/<config-name>.yml
 #   run-name:    output folder under runs/. When it differs from the config name, output_dir is overridden.
-#   key=value:   further --set overrides (e.g. pretrained_ckpt=..., max_train_steps=20)
+#   key=value:   further --set overrides (e.g. pretrained_ckpt=..., max_train_steps=20);
+#                checkpointing_steps= and output_dir= are refused (the wrapper sets them).
 # checkpointing_steps=500 is always set (user ruling; the pruner keeps the 1000-step ones).
+# Writes the current size of $LOGS/yield_events.log to <run>/yield_cursor, so wait_runs.sh also sees a
+# yield that happens before it starts.
 set -u
 . "$(dirname "$(readlink -f "$0")")/env.sh"
 export LOOPEDVOSR_JOB=1   # marks this job and its children as ours (project/scripts/ours.sh)
-require_watcher
 [ $# -ge 4 ] || { echo "usage: $0 <config> <run> <cards> <port> [key=value ...]"; exit 2; }
 CFG=$1; RUN=$2; CARDS=$3; PORT=$4; shift 4
 [ -f "configs/looped/$CFG.yml" ] || { echo "no config configs/looped/$CFG.yml"; exit 2; }
 [ "$PORT" != 29500 ] || { echo "pick a master port other than 29500"; exit 2; }
+for kv in "$@"; do
+  case "$kv" in checkpointing_steps=*|output_dir=*) echo "refusing override $kv (set by this wrapper)"; exit 2 ;; esac
+done
+require_watcher
 NP=$(echo "$CARDS" | tr ',' '\n' | grep -c .)
 OUT=$RUNS/$RUN
 mkdir -p "$OUT"
+stat -c %s "$LOGS/yield_events.log" 2>/dev/null > "$OUT/yield_cursor" || echo 0 > "$OUT/yield_cursor"
 SET=(checkpointing_steps=500)
 [ "$RUN" = "$CFG" ] || SET+=("output_dir=$OUT")
 SET+=("$@")
 {
   echo "[$(kst) KST] cards=$CARDS nproc=$NP port=$PORT commit=$(git rev-parse HEAD) set: ${SET[*]}"
   git status --short | grep -v '^??' | sed 's/^/  uncommitted: /'
 } >> "$OUT/launch_info.txt"
-if [ "$NP" -eq 1 ]; then
-  CUDA_VISIBLE_DEVICES=$CARDS setsid nohup $PY/python train_vosr_distill.py \
-    --config "configs/looped/$CFG.yml" --set "${SET[@]}" >> "$OUT/launch.log" 2>&1 &
-else
-  CUDA_VISIBLE_DEVICES=$CARDS setsid nohup $PY/torchrun --nproc_per_node="$NP" --master_port "$PORT" train_vosr_distill.py \
-    --config "configs/looped/$CFG.yml" --set "${SET[@]}" >> "$OUT/launch.log" 2>&1 &
-fi
+CUDA_VISIBLE_DEVICES=$CARDS setsid nohup $PY/torchrun --nproc_per_node="$NP" --master_port "$PORT" train_vosr_distill.py \
+  --config "configs/looped/$CFG.yml" --set "${SET[@]}" >> "$OUT/launch.log" 2>&1 &
 echo "launched $RUN on cards $CARDS (log $OUT/launch.log)"
diff --git a/project/scripts/pilot/track_wave.sh b/project/scripts/pilot/track_wave.sh
index 3dfbaa9..00d904c 100755
--- a/project/scripts/pilot/track_wave.sh
+++ b/project/scripts/pilot/track_wave.sh
@@ -1,28 +1,37 @@
 #!/usr/bin/env bash
 # Run a list of tracking evaluations over several cards: one worker per card, each taking the next job
 # from a shared queue. Put the long (looped) jobs first in the list.
 # usage: track_wave.sh <jobs-file> <gpu> [<gpu> ...]
 #   jobs-file lines: <run-name> <step> <raw|ema> <looped|control|frozen> [control-run-name]
 # Prints each job's TRACK line and ends with TRACK_WAVE_DONE ok=<n> failed=<n>.
+# Each per-card worker (its queue loop included) runs in its own session (internal: --worker <gpu> <queue>),
+# so yielding one card kills only that card's worker and nothing new starts on that card.
 set -u
 HERE=$(dirname "$(readlink -f "$0")")
 . "$HERE/env.sh"
 export LOOPEDVOSR_JOB=1   # marks this job and its children as ours (project/scripts/ours.sh)
-require_watcher
-[ $# -ge 2 ] || { echo "usage: $0 <jobs-file> <gpu> [<gpu> ...]"; exit 2; }
-JOBS=$1; shift
-Q=$LOGS/track/queue_$(TZ=Asia/Seoul date +%m%d_%H%M%S).txt; mkdir -p "$LOGS/track"
-grep -v '^\s*\(#\|$\)' "$JOBS" > "$Q"
-RES=$Q.results; : > "$RES"
-worker() {
-  local gpu=$1 line
+if [ "${1:-}" = --worker ]; then
+  gpu=$2; Q=$3
   while true; do
     line=$(flock "$Q.lock" sh -c 'head -n 1 "$0"; sed -i 1d "$0"' "$Q")
     [ -n "$line" ] || break
     # shellcheck disable=SC2086
-    "$HERE/track_eval.sh" "$gpu" $line | tee -a "$RES"
+    "$HERE/track_eval.sh" "$gpu" $line | tee -a "$Q.results"
   done
-}
-for g in "$@"; do worker "$g" & done
-wait
+  exit 0
+fi
+[ $# -ge 2 ] || { echo "usage: $0 <jobs-file> <gpu> [<gpu> ...]"; exit 2; }
+require_watcher
+JOBS=$1; shift
+Q=$LOGS/track/queue_$(TZ=Asia/Seoul date +%m%d_%H%M%S).txt; mkdir -p "$LOGS/track"
+grep -v '^\s*\(#\|$\)' "$JOBS" > "$Q"
+RES=$Q.results; : > "$RES"
+pids=()
+for g in "$@"; do setsid -w "$HERE/track_wave.sh" --worker "$g" "$Q" & pids+=($!); done
+i=0
+for g in "$@"; do
+  wait "${pids[$i]}"; rc=$?
+  [ $rc -eq 0 ] || echo "TRACK_WORKER gpu=$g exit=$rc (worker killed, e.g. by a yield; its card took no further jobs)" | tee -a "$RES"
+  i=$((i + 1))
+done
 echo "TRACK_WAVE_DONE ok=$(grep -c 'exit=0 ' "$RES") failed=$(grep -vc 'exit=0 ' "$RES")"
diff --git a/project/scripts/pilot/wait_runs.sh b/project/scripts/pilot/wait_runs.sh
index 46c2b17..aa2c387 100755
--- a/project/scripts/pilot/wait_runs.sh
+++ b/project/scripts/pilot/wait_runs.sh
@@ -1,56 +1,68 @@
 #!/usr/bin/env bash
 # Block until the named runs reach a step, or something needs attention. Prints ONE line and exits.
-# usage: wait_runs.sh <log|ckpt> <step> <run-name> [<run-name> ...]
-#   log  N: every run's step_log.jsonl has reached step N
-#   ckpt N: every run's checkpoint-N is completely written (sizes stable)
+# usage: wait_runs.sh <log|ckpt> <N> <run-name> [<run-name> ...]
+#   log  N: every run has completed N updates. step_log.jsonl records the step index before it is
+#           incremented (a 5,000-update run ends with "step": 4999), so a record s means s+1 updates.
+#   ckpt N: every run's checkpoint-N clean_weights/ is completely written (sizes stable, no file open)
 # Lines printed:
-#   REACHED <mode> <N>: <run>=<last step> ...
-#   STALLED <run> last_step=<n> (no step logged for 15 minutes; crash or hang)
-#   YIELD_EVENT <newest YIELD line of $LOGS/yield_events.log>   (yield_watch.sh killed one of our jobs)
+#   REACHED <mode> <N>: <run>=<completed updates> ...
+#   STALLED <run> updates=<n> (no step logged for 15 minutes; crash or hang)
+#   YIELD_EVENT <newest YIELD line of $LOGS/yield_events.log>   (yield_watch.sh killed one of our jobs;
+#               counted from the smallest <run>/yield_cursor written at launch, else from now)
 #   WATCHER_DEAD   (yield_watch.sh's heartbeat is older than 90 seconds)
 # Exit codes: REACHED 0, STALLED 1, YIELD_EVENT 4, WATCHER_DEAD 5. Polls every 30 seconds.
+# tests: LOGS_OVERRIDE, RUNS_OVERRIDE (pilot/env.sh)
 set -u
 . "$(dirname "$(readlink -f "$0")")/env.sh"
-LOGS=${LOGS_OVERRIDE:-$LOGS}   # tests
 MODE=$1; N=$2; shift 2
 EV=$LOGS/yield_events.log
 ev_size() { stat -c %s "$EV" 2>/dev/null || echo 0; }
 EV0=$(ev_size)
-last_step() {  # last step in a run's step log, or -1
-  local f; f=$(run_dir "$1")/step_log.jsonl
-  [ -s "$f" ] && tail -n 1 "$f" | sed -n 's/.*"step": *\([0-9]*\).*/\1/p' || echo -1
+for r in "$@"; do
+  c=$(cat "$RUNS/$r/yield_cursor" 2>/dev/null)
+  [[ "$c" =~ ^[0-9]+$ ]] && [ "$c" -lt "$EV0" ] && EV0=$c
+done
+updates() {  # completed updates of a run (last logged step + 1), or 0
+  local f s; f=$(run_dir "$1")/step_log.jsonl
+  s=$([ -s "$f" ] && tail -n 1 "$f" | sed -n 's/.*"step": *\([0-9]*\).*/\1/p')
+  echo $(( ${s:--1} + 1 ))
 }
 log_age() {  # seconds since the step log (or, before it exists, the launch log) was written
   local f; f=$(run_dir "$1")/step_log.jsonl; [ -e "$f" ] || f=$RUNS/$1/launch.log
   [ -e "$f" ] && echo $(( $(date +%s) - $(stat -c %Y "$f") )) || echo 0
 }
+in_use() {  # is any process holding a file of folder $1 open? (as in prune_ckpts.sh)
+  local p
+  for p in /proc/[0-9]*; do ls -l "$p/fd" 2>/dev/null | grep -qF -- "$1/" && return 0; done
+  return 1
+}
 ckpt_done() {  # clean_weights/ is the last thing a checkpoint writes; the pruner may already have removed the resume state
   local d s1 s2; d=$(run_dir "$1")/checkpoints/checkpoint-$(printf %08d "$N")
   [ -s "$d/clean_weights/ema_model.safetensors" ] && [ -s "$d/clean_weights/model.safetensors" ] || return 1
   s1=$(stat -c %s "$d/clean_weights/ema_model.safetensors" "$d/clean_weights/model.safetensors" | tr '\n' ' ')
   sleep 20
   s2=$(stat -c %s "$d/clean_weights/ema_model.safetensors" "$d/clean_weights/model.safetensors" | tr '\n' ' ')
-  [ "$s1" = "$s2" ]
+  [ "$s1" = "$s2" ] && ! in_use "$d"
 }
 while true; do
   all=1; summary=""
   for r in "$@"; do
-    s=$(last_step "$r"); s=${s:--1}; summary="$summary $r=$s"
-    if [ "$MODE" = ckpt ]; then ckpt_done "$r" || all=0; else [ "$s" -ge "$N" ] || all=0; fi
+    u=$(updates "$r"); summary="$summary $r=$u"
+    if [ "$MODE" = ckpt ]; then ckpt_done "$r" || all=0; else [ "$u" -ge "$N" ] || all=0; fi
   done
   [ $all -eq 1 ] && { echo "REACHED $MODE $N:$summary"; exit 0; }
   for r in "$@"; do
-    s=$(last_step "$r"); s=${s:--1}
+    u=$(updates "$r")
     if [ "$MODE" = ckpt ] && ckpt_done "$r"; then continue; fi
-    if [ "$MODE" = log ] && [ "$s" -ge "$N" ]; then continue; fi
-    [ "$(log_age "$r")" -gt 900 ] && { echo "STALLED $r last_step=$s"; exit 1; }
+    if [ "$MODE" = log ] && [ "$u" -ge "$N" ]; then continue; fi
+    [ "$(log_age "$r")" -gt 900 ] && { echo "STALLED $r updates=$u"; exit 1; }
   done
   if [ "$(ev_size)" -gt "$EV0" ]; then
     echo "YIELD_EVENT $(grep 'YIELD gpu=' "$EV" | tail -n 1 | cut -c1-400)"; exit 4
   fi
   hb=$LOGS/yield_watch.heartbeat
   if [ ! -e "$hb" ] || [ $(( $(date +%s) - $(stat -c %Y "$hb") )) -gt 90 ]; then
     echo "WATCHER_DEAD (no fresh $hb): restart yield_watch.sh"; exit 5
   fi
   sleep 30
 done
diff --git a/project/scripts/yield_watch.sh b/project/scripts/yield_watch.sh
index 2b76ac9..431863d 100755
--- a/project/scripts/yield_watch.sh
+++ b/project/scripts/yield_watch.sh
@@ -1,74 +1,81 @@
 #!/usr/bin/env bash
 # Borrowed-GPU rule (user, 2026-12-12): our jobs have no priority. If a process that is not ours
 # (ours.sh) appears on a GPU that one of our jobs holds, we yield that GPU at once: our job on that
 # card is killed (release_gpus.sh <idx>: its whole session, since a multi-GPU run dies as one) and is
 # never restarted. The other process is never signalled.
 #
 # Each poll lists the compute processes per GPU index; a pid with no /proc entry (or a zombie) is
-# ignored. A GPU index holding at least one of our processes and at least one that is not ours on
-# two consecutive polls is yielded. Events go to $LOGS/yield_events.log (one YIELD line, then the
-# output of release_gpus.sh); the watcher's own messages to $LOGS/yield_watch.log; every poll
-# touches $LOGS/yield_watch.heartbeat.
+# ignored. The first poll that shows a GPU index holding at least one of our processes and at least
+# one that is not ours yields that index, after re-checking just before the kill that the other
+# process is still there and still not ours, and that one of ours is still alive. Events go to
+# $LOGS/yield_events.log (one YIELD line, then the output of release_gpus.sh); the watcher's own
+# messages to $LOGS/yield_watch.log. $LOGS/yield_watch.heartbeat is touched after every successful
+# poll only, so a failing nvidia-smi makes the watcher look dead (require_watcher, wait_runs.sh).
 #
-# usage: setsid nohup yield_watch.sh [poll-seconds, default 5] > /dev/null 2>&1 &   # forever
-#        yield_watch.sh --once [poll-seconds]   # one decision: two polls, poll-seconds apart
-#        DRY_RUN=1 yield_watch.sh ...           # log "DRY YIELD" lines, kill nothing
-# tests: NVSMI overrides the nvidia-smi command, LOGS_OVERRIDE the log folder.
+# usage: setsid nohup yield_watch.sh [poll-seconds, default 3] > /dev/null 2>&1 &   # forever
+#        yield_watch.sh --once     # a single poll
+#        DRY_RUN=1 yield_watch.sh ...   # log "DRY YIELD" lines, kill nothing
+# tests: NVSMI overrides the nvidia-smi command, LOGS_OVERRIDE the log folder (pilot/env.sh).
 set -u
 HERE=$(dirname "$(readlink -f "$0")")
 . "$HERE/pilot/env.sh"   # $LOGS, kst; this watcher is not a job, so no LOOPEDVOSR_JOB here
 . "$HERE/ours.sh"
-LOGS=${LOGS_OVERRIDE:-$LOGS}; mkdir -p "$LOGS"
 NVSMI=${NVSMI:-nvidia-smi}
 ONCE=0; [ "${1:-}" = --once ] && { ONCE=1; shift; }
-POLL=${1:-5}
+POLL=${1:-3}
 DRY=${DRY_RUN:-0}
 EV=$LOGS/yield_events.log
 say() { echo "[$(kst) KST] $*" >> "$LOGS/yield_watch.log"; }
 cmdline() { local c; c=$(tr '\0' ' ' 2>/dev/null < "/proc/$1/cmdline"); echo "${c% }"; }
+live() { [ -n "$(cmdline "$1")" ]; }   # has a /proc entry and is not a zombie
 
 poll() {  # print "<idx> <pid> ours|foreign" per live GPU process; fail if nvidia-smi fails
   local map apps uuid pid idx
   map=$("$NVSMI" --query-gpu=index,uuid --format=csv,noheader 2>/dev/null) || return 1
   apps=$("$NVSMI" --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null) || return 1
   while IFS=', ' read -r uuid pid; do
-    [ -n "$pid" ] && [ -n "$(cmdline "$pid")" ] || continue   # no /proc entry (or a zombie): ignore
+    [ -n "$pid" ] && live "$pid" || continue   # no /proc entry (or a zombie): ignore
     idx=$(awk -F', ' -v u="$uuid" '$2==u{print $1}' <<< "$map")
-    if ours "$pid"; then echo "${idx:-?} $pid ours"; else echo "${idx:-?} $pid foreign"; fi
+    if ours "$pid"; then echo "${idx:-?} $pid ours"
+    elif live "$pid"; then echo "${idx:-?} $pid foreign"   # re-read: one of ours exiting meanwhile is ignored
+    fi
   done <<< "$apps"
   return 0
 }
 
 dry_done=" "
 yield() {  # yield GPU $1; $2 = this poll's rows
-  local idx=$1 f o="" p tag=YIELD c
-  f=$(awk -v i="$idx" '$1==i && $3=="foreign"{print $2; exit}' <<< "$2")
-  if [ "$DRY" = 1 ]; then   # a dry run logs each (card, foreign pid) once instead of every two polls
+  local idx=$1 f="" o="" p tag=YIELD c alive=0
+  for p in $(awk -v i="$idx" '$1==i && $3=="foreign"{print $2}' <<< "$2"); do   # re-validate now
+    live "$p" && ! ours "$p" && { f=$p; break; }
+  done
+  for p in $(awk -v i="$idx" '$1==i && $3=="ours"{print $2}' <<< "$2"); do
+    c=$(cmdline "$p"); [ -n "$c" ] && { alive=1; o="$o$p:${c:0:200}; "; }
+  done
+  [ -n "$f" ] && [ $alive = 1 ] || { say "gpu $idx: conflict gone before the yield (foreign=${f:-none} ours_alive=$alive)"; return; }
+  if [ "$DRY" = 1 ]; then   # a dry run logs each (card, foreign pid) once instead of every poll
     case "$dry_done" in *" $idx:$f "*) return ;; esac
     dry_done="$dry_done$idx:$f "; tag="DRY YIELD"
   fi
-  for p in $(awk -v i="$idx" '$1==i && $3=="ours"{print $2}' <<< "$2"); do c=$(cmdline "$p"); o="$o$p:${c:0:200}; "; done
   c=$(cmdline "$f")
   echo "[$(kst) KST] $tag gpu=$idx foreign_pid=$f foreign_cmd=${c:0:160} foreign_cwd=$(readlink "/proc/$f/cwd" 2>/dev/null || echo '?') ours=${o%; }" >> "$EV"
   DRY_RUN=$DRY "$HERE/release_gpus.sh" "$idx" >> "$EV" 2>&1
 }
 
 say "start (poll ${POLL}s, once=$ONCE, dry=$DRY, pid $$)"
-prev=" "; failing=0; n=0
+failing=0
 while true; do
-  touch "$LOGS/yield_watch.heartbeat"
   if rows=$(poll); then
+    touch "$LOGS/yield_watch.heartbeat"
     [ $failing = 1 ] && say "nvidia-smi answers again"
-    failing=0; cur=" "
+    failing=0
     for idx in $(awk '{print $1}' <<< "$rows" | sort -u); do
-      grep -q "^$idx .* ours$" <<< "$rows" && grep -q "^$idx .* foreign$" <<< "$rows" || continue
-      case "$prev" in *" $idx "*) yield "$idx" "$rows" ;; *) cur="$cur$idx " ;; esac
+      grep -q "^$idx .* ours$" <<< "$rows" && grep -q "^$idx .* foreign$" <<< "$rows" && yield "$idx" "$rows"
     done
-    prev=$cur
   else
-    [ $failing = 0 ] && say "nvidia-smi failed; skipping polls until it answers again"
-    failing=1; prev=" "
+    [ $failing = 0 ] && say "nvidia-smi failed; heartbeat not touched until it answers again"
+    failing=1
   fi
-  n=$((n + 1)); [ $ONCE = 1 ] && [ $n -ge 2 ] && break
+  [ $ONCE = 1 ] && break
   sleep "$POLL"
 done
     1	#!/usr/bin/env bash
     2	# CPU-only test of yield_watch.sh (+ release_gpus.sh, ours.sh), wait_runs.sh and launch_train.sh's
     3	# argument checks. A fake nvidia-smi (NVSMI) lists sleep processes: "our" runs carry LOOPEDVOSR_JOB=1,
     4	# each in its own session (one run of two sleeps on fake GPU 3, one on fake GPU 5); an unmarked sleep
     5	# is another user. Only processes this test started are ever signalled; nothing is launched on a GPU.
     6	# Prints one PASS/FAIL line per case.
     7	set -u
     8	export LC_ALL=C TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp
     9	unset DRY_RUN LOOPEDVOSR_JOB LOGS_OVERRIDE RUNS_OVERRIDE
    10	S=$(dirname "$(dirname "$(readlink -f "$0")")")   # project/scripts
    11	T=$TMPDIR/yield_test_$$
    12	export NVSMI=$S/tests/fake_nvidia_smi.sh FAKE_SMI_DIR=$T
    13	CASES="foreign_elsewhere ours_alone ghost zombie dry smi_fail yield wait wr cursor launch"
    14	CK=$T/runs/fck/ldit_distill_t/checkpoints/checkpoint-00001000
    15	fails=0; ALL=""; APPENDER=""; HOLDER=""
    16	check() { if eval "$2"; then echo "PASS $1"; else echo "FAIL $1"; fails=$((fails + 1)); fi; }
    17	alive() { local s; s=$(ps -o stat= -p "$1" 2>/dev/null); [ -n "$s" ] && [ "${s:0:1}" != Z ]; }
    18	all_alive() { local p; for p in "$@"; do alive "$p" || return 1; done; }
    19	none_alive() { local p; for p in "$@"; do alive "$p" && return 1; done; return 0; }
    20	apps() { local r; : > "$T/apps.csv"; for r in "$@"; do echo "$r" >> "$T/apps.csv"; done; }
    21	watch_once() { LOGS_OVERRIDE=$T/logs_$1 "$S/yield_watch.sh" --once; }   # watch_once <case>: a single poll
    22	nyield() { grep -c "^\[.*\] YIELD gpu=" "$T/logs_$1/yield_events.log" 2>/dev/null; }
    23	waiter() {  # waiter <logs-case> <timeout> <args...>: run wait_runs.sh against the test folders
    24	  local c=$1 t=$2; shift 2
    25	  LOGS_OVERRIDE=$T/logs_$c RUNS_OVERRIDE=$T/runs timeout "$t" "$S/pilot/wait_runs.sh" "$@" > "$T/wr.out" 2>&1
    26	}
    27	
    28	cleanup() {  # stop our own test processes by pid; delete files by name, folders with rmdir
    29	  local p c f
    30	  for p in $ALL $APPENDER $HOLDER; do alive "$p" && kill "$p" 2>/dev/null; done
    31	  for c in $CASES; do
    32	    for f in yield_events.log yield_watch.log yield_watch.heartbeat; do rm -f -- "$T/logs_$c/$f"; done
    33	    [ -d "$T/logs_$c" ] && rmdir "$T/logs_$c"
    34	  done
    35	  for f in gpus.csv apps.csv fail r3sh r3a r3b r5sh r5a fsh zp zc wr.out job.log; do rm -f -- "$T/$f"; done
    36	  rm -f -- "$T/runs/flog/ldit_distill_t/step_log.jsonl" "$CK/clean_weights/ema_model.safetensors" \
    37	           "$CK/clean_weights/model.safetensors" "$T/runs/fy/yield_cursor"
    38	  rmdir "$CK/clean_weights" "$CK" "$T/runs/fck/ldit_distill_t/checkpoints" "$T/runs/fck/ldit_distill_t" "$T/runs/fck" \
    39	        "$T/runs/flog/ldit_distill_t" "$T/runs/flog" "$T/runs/fy" "$T/runs" 2>/dev/null
    40	  rmdir "$T" || echo "NOTE: $T not empty after cleanup"
    41	}
    42	trap cleanup EXIT
    43	mkdir -p "$T"; for c in $CASES; do mkdir -p "$T/logs_$c"; done
    44	for i in 0 1 2 3 4 5 6 7; do echo "$i, GPU-fake-$i"; done > "$T/gpus.csv"
    45	apps
    46	
    47	# Stand-ins, double-forked so they are not this shell's children (no zombies when killed). ZP is one
    48	# of ours whose child ZC has exited and is never reaped: ZC stays a zombie (a process of ours that just exited).
    49	( env LOOPEDVOSR_JOB=1 setsid sh -c 'echo $$ > "$0/r3sh"; sleep 3001 & echo $! > "$0/r3a"; sleep 3002 & echo $! > "$0/r3b"; wait' "$T" 2>/dev/null & )
    50	( env LOOPEDVOSR_JOB=1 setsid sh -c 'echo $$ > "$0/r5sh"; sleep 3005 & echo $! > "$0/r5a"; wait' "$T" 2>/dev/null & )
    51	( cd "$T" || exit; sh -c 'echo $$ > "$0/fsh"; exec sleep 3009' "$T" 2>/dev/null & )
    52	( env LOOPEDVOSR_JOB=1 setsid sh -c 'sleep 0.2 & echo $! > "$0/zc"; echo $$ > "$0/zp"; exec sleep 3011' "$T" 2>/dev/null & )
    53	for i in $(seq 50); do [ -s "$T/r3b" ] && [ -s "$T/r5a" ] && [ -s "$T/fsh" ] && [ -s "$T/zp" ] && break; sleep 0.1; done
    54	sleep 0.5
    55	R3SH=$(cat "$T/r3sh"); R3A=$(cat "$T/r3a"); R3B=$(cat "$T/r3b"); R5SH=$(cat "$T/r5sh"); R5A=$(cat "$T/r5a"); F=$(cat "$T/fsh")
    56	ZP=$(cat "$T/zp"); ZC=$(cat "$T/zc")
    57	ALL="$R3SH $R3A $R3B $R5SH $R5A $F $ZP"
    58	# Safety: each of our runs must be in its own session, not in this shell's.
    59	MYSID=$(ps -o sid= -p $$ | tr -d ' ')
    60	if [ "$(ps -o sid= -p "$R3A" | tr -d ' ')" != "$R3SH" ] || [ "$(ps -o sid= -p "$R5A" | tr -d ' ')" != "$R5SH" ] \
    61	   || [ "$R3SH" = "$MYSID" ] || ! all_alive $ALL; then
    62	  echo "FAIL setup (sessions or stand-in processes not as expected); aborting"; exit 1
    63	fi
    64	GHOST=4194000; while [ -e "/proc/$GHOST" ]; do GHOST=$((GHOST - 1)); done
    65	
    66	apps "GPU-fake-3, $R3A" "GPU-fake-3, $R3B" "GPU-fake-5, $R5A" "GPU-fake-1, $F"
    67	watch_once foreign_elsewhere
    68	check "foreign process on a card without ours: nothing killed" 'all_alive $ALL && [ ! -s "$T/logs_foreign_elsewhere/yield_events.log" ]'
    69	
    70	apps "GPU-fake-3, $R3A" "GPU-fake-3, $R3B" "GPU-fake-5, $R5A"
    71	watch_once ours_alone
    72	check "ours alone: nothing killed" 'all_alive $ALL && [ ! -s "$T/logs_ours_alone/yield_events.log" ]'
    73	
    74	apps "GPU-fake-3, $R3A" "GPU-fake-3, $R3B" "GPU-fake-3, $GHOST"
    75	watch_once ghost
    76	check "listed pid with no /proc entry ignored" 'all_alive $ALL && [ ! -s "$T/logs_ghost/yield_events.log" ]'
    77	
    78	apps "GPU-fake-3, $R3A" "GPU-fake-3, $R3B" "GPU-fake-3, $ZC"
    79	watch_once zombie
    80	check "listed pid of ours that has just exited (zombie) not taken for a foreign process" \
    81	  '[ "$(ps -o stat= -p "$ZC" | cut -c1)" = Z ] && all_alive $ALL && [ ! -s "$T/logs_zombie/yield_events.log" ]'
    82	
    83	apps "GPU-fake-3, $R3A" "GPU-fake-3, $R3B" "GPU-fake-3, $F" "GPU-fake-5, $R5A"
    84	DRY_RUN=1 watch_once dry
    85	want=$(echo $R3SH $R3A $R3B | tr ' ' '\n' | sort -u | tr '\n' ' ')
    86	check "DRY_RUN=1: nothing killed, DRY YIELD logged, targets exactly our GPU-3 session" \
    87	  'all_alive $ALL && grep -q "DRY YIELD gpu=3 foreign_pid=$F " "$T/logs_dry/yield_events.log" && [ "$(nyield dry)" = 0 ] && grep -qx "DRY RUN would TERM: $want" "$T/logs_dry/yield_events.log"'
    88	[ $fails -eq 0 ] || { echo "aborting before the case that kills"; exit 1; }
    89	
    90	touch -d '2026-01-01 00:00:00' "$T/logs_smi_fail/yield_watch.heartbeat"; old=$(stat -c %Y "$T/logs_smi_fail/yield_watch.heartbeat")
    91	touch "$T/fail"
    92	LOGS_OVERRIDE=$T/logs_smi_fail timeout 3.5 "$S/yield_watch.sh" 1   # about four failing polls in one streak
    93	rm -f -- "$T/fail"
    94	check "nvidia-smi failure: logged once per streak, heartbeat NOT touched" \
    95	  'all_alive $ALL && [ "$(grep -c "nvidia-smi failed" "$T/logs_smi_fail/yield_watch.log")" = 1 ] && [ "$(stat -c %Y "$T/logs_smi_fail/yield_watch.heartbeat")" = "$old" ] && [ ! -s "$T/logs_smi_fail/yield_events.log" ]'
    96	LOGS_OVERRIDE=$T/logs_smi_fail "$S/pilot/gpu_job.sh" 0 "$T/job.log" true > /dev/null 2>&1; rc=$?
    97	check "stale heartbeat: require_watcher refuses a new job (exit 3)" '[ $rc = 3 ] && [ ! -e "$T/job.log" ]'
    98	waiter smi_fail 60 log 999999 no_such_run_yield_test; rc=$?
    99	check "stale heartbeat: wait_runs.sh reports WATCHER_DEAD (exit 5)" '[ $rc = 5 ] && grep -q "^WATCHER_DEAD" "$T/wr.out"'
   100	
   101	apps "GPU-fake-3, $R3A" "GPU-fake-3, $R3B" "GPU-fake-3, $F" "GPU-fake-5, $R5A"
   102	watch_once yield
   103	check "a single poll yields GPU 3: our GPU-3 session dead, the GPU-5 run (own session) and the foreign process alive, one YIELD line" \
   104	  'none_alive $R3SH $R3A $R3B && all_alive $R5SH $R5A $F && [ "$(nyield yield)" = 1 ] && grep -q "YIELD gpu=3 foreign_pid=$F foreign_cmd=sleep 3009 foreign_cwd=$T ours=$R3A:sleep 3001; $R3B:sleep 3002$" "$T/logs_yield/yield_events.log" && [ -e "$T/logs_yield/yield_watch.heartbeat" ]'
   105	sed 's/^/    | /' "$T/logs_yield/yield_events.log"
   106	
   107	# --- wait_runs.sh (RUNS_OVERRIDE / LOGS_OVERRIDE point at the test folders)
   108	for c in wait wr cursor; do touch "$T/logs_$c/yield_watch.heartbeat"; done   # a live watcher
   109	mkdir -p "$T/runs/flog/ldit_distill_t" "$CK/clean_weights" "$T/runs/fy"
   110	printf '{"step": 4998, "loss": 1}\n{"step": 4999, "loss": 1}\n' > "$T/runs/flog/ldit_distill_t/step_log.jsonl"
   111	waiter wr 60 log 5000 flog; rc=$?
   112	check "wait_runs.sh log 5000: REACHED on a step log ending at 4999" '[ $rc = 0 ] && [ "$(cat "$T/wr.out")" = "REACHED log 5000: flog=5000" ]'
   113	
   114	printf x > "$CK/clean_weights/ema_model.safetensors"; printf x > "$CK/clean_weights/model.safetensors"
   115	sleep 300 < "$CK/clean_weights/ema_model.safetensors" & HOLDER=$!
   116	sleep 0.5
   117	waiter wr 30 ckpt 1000 fck; rc=$?
   118	kill "$HOLDER"; wait "$HOLDER" 2>/dev/null; HOLDER=""
   119	touch "$T/logs_wr/yield_watch.heartbeat"
   120	waiter wr 60 ckpt 1000 fck; rc2=$?
   121	check "wait_runs.sh ckpt: refuses a checkpoint with a file held open, REACHED once it is closed" \
   122	  '[ $rc = 124 ] && [ $rc2 = 0 ] && [ "$(cat "$T/wr.out")" = "REACHED ckpt 1000: fck=0" ]'
   123	
   124	echo 0 > "$T/runs/fy/yield_cursor"   # what launch_train.sh writes while the yield log is still empty
   125	echo "[12-12 00:00:01 KST] YIELD gpu=2 foreign_pid=2 before the waiter" >> "$T/logs_cursor/yield_events.log"
   126	waiter cursor 60 log 999999 fy; rc=$?
   127	check "wait_runs.sh reports a YIELD_EVENT logged between the launch's cursor and its own start" \
   128	  '[ $rc = 4 ] && [ "$(cat "$T/wr.out")" = "YIELD_EVENT [12-12 00:00:01 KST] YIELD gpu=2 foreign_pid=2 before the waiter" ]'
   129	
   130	( sleep 3; echo "[12-12 00:00:00 KST] YIELD gpu=9 foreign_pid=1 test line" >> "$T/logs_wait/yield_events.log" ) & APPENDER=$!
   131	waiter wait 60 log 999999 no_such_run_yield_test; rc=$?
   132	wait "$APPENDER"; APPENDER=""
   133	check "wait_runs.sh exits 4 with YIELD_EVENT when the yield log grows (run without cursor)" \
   134	  '[ $rc = 4 ] && [ "$(cat "$T/wr.out")" = "YIELD_EVENT [12-12 00:00:00 KST] YIELD gpu=9 foreign_pid=1 test line" ]'
   135	
   136	rm -f -- "$T/logs_wait/yield_watch.heartbeat"
   137	waiter wait 60 log 999999 no_such_run_yield_test; rc=$?
   138	check "wait_runs.sh exits 5 with WATCHER_DEAD when the watcher's heartbeat is missing" \
   139	  '[ $rc = 5 ] && grep -q "^WATCHER_DEAD" "$T/wr.out"'
   140	
   141	# --- launch_train.sh refuses the wrapper's own settings. Guard: logs_launch has no heartbeat, so even
   142	# a broken check would stop at require_watcher (exit 3) before anything starts.
   143	[ ! -e "$T/logs_launch/yield_watch.heartbeat" ] || { echo "FAIL guard: heartbeat in logs_launch"; exit 1; }
   144	for kv in output_dir=/mnt/sdf/hyunbin/LoopedVOSR/.tmp/x checkpointing_steps=1000; do
   145	  out=$(LOGS_OVERRIDE=$T/logs_launch RUNS_OVERRIDE=$T/runs "$S/pilot/launch_train.sh" A_c1 launch_test_run 0 29999 "$kv" 2>&1); rc=$?
   146	  check "launch_train.sh exits 2 on ${kv%%=*}= without starting anything" \
   147	    '[ $rc = 2 ] && [[ "$out" == "refusing override $kv"* ]] && [ ! -e "$T/runs/launch_test_run" ]'
   148	done
   149	
   150	[ $fails -eq 0 ] && echo "ALL PASS" || echo "$fails FAILED"
   151	[ $fails -eq 0 ]

exec
/bin/bash -lc "setsid --version | head -1
bash -c 'setsid -w sleep 2 & p="'$!; sleep 0.2; echo "direct_background_pid=$p"; ps -o pid=,ppid=,sid=,pgid=,stat=,comm= -p "$p" --ppid "$p"; wait "$p"; echo "direct_rc=$?"'"'
bash -c 'run(){ ( setsid -w sh -c '\\''ps -o pid=,ppid=,sid=,pgid=,stat=,comm= -p "'$$ -p $PPID; exit 7'"'\\''; echo \"subshell_sets_id_rc="'$?" ) & p=$!; echo "collector_pid=$p"; wait "$p"; echo "collector_rc=$?"; }; run'"'
for f in project/scripts/yield_watch.sh project/scripts/release_gpus.sh project/scripts/ours.sh project/scripts/pilot/env.sh project/scripts/pilot/gpu_checks.sh project/scripts/pilot/gpu_job.sh project/scripts/pilot/launch_train.sh project/scripts/pilot/track_eval.sh project/scripts/pilot/track_wave.sh project/scripts/pilot/wait_runs.sh project/scripts/tests/fake_nvidia_smi.sh project/scripts/tests/test_prune.sh project/scripts/tests/test_yield.sh; do git show 3590b46:\""'$f" | bash -n || echo "syntax fail: $f"; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 1932ms:
setsid from util-linux 2.37.2
direct_background_pid=9
      9       8       9       9 Ss   sleep
direct_rc=0
collector_pid=13
     13      12       1       1 S    bash
     14      13      14      14 Ss   sh
subshell_sets_id_rc=7
collector_rc=0

exec
/bin/bash -lc "git show 3590b46:project/scripts/tests/fake_nvidia_smi.sh | nl -ba && git show 3590b46:project/scripts/prune_ckpts.sh | nl -ba | sed -n '1,240p' && git show 3590b46:project/HANDOFF.md 2>/dev/null | rg -n \"track_wave|gpu_checks|wait_runs|yield_watch|launch_train|release_gpus|yield\" | tail -n 80" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	#!/usr/bin/env bash
     2	# Test stand-in for nvidia-smi (pass it as NVSMI). Prints the synthetic rows in $FAKE_SMI_DIR:
     3	# gpus.csv ("<index>, <uuid>") and apps.csv ("<uuid>, <pid>"); fails while $FAKE_SMI_DIR/fail exists.
     4	[ -e "$FAKE_SMI_DIR/fail" ] && { echo "fake nvidia-smi failure" >&2; exit 9; }
     5	case "$*" in
     6	  *--query-gpu=index,uuid*) cat "$FAKE_SMI_DIR/gpus.csv" ;;
     7	  *--query-gpu=*)           awk -F', ' '{print $1 ", 0 MiB"}' "$FAKE_SMI_DIR/gpus.csv" ;;
     8	  *--query-compute-apps=*)  cat "$FAKE_SMI_DIR/apps.csv" ;;
     9	  *) echo "fake nvidia-smi: unsupported arguments: $*" >&2; exit 2 ;;
    10	esac
     1	#!/usr/bin/env bash
     2	# Checkpoint pruning policy. Training saves a resumable checkpoint every 500 steps.
     3	#   (user, 2026-12-11) a checkpoint whose step is not a multiple of 1000 is deleted entirely once a
     4	#                      newer checkpoint is completely written;
     5	#   (user, 2026-12-12) the resume state of every checkpoint except the latest complete one is deleted;
     6	#                      the 1000-step checkpoints keep clean_weights/ (what evaluation reads).
     7	# So a run holds: its latest complete checkpoint L in full (and anything newer than L untouched), and
     8	# for each older 1000-step checkpoint only clean_weights/.
     9	#
    10	# Deletes by explicit file name only (no recursive delete), then empty directories with rmdir.
    11	# Anything unexpected is left in place and reported. A checkpoint that a running process has open is
    12	# skipped. Runs named smoke_* and upstream_* are never touched.
    13	#
    14	# usage: prune_ckpts.sh once          # one pass over all runs
    15	#        prune_ckpts.sh watch [secs]  # repeat every [secs] (default 120)
    16	#        DRY_RUN=1 prune_ckpts.sh once
    17	# tests only: PRUNE_ROOT (must lie under /mnt/sdf/hyunbin/LoopedVOSR/.tmp/), PRUNE_SETTLE_SECS (default 20)
    18	set -u
    19	export LC_ALL=C
    20	REAL_ROOT=/mnt/sdf/hyunbin/LoopedVOSR/runs
    21	ROOT=${PRUNE_ROOT:-$REAL_ROOT}
    22	SETTLE=${PRUNE_SETTLE_SECS:-20}
    23	case "$ROOT" in
    24	  "$REAL_ROOT"|/mnt/sdf/hyunbin/LoopedVOSR/.tmp/?*) ;;
    25	  *) echo "refusing root $ROOT (only $REAL_ROOT, or for tests a folder under /mnt/sdf/hyunbin/LoopedVOSR/.tmp/)"; exit 2 ;;
    26	esac
    27	[[ "$ROOT" =~ ^[A-Za-z0-9_./-]+$ ]] && [ "$(readlink -f "$ROOT")" = "$ROOT" ] \
    28	  || { echo "refusing root $ROOT (not a plain absolute path)"; exit 2; }
    29	PAT="^${ROOT//./\\.}/[A-Za-z0-9_]+/ldit_[^/]+/checkpoints/checkpoint-[0-9]{8}$"
    30	WEIGHTS="clean_weights/ema_model.safetensors clean_weights/model.safetensors"
    31	RESUME="optimizer.bin custom_checkpoint_0.pkl model.safetensors model_1.safetensors scheduler.bin"
    32	G8='[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]'
    33	log() { echo "[$(TZ=Asia/Seoul date '+%m-%d %H:%M:%S')] $*"; }
    34	
    35	rng() { local f; for f in "$1"/random_states_[0-9].pkl "$1"/random_states_[0-9][0-9].pkl; do [ -f "$f" ] && echo "$f"; done; }
    36	
    37	needs_work() {  # does older checkpoint dir $1 still hold something the policy removes?
    38	  local f
    39	  [ $((10#${1##*-} % 1000)) -ne 0 ] && return 0
    40	  for f in $RESUME; do [ -e "$1/$f" ] && return 0; done
    41	  [ -n "$(rng "$1")" ]
    42	}
    43	
    44	complete() {  # is checkpoint dir $1 fully written (all files present and non-empty, sizes stable)?
    45	  local d=$1 f s1 s2 big
    46	  for f in $WEIGHTS optimizer.bin model.safetensors custom_checkpoint_0.pkl scheduler.bin; do
    47	    [ -s "$d/$f" ] || return 1
    48	  done
    49	  big="$d/optimizer.bin $d/custom_checkpoint_0.pkl $d/clean_weights/model.safetensors $d/clean_weights/ema_model.safetensors"
    50	  s1=$(stat -c %s $big | tr '\n' ' ')
    51	  sleep "$SETTLE"
    52	  s2=$(stat -c %s $big | tr '\n' ' ')
    53	  [ "$s1" = "$s2" ]
    54	}
    55	
    56	in_use() {  # is any process holding a file of checkpoint dir $1 open?
    57	  local d=$1 p
    58	  for p in /proc/[0-9]*; do
    59	    ls -l "$p/fd" 2>/dev/null | grep -qF -- "$d/" && return 0
    60	  done
    61	  return 1
    62	}
    63	
    64	prune_old() {  # $1: a checkpoint older than $2, the run's latest complete checkpoint
    65	  local d=$1 L=$2 step f files what size
    66	  [[ "$d" =~ $PAT ]] || { log "SKIP (path does not match the expected pattern): $d"; return; }
    67	  step=$((10#${d##*-}))
    68	  in_use "$d" && { log "wait: $d is open in a running process"; return; }
    69	  if [ $((step % 1000)) -ne 0 ]; then what=delete; files="$WEIGHTS $RESUME"; else what=slim; files=$RESUME; fi
    70	  files=$(echo $(for f in $files; do [ -f "$d/$f" ] && echo "$d/$f"; done) $(rng "$d"))
    71	  size=0; [ -n "$files" ] && size=$(du -ch $files | tail -n 1 | cut -f1)
    72	  if [ "${DRY_RUN:-0}" = 1 ]; then
    73	    if [ $what = delete ]; then log "DRY RUN would delete $d ($size)"; else log "DRY RUN would slim $d to clean_weights/ (frees $size)"; fi
    74	    return
    75	  fi
    76	  if [ $what = delete ]; then log "deleting $d ($size); latest complete $L"; else log "slimming $d to clean_weights/ (frees $size); latest complete $L"; fi
    77	  for f in $files; do rm -- "$f"; done
    78	  if [ $what = delete ]; then
    79	    rmdir -- "$d/clean_weights" 2>/dev/null
    80	    rmdir -- "$d" 2>/dev/null || log "LEFT IN PLACE (unexpected contents): $d: $(ls -A "$d" | tr '\n' ' ')"
    81	  else
    82	    f=$(ls -A "$d" | grep -vx clean_weights | tr '\n' ' ')
    83	    [ -z "$f" ] || log "LEFT IN PLACE (unexpected contents): $d: $f"
    84	  fi
    85	}
    86	
    87	prune_run() {  # $1: a <run>/ldit_*/checkpoints folder
    88	  local L="" d o todo ck
    89	  ck=$(ls -d "$1"/checkpoint-$G8 2>/dev/null | sort -r)   # newest first
    90	  for d in $ck; do
    91	    if [ -z "$L" ]; then   # still looking for the latest complete checkpoint
    92	      todo=0; for o in $ck; do [[ "$o" < "$d" ]] && needs_work "$o" && { todo=1; break; }; done
    93	      [ $todo = 1 ] || return   # nothing older left to prune: skip the settle pause
    94	      complete "$d" && ! in_use "$d" && L=$d   # a checkpoint still open in a process is not taken as complete
    95	    else
    96	      needs_work "$d" && prune_old "$d" "$L"
    97	    fi
    98	  done
    99	}
   100	
   101	pass() {
   102	  local c
   103	  for c in "$ROOT"/*/ldit_*/checkpoints; do
   104	    [ -d "$c" ] || continue
   105	    case "$c" in "$ROOT"/smoke_*|"$ROOT"/upstream_*) continue ;; esac
   106	    prune_run "$c"
   107	  done
   108	}
   109	
   110	case "${1:-once}" in
   111	  once)  pass ;;
   112	  watch) while true; do pass; sleep "${2:-120}"; done ;;
   113	  *) echo "usage: $0 once|watch [secs]"; exit 2 ;;
   114	esac
15:- **Pilot wrapper scripts** in `project/scripts/pilot/` (`env.sh`, `gpu_checks.sh`, `launch_train.sh`, `track_eval.sh`, `track_wave.sh`, `wait_runs.sh`). They only call the reviewed commands below with the options written here; they were not sent to Codex. After each launch, compare the run's `args.json` with its config.
16:- **Tracking evaluations cannot share a card with training:** set A at 4 images per card peaks at 40 GB of 48 GB. With two 4-card runs per wave no card is free, so the 1000-step tracking evaluations of a wave run in the gap after it, spread over all 8 cards (`track_wave.sh`). During a wave, watch the training loss by pass count in `step_log.jsonl`. Wave 4 runs `A_loop_rms_bp2` alone; its 4 free cards take the step-5000 evaluations. `A_loop_rms_lr3` runs only if cards would otherwise idle.
42:The old paths `/mnt/sde/hyunbin/LoopedVOSR/{plan.md,reviews,release_gpus.sh,prune_ckpts.sh}` are symlinks into `VOSR/project/`.
46:1. **`lipforcing` has full priority on GPUs and storage, always.** It is another Claude session of the same user (`ListAgents`, then `SendMessage` to `lipforcing`). Before any GPU launch: confirm the cards are empty, tell it which cards you take and for how long. When it asks for a card: `/mnt/sde/hyunbin/LoopedVOSR/release_gpus.sh <indices|all>`, check `nvidia-smi`, and reply with a one-line confirmation that those cards show no processes; it launches only after that. On first contact after this handoff, tell it this session's name, since it will address its all-clear to `looped_sr`.
72:The wrappers in `project/scripts/pilot/` run the steps below: `gpu_checks.sh g g g g` (step 2, the four scripts in parallel), `launch_train.sh <config> <run> <cards> <port> [key=value ...]` (step 3), `wait_runs.sh <log|ckpt> <step> <runs...>` (one line when the runs reach a step, stall, or a foreign process appears on a GPU), `track_eval.sh` and `track_wave.sh <jobs-file> <gpus...>` (step 4).

codex
The session topology itself checks out: each GPU check command gets a distinct session while its collector remains able to record the exit code, and each tracking worker’s entire queue loop is the session leader that the parent waits on. I found one failed race fix in the foreign-PID revalidation, plus one older release snapshot race that the commit did not introduce but that directly affects the “no next job on a yielded card” check.
codex
One failed fix remains: INF-02. The other seven findings are closed, and I found no additional defect introduced by `3590b46`.

## Confirmation

- **INF-01 — CLOSED.** The heartbeat is touched only after `poll` succeeds in [yield_watch.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/yield_watch.sh:68).
- **INF-02 — NOT CLOSED — major.** Foreign-PID revalidation at [yield_watch.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/yield_watch.sh:49) checks `live "$p"` before `ours "$p"`, but does not re-read the command line afterward.

  Trigger:

  1. The poll correctly observes our process and a short-lived foreign process on the same card.
  2. In `yield`, `live "$p"` succeeds.
  3. The foreign process exits before `ours "$p"` runs.
  4. `ours` returns false because `/proc/$p` is gone, so `! ours "$p"` succeeds and the PID is accepted as foreign.
  5. `release_gpus.sh` re-queries the card, finds our still-running process, and kills its session even though no foreign process remains.

  Smallest fix: after `ours` returns false, re-read the command line and accept the PID only if that read is non-empty, matching the ordering already used by `poll`.
- **INF-03 — CLOSED.** `setsid -w` gives each GPU check command and each complete tracking-worker queue loop its own session. It still propagates the child status, so [gpu_checks.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/gpu_checks.sh:13) records every result and [track_wave.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/track_wave.sh:30) waits for every worker. With a stable current child, releasing a card selects only that worker’s session and descendants.
- **INF-04 — CLOSED.** [wait_runs.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/wait_runs.sh:25) consistently interprets logged step `s` as `s+1` completed updates.
- **INF-05 — CLOSED.** `ckpt_done` now requires stable sizes and no open descriptor anywhere under the checkpoint at [wait_runs.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/wait_runs.sh:34).
- **INF-06 — CLOSED.** Launch records the event-log size in `yield_cursor`, and the waiter uses the smallest cursor among its runs at [launch_train.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/launch_train.sh:25) and [wait_runs.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/wait_runs.sh:20).
- **INF-07 — CLOSED.** Protected overrides are rejected before watcher checks, run-directory creation, or launch at [launch_train.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/launch_train.sh:14).
- **INF-08 — CLOSED.** Every launch now uses `torchrun`, including one-card launches, at [launch_train.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/launch_train.sh:33).

The cleaner remains sound and unchanged. The modified tests are capable of failing and restrict their writes and signals to resources they create. All reviewed scripts passed read-only `bash -n` checks; the signal/delete test suite was not executed under the read-only instruction.

## Note

- Pre-existing release race, not introduced by `3590b46`: if a tracking child exits before [release_gpus.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/release_gpus.sh:35) re-queries the card, or the worker forks its next child after the session-PID snapshot, the worker or new child can escape and run another job on the yielded card.

INFRAR2_VERDICT: FINDINGS
tokens used
64,985
One failed fix remains: INF-02. The other seven findings are closed, and I found no additional defect introduced by `3590b46`.

## Confirmation

- **INF-01 — CLOSED.** The heartbeat is touched only after `poll` succeeds in [yield_watch.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/yield_watch.sh:68).
- **INF-02 — NOT CLOSED — major.** Foreign-PID revalidation at [yield_watch.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/yield_watch.sh:49) checks `live "$p"` before `ours "$p"`, but does not re-read the command line afterward.

  Trigger:

  1. The poll correctly observes our process and a short-lived foreign process on the same card.
  2. In `yield`, `live "$p"` succeeds.
  3. The foreign process exits before `ours "$p"` runs.
  4. `ours` returns false because `/proc/$p` is gone, so `! ours "$p"` succeeds and the PID is accepted as foreign.
  5. `release_gpus.sh` re-queries the card, finds our still-running process, and kills its session even though no foreign process remains.

  Smallest fix: after `ours` returns false, re-read the command line and accept the PID only if that read is non-empty, matching the ordering already used by `poll`.
- **INF-03 — CLOSED.** `setsid -w` gives each GPU check command and each complete tracking-worker queue loop its own session. It still propagates the child status, so [gpu_checks.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/gpu_checks.sh:13) records every result and [track_wave.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/track_wave.sh:30) waits for every worker. With a stable current child, releasing a card selects only that worker’s session and descendants.
- **INF-04 — CLOSED.** [wait_runs.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/wait_runs.sh:25) consistently interprets logged step `s` as `s+1` completed updates.
- **INF-05 — CLOSED.** `ckpt_done` now requires stable sizes and no open descriptor anywhere under the checkpoint at [wait_runs.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/wait_runs.sh:34).
- **INF-06 — CLOSED.** Launch records the event-log size in `yield_cursor`, and the waiter uses the smallest cursor among its runs at [launch_train.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/launch_train.sh:25) and [wait_runs.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/wait_runs.sh:20).
- **INF-07 — CLOSED.** Protected overrides are rejected before watcher checks, run-directory creation, or launch at [launch_train.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/launch_train.sh:14).
- **INF-08 — CLOSED.** Every launch now uses `torchrun`, including one-card launches, at [launch_train.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/pilot/launch_train.sh:33).

The cleaner remains sound and unchanged. The modified tests are capable of failing and restrict their writes and signals to resources they create. All reviewed scripts passed read-only `bash -n` checks; the signal/delete test suite was not executed under the read-only instruction.

## Note

- Pre-existing release race, not introduced by `3590b46`: if a tracking child exits before [release_gpus.sh](/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/release_gpus.sh:35) re-queries the card, or the worker forks its next child after the session-PID snapshot, the worker or new child can escape and run another job on the yielded card.

INFRAR2_VERDICT: FINDINGS
