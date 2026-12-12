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
+GPU=$1; LOG=$2; shift 2
+mkdir -p "$(dirname "$LOG")"
+t0=$(date +%s)
+CUDA_VISIBLE_DEVICES=$GPU "$@" >> "$LOG" 2>&1
+rc=$?
+echo "JOB exit=$rc sec=$(( $(date +%s) - t0 )) $LOG"
+exit $rc
diff --git a/project/scripts/pilot/launch_train.sh b/project/scripts/pilot/launch_train.sh
new file mode 100755
index 0000000..ae4f2ca
--- /dev/null
+++ b/project/scripts/pilot/launch_train.sh
@@ -0,0 +1,33 @@
+#!/usr/bin/env bash
+# Launch (or resume: rerun the identical command) one training run, detached.
+# usage: launch_train.sh <config-name> <run-name> <cards, e.g. 0,1,2,3> <master_port> [key=value ...]
+#   config-name: configs/looped/<config-name>.yml
+#   run-name:    output folder under runs/. When it differs from the config name, output_dir is overridden.
+#   key=value:   further --set overrides (e.g. pretrained_ckpt=..., max_train_steps=20)
+# checkpointing_steps=500 is always set (user ruling; the pruner keeps the 1000-step ones).
+set -u
+. "$(dirname "$(readlink -f "$0")")/env.sh"
+export LOOPEDVOSR_JOB=1   # marks this job and its children as ours (project/scripts/ours.sh)
+require_watcher
+[ $# -ge 4 ] || { echo "usage: $0 <config> <run> <cards> <port> [key=value ...]"; exit 2; }
+CFG=$1; RUN=$2; CARDS=$3; PORT=$4; shift 4
+[ -f "configs/looped/$CFG.yml" ] || { echo "no config configs/looped/$CFG.yml"; exit 2; }
+[ "$PORT" != 29500 ] || { echo "pick a master port other than 29500"; exit 2; }
+NP=$(echo "$CARDS" | tr ',' '\n' | grep -c .)
+OUT=$RUNS/$RUN
+mkdir -p "$OUT"
+SET=(checkpointing_steps=500)
+[ "$RUN" = "$CFG" ] || SET+=("output_dir=$OUT")
+SET+=("$@")
+{
+  echo "[$(kst) KST] cards=$CARDS nproc=$NP port=$PORT commit=$(git rev-parse HEAD) set: ${SET[*]}"
+  git status --short | grep -v '^??' | sed 's/^/  uncommitted: /'
+} >> "$OUT/launch_info.txt"
+if [ "$NP" -eq 1 ]; then
+  CUDA_VISIBLE_DEVICES=$CARDS setsid nohup $PY/python train_vosr_distill.py \
+    --config "configs/looped/$CFG.yml" --set "${SET[@]}" >> "$OUT/launch.log" 2>&1 &
+else
+  CUDA_VISIBLE_DEVICES=$CARDS setsid nohup $PY/torchrun --nproc_per_node="$NP" --master_port "$PORT" train_vosr_distill.py \
+    --config "configs/looped/$CFG.yml" --set "${SET[@]}" >> "$OUT/launch.log" 2>&1 &
+fi
+echo "launched $RUN on cards $CARDS (log $OUT/launch.log)"
diff --git a/project/scripts/pilot/track_eval.sh b/project/scripts/pilot/track_eval.sh
new file mode 100755
index 0000000..115c9fa
--- /dev/null
+++ b/project/scripts/pilot/track_eval.sh
@@ -0,0 +1,29 @@
+#!/usr/bin/env bash
+# Tracking evaluation of one 1000-step checkpoint (HANDOFF.md step 4): first 300 SA-Text lv2 images,
+# seed 0, one sampling step, adain. Looped runs: 1 2 4 8 16 passes with --diagnostics. Controls: 1 pass.
+# Frozen-backbone runs also assert that every non-feedback tensor equals the control's step-5000 EMA weights.
+# usage: track_eval.sh <gpu> <run-name> <step> <raw|ema> <looped|control|frozen> [control-run-name, for frozen]
+# Prints "TRACK <tag> exit=N sec=S" when done; the full output is in logs/track/<tag>.log.
+set -u
+. "$(dirname "$(readlink -f "$0")")/env.sh"
+export LOOPEDVOSR_JOB=1   # marks this job and its children as ours (project/scripts/ours.sh)
+require_watcher
+[ $# -ge 5 ] || { echo "usage: $0 <gpu> <run> <step> <raw|ema> <looped|control|frozen> [control-run]"; exit 2; }
+GPU=$1; RUN=$2; STEP=$3; W=$4; KIND=$5; CTRL=${6:-}
+D=$(run_dir "$RUN"); [ -n "$D" ] || { echo "TRACK ${RUN}_step${STEP}_${W} exit=no_run_dir"; exit 1; }
+TAG=${RUN}_step${STEP}_${W}   # eval_looped's default tag for a run directory
+mkdir -p "$LOGS/track"; LOG=$LOGS/track/$TAG.log
+case "$KIND" in
+  control) EXTRA=(--n_loops 1) ;;
+  looped)  EXTRA=(--n_loops 1 2 4 8 16 --diagnostics) ;;
+  frozen)  C=$(run_dir "$CTRL"); [ -n "$C" ] || { echo "TRACK $TAG exit=no_control_dir"; exit 1; }
+           EXTRA=(--n_loops 1 2 4 8 16 --diagnostics --assert_same_backbone "$C" --backbone_step 5000 --backbone_weights ema) ;;
+  *) echo "unknown kind $KIND"; exit 2 ;;
+esac
+t0=$(date +%s)
+CUDA_VISIBLE_DEVICES=$GPU $PY/python eval_looped.py --ckpt "$D" --step "$STEP" --weights "$W" \
+  --datasets satext_lv2 --seeds 0 --n_steps 1 "${EXTRA[@]}" --color_fix adain \
+  --out_dir "$EVAL" --nr_extra_seed -1 --limit 300 >> "$LOG" 2>&1
+rc=$?
+echo "TRACK $TAG exit=$rc sec=$(( $(date +%s) - t0 ))"
+exit $rc
diff --git a/project/scripts/pilot/track_wave.sh b/project/scripts/pilot/track_wave.sh
new file mode 100755
index 0000000..3dfbaa9
--- /dev/null
+++ b/project/scripts/pilot/track_wave.sh
@@ -0,0 +1,28 @@
+#!/usr/bin/env bash
+# Run a list of tracking evaluations over several cards: one worker per card, each taking the next job
+# from a shared queue. Put the long (looped) jobs first in the list.
+# usage: track_wave.sh <jobs-file> <gpu> [<gpu> ...]
+#   jobs-file lines: <run-name> <step> <raw|ema> <looped|control|frozen> [control-run-name]
+# Prints each job's TRACK line and ends with TRACK_WAVE_DONE ok=<n> failed=<n>.
+set -u
+HERE=$(dirname "$(readlink -f "$0")")
+. "$HERE/env.sh"
+export LOOPEDVOSR_JOB=1   # marks this job and its children as ours (project/scripts/ours.sh)
+require_watcher
+[ $# -ge 2 ] || { echo "usage: $0 <jobs-file> <gpu> [<gpu> ...]"; exit 2; }
+JOBS=$1; shift
+Q=$LOGS/track/queue_$(TZ=Asia/Seoul date +%m%d_%H%M%S).txt; mkdir -p "$LOGS/track"
+grep -v '^\s*\(#\|$\)' "$JOBS" > "$Q"
+RES=$Q.results; : > "$RES"
+worker() {
+  local gpu=$1 line
+  while true; do
+    line=$(flock "$Q.lock" sh -c 'head -n 1 "$0"; sed -i 1d "$0"' "$Q")
+    [ -n "$line" ] || break
+    # shellcheck disable=SC2086
+    "$HERE/track_eval.sh" "$gpu" $line | tee -a "$RES"
+  done
+}
+for g in "$@"; do worker "$g" & done
+wait
+echo "TRACK_WAVE_DONE ok=$(grep -c 'exit=0 ' "$RES") failed=$(grep -vc 'exit=0 ' "$RES")"
diff --git a/project/scripts/pilot/wait_runs.sh b/project/scripts/pilot/wait_runs.sh
new file mode 100755
index 0000000..46c2b17
--- /dev/null
+++ b/project/scripts/pilot/wait_runs.sh
@@ -0,0 +1,56 @@
+#!/usr/bin/env bash
+# Block until the named runs reach a step, or something needs attention. Prints ONE line and exits.
+# usage: wait_runs.sh <log|ckpt> <step> <run-name> [<run-name> ...]
+#   log  N: every run's step_log.jsonl has reached step N
+#   ckpt N: every run's checkpoint-N is completely written (sizes stable)
+# Lines printed:
+#   REACHED <mode> <N>: <run>=<last step> ...
+#   STALLED <run> last_step=<n> (no step logged for 15 minutes; crash or hang)
+#   YIELD_EVENT <newest YIELD line of $LOGS/yield_events.log>   (yield_watch.sh killed one of our jobs)
+#   WATCHER_DEAD   (yield_watch.sh's heartbeat is older than 90 seconds)
+# Exit codes: REACHED 0, STALLED 1, YIELD_EVENT 4, WATCHER_DEAD 5. Polls every 30 seconds.
+set -u
+. "$(dirname "$(readlink -f "$0")")/env.sh"
+LOGS=${LOGS_OVERRIDE:-$LOGS}   # tests
+MODE=$1; N=$2; shift 2
+EV=$LOGS/yield_events.log
+ev_size() { stat -c %s "$EV" 2>/dev/null || echo 0; }
+EV0=$(ev_size)
+last_step() {  # last step in a run's step log, or -1
+  local f; f=$(run_dir "$1")/step_log.jsonl
+  [ -s "$f" ] && tail -n 1 "$f" | sed -n 's/.*"step": *\([0-9]*\).*/\1/p' || echo -1
+}
+log_age() {  # seconds since the step log (or, before it exists, the launch log) was written
+  local f; f=$(run_dir "$1")/step_log.jsonl; [ -e "$f" ] || f=$RUNS/$1/launch.log
+  [ -e "$f" ] && echo $(( $(date +%s) - $(stat -c %Y "$f") )) || echo 0
+}
+ckpt_done() {  # clean_weights/ is the last thing a checkpoint writes; the pruner may already have removed the resume state
+  local d s1 s2; d=$(run_dir "$1")/checkpoints/checkpoint-$(printf %08d "$N")
+  [ -s "$d/clean_weights/ema_model.safetensors" ] && [ -s "$d/clean_weights/model.safetensors" ] || return 1
+  s1=$(stat -c %s "$d/clean_weights/ema_model.safetensors" "$d/clean_weights/model.safetensors" | tr '\n' ' ')
+  sleep 20
+  s2=$(stat -c %s "$d/clean_weights/ema_model.safetensors" "$d/clean_weights/model.safetensors" | tr '\n' ' ')
+  [ "$s1" = "$s2" ]
+}
+while true; do
+  all=1; summary=""
+  for r in "$@"; do
+    s=$(last_step "$r"); s=${s:--1}; summary="$summary $r=$s"
+    if [ "$MODE" = ckpt ]; then ckpt_done "$r" || all=0; else [ "$s" -ge "$N" ] || all=0; fi
+  done
+  [ $all -eq 1 ] && { echo "REACHED $MODE $N:$summary"; exit 0; }
+  for r in "$@"; do
+    s=$(last_step "$r"); s=${s:--1}
+    if [ "$MODE" = ckpt ] && ckpt_done "$r"; then continue; fi
+    if [ "$MODE" = log ] && [ "$s" -ge "$N" ]; then continue; fi
+    [ "$(log_age "$r")" -gt 900 ] && { echo "STALLED $r last_step=$s"; exit 1; }
+  done
+  if [ "$(ev_size)" -gt "$EV0" ]; then
+    echo "YIELD_EVENT $(grep 'YIELD gpu=' "$EV" | tail -n 1 | cut -c1-400)"; exit 4
+  fi
+  hb=$LOGS/yield_watch.heartbeat
+  if [ ! -e "$hb" ] || [ $(( $(date +%s) - $(stat -c %Y "$hb") )) -gt 90 ]; then
+    echo "WATCHER_DEAD (no fresh $hb): restart yield_watch.sh"; exit 5
+  fi
+  sleep 30
+done
diff --git a/project/scripts/prune_ckpts.sh b/project/scripts/prune_ckpts.sh
index 5637972..e48776e 100755
--- a/project/scripts/prune_ckpts.sh
+++ b/project/scripts/prune_ckpts.sh
@@ -1,68 +1,114 @@
 #!/usr/bin/env bash
-# Checkpoint pruning policy (user, 2026-12-11): training saves every 500 steps, but only the
-# 1000-step checkpoints are kept. A checkpoint at step N with N % 1000 == 500 is a resume point
-# only; it is deleted once the checkpoint at N+500 is completely written.
+# Checkpoint pruning policy. Training saves a resumable checkpoint every 500 steps.
+#   (user, 2026-12-11) a checkpoint whose step is not a multiple of 1000 is deleted entirely once a
+#                      newer checkpoint is completely written;
+#   (user, 2026-12-12) the resume state of every checkpoint except the latest complete one is deleted;
+#                      the 1000-step checkpoints keep clean_weights/ (what evaluation reads).
+# So a run holds: its latest complete checkpoint L in full (and anything newer than L untouched), and
+# for each older 1000-step checkpoint only clean_weights/.
 #
-# Deletes by explicit file name only (no recursive delete): the known files of an accelerate
-# checkpoint, then the two now-empty directories with rmdir. Anything unexpected is left in place
-# and reported.
+# Deletes by explicit file name only (no recursive delete), then empty directories with rmdir.
+# Anything unexpected is left in place and reported. A checkpoint that a running process has open is
+# skipped. Runs named smoke_* and upstream_* are never touched.
 #
 # usage: prune_ckpts.sh once          # one pass over all runs
 #        prune_ckpts.sh watch [secs]  # repeat every [secs] (default 120)
 #        DRY_RUN=1 prune_ckpts.sh once
+# tests only: PRUNE_ROOT (must lie under /mnt/sdf/hyunbin/LoopedVOSR/.tmp/), PRUNE_SETTLE_SECS (default 20)
 set -u
-ROOT=/mnt/sdf/hyunbin/LoopedVOSR/runs
-PAT='^/mnt/sdf/hyunbin/LoopedVOSR/runs/[A-Za-z0-9_]+/ldit_[^/]+/checkpoints/checkpoint-[0-9]{8}$'
-FILES="clean_weights/ema_model.safetensors clean_weights/model.safetensors custom_checkpoint_0.pkl model.safetensors model_1.safetensors optimizer.bin scheduler.bin"
+export LC_ALL=C
+REAL_ROOT=/mnt/sdf/hyunbin/LoopedVOSR/runs
+ROOT=${PRUNE_ROOT:-$REAL_ROOT}
+SETTLE=${PRUNE_SETTLE_SECS:-20}
+case "$ROOT" in
+  "$REAL_ROOT"|/mnt/sdf/hyunbin/LoopedVOSR/.tmp/?*) ;;
+  *) echo "refusing root $ROOT (only $REAL_ROOT, or for tests a folder under /mnt/sdf/hyunbin/LoopedVOSR/.tmp/)"; exit 2 ;;
+esac
+[[ "$ROOT" =~ ^[A-Za-z0-9_./-]+$ ]] && [ "$(readlink -f "$ROOT")" = "$ROOT" ] \
+  || { echo "refusing root $ROOT (not a plain absolute path)"; exit 2; }
+PAT="^${ROOT//./\\.}/[A-Za-z0-9_]+/ldit_[^/]+/checkpoints/checkpoint-[0-9]{8}$"
+WEIGHTS="clean_weights/ema_model.safetensors clean_weights/model.safetensors"
+RESUME="optimizer.bin custom_checkpoint_0.pkl model.safetensors model_1.safetensors scheduler.bin"
+G8='[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]'
 log() { echo "[$(TZ=Asia/Seoul date '+%m-%d %H:%M:%S')] $*"; }
 
-complete() {  # is checkpoint dir $1 fully written (all big files present, sizes stable)?
-  local d=$1 f s1 s2
-  for f in clean_weights/ema_model.safetensors clean_weights/model.safetensors optimizer.bin model.safetensors; do
+rng() { local f; for f in "$1"/random_states_[0-9].pkl "$1"/random_states_[0-9][0-9].pkl; do [ -f "$f" ] && echo "$f"; done; }
+
+needs_work() {  # does older checkpoint dir $1 still hold something the policy removes?
+  local f
+  [ $((10#${1##*-} % 1000)) -ne 0 ] && return 0
+  for f in $RESUME; do [ -e "$1/$f" ] && return 0; done
+  [ -n "$(rng "$1")" ]
+}
+
+complete() {  # is checkpoint dir $1 fully written (all files present and non-empty, sizes stable)?
+  local d=$1 f s1 s2 big
+  for f in $WEIGHTS optimizer.bin model.safetensors custom_checkpoint_0.pkl scheduler.bin; do
     [ -s "$d/$f" ] || return 1
   done
-  s1=$(stat -c %s "$d/optimizer.bin" "$d/clean_weights/ema_model.safetensors" | tr '\n' ' ')
-  sleep 20
-  s2=$(stat -c %s "$d/optimizer.bin" "$d/clean_weights/ema_model.safetensors" | tr '\n' ' ')
+  big="$d/optimizer.bin $d/custom_checkpoint_0.pkl $d/clean_weights/model.safetensors $d/clean_weights/ema_model.safetensors"
+  s1=$(stat -c %s $big | tr '\n' ' ')
+  sleep "$SETTLE"
+  s2=$(stat -c %s $big | tr '\n' ' ')
   [ "$s1" = "$s2" ]
 }
 
 in_use() {  # is any process holding a file of checkpoint dir $1 open?
   local d=$1 p
   for p in /proc/[0-9]*; do
-    ls -l "$p/fd" 2>/dev/null | grep -q -- "$d/" && return 0
+    ls -l "$p/fd" 2>/dev/null | grep -qF -- "$d/" && return 0
   done
   return 1
 }
 
-prune_one() {
-  local d=$1 step next f
+prune_old() {  # $1: a checkpoint older than $2, the run's latest complete checkpoint
+  local d=$1 L=$2 step f files what size
   [[ "$d" =~ $PAT ]] || { log "SKIP (path does not match the expected pattern): $d"; return; }
   step=$((10#${d##*-}))
-  [ $((step % 1000)) -eq 500 ] || return
-  next=$(printf '%s/checkpoint-%08d' "$(dirname "$d")" $((step + 500)))
-  [ -d "$next" ] || return
-  complete "$next" || { log "wait: $next not complete yet"; return; }
   in_use "$d" && { log "wait: $d is open in a running process"; return; }
-  if [ "${DRY_RUN:-0}" = 1 ]; then log "DRY RUN would delete $d ($(du -sh "$d" | cut -f1))"; return; fi
-  log "deleting $d ($(du -sh "$d" | cut -f1)); kept $next"
-  for f in $FILES; do [ -f "$d/$f" ] && rm -- "$d/$f"; done
-  for f in "$d"/random_states_[0-9].pkl "$d"/random_states_[0-9][0-9].pkl; do [ -f "$f" ] && rm -- "$f"; done
-  rmdir -- "$d/clean_weights" 2>/dev/null
-  rmdir -- "$d" 2>/dev/null || log "LEFT IN PLACE (unexpected contents): $d: $(ls -A "$d" | tr '\n' ' ')"
+  if [ $((step % 1000)) -ne 0 ]; then what=delete; files="$WEIGHTS $RESUME"; else what=slim; files=$RESUME; fi
+  files=$(echo $(for f in $files; do [ -f "$d/$f" ] && echo "$d/$f"; done) $(rng "$d"))
+  size=0; [ -n "$files" ] && size=$(du -ch $files | tail -n 1 | cut -f1)
+  if [ "${DRY_RUN:-0}" = 1 ]; then
+    if [ $what = delete ]; then log "DRY RUN would delete $d ($size)"; else log "DRY RUN would slim $d to clean_weights/ (frees $size)"; fi
+    return
+  fi
+  if [ $what = delete ]; then log "deleting $d ($size); latest complete $L"; else log "slimming $d to clean_weights/ (frees $size); latest complete $L"; fi
+  for f in $files; do rm -- "$f"; done
+  if [ $what = delete ]; then
+    rmdir -- "$d/clean_weights" 2>/dev/null
+    rmdir -- "$d" 2>/dev/null || log "LEFT IN PLACE (unexpected contents): $d: $(ls -A "$d" | tr '\n' ' ')"
+  else
+    f=$(ls -A "$d" | grep -vx clean_weights | tr '\n' ' ')
+    [ -z "$f" ] || log "LEFT IN PLACE (unexpected contents): $d: $f"
+  fi
+}
+
+prune_run() {  # $1: a <run>/ldit_*/checkpoints folder
+  local L="" d o todo ck
+  ck=$(ls -d "$1"/checkpoint-$G8 2>/dev/null | sort -r)   # newest first
+  for d in $ck; do
+    if [ -z "$L" ]; then   # still looking for the latest complete checkpoint
+      todo=0; for o in $ck; do [[ "$o" < "$d" ]] && needs_work "$o" && { todo=1; break; }; done
+      [ $todo = 1 ] || return   # nothing older left to prune: skip the settle pause
+      complete "$d" && ! in_use "$d" && L=$d   # a checkpoint still open in a process is not taken as complete
+    else
+      needs_work "$d" && prune_old "$d" "$L"
+    fi
+  done
 }
 
 pass() {
-  local d
-  for d in "$ROOT"/*/ldit_*/checkpoints/checkpoint-[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]; do
-    [ -d "$d" ] || continue
-    case "$d" in "$ROOT"/smoke_*|"$ROOT"/upstream_*) continue ;; esac
-    prune_one "$d"
+  local c
+  for c in "$ROOT"/*/ldit_*/checkpoints; do
+    [ -d "$c" ] || continue
+    case "$c" in "$ROOT"/smoke_*|"$ROOT"/upstream_*) continue ;; esac
+    prune_run "$c"
   done
 }
 
 case "${1:-once}" in
   once)  pass ;;
   watch) while true; do pass; sleep "${2:-120}"; done ;;
   *) echo "usage: $0 once|watch [secs]"; exit 2 ;;
 esac
diff --git a/project/scripts/release_gpus.sh b/project/scripts/release_gpus.sh
index 6a83971..3d6373c 100755
--- a/project/scripts/release_gpus.sh
+++ b/project/scripts/release_gpus.sh
@@ -1,67 +1,61 @@
 #!/usr/bin/env bash
 # Kill every LoopedVOSR process holding the given GPUs (or all LoopedVOSR GPU work with "all"),
-# then print what is left on the cards. Only touches processes started from this project's
-# Python environment (/mnt/sde/hyunbin/LoopedVOSR/env/bin/...), i.e. our own jobs.
+# then print what is left on the cards. Only touches our own jobs, as defined by ours.sh.
 #
 # usage: release_gpus.sh all        # everything of ours, every card
 #        release_gpus.sh 0 3        # only our processes that hold GPU 0 or GPU 3
+#        DRY_RUN=1 release_gpus.sh 3   # print the targets, signal nothing
+# NVSMI overrides the nvidia-smi command (tests).
 set -u
-ENV_TAG="/mnt/sde/hyunbin/LoopedVOSR/env/bin/"
+. "$(dirname "$(readlink -f "$0")")/ours.sh"
+NVSMI=${NVSMI:-nvidia-smi}
 
 SELF_TREE=" $$ $PPID $(ps -o ppid= -p $PPID 2>/dev/null | tr -d ' ') "
-
-ours() {  # is PID one of ours? Jobs are launched either with the absolute env path or as
-          # ../env/bin/python from inside the project, so also accept python/torchrun/eval/train
-          # command lines whose working directory is under the project root. Queue shells that
-          # would start the next job are matched the same way, so a queue dies with its job.
+mine() {  # ours, but never this script or its caller
   case "$SELF_TREE" in *" $1 "*) return 1 ;; esac
-  local cmd cwd
-  cmd=$(tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null) || return 1
-  [ -z "$cmd" ] && return 1
-  case "$cmd" in *"$ENV_TAG"*|*LoopedVOSR/logs/eval_queue*) return 0 ;; esac   # jobs, and queue scripts that would start the next job
-  cwd=$(readlink "/proc/$1/cwd" 2>/dev/null)
-  case "$cwd" in /mnt/sde/hyunbin/LoopedVOSR*)
-    case "$cmd" in *env/bin/python*|*torchrun*|*eval_looped.py*|*train_vosr_distill.py*|*stage0/*) return 0 ;; esac ;;
-  esac
-  return 1
+  ours "$1"
 }
 
 pids_all() {  # every process of ours (launchers, ranks, dataloader workers)
-  for d in /proc/[0-9]*; do p=${d#/proc/}; ours "$p" && echo "$p"; done
+  for d in /proc/[0-9]*; do p=${d#/proc/}; mine "$p" && echo "$p"; done
 }
 
-pids_on_gpus() {  # our processes holding the listed GPU indices, plus their process groups
-  local want=" $* "
-  nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null | while IFS=', ' read -r uuid pid; do
-    idx=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v u="$uuid" '$2==u{print $1}')
-    case "$want" in *" $idx "*) ours "$pid" && echo "$pid" ;; esac
+pids_on_gpus() {  # our processes holding the listed GPU indices
+  local want=" $* " map
+  map=$("$NVSMI" --query-gpu=index,uuid --format=csv,noheader)
+  "$NVSMI" --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null | while IFS=', ' read -r uuid pid; do
+    idx=$(awk -F', ' -v u="$uuid" '$2==u{print $1}' <<< "$map")
+    case "$want" in *" $idx "*) mine "$pid" && echo "$pid" ;; esac
   done
 }
 
 if [ "${1:-}" = "all" ]; then
   targets=$(pids_all)
 else
   seeds=$(pids_on_gpus "$@")
   # a multi-GPU run must die as a whole: take the whole session of each seed PID
   targets=""
   for p in $seeds; do
     sid=$(ps -o sid= -p "$p" 2>/dev/null | tr -d ' ')
-    for q in $(ps -o pid= -s "$sid" 2>/dev/null); do ours "$q" && targets="$targets $q"; done
+    [ -n "$sid" ] && for q in $(ps -o pid= -s "$sid" 2>/dev/null); do mine "$q" && targets="$targets $q"; done
     targets="$targets $p"
   done
 fi
 targets=$(echo $targets | tr ' ' '\n' | sort -u | tr '\n' ' ')
 
 if [ -z "${targets// }" ]; then
   echo "nothing of ours to kill"
+elif [ "${DRY_RUN:-0}" = 1 ]; then
+  echo "DRY RUN would TERM: $targets"
+  for p in $targets; do echo "  $p $(tr '\0' ' ' 2>/dev/null < "/proc/$p/cmdline" | cut -c1-160)"; done
 else
   echo "TERM: $targets"; kill -TERM $targets 2>/dev/null
   for i in 1 2 3 4 5 6 7 8; do
     sleep 1; alive=""; for p in $targets; do kill -0 "$p" 2>/dev/null && alive="$alive $p"; done
     [ -z "$alive" ] && break
   done
   [ -n "${alive:-}" ] && { echo "KILL: $alive"; kill -KILL $alive 2>/dev/null; sleep 2; }
 fi
 echo "--- GPU state $(TZ=Asia/Seoul date '+%H:%M:%S KST')"
-nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ';'; echo
-nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader | cut -c1-140
+"$NVSMI" --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ';'; echo
+"$NVSMI" --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader | cut -c1-140
diff --git a/project/scripts/tests/fake_nvidia_smi.sh b/project/scripts/tests/fake_nvidia_smi.sh
new file mode 100755
index 0000000..8f50286
--- /dev/null
+++ b/project/scripts/tests/fake_nvidia_smi.sh
@@ -0,0 +1,10 @@
+#!/usr/bin/env bash
+# Test stand-in for nvidia-smi (pass it as NVSMI). Prints the synthetic rows in $FAKE_SMI_DIR:
+# gpus.csv ("<index>, <uuid>") and apps.csv ("<uuid>, <pid>"); fails while $FAKE_SMI_DIR/fail exists.
+[ -e "$FAKE_SMI_DIR/fail" ] && { echo "fake nvidia-smi failure" >&2; exit 9; }
+case "$*" in
+  *--query-gpu=index,uuid*) cat "$FAKE_SMI_DIR/gpus.csv" ;;
+  *--query-gpu=*)           awk -F', ' '{print $1 ", 0 MiB"}' "$FAKE_SMI_DIR/gpus.csv" ;;
+  *--query-compute-apps=*)  cat "$FAKE_SMI_DIR/apps.csv" ;;
+  *) echo "fake nvidia-smi: unsupported arguments: $*" >&2; exit 2 ;;
+esac
diff --git a/project/scripts/tests/test_prune.sh b/project/scripts/tests/test_prune.sh
new file mode 100755
index 0000000..4971c99
--- /dev/null
+++ b/project/scripts/tests/test_prune.sh
@@ -0,0 +1,94 @@
+#!/usr/bin/env bash
+# CPU-only test of prune_ckpts.sh on fake run trees of tiny files under .tmp/prune_test_<pid>/.
+# Prints one PASS/FAIL line per case; exits 1 on any failure.
+set -u
+export LC_ALL=C TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp PRUNE_SETTLE_SECS=1
+unset DRY_RUN PRUNE_ROOT
+P=$(dirname "$(dirname "$(readlink -f "$0")")")/prune_ckpts.sh
+T=$TMPDIR/prune_test_$$
+FILES="clean_weights/ema_model.safetensors clean_weights/model.safetensors optimizer.bin custom_checkpoint_0.pkl
+       model.safetensors model_1.safetensors scheduler.bin random_states_0.pkl random_states_1.pkl notes.txt"
+SLIM="./clean_weights ./clean_weights/ema_model.safetensors ./clean_weights/model.safetensors "
+FULL="./clean_weights ./clean_weights/ema_model.safetensors ./clean_weights/model.safetensors ./custom_checkpoint_0.pkl ./model.safetensors ./model_1.safetensors ./optimizer.bin ./random_states_0.pkl ./random_states_1.pkl ./scheduler.bin "
+HALF="./clean_weights ./clean_weights/model.safetensors ./custom_checkpoint_0.pkl ./model.safetensors ./model_1.safetensors ./optimizer.bin ./random_states_0.pkl ./random_states_1.pkl ./scheduler.bin "
+fails=0; HOLDER=""
+check() { if eval "$2"; then echo "PASS $1"; else echo "FAIL $1"; fails=$((fails + 1)); fi; }
+ck() { printf '%s/%s/runs/%s/ldit_distill_test/checkpoints/checkpoint-%08d' "$T" "$1" "$2" "$3"; }  # ck <scenario> <run> <step>
+mk() {  # mk <scenario> <run> <step> [half]: a checkpoint of 1-byte files; "half" lacks the EMA weights
+  local d f; d=$(ck "$1" "$2" "$3"); mkdir -p "$d/clean_weights"
+  for f in $FILES; do [ "$f" = notes.txt ] || printf x > "$d/$f"; done
+  [ "${4:-}" = half ] && rm -- "$d/clean_weights/ema_model.safetensors"
+  return 0
+}
+contents() { if [ -d "$1" ]; then (cd "$1" && find . -mindepth 1 | sort | tr '\n' ' '); else echo GONE; fi; }
+prune() { PRUNE_ROOT=$T/$1/runs "$P" once; }   # prune <scenario>
+
+cleanup() {  # explicit names and rmdir only
+  local d f s r
+  [ -n "$HOLDER" ] && kill "$HOLDER" 2>/dev/null
+  for s in main busy odd; do
+    for r in A_x smoke_A_x; do
+      for d in "$T/$s/runs/$r"/ldit_distill_test/checkpoints/checkpoint-*; do
+        [ -d "$d" ] || continue
+        for f in $FILES; do rm -f -- "$d/$f"; done
+        rmdir "$d/clean_weights" 2>/dev/null; rmdir "$d"
+      done
+      [ -d "$T/$s/runs/$r" ] && rmdir "$T/$s/runs/$r/ldit_distill_test/checkpoints" "$T/$s/runs/$r/ldit_distill_test" "$T/$s/runs/$r"
+    done
+    [ -d "$T/$s" ] && rmdir "$T/$s/runs" "$T/$s"
+  done
+  rm -f -- "$T"/*.out; rmdir "$T" || echo "NOTE: $T not empty after cleanup"
+}
+trap cleanup EXIT
+mkdir -p "$T"
+
+# --- main: 500 1000 1500 2000 complete, 2500 half-written; a smoke_ run with the same layout
+for s in 500 1000 1500 2000; do mk main A_x $s; mk main smoke_A_x $s; done
+mk main A_x 2500 half; mk main smoke_A_x 2500 half
+before=$(contents "$T/main")
+DRY_RUN=1 prune main > "$T/dry.out" 2>&1
+check "DRY_RUN=1 deletes nothing (and reports what it would do)" \
+  '[ "$(contents "$T/main")" = "$before" ] && grep -q "DRY RUN would delete .*checkpoint-00000500" "$T/dry.out" && grep -q "DRY RUN would slim .*checkpoint-00001000" "$T/dry.out"'
+
+smoke_before=$(contents "$T/main/runs/smoke_A_x")
+prune main > "$T/p1.out" 2>&1
+check "pass 1: 500 and 1500 deleted" '[ "$(contents "$(ck main A_x 500)")" = GONE ] && [ "$(contents "$(ck main A_x 1500)")" = GONE ]'
+check "pass 1: 1000 slimmed to clean_weights/" '[ "$(contents "$(ck main A_x 1000)")" = "$SLIM" ]'
+check "pass 1: 2000 (latest complete) and 2500 (half-written) untouched" \
+  '[ "$(contents "$(ck main A_x 2000)")" = "$FULL" ] && [ "$(contents "$(ck main A_x 2500)")" = "$HALF" ]'
+check "smoke_ run skipped" '[ "$(contents "$T/main/runs/smoke_A_x")" = "$smoke_before" ] && ! grep -q smoke_ "$T/p1.out"'
+
+printf x > "$(ck main A_x 2500)/clean_weights/ema_model.safetensors"   # 2500 finishes writing
+prune main > "$T/p2.out" 2>&1
+check "pass 2: 2000 slimmed, 2500 untouched" \
+  '[ "$(contents "$(ck main A_x 2000)")" = "$SLIM" ] && [ "$(contents "$(ck main A_x 2500)")" = "$FULL" ]'
+check "pass 2: slimmed 1000 not touched or logged again" \
+  '[ "$(contents "$(ck main A_x 1000)")" = "$SLIM" ] && ! grep -q checkpoint-00001000 "$T/p2.out"'
+after2=$(contents "$T/main")
+prune main > "$T/p3.out" 2>&1
+check "pass 3: nothing left to do, no output" '[ "$(contents "$T/main")" = "$after2" ] && [ ! -s "$T/p3.out" ]'
+
+# --- busy: a process holds a file of 1500 open; 2000 is the latest complete
+for s in 1000 1500 2000; do mk busy A_x $s; done
+sleep 300 < "$(ck busy A_x 1500)/optimizer.bin" & HOLDER=$!
+sleep 1
+prune busy > "$T/busy.out" 2>&1
+check "checkpoint held open by a process is skipped" \
+  '[ "$(contents "$(ck busy A_x 1500)")" = "$FULL" ] && grep -q "checkpoint-00001500 is open in a running process" "$T/busy.out" && [ "$(contents "$(ck busy A_x 1000)")" = "$SLIM" ]'
+kill "$HOLDER"; wait "$HOLDER" 2>/dev/null; HOLDER=""
+
+# --- odd: an unexpected file in a checkpoint that is to be deleted
+mk odd A_x 500; printf x > "$(ck odd A_x 500)/notes.txt"; mk odd A_x 1000
+prune odd > "$T/odd.out" 2>&1
+check "unexpected file left in place and reported" \
+  '[ "$(contents "$(ck odd A_x 500)")" = "./notes.txt " ] && grep -q "LEFT IN PLACE (unexpected contents): .*checkpoint-00000500: notes.txt" "$T/odd.out"'
+
+# --- roots outside the allowed places are refused (DRY_RUN=1 as a second guard)
+out1=$(DRY_RUN=1 PRUNE_ROOT=/mnt/sdf/hyunbin/LoopedVOSR/.tmp_x/runs "$P" once 2>&1); rc1=$?
+out2=$(DRY_RUN=1 PRUNE_ROOT=/mnt/sdf/hyunbin/LoopedVOSR/.tmp/../runs "$P" once 2>&1); rc2=$?
+out3=$(DRY_RUN=1 PRUNE_ROOT=/mnt/sdf/hyunbin/LoopedVOSR/.tmp/ "$P" once 2>&1); rc3=$?
+check "root outside the allowed places refused" \
+  '[ $rc1 = 2 ] && [ $rc2 = 2 ] && [ $rc3 = 2 ] && [[ "$out1$out2$out3" == refusing*refusing*refusing* ]]'
+
+[ $fails -eq 0 ] && echo "ALL PASS" || echo "$fails FAILED"
+[ $fails -eq 0 ]
diff --git a/project/scripts/tests/test_yield.sh b/project/scripts/tests/test_yield.sh
new file mode 100755
index 0000000..5dc7b32
--- /dev/null
+++ b/project/scripts/tests/test_yield.sh
@@ -0,0 +1,96 @@
+#!/usr/bin/env bash
+# CPU-only test of yield_watch.sh (+ release_gpus.sh, ours.sh) and of wait_runs.sh's YIELD_EVENT exit.
+# A fake nvidia-smi (NVSMI) lists sleep processes: "our" runs carry LOOPEDVOSR_JOB=1, each in its own
+# session (one run of two sleeps on fake GPU 3, one on fake GPU 5); an unmarked sleep is another user.
+# Only processes this test started are ever signalled. Prints one PASS/FAIL line per case.
+set -u
+export LC_ALL=C TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp
+unset DRY_RUN LOOPEDVOSR_JOB LOGS_OVERRIDE
+S=$(dirname "$(dirname "$(readlink -f "$0")")")   # project/scripts
+T=$TMPDIR/yield_test_$$
+export NVSMI=$S/tests/fake_nvidia_smi.sh FAKE_SMI_DIR=$T
+CASES="foreign_elsewhere ours_alone ghost dry smi_fail yield wait"
+fails=0; ALL=""; APPENDER=""
+check() { if eval "$2"; then echo "PASS $1"; else echo "FAIL $1"; fails=$((fails + 1)); fi; }
+alive() { local s; s=$(ps -o stat= -p "$1" 2>/dev/null); [ -n "$s" ] && [ "${s:0:1}" != Z ]; }
+all_alive() { local p; for p in "$@"; do alive "$p" || return 1; done; }
+none_alive() { local p; for p in "$@"; do alive "$p" && return 1; done; return 0; }
+apps() { local r; : > "$T/apps.csv"; for r in "$@"; do echo "$r" >> "$T/apps.csv"; done; }
+watch_once() { LOGS_OVERRIDE=$T/logs_$1 "$S/yield_watch.sh" --once 1; }   # watch_once <case>
+nyield() { grep -c "^\[.*\] YIELD gpu=" "$T/logs_$1/yield_events.log" 2>/dev/null; }
+
+cleanup() {  # stop our own test processes by pid; delete files by name, folders with rmdir
+  local p c f
+  for p in $ALL $APPENDER; do alive "$p" && kill "$p" 2>/dev/null; done
+  for c in $CASES; do
+    for f in yield_events.log yield_watch.log yield_watch.heartbeat; do rm -f -- "$T/logs_$c/$f"; done
+    [ -d "$T/logs_$c" ] && rmdir "$T/logs_$c"
+  done
+  for f in gpus.csv apps.csv fail r3sh r3a r3b r5sh r5a fsh wr.out; do rm -f -- "$T/$f"; done
+  rmdir "$T" || echo "NOTE: $T not empty after cleanup"
+}
+trap cleanup EXIT
+mkdir -p "$T"; for c in $CASES; do mkdir -p "$T/logs_$c"; done
+for i in 0 1 2 3 4 5 6 7; do echo "$i, GPU-fake-$i"; done > "$T/gpus.csv"
+apps
+
+# Start the stand-ins, double-forked so they are not this shell's children (no zombies when killed).
+( env LOOPEDVOSR_JOB=1 setsid sh -c 'echo $$ > "$0/r3sh"; sleep 3001 & echo $! > "$0/r3a"; sleep 3002 & echo $! > "$0/r3b"; wait' "$T" 2>/dev/null & )
+( env LOOPEDVOSR_JOB=1 setsid sh -c 'echo $$ > "$0/r5sh"; sleep 3005 & echo $! > "$0/r5a"; wait' "$T" 2>/dev/null & )
+( cd "$T" || exit; sh -c 'echo $$ > "$0/fsh"; exec sleep 3009' "$T" 2>/dev/null & )
+for i in $(seq 50); do [ -s "$T/r3b" ] && [ -s "$T/r5a" ] && [ -s "$T/fsh" ] && break; sleep 0.1; done
+R3SH=$(cat "$T/r3sh"); R3A=$(cat "$T/r3a"); R3B=$(cat "$T/r3b"); R5SH=$(cat "$T/r5sh"); R5A=$(cat "$T/r5a"); F=$(cat "$T/fsh")
+ALL="$R3SH $R3A $R3B $R5SH $R5A $F"
+# Safety: each of our runs must be in its own session, not in this shell's.
+MYSID=$(ps -o sid= -p $$ | tr -d ' ')
+if [ "$(ps -o sid= -p "$R3A" | tr -d ' ')" != "$R3SH" ] || [ "$(ps -o sid= -p "$R5A" | tr -d ' ')" != "$R5SH" ] \
+   || [ "$R3SH" = "$MYSID" ] || ! all_alive $ALL; then
+  echo "FAIL setup (sessions or stand-in processes not as expected); aborting"; exit 1
+fi
+GHOST=4194000; while [ -e "/proc/$GHOST" ]; do GHOST=$((GHOST - 1)); done
+
+apps "GPU-fake-3, $R3A" "GPU-fake-3, $R3B" "GPU-fake-5, $R5A" "GPU-fake-1, $F"
+watch_once foreign_elsewhere
+check "foreign process on a card without ours: nothing killed" 'all_alive $ALL && [ ! -s "$T/logs_foreign_elsewhere/yield_events.log" ]'
+
+apps "GPU-fake-3, $R3A" "GPU-fake-3, $R3B" "GPU-fake-5, $R5A"
+watch_once ours_alone
+check "ours alone: nothing killed" 'all_alive $ALL && [ ! -s "$T/logs_ours_alone/yield_events.log" ]'
+
+apps "GPU-fake-3, $R3A" "GPU-fake-3, $R3B" "GPU-fake-3, $GHOST"
+watch_once ghost
+check "listed pid with no /proc entry ignored" 'all_alive $ALL && [ ! -s "$T/logs_ghost/yield_events.log" ]'
+
+apps "GPU-fake-3, $R3A" "GPU-fake-3, $R3B" "GPU-fake-3, $F" "GPU-fake-5, $R5A"
+DRY_RUN=1 watch_once dry
+want=$(echo $R3SH $R3A $R3B | tr ' ' '\n' | sort -u | tr '\n' ' ')
+check "DRY_RUN=1: nothing killed, DRY YIELD logged, targets exactly our GPU-3 session" \
+  'all_alive $ALL && grep -q "DRY YIELD gpu=3 foreign_pid=$F " "$T/logs_dry/yield_events.log" && [ "$(nyield dry)" = 0 ] && grep -qx "DRY RUN would TERM: $want" "$T/logs_dry/yield_events.log"'
+[ $fails -eq 0 ] || { echo "aborting before the case that kills"; exit 1; }
+
+touch "$T/fail"
+watch_once smi_fail
+rm -f -- "$T/fail"
+check "nvidia-smi failure: poll skipped, logged once, heartbeat touched" \
+  'all_alive $ALL && [ "$(grep -c "nvidia-smi failed" "$T/logs_smi_fail/yield_watch.log")" = 1 ] && [ -e "$T/logs_smi_fail/yield_watch.heartbeat" ] && [ ! -s "$T/logs_smi_fail/yield_events.log" ]'
+
+apps "GPU-fake-3, $R3A" "GPU-fake-3, $R3B" "GPU-fake-3, $F" "GPU-fake-5, $R5A"
+watch_once yield
+check "co-located on GPU 3: our GPU-3 session dead, GPU-5 run and foreign process alive, one YIELD line" \
+  'none_alive $R3SH $R3A $R3B && all_alive $R5SH $R5A $F && [ "$(nyield yield)" = 1 ] && grep -q "YIELD gpu=3 foreign_pid=$F foreign_cmd=sleep 3009 foreign_cwd=$T ours=$R3A:sleep 3001; $R3B:sleep 3002$" "$T/logs_yield/yield_events.log"'
+sed 's/^/    | /' "$T/logs_yield/yield_events.log"
+
+touch "$T/logs_wait/yield_watch.heartbeat"   # wait_runs.sh needs a live watcher (fresh heartbeat)
+( sleep 3; echo "[12-12 00:00:00 KST] YIELD gpu=9 foreign_pid=1 test line" >> "$T/logs_wait/yield_events.log" ) & APPENDER=$!
+LOGS_OVERRIDE=$T/logs_wait timeout 60 "$S/pilot/wait_runs.sh" log 999999 no_such_run_yield_test > "$T/wr.out" 2>&1; rc=$?
+wait "$APPENDER"; APPENDER=""
+check "wait_runs.sh exits 4 with YIELD_EVENT when the yield log grows" \
+  '[ $rc = 4 ] && [ "$(cat "$T/wr.out")" = "YIELD_EVENT [12-12 00:00:00 KST] YIELD gpu=9 foreign_pid=1 test line" ]'
+
+rm -f -- "$T/logs_wait/yield_watch.heartbeat"
+LOGS_OVERRIDE=$T/logs_wait timeout 60 "$S/pilot/wait_runs.sh" log 999999 no_such_run_yield_test > "$T/wr.out" 2>&1; rc=$?
+check "wait_runs.sh exits 5 with WATCHER_DEAD when the watcher's heartbeat is missing" \
+  '[ $rc = 5 ] && grep -q "^WATCHER_DEAD" "$T/wr.out"'
+
+[ $fails -eq 0 ] && echo "ALL PASS" || echo "$fails FAILED"
+[ $fails -eq 0 ]
diff --git a/project/scripts/yield_watch.sh b/project/scripts/yield_watch.sh
new file mode 100755
index 0000000..2b76ac9
--- /dev/null
+++ b/project/scripts/yield_watch.sh
@@ -0,0 +1,74 @@
+#!/usr/bin/env bash
+# Borrowed-GPU rule (user, 2026-12-12): our jobs have no priority. If a process that is not ours
+# (ours.sh) appears on a GPU that one of our jobs holds, we yield that GPU at once: our job on that
+# card is killed (release_gpus.sh <idx>: its whole session, since a multi-GPU run dies as one) and is
+# never restarted. The other process is never signalled.
+#
+# Each poll lists the compute processes per GPU index; a pid with no /proc entry (or a zombie) is
+# ignored. A GPU index holding at least one of our processes and at least one that is not ours on
+# two consecutive polls is yielded. Events go to $LOGS/yield_events.log (one YIELD line, then the
+# output of release_gpus.sh); the watcher's own messages to $LOGS/yield_watch.log; every poll
+# touches $LOGS/yield_watch.heartbeat.
+#
+# usage: setsid nohup yield_watch.sh [poll-seconds, default 5] > /dev/null 2>&1 &   # forever
+#        yield_watch.sh --once [poll-seconds]   # one decision: two polls, poll-seconds apart
+#        DRY_RUN=1 yield_watch.sh ...           # log "DRY YIELD" lines, kill nothing
+# tests: NVSMI overrides the nvidia-smi command, LOGS_OVERRIDE the log folder.
+set -u
+HERE=$(dirname "$(readlink -f "$0")")
+. "$HERE/pilot/env.sh"   # $LOGS, kst; this watcher is not a job, so no LOOPEDVOSR_JOB here
+. "$HERE/ours.sh"
+LOGS=${LOGS_OVERRIDE:-$LOGS}; mkdir -p "$LOGS"
+NVSMI=${NVSMI:-nvidia-smi}
+ONCE=0; [ "${1:-}" = --once ] && { ONCE=1; shift; }
+POLL=${1:-5}
+DRY=${DRY_RUN:-0}
+EV=$LOGS/yield_events.log
+say() { echo "[$(kst) KST] $*" >> "$LOGS/yield_watch.log"; }
+cmdline() { local c; c=$(tr '\0' ' ' 2>/dev/null < "/proc/$1/cmdline"); echo "${c% }"; }
+
+poll() {  # print "<idx> <pid> ours|foreign" per live GPU process; fail if nvidia-smi fails
+  local map apps uuid pid idx
+  map=$("$NVSMI" --query-gpu=index,uuid --format=csv,noheader 2>/dev/null) || return 1
+  apps=$("$NVSMI" --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null) || return 1
+  while IFS=', ' read -r uuid pid; do
+    [ -n "$pid" ] && [ -n "$(cmdline "$pid")" ] || continue   # no /proc entry (or a zombie): ignore
+    idx=$(awk -F', ' -v u="$uuid" '$2==u{print $1}' <<< "$map")
+    if ours "$pid"; then echo "${idx:-?} $pid ours"; else echo "${idx:-?} $pid foreign"; fi
+  done <<< "$apps"
+  return 0
+}
+
+dry_done=" "
+yield() {  # yield GPU $1; $2 = this poll's rows
+  local idx=$1 f o="" p tag=YIELD c
+  f=$(awk -v i="$idx" '$1==i && $3=="foreign"{print $2; exit}' <<< "$2")
+  if [ "$DRY" = 1 ]; then   # a dry run logs each (card, foreign pid) once instead of every two polls
+    case "$dry_done" in *" $idx:$f "*) return ;; esac
+    dry_done="$dry_done$idx:$f "; tag="DRY YIELD"
+  fi
+  for p in $(awk -v i="$idx" '$1==i && $3=="ours"{print $2}' <<< "$2"); do c=$(cmdline "$p"); o="$o$p:${c:0:200}; "; done
+  c=$(cmdline "$f")
+  echo "[$(kst) KST] $tag gpu=$idx foreign_pid=$f foreign_cmd=${c:0:160} foreign_cwd=$(readlink "/proc/$f/cwd" 2>/dev/null || echo '?') ours=${o%; }" >> "$EV"
+  DRY_RUN=$DRY "$HERE/release_gpus.sh" "$idx" >> "$EV" 2>&1
+}
+
+say "start (poll ${POLL}s, once=$ONCE, dry=$DRY, pid $$)"
+prev=" "; failing=0; n=0
+while true; do
+  touch "$LOGS/yield_watch.heartbeat"
+  if rows=$(poll); then
+    [ $failing = 1 ] && say "nvidia-smi answers again"
+    failing=0; cur=" "
+    for idx in $(awk '{print $1}' <<< "$rows" | sort -u); do
+      grep -q "^$idx .* ours$" <<< "$rows" && grep -q "^$idx .* foreign$" <<< "$rows" || continue
+      case "$prev" in *" $idx "*) yield "$idx" "$rows" ;; *) cur="$cur$idx " ;; esac
+    done
+    prev=$cur
+  else
+    [ $failing = 0 ] && say "nvidia-smi failed; skipping polls until it answers again"
+    failing=1; prev=" "
+  fi
+  n=$((n + 1)); [ $ONCE = 1 ] && [ $n -ge 2 ] && break
+  sleep "$POLL"
+done

codex
The repository is on the requested branch and exact commit. I’m now tracing three state machines separately: checkpoint completion/pruning, GPU ownership/session termination, and wrapper argument-to-command translation.
exec
/bin/bash -lc 'nl -ba project/scripts/prune_ckpts.sh && git show 6645601:project/scripts/prune_ckpts.sh | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
     1	#!/usr/bin/env bash
     2	# Checkpoint pruning policy (user, 2026-12-11): training saves every 500 steps, but only the
     3	# 1000-step checkpoints are kept. A checkpoint at step N with N % 1000 == 500 is a resume point
     4	# only; it is deleted once the checkpoint at N+500 is completely written.
     5	#
     6	# Deletes by explicit file name only (no recursive delete): the known files of an accelerate
     7	# checkpoint, then the two now-empty directories with rmdir. Anything unexpected is left in place
     8	# and reported.
     9	#
    10	# usage: prune_ckpts.sh once          # one pass over all runs
    11	#        prune_ckpts.sh watch [secs]  # repeat every [secs] (default 120)
    12	#        DRY_RUN=1 prune_ckpts.sh once
    13	set -u
    14	ROOT=/mnt/sdf/hyunbin/LoopedVOSR/runs
    15	PAT='^/mnt/sdf/hyunbin/LoopedVOSR/runs/[A-Za-z0-9_]+/ldit_[^/]+/checkpoints/checkpoint-[0-9]{8}$'
    16	FILES="clean_weights/ema_model.safetensors clean_weights/model.safetensors custom_checkpoint_0.pkl model.safetensors model_1.safetensors optimizer.bin scheduler.bin"
    17	log() { echo "[$(TZ=Asia/Seoul date '+%m-%d %H:%M:%S')] $*"; }
    18	
    19	complete() {  # is checkpoint dir $1 fully written (all big files present, sizes stable)?
    20	  local d=$1 f s1 s2
    21	  for f in clean_weights/ema_model.safetensors clean_weights/model.safetensors optimizer.bin model.safetensors; do
    22	    [ -s "$d/$f" ] || return 1
    23	  done
    24	  s1=$(stat -c %s "$d/optimizer.bin" "$d/clean_weights/ema_model.safetensors" | tr '\n' ' ')
    25	  sleep 20
    26	  s2=$(stat -c %s "$d/optimizer.bin" "$d/clean_weights/ema_model.safetensors" | tr '\n' ' ')
    27	  [ "$s1" = "$s2" ]
    28	}
    29	
    30	in_use() {  # is any process holding a file of checkpoint dir $1 open?
    31	  local d=$1 p
    32	  for p in /proc/[0-9]*; do
    33	    ls -l "$p/fd" 2>/dev/null | grep -q -- "$d/" && return 0
    34	  done
    35	  return 1
    36	}
    37	
    38	prune_one() {
    39	  local d=$1 step next f
    40	  [[ "$d" =~ $PAT ]] || { log "SKIP (path does not match the expected pattern): $d"; return; }
    41	  step=$((10#${d##*-}))
    42	  [ $((step % 1000)) -eq 500 ] || return
    43	  next=$(printf '%s/checkpoint-%08d' "$(dirname "$d")" $((step + 500)))
    44	  [ -d "$next" ] || return
    45	  complete "$next" || { log "wait: $next not complete yet"; return; }
    46	  in_use "$d" && { log "wait: $d is open in a running process"; return; }
    47	  if [ "${DRY_RUN:-0}" = 1 ]; then log "DRY RUN would delete $d ($(du -sh "$d" | cut -f1))"; return; fi
    48	  log "deleting $d ($(du -sh "$d" | cut -f1)); kept $next"
    49	  for f in $FILES; do [ -f "$d/$f" ] && rm -- "$d/$f"; done
    50	  for f in "$d"/random_states_[0-9].pkl "$d"/random_states_[0-9][0-9].pkl; do [ -f "$f" ] && rm -- "$f"; done
    51	  rmdir -- "$d/clean_weights" 2>/dev/null
    52	  rmdir -- "$d" 2>/dev/null || log "LEFT IN PLACE (unexpected contents): $d: $(ls -A "$d" | tr '\n' ' ')"
    53	}
    54	
    55	pass() {
    56	  local d
    57	  for d in "$ROOT"/*/ldit_*/checkpoints/checkpoint-[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]; do
    58	    [ -d "$d" ] || continue
    59	    case "$d" in "$ROOT"/smoke_*|"$ROOT"/upstream_*) continue ;; esac
    60	    prune_one "$d"
    61	  done
    62	}
    63	
    64	case "${1:-once}" in
    65	  once)  pass ;;
    66	  watch) while true; do pass; sleep "${2:-120}"; done ;;
    67	  *) echo "usage: $0 once|watch [secs]"; exit 2 ;;
    68	esac

exec
/bin/bash -lc 'nl -ba project/scripts/ours.sh && nl -ba project/scripts/release_gpus.sh && nl -ba project/scripts/yield_watch.sh' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
     1	#!/usr/bin/env bash
     2	# Borrowed-GPU rule (user, 2026-12-12): our jobs have no priority. If a process that is not ours
     3	# (ours.sh) appears on a GPU that one of our jobs holds, we yield that GPU at once: our job on that
     4	# card is killed (release_gpus.sh <idx>: its whole session, since a multi-GPU run dies as one) and is
     5	# never restarted. The other process is never signalled.
     6	#
     7	# Each poll lists the compute processes per GPU index; a pid with no /proc entry (or a zombie) is
     8	# ignored. A GPU index holding at least one of our processes and at least one that is not ours on
     9	# two consecutive polls is yielded. Events go to $LOGS/yield_events.log (one YIELD line, then the
    10	# output of release_gpus.sh); the watcher's own messages to $LOGS/yield_watch.log; every poll
    11	# touches $LOGS/yield_watch.heartbeat.
    12	#
    13	# usage: setsid nohup yield_watch.sh [poll-seconds, default 5] > /dev/null 2>&1 &   # forever
    14	#        yield_watch.sh --once [poll-seconds]   # one decision: two polls, poll-seconds apart
    15	#        DRY_RUN=1 yield_watch.sh ...           # log "DRY YIELD" lines, kill nothing
    16	# tests: NVSMI overrides the nvidia-smi command, LOGS_OVERRIDE the log folder.
    17	set -u
    18	HERE=$(dirname "$(readlink -f "$0")")
    19	. "$HERE/pilot/env.sh"   # $LOGS, kst; this watcher is not a job, so no LOOPEDVOSR_JOB here
    20	. "$HERE/ours.sh"
    21	LOGS=${LOGS_OVERRIDE:-$LOGS}; mkdir -p "$LOGS"
    22	NVSMI=${NVSMI:-nvidia-smi}
    23	ONCE=0; [ "${1:-}" = --once ] && { ONCE=1; shift; }
    24	POLL=${1:-5}
    25	DRY=${DRY_RUN:-0}
    26	EV=$LOGS/yield_events.log
    27	say() { echo "[$(kst) KST] $*" >> "$LOGS/yield_watch.log"; }
    28	cmdline() { local c; c=$(tr '\0' ' ' 2>/dev/null < "/proc/$1/cmdline"); echo "${c% }"; }
    29	
    30	poll() {  # print "<idx> <pid> ours|foreign" per live GPU process; fail if nvidia-smi fails
    31	  local map apps uuid pid idx
    32	  map=$("$NVSMI" --query-gpu=index,uuid --format=csv,noheader 2>/dev/null) || return 1
    33	  apps=$("$NVSMI" --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null) || return 1
    34	  while IFS=', ' read -r uuid pid; do
    35	    [ -n "$pid" ] && [ -n "$(cmdline "$pid")" ] || continue   # no /proc entry (or a zombie): ignore
    36	    idx=$(awk -F', ' -v u="$uuid" '$2==u{print $1}' <<< "$map")
    37	    if ours "$pid"; then echo "${idx:-?} $pid ours"; else echo "${idx:-?} $pid foreign"; fi
    38	  done <<< "$apps"
    39	  return 0
    40	}
    41	
    42	dry_done=" "
    43	yield() {  # yield GPU $1; $2 = this poll's rows
    44	  local idx=$1 f o="" p tag=YIELD c
    45	  f=$(awk -v i="$idx" '$1==i && $3=="foreign"{print $2; exit}' <<< "$2")
    46	  if [ "$DRY" = 1 ]; then   # a dry run logs each (card, foreign pid) once instead of every two polls
    47	    case "$dry_done" in *" $idx:$f "*) return ;; esac
    48	    dry_done="$dry_done$idx:$f "; tag="DRY YIELD"
    49	  fi
    50	  for p in $(awk -v i="$idx" '$1==i && $3=="ours"{print $2}' <<< "$2"); do c=$(cmdline "$p"); o="$o$p:${c:0:200}; "; done
    51	  c=$(cmdline "$f")
    52	  echo "[$(kst) KST] $tag gpu=$idx foreign_pid=$f foreign_cmd=${c:0:160} foreign_cwd=$(readlink "/proc/$f/cwd" 2>/dev/null || echo '?') ours=${o%; }" >> "$EV"
    53	  DRY_RUN=$DRY "$HERE/release_gpus.sh" "$idx" >> "$EV" 2>&1
    54	}
    55	
    56	say "start (poll ${POLL}s, once=$ONCE, dry=$DRY, pid $$)"
    57	prev=" "; failing=0; n=0
    58	while true; do
    59	  touch "$LOGS/yield_watch.heartbeat"
    60	  if rows=$(poll); then
    61	    [ $failing = 1 ] && say "nvidia-smi answers again"
    62	    failing=0; cur=" "
    63	    for idx in $(awk '{print $1}' <<< "$rows" | sort -u); do
    64	      grep -q "^$idx .* ours$" <<< "$rows" && grep -q "^$idx .* foreign$" <<< "$rows" || continue
    65	      case "$prev" in *" $idx "*) yield "$idx" "$rows" ;; *) cur="$cur$idx " ;; esac
    66	    done
    67	    prev=$cur
    68	  else
    69	    [ $failing = 0 ] && say "nvidia-smi failed; skipping polls until it answers again"
    70	    failing=1; prev=" "
    71	  fi
    72	  n=$((n + 1)); [ $ONCE = 1 ] && [ $n -ge 2 ] && break
    73	  sleep "$POLL"
    74	done

exec
/bin/bash -lc 'for f in project/scripts/tests/*.sh; do echo FILE:$f; nl -ba "$f"; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
FILE:project/scripts/tests/fake_nvidia_smi.sh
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
FILE:project/scripts/tests/test_prune.sh
     1	#!/usr/bin/env bash
     2	# CPU-only test of prune_ckpts.sh on fake run trees of tiny files under .tmp/prune_test_<pid>/.
     3	# Prints one PASS/FAIL line per case; exits 1 on any failure.
     4	set -u
     5	export LC_ALL=C TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp PRUNE_SETTLE_SECS=1
     6	unset DRY_RUN PRUNE_ROOT
     7	P=$(dirname "$(dirname "$(readlink -f "$0")")")/prune_ckpts.sh
     8	T=$TMPDIR/prune_test_$$
     9	FILES="clean_weights/ema_model.safetensors clean_weights/model.safetensors optimizer.bin custom_checkpoint_0.pkl
    10	       model.safetensors model_1.safetensors scheduler.bin random_states_0.pkl random_states_1.pkl notes.txt"
    11	SLIM="./clean_weights ./clean_weights/ema_model.safetensors ./clean_weights/model.safetensors "
    12	FULL="./clean_weights ./clean_weights/ema_model.safetensors ./clean_weights/model.safetensors ./custom_checkpoint_0.pkl ./model.safetensors ./model_1.safetensors ./optimizer.bin ./random_states_0.pkl ./random_states_1.pkl ./scheduler.bin "
    13	HALF="./clean_weights ./clean_weights/model.safetensors ./custom_checkpoint_0.pkl ./model.safetensors ./model_1.safetensors ./optimizer.bin ./random_states_0.pkl ./random_states_1.pkl ./scheduler.bin "
    14	fails=0; HOLDER=""
    15	check() { if eval "$2"; then echo "PASS $1"; else echo "FAIL $1"; fails=$((fails + 1)); fi; }
    16	ck() { printf '%s/%s/runs/%s/ldit_distill_test/checkpoints/checkpoint-%08d' "$T" "$1" "$2" "$3"; }  # ck <scenario> <run> <step>
    17	mk() {  # mk <scenario> <run> <step> [half]: a checkpoint of 1-byte files; "half" lacks the EMA weights
    18	  local d f; d=$(ck "$1" "$2" "$3"); mkdir -p "$d/clean_weights"
    19	  for f in $FILES; do [ "$f" = notes.txt ] || printf x > "$d/$f"; done
    20	  [ "${4:-}" = half ] && rm -- "$d/clean_weights/ema_model.safetensors"
    21	  return 0
    22	}
    23	contents() { if [ -d "$1" ]; then (cd "$1" && find . -mindepth 1 | sort | tr '\n' ' '); else echo GONE; fi; }
    24	prune() { PRUNE_ROOT=$T/$1/runs "$P" once; }   # prune <scenario>
    25	
    26	cleanup() {  # explicit names and rmdir only
    27	  local d f s r
    28	  [ -n "$HOLDER" ] && kill "$HOLDER" 2>/dev/null
    29	  for s in main busy odd; do
    30	    for r in A_x smoke_A_x; do
    31	      for d in "$T/$s/runs/$r"/ldit_distill_test/checkpoints/checkpoint-*; do
    32	        [ -d "$d" ] || continue
    33	        for f in $FILES; do rm -f -- "$d/$f"; done
    34	        rmdir "$d/clean_weights" 2>/dev/null; rmdir "$d"
    35	      done
    36	      [ -d "$T/$s/runs/$r" ] && rmdir "$T/$s/runs/$r/ldit_distill_test/checkpoints" "$T/$s/runs/$r/ldit_distill_test" "$T/$s/runs/$r"
    37	    done
    38	    [ -d "$T/$s" ] && rmdir "$T/$s/runs" "$T/$s"
    39	  done
    40	  rm -f -- "$T"/*.out; rmdir "$T" || echo "NOTE: $T not empty after cleanup"
    41	}
    42	trap cleanup EXIT
    43	mkdir -p "$T"
    44	
    45	# --- main: 500 1000 1500 2000 complete, 2500 half-written; a smoke_ run with the same layout
    46	for s in 500 1000 1500 2000; do mk main A_x $s; mk main smoke_A_x $s; done
    47	mk main A_x 2500 half; mk main smoke_A_x 2500 half
    48	before=$(contents "$T/main")
    49	DRY_RUN=1 prune main > "$T/dry.out" 2>&1
    50	check "DRY_RUN=1 deletes nothing (and reports what it would do)" \
    51	  '[ "$(contents "$T/main")" = "$before" ] && grep -q "DRY RUN would delete .*checkpoint-00000500" "$T/dry.out" && grep -q "DRY RUN would slim .*checkpoint-00001000" "$T/dry.out"'
    52	
    53	smoke_before=$(contents "$T/main/runs/smoke_A_x")
    54	prune main > "$T/p1.out" 2>&1
    55	check "pass 1: 500 and 1500 deleted" '[ "$(contents "$(ck main A_x 500)")" = GONE ] && [ "$(contents "$(ck main A_x 1500)")" = GONE ]'
    56	check "pass 1: 1000 slimmed to clean_weights/" '[ "$(contents "$(ck main A_x 1000)")" = "$SLIM" ]'
    57	check "pass 1: 2000 (latest complete) and 2500 (half-written) untouched" \
    58	  '[ "$(contents "$(ck main A_x 2000)")" = "$FULL" ] && [ "$(contents "$(ck main A_x 2500)")" = "$HALF" ]'
    59	check "smoke_ run skipped" '[ "$(contents "$T/main/runs/smoke_A_x")" = "$smoke_before" ] && ! grep -q smoke_ "$T/p1.out"'
    60	
    61	printf x > "$(ck main A_x 2500)/clean_weights/ema_model.safetensors"   # 2500 finishes writing
    62	prune main > "$T/p2.out" 2>&1
    63	check "pass 2: 2000 slimmed, 2500 untouched" \
    64	  '[ "$(contents "$(ck main A_x 2000)")" = "$SLIM" ] && [ "$(contents "$(ck main A_x 2500)")" = "$FULL" ]'
    65	check "pass 2: slimmed 1000 not touched or logged again" \
    66	  '[ "$(contents "$(ck main A_x 1000)")" = "$SLIM" ] && ! grep -q checkpoint-00001000 "$T/p2.out"'
    67	after2=$(contents "$T/main")
    68	prune main > "$T/p3.out" 2>&1
    69	check "pass 3: nothing left to do, no output" '[ "$(contents "$T/main")" = "$after2" ] && [ ! -s "$T/p3.out" ]'
    70	
    71	# --- busy: a process holds a file of 1500 open; 2000 is the latest complete
    72	for s in 1000 1500 2000; do mk busy A_x $s; done
    73	sleep 300 < "$(ck busy A_x 1500)/optimizer.bin" & HOLDER=$!
    74	sleep 1
    75	prune busy > "$T/busy.out" 2>&1
    76	check "checkpoint held open by a process is skipped" \
    77	  '[ "$(contents "$(ck busy A_x 1500)")" = "$FULL" ] && grep -q "checkpoint-00001500 is open in a running process" "$T/busy.out" && [ "$(contents "$(ck busy A_x 1000)")" = "$SLIM" ]'
    78	kill "$HOLDER"; wait "$HOLDER" 2>/dev/null; HOLDER=""
    79	
    80	# --- odd: an unexpected file in a checkpoint that is to be deleted
    81	mk odd A_x 500; printf x > "$(ck odd A_x 500)/notes.txt"; mk odd A_x 1000
    82	prune odd > "$T/odd.out" 2>&1
    83	check "unexpected file left in place and reported" \
    84	  '[ "$(contents "$(ck odd A_x 500)")" = "./notes.txt " ] && grep -q "LEFT IN PLACE (unexpected contents): .*checkpoint-00000500: notes.txt" "$T/odd.out"'
    85	
    86	# --- roots outside the allowed places are refused (DRY_RUN=1 as a second guard)
    87	out1=$(DRY_RUN=1 PRUNE_ROOT=/mnt/sdf/hyunbin/LoopedVOSR/.tmp_x/runs "$P" once 2>&1); rc1=$?
    88	out2=$(DRY_RUN=1 PRUNE_ROOT=/mnt/sdf/hyunbin/LoopedVOSR/.tmp/../runs "$P" once 2>&1); rc2=$?
    89	out3=$(DRY_RUN=1 PRUNE_ROOT=/mnt/sdf/hyunbin/LoopedVOSR/.tmp/ "$P" once 2>&1); rc3=$?
    90	check "root outside the allowed places refused" \
    91	  '[ $rc1 = 2 ] && [ $rc2 = 2 ] && [ $rc3 = 2 ] && [[ "$out1$out2$out3" == refusing*refusing*refusing* ]]'
    92	
    93	[ $fails -eq 0 ] && echo "ALL PASS" || echo "$fails FAILED"
    94	[ $fails -eq 0 ]
FILE:project/scripts/tests/test_yield.sh
     1	#!/usr/bin/env bash
     2	# CPU-only test of yield_watch.sh (+ release_gpus.sh, ours.sh) and of wait_runs.sh's YIELD_EVENT exit.
     3	# A fake nvidia-smi (NVSMI) lists sleep processes: "our" runs carry LOOPEDVOSR_JOB=1, each in its own
     4	# session (one run of two sleeps on fake GPU 3, one on fake GPU 5); an unmarked sleep is another user.
     5	# Only processes this test started are ever signalled. Prints one PASS/FAIL line per case.
     6	set -u
     7	export LC_ALL=C TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp
     8	unset DRY_RUN LOOPEDVOSR_JOB LOGS_OVERRIDE
     9	S=$(dirname "$(dirname "$(readlink -f "$0")")")   # project/scripts
    10	T=$TMPDIR/yield_test_$$
    11	export NVSMI=$S/tests/fake_nvidia_smi.sh FAKE_SMI_DIR=$T
    12	CASES="foreign_elsewhere ours_alone ghost dry smi_fail yield wait"
    13	fails=0; ALL=""; APPENDER=""
    14	check() { if eval "$2"; then echo "PASS $1"; else echo "FAIL $1"; fails=$((fails + 1)); fi; }
    15	alive() { local s; s=$(ps -o stat= -p "$1" 2>/dev/null); [ -n "$s" ] && [ "${s:0:1}" != Z ]; }
    16	all_alive() { local p; for p in "$@"; do alive "$p" || return 1; done; }
    17	none_alive() { local p; for p in "$@"; do alive "$p" && return 1; done; return 0; }
    18	apps() { local r; : > "$T/apps.csv"; for r in "$@"; do echo "$r" >> "$T/apps.csv"; done; }
    19	watch_once() { LOGS_OVERRIDE=$T/logs_$1 "$S/yield_watch.sh" --once 1; }   # watch_once <case>
    20	nyield() { grep -c "^\[.*\] YIELD gpu=" "$T/logs_$1/yield_events.log" 2>/dev/null; }
    21	
    22	cleanup() {  # stop our own test processes by pid; delete files by name, folders with rmdir
    23	  local p c f
    24	  for p in $ALL $APPENDER; do alive "$p" && kill "$p" 2>/dev/null; done
    25	  for c in $CASES; do
    26	    for f in yield_events.log yield_watch.log yield_watch.heartbeat; do rm -f -- "$T/logs_$c/$f"; done
    27	    [ -d "$T/logs_$c" ] && rmdir "$T/logs_$c"
    28	  done
    29	  for f in gpus.csv apps.csv fail r3sh r3a r3b r5sh r5a fsh wr.out; do rm -f -- "$T/$f"; done
    30	  rmdir "$T" || echo "NOTE: $T not empty after cleanup"
    31	}
    32	trap cleanup EXIT
    33	mkdir -p "$T"; for c in $CASES; do mkdir -p "$T/logs_$c"; done
    34	for i in 0 1 2 3 4 5 6 7; do echo "$i, GPU-fake-$i"; done > "$T/gpus.csv"
    35	apps
    36	
    37	# Start the stand-ins, double-forked so they are not this shell's children (no zombies when killed).
    38	( env LOOPEDVOSR_JOB=1 setsid sh -c 'echo $$ > "$0/r3sh"; sleep 3001 & echo $! > "$0/r3a"; sleep 3002 & echo $! > "$0/r3b"; wait' "$T" 2>/dev/null & )
    39	( env LOOPEDVOSR_JOB=1 setsid sh -c 'echo $$ > "$0/r5sh"; sleep 3005 & echo $! > "$0/r5a"; wait' "$T" 2>/dev/null & )
    40	( cd "$T" || exit; sh -c 'echo $$ > "$0/fsh"; exec sleep 3009' "$T" 2>/dev/null & )
    41	for i in $(seq 50); do [ -s "$T/r3b" ] && [ -s "$T/r5a" ] && [ -s "$T/fsh" ] && break; sleep 0.1; done
    42	R3SH=$(cat "$T/r3sh"); R3A=$(cat "$T/r3a"); R3B=$(cat "$T/r3b"); R5SH=$(cat "$T/r5sh"); R5A=$(cat "$T/r5a"); F=$(cat "$T/fsh")
    43	ALL="$R3SH $R3A $R3B $R5SH $R5A $F"
    44	# Safety: each of our runs must be in its own session, not in this shell's.
    45	MYSID=$(ps -o sid= -p $$ | tr -d ' ')
    46	if [ "$(ps -o sid= -p "$R3A" | tr -d ' ')" != "$R3SH" ] || [ "$(ps -o sid= -p "$R5A" | tr -d ' ')" != "$R5SH" ] \
    47	   || [ "$R3SH" = "$MYSID" ] || ! all_alive $ALL; then
    48	  echo "FAIL setup (sessions or stand-in processes not as expected); aborting"; exit 1
    49	fi
    50	GHOST=4194000; while [ -e "/proc/$GHOST" ]; do GHOST=$((GHOST - 1)); done
    51	
    52	apps "GPU-fake-3, $R3A" "GPU-fake-3, $R3B" "GPU-fake-5, $R5A" "GPU-fake-1, $F"
    53	watch_once foreign_elsewhere
    54	check "foreign process on a card without ours: nothing killed" 'all_alive $ALL && [ ! -s "$T/logs_foreign_elsewhere/yield_events.log" ]'
    55	
    56	apps "GPU-fake-3, $R3A" "GPU-fake-3, $R3B" "GPU-fake-5, $R5A"
    57	watch_once ours_alone
    58	check "ours alone: nothing killed" 'all_alive $ALL && [ ! -s "$T/logs_ours_alone/yield_events.log" ]'
    59	
    60	apps "GPU-fake-3, $R3A" "GPU-fake-3, $R3B" "GPU-fake-3, $GHOST"
    61	watch_once ghost
    62	check "listed pid with no /proc entry ignored" 'all_alive $ALL && [ ! -s "$T/logs_ghost/yield_events.log" ]'
    63	
    64	apps "GPU-fake-3, $R3A" "GPU-fake-3, $R3B" "GPU-fake-3, $F" "GPU-fake-5, $R5A"
    65	DRY_RUN=1 watch_once dry
    66	want=$(echo $R3SH $R3A $R3B | tr ' ' '\n' | sort -u | tr '\n' ' ')
    67	check "DRY_RUN=1: nothing killed, DRY YIELD logged, targets exactly our GPU-3 session" \
    68	  'all_alive $ALL && grep -q "DRY YIELD gpu=3 foreign_pid=$F " "$T/logs_dry/yield_events.log" && [ "$(nyield dry)" = 0 ] && grep -qx "DRY RUN would TERM: $want" "$T/logs_dry/yield_events.log"'
    69	[ $fails -eq 0 ] || { echo "aborting before the case that kills"; exit 1; }
    70	
    71	touch "$T/fail"
    72	watch_once smi_fail
    73	rm -f -- "$T/fail"
    74	check "nvidia-smi failure: poll skipped, logged once, heartbeat touched" \
    75	  'all_alive $ALL && [ "$(grep -c "nvidia-smi failed" "$T/logs_smi_fail/yield_watch.log")" = 1 ] && [ -e "$T/logs_smi_fail/yield_watch.heartbeat" ] && [ ! -s "$T/logs_smi_fail/yield_events.log" ]'
    76	
    77	apps "GPU-fake-3, $R3A" "GPU-fake-3, $R3B" "GPU-fake-3, $F" "GPU-fake-5, $R5A"
    78	watch_once yield
    79	check "co-located on GPU 3: our GPU-3 session dead, GPU-5 run and foreign process alive, one YIELD line" \
    80	  'none_alive $R3SH $R3A $R3B && all_alive $R5SH $R5A $F && [ "$(nyield yield)" = 1 ] && grep -q "YIELD gpu=3 foreign_pid=$F foreign_cmd=sleep 3009 foreign_cwd=$T ours=$R3A:sleep 3001; $R3B:sleep 3002$" "$T/logs_yield/yield_events.log"'
    81	sed 's/^/    | /' "$T/logs_yield/yield_events.log"
    82	
    83	touch "$T/logs_wait/yield_watch.heartbeat"   # wait_runs.sh needs a live watcher (fresh heartbeat)
    84	( sleep 3; echo "[12-12 00:00:00 KST] YIELD gpu=9 foreign_pid=1 test line" >> "$T/logs_wait/yield_events.log" ) & APPENDER=$!
    85	LOGS_OVERRIDE=$T/logs_wait timeout 60 "$S/pilot/wait_runs.sh" log 999999 no_such_run_yield_test > "$T/wr.out" 2>&1; rc=$?
    86	wait "$APPENDER"; APPENDER=""
    87	check "wait_runs.sh exits 4 with YIELD_EVENT when the yield log grows" \
    88	  '[ $rc = 4 ] && [ "$(cat "$T/wr.out")" = "YIELD_EVENT [12-12 00:00:00 KST] YIELD gpu=9 foreign_pid=1 test line" ]'
    89	
    90	rm -f -- "$T/logs_wait/yield_watch.heartbeat"
    91	LOGS_OVERRIDE=$T/logs_wait timeout 60 "$S/pilot/wait_runs.sh" log 999999 no_such_run_yield_test > "$T/wr.out" 2>&1; rc=$?
    92	check "wait_runs.sh exits 5 with WATCHER_DEAD when the watcher's heartbeat is missing" \
    93	  '[ $rc = 5 ] && grep -q "^WATCHER_DEAD" "$T/wr.out"'
    94	
    95	[ $fails -eq 0 ] && echo "ALL PASS" || echo "$fails FAILED"
    96	[ $fails -eq 0 ]

exec
/bin/bash -lc 'for f in project/scripts/pilot/*.sh; do echo FILE:$f; nl -ba "$f"; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
FILE:project/scripts/pilot/env.sh
     1	# Sourced by the pilot scripts. Environment of HANDOFF.md "Next steps", with one change:
     2	# TMPDIR is on /mnt/sdf, because lipforcing asked (2026-12-12) that nothing more be added to /mnt/sde.
     3	cd /mnt/sde/hyunbin/LoopedVOSR/VOSR || exit 1
     4	RUNS=/mnt/sdf/hyunbin/LoopedVOSR/runs
     5	EVAL=/mnt/sdf/hyunbin/LoopedVOSR/eval
     6	LOGS=/mnt/sdf/hyunbin/LoopedVOSR/logs
     7	mkdir -p /mnt/sdf/hyunbin/LoopedVOSR/.tmp "$LOGS"
     8	export PYTHONPATH=. TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
     9	       TORCH_HOME=$PWD/preset/ckpts/torch_cache HF_HOME=/mnt/sde/hyunbin/LoopedVOSR/.hf_cache \
    10	       WANDB_MODE=disabled PYTHONUNBUFFERED=1
    11	PY=/mnt/sde/hyunbin/LoopedVOSR/env/bin
    12	kst() { TZ=Asia/Seoul date '+%m-%d %H:%M:%S'; }
    13	run_dir() {  # run_dir <run-name>: the inner ldit_distill_* folder that holds args.json
    14	  local d; d=$(ls -d "$RUNS/$1"/ldit_distill_*/ 2>/dev/null | head -1); echo "${d%/}"
    15	}
    16	require_watcher() {  # borrowed-GPU rule: a GPU job starts only while yield_watch.sh is alive
    17	  local hb=$LOGS/yield_watch.heartbeat
    18	  [ -e "$hb" ] && [ $(( $(date +%s) - $(stat -c %Y "$hb") )) -le 30 ] && return 0
    19	  echo "yield_watch.sh is not running (no fresh $hb); start it before any GPU job"; exit 3
    20	}
FILE:project/scripts/pilot/gpu_checks.sh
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
    11	run() {  # run <name> <gpu> <command...>
    12	  local name=$1 gpu=$2; shift 2
    13	  ( CUDA_VISIBLE_DEVICES=$gpu "$@" > "$D/$name.log" 2>&1; echo "$name exit=$?" >> "$D/status.txt" ) &
    14	}
    15	run grad_check "$1" $PY/python tests/gpu_feedback_grad_check.py
    16	run zero_fuse  "$2" $PY/python tests/gpu_zero_fuse_equiv.py
    17	run equiv_hq   "$3" $PY/python stage0/assert_equivalence.py --loop_feedback hq
    18	run equiv_both "$4" $PY/python stage0/assert_equivalence.py --loop_feedback both
    19	wait
    20	echo "logs: $D"
    21	sort "$D/status.txt"
    22	if [ "$(grep -c 'exit=0$' "$D/status.txt")" -eq 4 ]; then echo CHECKS_ALL_PASS; else echo CHECKS_FAILED; exit 1; fi
FILE:project/scripts/pilot/gpu_job.sh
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
FILE:project/scripts/pilot/launch_train.sh
     1	#!/usr/bin/env bash
     2	# Launch (or resume: rerun the identical command) one training run, detached.
     3	# usage: launch_train.sh <config-name> <run-name> <cards, e.g. 0,1,2,3> <master_port> [key=value ...]
     4	#   config-name: configs/looped/<config-name>.yml
     5	#   run-name:    output folder under runs/. When it differs from the config name, output_dir is overridden.
     6	#   key=value:   further --set overrides (e.g. pretrained_ckpt=..., max_train_steps=20)
     7	# checkpointing_steps=500 is always set (user ruling; the pruner keeps the 1000-step ones).
     8	set -u
     9	. "$(dirname "$(readlink -f "$0")")/env.sh"
    10	export LOOPEDVOSR_JOB=1   # marks this job and its children as ours (project/scripts/ours.sh)
    11	require_watcher
    12	[ $# -ge 4 ] || { echo "usage: $0 <config> <run> <cards> <port> [key=value ...]"; exit 2; }
    13	CFG=$1; RUN=$2; CARDS=$3; PORT=$4; shift 4
    14	[ -f "configs/looped/$CFG.yml" ] || { echo "no config configs/looped/$CFG.yml"; exit 2; }
    15	[ "$PORT" != 29500 ] || { echo "pick a master port other than 29500"; exit 2; }
    16	NP=$(echo "$CARDS" | tr ',' '\n' | grep -c .)
    17	OUT=$RUNS/$RUN
    18	mkdir -p "$OUT"
    19	SET=(checkpointing_steps=500)
    20	[ "$RUN" = "$CFG" ] || SET+=("output_dir=$OUT")
    21	SET+=("$@")
    22	{
    23	  echo "[$(kst) KST] cards=$CARDS nproc=$NP port=$PORT commit=$(git rev-parse HEAD) set: ${SET[*]}"
    24	  git status --short | grep -v '^??' | sed 's/^/  uncommitted: /'
    25	} >> "$OUT/launch_info.txt"
    26	if [ "$NP" -eq 1 ]; then
    27	  CUDA_VISIBLE_DEVICES=$CARDS setsid nohup $PY/python train_vosr_distill.py \
    28	    --config "configs/looped/$CFG.yml" --set "${SET[@]}" >> "$OUT/launch.log" 2>&1 &
    29	else
    30	  CUDA_VISIBLE_DEVICES=$CARDS setsid nohup $PY/torchrun --nproc_per_node="$NP" --master_port "$PORT" train_vosr_distill.py \
    31	    --config "configs/looped/$CFG.yml" --set "${SET[@]}" >> "$OUT/launch.log" 2>&1 &
    32	fi
    33	echo "launched $RUN on cards $CARDS (log $OUT/launch.log)"
FILE:project/scripts/pilot/track_eval.sh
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
FILE:project/scripts/pilot/track_wave.sh
     1	#!/usr/bin/env bash
     2	# Run a list of tracking evaluations over several cards: one worker per card, each taking the next job
     3	# from a shared queue. Put the long (looped) jobs first in the list.
     4	# usage: track_wave.sh <jobs-file> <gpu> [<gpu> ...]
     5	#   jobs-file lines: <run-name> <step> <raw|ema> <looped|control|frozen> [control-run-name]
     6	# Prints each job's TRACK line and ends with TRACK_WAVE_DONE ok=<n> failed=<n>.
     7	set -u
     8	HERE=$(dirname "$(readlink -f "$0")")
     9	. "$HERE/env.sh"
    10	export LOOPEDVOSR_JOB=1   # marks this job and its children as ours (project/scripts/ours.sh)
    11	require_watcher
    12	[ $# -ge 2 ] || { echo "usage: $0 <jobs-file> <gpu> [<gpu> ...]"; exit 2; }
    13	JOBS=$1; shift
    14	Q=$LOGS/track/queue_$(TZ=Asia/Seoul date +%m%d_%H%M%S).txt; mkdir -p "$LOGS/track"
    15	grep -v '^\s*\(#\|$\)' "$JOBS" > "$Q"
    16	RES=$Q.results; : > "$RES"
    17	worker() {
    18	  local gpu=$1 line
    19	  while true; do
    20	    line=$(flock "$Q.lock" sh -c 'head -n 1 "$0"; sed -i 1d "$0"' "$Q")
    21	    [ -n "$line" ] || break
    22	    # shellcheck disable=SC2086
    23	    "$HERE/track_eval.sh" "$gpu" $line | tee -a "$RES"
    24	  done
    25	}
    26	for g in "$@"; do worker "$g" & done
    27	wait
    28	echo "TRACK_WAVE_DONE ok=$(grep -c 'exit=0 ' "$RES") failed=$(grep -vc 'exit=0 ' "$RES")"
FILE:project/scripts/pilot/wait_runs.sh
     1	#!/usr/bin/env bash
     2	# Block until the named runs reach a step, or something needs attention. Prints ONE line and exits.
     3	# usage: wait_runs.sh <log|ckpt> <step> <run-name> [<run-name> ...]
     4	#   log  N: every run's step_log.jsonl has reached step N
     5	#   ckpt N: every run's checkpoint-N is completely written (sizes stable)
     6	# Lines printed:
     7	#   REACHED <mode> <N>: <run>=<last step> ...
     8	#   STALLED <run> last_step=<n> (no step logged for 15 minutes; crash or hang)
     9	#   YIELD_EVENT <newest YIELD line of $LOGS/yield_events.log>   (yield_watch.sh killed one of our jobs)
    10	#   WATCHER_DEAD   (yield_watch.sh's heartbeat is older than 90 seconds)
    11	# Exit codes: REACHED 0, STALLED 1, YIELD_EVENT 4, WATCHER_DEAD 5. Polls every 30 seconds.
    12	set -u
    13	. "$(dirname "$(readlink -f "$0")")/env.sh"
    14	LOGS=${LOGS_OVERRIDE:-$LOGS}   # tests
    15	MODE=$1; N=$2; shift 2
    16	EV=$LOGS/yield_events.log
    17	ev_size() { stat -c %s "$EV" 2>/dev/null || echo 0; }
    18	EV0=$(ev_size)
    19	last_step() {  # last step in a run's step log, or -1
    20	  local f; f=$(run_dir "$1")/step_log.jsonl
    21	  [ -s "$f" ] && tail -n 1 "$f" | sed -n 's/.*"step": *\([0-9]*\).*/\1/p' || echo -1
    22	}
    23	log_age() {  # seconds since the step log (or, before it exists, the launch log) was written
    24	  local f; f=$(run_dir "$1")/step_log.jsonl; [ -e "$f" ] || f=$RUNS/$1/launch.log
    25	  [ -e "$f" ] && echo $(( $(date +%s) - $(stat -c %Y "$f") )) || echo 0
    26	}
    27	ckpt_done() {  # clean_weights/ is the last thing a checkpoint writes; the pruner may already have removed the resume state
    28	  local d s1 s2; d=$(run_dir "$1")/checkpoints/checkpoint-$(printf %08d "$N")
    29	  [ -s "$d/clean_weights/ema_model.safetensors" ] && [ -s "$d/clean_weights/model.safetensors" ] || return 1
    30	  s1=$(stat -c %s "$d/clean_weights/ema_model.safetensors" "$d/clean_weights/model.safetensors" | tr '\n' ' ')
    31	  sleep 20
    32	  s2=$(stat -c %s "$d/clean_weights/ema_model.safetensors" "$d/clean_weights/model.safetensors" | tr '\n' ' ')
    33	  [ "$s1" = "$s2" ]
    34	}
    35	while true; do
    36	  all=1; summary=""
    37	  for r in "$@"; do
    38	    s=$(last_step "$r"); s=${s:--1}; summary="$summary $r=$s"
    39	    if [ "$MODE" = ckpt ]; then ckpt_done "$r" || all=0; else [ "$s" -ge "$N" ] || all=0; fi
    40	  done
    41	  [ $all -eq 1 ] && { echo "REACHED $MODE $N:$summary"; exit 0; }
    42	  for r in "$@"; do
    43	    s=$(last_step "$r"); s=${s:--1}
    44	    if [ "$MODE" = ckpt ] && ckpt_done "$r"; then continue; fi
    45	    if [ "$MODE" = log ] && [ "$s" -ge "$N" ]; then continue; fi
    46	    [ "$(log_age "$r")" -gt 900 ] && { echo "STALLED $r last_step=$s"; exit 1; }
    47	  done
    48	  if [ "$(ev_size)" -gt "$EV0" ]; then
    49	    echo "YIELD_EVENT $(grep 'YIELD gpu=' "$EV" | tail -n 1 | cut -c1-400)"; exit 4
    50	  fi
    51	  hb=$LOGS/yield_watch.heartbeat
    52	  if [ ! -e "$hb" ] || [ $(( $(date +%s) - $(stat -c %Y "$hb") )) -gt 90 ]; then
    53	    echo "WATCHER_DEAD (no fresh $hb): restart yield_watch.sh"; exit 5
    54	  fi
    55	  sleep 30
    56	done

exec
/bin/bash -lc 'for f in project/scripts/pilot/gpu_checks.sh project/scripts/pilot/gpu_job.sh project/scripts/pilot/launch_train.sh project/scripts/pilot/track_eval.sh project/scripts/pilot/track_wave.sh project/scripts/pilot/wait_runs.sh; do echo FILE:$f; nl -ba "$f"; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
FILE:project/scripts/pilot/gpu_checks.sh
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
    11	run() {  # run <name> <gpu> <command...>
    12	  local name=$1 gpu=$2; shift 2
    13	  ( CUDA_VISIBLE_DEVICES=$gpu "$@" > "$D/$name.log" 2>&1; echo "$name exit=$?" >> "$D/status.txt" ) &
    14	}
    15	run grad_check "$1" $PY/python tests/gpu_feedback_grad_check.py
    16	run zero_fuse  "$2" $PY/python tests/gpu_zero_fuse_equiv.py
    17	run equiv_hq   "$3" $PY/python stage0/assert_equivalence.py --loop_feedback hq
    18	run equiv_both "$4" $PY/python stage0/assert_equivalence.py --loop_feedback both
    19	wait
    20	echo "logs: $D"
    21	sort "$D/status.txt"
    22	if [ "$(grep -c 'exit=0$' "$D/status.txt")" -eq 4 ]; then echo CHECKS_ALL_PASS; else echo CHECKS_FAILED; exit 1; fi
FILE:project/scripts/pilot/gpu_job.sh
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
FILE:project/scripts/pilot/launch_train.sh
     1	#!/usr/bin/env bash
     2	# Launch (or resume: rerun the identical command) one training run, detached.
     3	# usage: launch_train.sh <config-name> <run-name> <cards, e.g. 0,1,2,3> <master_port> [key=value ...]
     4	#   config-name: configs/looped/<config-name>.yml
     5	#   run-name:    output folder under runs/. When it differs from the config name, output_dir is overridden.
     6	#   key=value:   further --set overrides (e.g. pretrained_ckpt=..., max_train_steps=20)
     7	# checkpointing_steps=500 is always set (user ruling; the pruner keeps the 1000-step ones).
     8	set -u
     9	. "$(dirname "$(readlink -f "$0")")/env.sh"
    10	export LOOPEDVOSR_JOB=1   # marks this job and its children as ours (project/scripts/ours.sh)
    11	require_watcher
    12	[ $# -ge 4 ] || { echo "usage: $0 <config> <run> <cards> <port> [key=value ...]"; exit 2; }
    13	CFG=$1; RUN=$2; CARDS=$3; PORT=$4; shift 4
    14	[ -f "configs/looped/$CFG.yml" ] || { echo "no config configs/looped/$CFG.yml"; exit 2; }
    15	[ "$PORT" != 29500 ] || { echo "pick a master port other than 29500"; exit 2; }
    16	NP=$(echo "$CARDS" | tr ',' '\n' | grep -c .)
    17	OUT=$RUNS/$RUN
    18	mkdir -p "$OUT"
    19	SET=(checkpointing_steps=500)
    20	[ "$RUN" = "$CFG" ] || SET+=("output_dir=$OUT")
    21	SET+=("$@")
    22	{
    23	  echo "[$(kst) KST] cards=$CARDS nproc=$NP port=$PORT commit=$(git rev-parse HEAD) set: ${SET[*]}"
    24	  git status --short | grep -v '^??' | sed 's/^/  uncommitted: /'
    25	} >> "$OUT/launch_info.txt"
    26	if [ "$NP" -eq 1 ]; then
    27	  CUDA_VISIBLE_DEVICES=$CARDS setsid nohup $PY/python train_vosr_distill.py \
    28	    --config "configs/looped/$CFG.yml" --set "${SET[@]}" >> "$OUT/launch.log" 2>&1 &
    29	else
    30	  CUDA_VISIBLE_DEVICES=$CARDS setsid nohup $PY/torchrun --nproc_per_node="$NP" --master_port "$PORT" train_vosr_distill.py \
    31	    --config "configs/looped/$CFG.yml" --set "${SET[@]}" >> "$OUT/launch.log" 2>&1 &
    32	fi
    33	echo "launched $RUN on cards $CARDS (log $OUT/launch.log)"
FILE:project/scripts/pilot/track_eval.sh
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
FILE:project/scripts/pilot/track_wave.sh
     1	#!/usr/bin/env bash
     2	# Run a list of tracking evaluations over several cards: one worker per card, each taking the next job
     3	# from a shared queue. Put the long (looped) jobs first in the list.
     4	# usage: track_wave.sh <jobs-file> <gpu> [<gpu> ...]
     5	#   jobs-file lines: <run-name> <step> <raw|ema> <looped|control|frozen> [control-run-name]
     6	# Prints each job's TRACK line and ends with TRACK_WAVE_DONE ok=<n> failed=<n>.
     7	set -u
     8	HERE=$(dirname "$(readlink -f "$0")")
     9	. "$HERE/env.sh"
    10	export LOOPEDVOSR_JOB=1   # marks this job and its children as ours (project/scripts/ours.sh)
    11	require_watcher
    12	[ $# -ge 2 ] || { echo "usage: $0 <jobs-file> <gpu> [<gpu> ...]"; exit 2; }
    13	JOBS=$1; shift
    14	Q=$LOGS/track/queue_$(TZ=Asia/Seoul date +%m%d_%H%M%S).txt; mkdir -p "$LOGS/track"
    15	grep -v '^\s*\(#\|$\)' "$JOBS" > "$Q"
    16	RES=$Q.results; : > "$RES"
    17	worker() {
    18	  local gpu=$1 line
    19	  while true; do
    20	    line=$(flock "$Q.lock" sh -c 'head -n 1 "$0"; sed -i 1d "$0"' "$Q")
    21	    [ -n "$line" ] || break
    22	    # shellcheck disable=SC2086
    23	    "$HERE/track_eval.sh" "$gpu" $line | tee -a "$RES"
    24	  done
    25	}
    26	for g in "$@"; do worker "$g" & done
    27	wait
    28	echo "TRACK_WAVE_DONE ok=$(grep -c 'exit=0 ' "$RES") failed=$(grep -vc 'exit=0 ' "$RES")"
FILE:project/scripts/pilot/wait_runs.sh
     1	#!/usr/bin/env bash
     2	# Block until the named runs reach a step, or something needs attention. Prints ONE line and exits.
     3	# usage: wait_runs.sh <log|ckpt> <step> <run-name> [<run-name> ...]
     4	#   log  N: every run's step_log.jsonl has reached step N
     5	#   ckpt N: every run's checkpoint-N is completely written (sizes stable)
     6	# Lines printed:
     7	#   REACHED <mode> <N>: <run>=<last step> ...
     8	#   STALLED <run> last_step=<n> (no step logged for 15 minutes; crash or hang)
     9	#   YIELD_EVENT <newest YIELD line of $LOGS/yield_events.log>   (yield_watch.sh killed one of our jobs)
    10	#   WATCHER_DEAD   (yield_watch.sh's heartbeat is older than 90 seconds)
    11	# Exit codes: REACHED 0, STALLED 1, YIELD_EVENT 4, WATCHER_DEAD 5. Polls every 30 seconds.
    12	set -u
    13	. "$(dirname "$(readlink -f "$0")")/env.sh"
    14	LOGS=${LOGS_OVERRIDE:-$LOGS}   # tests
    15	MODE=$1; N=$2; shift 2
    16	EV=$LOGS/yield_events.log
    17	ev_size() { stat -c %s "$EV" 2>/dev/null || echo 0; }
    18	EV0=$(ev_size)
    19	last_step() {  # last step in a run's step log, or -1
    20	  local f; f=$(run_dir "$1")/step_log.jsonl
    21	  [ -s "$f" ] && tail -n 1 "$f" | sed -n 's/.*"step": *\([0-9]*\).*/\1/p' || echo -1
    22	}
    23	log_age() {  # seconds since the step log (or, before it exists, the launch log) was written
    24	  local f; f=$(run_dir "$1")/step_log.jsonl; [ -e "$f" ] || f=$RUNS/$1/launch.log
    25	  [ -e "$f" ] && echo $(( $(date +%s) - $(stat -c %Y "$f") )) || echo 0
    26	}
    27	ckpt_done() {  # clean_weights/ is the last thing a checkpoint writes; the pruner may already have removed the resume state
    28	  local d s1 s2; d=$(run_dir "$1")/checkpoints/checkpoint-$(printf %08d "$N")
    29	  [ -s "$d/clean_weights/ema_model.safetensors" ] && [ -s "$d/clean_weights/model.safetensors" ] || return 1
    30	  s1=$(stat -c %s "$d/clean_weights/ema_model.safetensors" "$d/clean_weights/model.safetensors" | tr '\n' ' ')
    31	  sleep 20
    32	  s2=$(stat -c %s "$d/clean_weights/ema_model.safetensors" "$d/clean_weights/model.safetensors" | tr '\n' ' ')
    33	  [ "$s1" = "$s2" ]
    34	}
    35	while true; do
    36	  all=1; summary=""
    37	  for r in "$@"; do
    38	    s=$(last_step "$r"); s=${s:--1}; summary="$summary $r=$s"
    39	    if [ "$MODE" = ckpt ]; then ckpt_done "$r" || all=0; else [ "$s" -ge "$N" ] || all=0; fi
    40	  done
    41	  [ $all -eq 1 ] && { echo "REACHED $MODE $N:$summary"; exit 0; }
    42	  for r in "$@"; do
    43	    s=$(last_step "$r"); s=${s:--1}
    44	    if [ "$MODE" = ckpt ] && ckpt_done "$r"; then continue; fi
    45	    if [ "$MODE" = log ] && [ "$s" -ge "$N" ]; then continue; fi
    46	    [ "$(log_age "$r")" -gt 900 ] && { echo "STALLED $r last_step=$s"; exit 1; }
    47	  done
    48	  if [ "$(ev_size)" -gt "$EV0" ]; then
    49	    echo "YIELD_EVENT $(grep 'YIELD gpu=' "$EV" | tail -n 1 | cut -c1-400)"; exit 4
    50	  fi
    51	  hb=$LOGS/yield_watch.heartbeat
    52	  if [ ! -e "$hb" ] || [ $(( $(date +%s) - $(stat -c %Y "$hb") )) -gt 90 ]; then
    53	    echo "WATCHER_DEAD (no fresh $hb): restart yield_watch.sh"; exit 5
    54	  fi
    55	  sleep 30
    56	done

exec
/bin/bash -lc "rg -n \"save_state|clean_weights|step_log|checkpointing_steps|--set|output_dir|resume_from_checkpoint|args.json\" train_vosr_distill.py | head -120 && rg -n \"--ckpt|weights|assert_same_backbone|backbone_step|default.*tag|step-|checkpoint-|clean_weights|args.json|diagnostics|n_loops|nr_extra_seed\" eval_looped.py looped_eval tests -g '*.py' | head -240 && find configs/looped -maxdepth 1 -type f -name '*.yml' -print | sort | xargs -r rg -n \""'^(output_dir|checkpointing_steps|pretrained_ckpt|max_train_steps|n_processes|train_batch_size|gradient_accumulation_steps):"' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
91:    Given a weight file like .../checkpoint-00010000/clean_weights/ema_model.safetensors,
116:    checkpoint_dir = f"{args.output_dir}/checkpoints"
346:                       inloop_eval=True, step_log=None, save_full_state=True,
349:PRETRAINED_PLACEHOLDER = '__SET_AT_LAUNCH__'  # configs whose pretrained_ckpt must come from --set
395:def step_log_terms(step_terms, reduce_mean):
421:                         f"--set pretrained_ckpt=<control run clean weights> at launch")
453:    for kv in overrides:  # --set key=value (value parsed as YAML)
505:    args.output_dir = os.path.join(args.output_dir, args.exp_name)
506:    if args.step_log and not os.path.isabs(args.step_log):
507:        args.step_log = os.path.join(args.output_dir, args.step_log)
509:    logging_out_dir = Path(args.output_dir, args.logging_dir)
510:    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=str(args.logging_dir))
524:    checkpoint_dir = f"{args.output_dir}/checkpoints"  # Stores saved model checkpoints
526:        if args.output_dir is not None:
527:            os.makedirs(args.output_dir, exist_ok=True)
531:        json_dir = os.path.join(args.output_dir, "args.json")
534:        # checkpoint_dir = f"{args.output_dir}/checkpoints"  # Stores saved model checkpoints
536:        logger = create_logger(args.output_dir)
537:        logger.info(f"Experiment directory created at {args.output_dir}")
556:        if args.output_dir is not None:
557:            os.makedirs(args.output_dir, exist_ok=True)
804:            with open(os.path.join(args.output_dir, "resume_events.jsonl"), "a") as f:
845:            wandb_id_file = os.path.join(args.output_dir, "wandb_id.txt")
856:                os.makedirs(args.output_dir, exist_ok=True)
863:                "dir": args.output_dir,
977:                if args.step_log:
997:                if args.step_log:  # every rank joins the reduction; the main process writes
998:                    terms_mean = step_log_terms(step_terms, lambda t: accelerator.reduce(t, reduction="mean"))
999:                if args.step_log and accelerator.is_main_process:
1004:                    with open(args.step_log, "a") as f:
1009:                if global_step % args.checkpointing_steps == 0 and global_step > 0:
1016:                        accelerator.save_state(ckpt_dir)
1025:                        def save_clean_weights(model_state, ema_state, save_dir):
1027:                            clean_model_dir = f"{save_dir}/clean_weights"
1035:                            target=save_clean_weights, 
1049:                        sr_dir   = Path(args.output_dir, "sr", f"{global_step:08d}")
1159:    parser.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='override config keys (YAML values)')
rg: unrecognized flag --ckpt|weights|assert_same_backbone|backbone_step|default.*tag|step-|checkpoint-|clean_weights|args.json|diagnostics|n_loops|nr_extra_seed
configs/looped/C_loop.yml:13:train_batch_size: 8   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 2/card x accumulation 4 = 32. One card: --set train_batch_size=2 gradient_accumulation_steps=16 (micro-batch 2 peaks at 34.9 GB; 4 does not fit)
configs/looped/C_loop.yml:14:gradient_accumulation_steps: 4
configs/looped/C_loop.yml:41:max_train_steps: 5000
configs/looped/C_loop.yml:42:checkpointing_steps: 2500
configs/looped/C_loop.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
configs/looped/C_loop.yml:100:output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/C_loop
configs/looped/A_loop.yml:13:train_batch_size: 16   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 4/card x accumulation 2 = 32. One card: --set train_batch_size=4 gradient_accumulation_steps=8 (micro-batch 8 OOMs in the decoder+LPIPS backward)
configs/looped/A_loop.yml:14:gradient_accumulation_steps: 2
configs/looped/A_loop.yml:41:max_train_steps: 5000
configs/looped/A_loop.yml:42:checkpointing_steps: 2500
configs/looped/A_loop.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
configs/looped/A_loop.yml:100:output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop
configs/looped/A_fb_rms_frozen.yml:13:train_batch_size: 16   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 4/card x accumulation 2 = 32. One card: --set train_batch_size=4 gradient_accumulation_steps=8 (micro-batch 8 OOMs in the decoder+LPIPS backward)
configs/looped/A_fb_rms_frozen.yml:14:gradient_accumulation_steps: 2
configs/looped/A_fb_rms_frozen.yml:41:max_train_steps: 5000
configs/looped/A_fb_rms_frozen.yml:42:checkpointing_steps: 2500
configs/looped/A_fb_rms_frozen.yml:95:pretrained_ckpt: __SET_AT_LAUNCH__  # placeholder: --set pretrained_ckpt=<un-looped control clean weights>
configs/looped/A_fb_rms_frozen.yml:100:output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_fb_rms_frozen
configs/looped/A_fb_hq_frozen.yml:13:train_batch_size: 16   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 4/card x accumulation 2 = 32. One card: --set train_batch_size=4 gradient_accumulation_steps=8 (micro-batch 8 OOMs in the decoder+LPIPS backward)
configs/looped/A_fb_hq_frozen.yml:14:gradient_accumulation_steps: 2
configs/looped/A_fb_hq_frozen.yml:41:max_train_steps: 5000
configs/looped/A_fb_hq_frozen.yml:42:checkpointing_steps: 2500
configs/looped/A_fb_hq_frozen.yml:95:pretrained_ckpt: __SET_AT_LAUNCH__  # placeholder: --set pretrained_ckpt=<un-looped control clean weights>
configs/looped/A_fb_hq_frozen.yml:100:output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_fb_hq_frozen
configs/looped/A_c1.yml:13:train_batch_size: 16   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 4/card x accumulation 2 = 32. One card: --set train_batch_size=4 gradient_accumulation_steps=8 (micro-batch 8 OOMs in the decoder+LPIPS backward)
configs/looped/A_c1.yml:14:gradient_accumulation_steps: 2
configs/looped/A_c1.yml:41:max_train_steps: 5000
configs/looped/A_c1.yml:42:checkpointing_steps: 2500
configs/looped/A_c1.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
configs/looped/A_c1.yml:100:output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1
configs/looped/B_loop.yml:13:train_batch_size: 32   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 8/card, accumulation 1. One card: --set train_batch_size=8 gradient_accumulation_steps=4
configs/looped/B_loop.yml:14:gradient_accumulation_steps: 1
configs/looped/B_loop.yml:41:max_train_steps: 5000
configs/looped/B_loop.yml:42:checkpointing_steps: 2500
configs/looped/B_loop.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
configs/looped/B_loop.yml:100:output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/B_loop
configs/looped/C_c1.yml:13:train_batch_size: 8   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 2/card x accumulation 4 = 32. One card: --set train_batch_size=2 gradient_accumulation_steps=16 (micro-batch 2 peaks at 34.9 GB; 4 does not fit)
configs/looped/C_c1.yml:14:gradient_accumulation_steps: 4
configs/looped/C_c1.yml:41:max_train_steps: 5000
configs/looped/C_c1.yml:42:checkpointing_steps: 2500
configs/looped/C_c1.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
configs/looped/C_c1.yml:100:output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/C_c1
configs/looped/A_loop_hq.yml:13:train_batch_size: 16   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 4/card x accumulation 2 = 32. One card: --set train_batch_size=4 gradient_accumulation_steps=8 (micro-batch 8 OOMs in the decoder+LPIPS backward)
configs/looped/A_loop_hq.yml:14:gradient_accumulation_steps: 2
configs/looped/A_loop_hq.yml:41:max_train_steps: 5000
configs/looped/A_loop_hq.yml:42:checkpointing_steps: 2500
configs/looped/A_loop_hq.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
configs/looped/A_loop_hq.yml:100:output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_hq
configs/looped/A_loop_rms_lr3.yml:13:train_batch_size: 16   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 4/card x accumulation 2 = 32. One card: --set train_batch_size=4 gradient_accumulation_steps=8 (micro-batch 8 OOMs in the decoder+LPIPS backward)
configs/looped/A_loop_rms_lr3.yml:14:gradient_accumulation_steps: 2
configs/looped/A_loop_rms_lr3.yml:41:max_train_steps: 5000
configs/looped/A_loop_rms_lr3.yml:42:checkpointing_steps: 2500
configs/looped/A_loop_rms_lr3.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
configs/looped/A_loop_rms_lr3.yml:100:output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms_lr3
configs/looped/A_loop_rms.yml:13:train_batch_size: 16   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 4/card x accumulation 2 = 32. One card: --set train_batch_size=4 gradient_accumulation_steps=8 (micro-batch 8 OOMs in the decoder+LPIPS backward)
configs/looped/A_loop_rms.yml:14:gradient_accumulation_steps: 2
configs/looped/A_loop_rms.yml:41:max_train_steps: 5000
configs/looped/A_loop_rms.yml:42:checkpointing_steps: 2500
configs/looped/A_loop_rms.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
configs/looped/A_loop_rms.yml:100:output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms
configs/looped/A_loop_rms_bp2.yml:13:train_batch_size: 8   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 2/card x accumulation 4 = 32 (half of A_loop_rms per card: activations of 2 passes are kept). One card: --set train_batch_size=2 gradient_accumulation_steps=16
configs/looped/A_loop_rms_bp2.yml:14:gradient_accumulation_steps: 4
configs/looped/A_loop_rms_bp2.yml:41:max_train_steps: 5000
configs/looped/A_loop_rms_bp2.yml:42:checkpointing_steps: 2500
configs/looped/A_loop_rms_bp2.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
configs/looped/A_loop_rms_bp2.yml:100:output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms_bp2
configs/looped/B_c1.yml:13:train_batch_size: 32   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 8/card, accumulation 1. One card: --set train_batch_size=8 gradient_accumulation_steps=4
configs/looped/B_c1.yml:14:gradient_accumulation_steps: 1
configs/looped/B_c1.yml:41:max_train_steps: 5000
configs/looped/B_c1.yml:42:checkpointing_steps: 2500
configs/looped/B_c1.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
configs/looped/B_c1.yml:100:output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/B_c1

exec
/bin/bash -lc "rg -n -e \"--ckpt\" -e \"assert_same_backbone\" -e \"backbone_step\" -e \"clean_weights\" -e \"args.json\" -e \"diagnostics\" -e \"n_loops\" -e \"nr_extra_seed\" -e \"checkpoint-\" eval_looped.py looped_eval tests -g '*.py' | head -320" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
eval_looped.py:3:A unit is (checkpoint tag, dataset, seed, n_steps, n_loops, colour fix). Each finished unit has
eval_looped.py:7:SHA-256, args.json SHA-256, dataset pair-list fingerprint, every output-affecting option, batch
eval_looped.py:13:  CUDA_VISIBLE_DEVICES=6 python eval_looped.py --ckpt preset/ckpts/VOSR_0.5B_os --datasets realsr screensr
eval_looped.py:35:def unit_name(seed, n_steps, n_loops, cf, limit=None):
eval_looped.py:36:    return f'seed{seed}_steps{n_steps}_loops{n_loops}_{cf}' + (f'_first{limit}' if limit else '')
eval_looped.py:64:# args.json and pair list (paths are recorded as realpaths for information only). batch_size is
eval_looped.py:67:COMPARED = ['weights_sha256', 'args_json_sha256', 'dataset', 'pairs_sha256', 'n_images', 'scale',
eval_looped.py:68:            'limit', 'seed', 'n_steps', 'n_loops', 'color_fix', 'metrics', 'diagnostics', 'noise',
eval_looped.py:69:            'batch_size', 'save_images', 'pixel_diagnostics', 'annotations_sha256', 'export_images']
eval_looped.py:71:MANIFEST_DEFAULTS = {'pixel_diagnostics': 0, 'annotations_sha256': None, 'export_images': False}
eval_looped.py:72:# 'diagnostics' in the manifest: False, or the version of the diagnostic record set. Version 1
eval_looped.py:75:# for again with --diagnostics fails loudly instead of being skipped.
eval_looped.py:79:def unit_manifest(a, weight_path, args_json, dataset, pairs, scale, seed, n_steps, n_loops, cf):
eval_looped.py:84:        'args_json': os.path.realpath(args_json), 'args_json_sha256': file_sha256(args_json),
eval_looped.py:86:        'scale': scale, 'limit': a.limit, 'seed': seed, 'n_steps': n_steps, 'n_loops': n_loops,
eval_looped.py:87:        'color_fix': cf, 'metrics': EVERY_SEED + (FIRST_SEED_ONLY if seed == a.nr_extra_seed else []),
eval_looped.py:88:        'diagnostics': DIAGNOSTICS_VERSION if (a.diagnostics and n_loops > 1) else False,
eval_looped.py:89:        'pixel_diagnostics': a.pixel_diagnostics if (a.diagnostics and n_loops > 1) else 0,
eval_looped.py:90:        # text regions used by the diagnostics: corrected annotations must not be silently skipped
eval_looped.py:91:        'annotations_sha256': (file_sha256(ANNOTATIONS[dataset]) if (a.diagnostics and n_loops > 1
eval_looped.py:143:    """Per-image loop diagnostics (looped_eval.mech) for one batch (one sampling step): rel_dh/rel_du,
eval_looped.py:145:    splits on annotated datasets) and, for images with index < --pixel_diagnostics, pixel-space
eval_looped.py:151:    assert len(diag['z_hat']) == 1, 'diagnostics are defined for one sampling step only'
eval_looped.py:161:    sel = [k for k in range(B) if idx[k] < a.pixel_diagnostics]
eval_looped.py:210:    p.add_argument('--ckpt', required=True, help='released ckpt dir or a training run dir')
eval_looped.py:217:    p.add_argument('--n_loops', nargs='+', type=int, default=[1])
eval_looped.py:227:    p.add_argument('--nr_extra_seed', type=int, default=None,
eval_looped.py:230:    p.add_argument('--diagnostics', action='store_true',
eval_looped.py:231:                   help='looped ckpts, n_loops > 1: per-pass change, latent correction stats vs the GT latent, '
eval_looped.py:233:    p.add_argument('--pixel_diagnostics', type=int, default=0,
eval_looped.py:234:                   help='with --diagnostics: decoded pixel-space correction stats for the first N images')
eval_looped.py:235:    p.add_argument('--assert_same_backbone', default=None, metavar='CONTROL_CKPT',
eval_looped.py:237:    p.add_argument('--backbone_step', type=int, default=None, help='step of --assert_same_backbone (run dirs)')
eval_looped.py:244:    if a.pixel_diagnostics and not a.diagnostics:
eval_looped.py:245:        p.error('--pixel_diagnostics needs --diagnostics')
eval_looped.py:246:    if a.diagnostics and any(n != 1 for n in a.n_steps):
eval_looped.py:248:        # statistics against the GT would be mislabelled: diagnostics are one-step only
eval_looped.py:249:        p.error('--diagnostics needs --n_steps 1')
eval_looped.py:252:    if a.nr_extra_seed is None:
eval_looped.py:253:        a.nr_extra_seed = a.seeds[0]
eval_looped.py:254:    elif a.nr_extra_seed != -1 and a.nr_extra_seed not in a.seeds:
eval_looped.py:255:        p.error(f'--nr_extra_seed {a.nr_extra_seed} is not in --seeds {a.seeds}')
eval_looped.py:259:def run_config(pipe, metrics, a, tag, dataset, pairs, scale, seed, n_steps, n_loops, cfs, manifests):
eval_looped.py:261:    names = {cf: unit_name(seed, n_steps, n_loops, cf, a.limit) for cf in cfs}
eval_looped.py:262:    metric_names = EVERY_SEED + (FIRST_SEED_ONLY if seed == a.nr_extra_seed else [])
eval_looped.py:278:        latent, diag = pipe.sample(lq_latent, z_fea, noise, n_steps, n_loops, a.diagnostics)
eval_looped.py:306:        print(f'[{tag}/{dataset}/seed{seed}/steps{n_steps}/loops{n_loops}] '
eval_looped.py:313:            'tag': tag, 'dataset': dataset, 'seed': seed, 'n_steps': n_steps, 'n_loops': n_loops,
eval_looped.py:316:            'shared_sampler': pipe.shared_sampler and not (a.diagnostics and n_loops > 1),
eval_looped.py:323:            'transformer_passes_per_image': n_steps * n_loops,
eval_looped.py:324:            'timing_includes_diagnostics': bool(diag_recs),
eval_looped.py:329:            summary['diagnostics'] = mean_structure([{k: v for k, v in r.items() if k != 'pixel'}
eval_looped.py:333:                summary['diagnostics']['pixel'] = mean_structure(pix)
eval_looped.py:349:    weight_path, args_json, tag = resolve_checkpoint(a.ckpt, a.step, a.weights)
eval_looped.py:351:    if a.assert_same_backbone:
eval_looped.py:352:        control_path = resolve_checkpoint(a.assert_same_backbone, a.backbone_step, a.backbone_weights)[0]
eval_looped.py:364:                for n_loops in a.n_loops:
eval_looped.py:365:                    manifests = {cf: unit_manifest(a, weight_path, args_json, dataset, pairs, scale,
eval_looped.py:366:                                                   seed, n_steps, n_loops, cf) for cf in a.color_fix}
eval_looped.py:368:                           if not unit_done(out_base, unit_name(seed, n_steps, n_loops, cf, a.limit),
eval_looped.py:371:                        print(f'skip (done): {tag}/{dataset} seed{seed} steps{n_steps} loops{n_loops}')
eval_looped.py:374:                        pipe = Pipeline(weight_path, args_json, a.device)
eval_looped.py:376:                        if any(L > 1 for L in a.n_loops) and not pipe.model.is_looped:
eval_looped.py:377:                            raise SystemExit(f'n_loops > 1 requested but {weight_path} has no loop '
eval_looped.py:380:                    run_config(pipe, metrics, a, tag, dataset, pairs, scale, seed, n_steps, n_loops, cfs,
tests/test_eval_mech.py:1:"""CPU tests for the mechanistic loop diagnostics, the backbone check and the paired analysis (E1).
tests/test_eval_mech.py:127:        out, passes = m(x, t, r, z, n_loops=4, return_passes=True)
tests/test_eval_mech.py:223:    (ck / 'args.json').write_text('{}')
tests/test_eval_mech.py:230:    argv = ['eval_looped.py', '--ckpt', str(ck), '--datasets', 'toy', '--seeds', '0', '--color_fix', 'nofix',
tests/test_eval_mech.py:236:def test_eval_diagnostics_end_to_end_to_16_passes(toy, monkeypatch, mode):
tests/test_eval_mech.py:240:    monkeypatch.setattr(sys, 'argv', argv + ['--n_loops', *loops, '--diagnostics', '--pixel_diagnostics', '2'])
tests/test_eval_mech.py:244:    assert 'diagnostics' not in s1 and s1['transformer_passes_per_image'] == 1
tests/test_eval_mech.py:246:    assert s['transformer_passes_per_image'] == 16 and s['timing_includes_diagnostics'] is True
tests/test_eval_mech.py:248:    assert s['manifest']['diagnostics'] == 3 and s['manifest']['pixel_diagnostics'] == 2
tests/test_eval_mech.py:259:    d = s['diagnostics']
tests/test_eval_mech.py:284:    (cdir / 'args.json').write_text('{}')
tests/test_eval_mech.py:287:    monkeypatch.setattr(sys, 'argv', argv + ['--assert_same_backbone', str(cdir)])
tests/test_eval_mech.py:294:def test_diagnostics_are_one_step_only(monkeypatch):
tests/test_eval_mech.py:296:    monkeypatch.setattr(sys, 'argv', ['eval_looped.py', '--ckpt', 'x', '--diagnostics', '--n_steps', '1', '2'])
tests/test_eval_mech.py:304:    monkeypatch.setattr(sys, 'argv', argv + ['--n_loops', '2', '--diagnostics'])
tests/test_eval_mech.py:314:def test_pixel_diagnostics_requires_diagnostics(monkeypatch):
tests/test_eval_mech.py:316:    monkeypatch.setattr(sys, 'argv', ['eval_looped.py', '--ckpt', 'x', '--pixel_diagnostics', '2'])
tests/test_eval_mech.py:321:def test_old_diagnostics_unit_fails_loudly(toy, monkeypatch):
tests/test_eval_mech.py:324:    monkeypatch.setattr(sys, 'argv', argv + ['--n_loops', '2', '--diagnostics'])
tests/test_eval_mech.py:329:    d['manifest']['diagnostics'] = 2  # as written by commit 430994f (latent stats without text split)
tests/test_eval_mech.py:330:    d['manifest'].pop('pixel_diagnostics')
tests/test_eval_mech.py:332:    with pytest.raises(SystemExit, match="'diagnostics'"):
tests/test_eval_mech.py:387:        summ['manifest'] = {'pairs_sha256': pairs_sha, 'weights_sha256': weights, 'args_json_sha256': 'j'}
tests/gpu_zero_fuse_equiv.py:3:n_loops in {1,2,4,8}, through forward and forward_flexible, fp32 and bf16 autocast. Exits non-zero on failure.
tests/gpu_zero_fuse_equiv.py:54:                    d = (m1(x, t, r, z, n_loops=n).float() - ref).abs().max().item()
tests/gpu_zero_fuse_equiv.py:55:                    df = (m1.forward_flexible(x, t, r, z, n_loops=n).float() - ref_flex).abs().max().item()
tests/gpu_zero_fuse_equiv.py:56:                    print(f'{mode} {dtype_name} n_loops={n}: max|diff| forward={d:.3e} forward_flexible={df:.3e} (|ref| max {ref.abs().max().item():.3f})')
tests/gpu_zero_fuse_equiv.py:57:                    failures += [f'{mode} {dtype_name} n_loops={n} {name} max|diff|={v:.3e}'
tests/gpu_zero_fuse_equiv.py:63:print('PASS: zero-fuse equivalence exact for every mode, n_loops, both forward paths, fp32 and bf16')
looped_eval/analyze.py:13:Checkpoint identity: every side of a comparison must have ONE (weights_sha256, args_json_sha256)
looped_eval/analyze.py:56:    """(weights_sha256, args_json_sha256) of a unit, or None without a manifest."""
looped_eval/analyze.py:58:    return (m['weights_sha256'], m['args_json_sha256']) if m else None
looped_eval/analyze.py:61:def unit_name(seed, n_steps, n_loops, cf, limit=None):  # same as eval_looped.unit_name
looped_eval/analyze.py:62:    return f'seed{seed}_steps{n_steps}_loops{n_loops}_{cf}' + (f'_first{limit}' if limit else '')
looped_eval/analyze.py:65:def load_unit(root, tag, dataset, seed, n_steps, n_loops, cf, limit):
looped_eval/analyze.py:67:    base = os.path.join(root, tag, dataset, unit_name(seed, n_steps, n_loops, cf, limit))
looped_eval/analyze.py:90:    """side = (tag, n_loops). Returns (stems, {metric: (n_images,) seed-averaged d_i}, seeds_used,
looped_eval/ocr_tair.py:212:            'n_loops': s.get('n_loops'), 'color_fix': s.get('color_fix'),
looped_eval/ocr_tair.py:213:            'identity': [m['weights_sha256'], m['args_json_sha256']] if m else None,
looped_eval/ocr_analyze.py:53:            'seed': u.get('seed'), 'n_steps': u.get('n_steps'), 'n_loops': u.get('n_loops'),
looped_eval/ocr_analyze.py:81:        if ua.get('n_loops') == ub.get('n_loops'):
looped_eval/ocr_analyze.py:82:            raise ValueError(f'same-checkpoint comparison needs distinct pass counts (both {ua["n_loops"]})')
looped_eval/pipeline.py:50:    """Return (weight_path, args_json_path, tag).
looped_eval/pipeline.py:52:    Released dir: <ckpt>/checkpoints/ema_model.safetensors (+ <ckpt>/args.json); `step` must be None.
looped_eval/pipeline.py:53:    Run dir: <ckpt>/checkpoints/checkpoint-<step>/clean_weights/{ema_model|model}.safetensors, as
looped_eval/pipeline.py:54:    train_vosr_distill.py saves it (the older <ckpt>/checkpoint-<step>/ is also accepted), with
looped_eval/pipeline.py:55:    <ckpt>/args.json. <step> is matched numerically (any zero padding).
looped_eval/pipeline.py:61:    args_json = os.path.join(ckpt, 'args.json')
looped_eval/pipeline.py:62:    assert os.path.isfile(args_json), f'missing {args_json}'
looped_eval/pipeline.py:67:        # the training script saves under <run>/checkpoints/checkpoint-XXXXXXXX/
looped_eval/pipeline.py:68:        cands = glob.glob(os.path.join(ckpt, 'checkpoints', 'checkpoint-*')) + glob.glob(os.path.join(ckpt, 'checkpoint-*'))
looped_eval/pipeline.py:71:        assert len(hits) == 1, f'expected one checkpoint-* dir for step {step} in {ckpt}, got {hits}'
looped_eval/pipeline.py:72:        path = os.path.join(hits[0], 'clean_weights', fname)
looped_eval/pipeline.py:77:    return path, args_json, tag
looped_eval/pipeline.py:80:def load_run_args(args_json):
looped_eval/pipeline.py:81:    """args.json as a Namespace, with the released script's inference defaults filled in."""
looped_eval/pipeline.py:82:    with open(args_json) as f:
looped_eval/pipeline.py:107:# args.json keys containing 'loop': those that change the model -> LightningDiT ctor argument,
looped_eval/pipeline.py:125:    """Loop-related LightningDiT kwargs from args.json, checked against the weights' feedback mode.
looped_eval/pipeline.py:128:    loop_embed.*). args.json `loop`, if recorded, must agree. loop_feedback: the recorded value must
looped_eval/pipeline.py:134:        raise ValueError(f'unrecognised loop-related args.json keys {unknown}: '
looped_eval/pipeline.py:138:        raise ValueError(f'args.json loop={rec["loop"]} but weights '
looped_eval/pipeline.py:142:        raise ValueError(f'weights imply loop_feedback={weight_mode!r} but args.json records no loop_feedback')
looped_eval/pipeline.py:144:        raise ValueError(f'args.json loop_feedback={recorded!r} but the weights imply {weight_mode!r}')
looped_eval/pipeline.py:146:        raise ValueError(f'args.json loop_feedback={recorded!r} but the weights have no feedback module')
looped_eval/pipeline.py:202:    def __init__(self, weight_path, args_json, device='cuda', auxiliary_time_cond=None):
looped_eval/pipeline.py:204:        self.args = args = load_run_args(args_json)
looped_eval/pipeline.py:225:        self.shared_sampler = 'noise' in params and 'n_loops' in params
looped_eval/pipeline.py:247:    def sample(self, lq_latent, z_fea, noise, n_steps=1, n_loops=1, diagnostics=False):
looped_eval/pipeline.py:250:        diag (n_loops > 1 only), one entry per sampling step:
looped_eval/pipeline.py:257:        assert n_loops == 1 or self.model.is_looped, \
looped_eval/pipeline.py:258:            f'n_loops={n_loops} needs a looped checkpoint (loop_fuse.* or loop_embed.* weights)'
looped_eval/pipeline.py:261:        diagnostics = diagnostics and n_loops > 1
looped_eval/pipeline.py:262:        if self.shared_sampler and not diagnostics:
looped_eval/pipeline.py:264:                                            n_loops=n_loops, noise=noise), None
looped_eval/pipeline.py:269:        diag = {'rel_dh': [], 'rel_du': [], 'z_hat': [], 'rho': []} if diagnostics else None
looped_eval/pipeline.py:274:            if n_loops == 1:
looped_eval/pipeline.py:276:            elif not diagnostics:
looped_eval/pipeline.py:277:                u = self.model(inp, t, r, z_fea, n_loops=n_loops)
looped_eval/pipeline.py:279:                u, passes = self.model(inp, t, r, z_fea, n_loops=n_loops, return_passes=True)
looped_eval/pipeline.py:280:                rep = replay_passes(self.model, inp, t, r, z_fea, n_loops)
looped_eval/pipeline.py:281:                check_replay(rep, passes, u, n_loops)
looped_eval/pipeline.py:301:def check_replay(rep, passes, u, n_loops):
looped_eval/pipeline.py:302:    """The replay must reproduce the model's return_passes exactly: n_loops entries in every list,
looped_eval/pipeline.py:305:        if not (len(rep[name]) == len(passes[name]) == n_loops):
looped_eval/pipeline.py:307:                               f'expected {n_loops}')
looped_eval/pipeline.py:313:    if len(rep['feedback']) != n_loops - 1:
looped_eval/pipeline.py:314:        raise RuntimeError(f'{len(rep["feedback"])} feedback terms for {n_loops} passes')
looped_eval/mech.py:1:"""Mechanistic loop diagnostics: replay of the looped forward pass and per-pass statistics.
looped_eval/mech.py:58:def replay_passes(model, x, t, r, z, n_loops):
looped_eval/mech.py:60:    the model's output for (x, t, r, z, n_loops)."""
looped_eval/mech.py:65:    for k in range(n_loops):
looped_eval/summarize.py:21:        print(s['tag'], s['dataset'], s['seed'], s['n_steps'], s['n_loops'], s['color_fix'], s['n_images'],
tests/gpu_feedback_grad_check.py:2:control (n_loops = 1) through the same loss terms.
tests/gpu_feedback_grad_check.py:6:per loss call, with the model's torch.compile ON (do not set TORCHDYNAMO_DISABLE), at n_loops 2, 3, 4.
tests/gpu_feedback_grad_check.py:91:def terms_for(loss_set, m, n_loops):
tests/gpu_feedback_grad_check.py:95:            vosr.loss_recon_onestep(m, lq, z, gt, decode_fn, lpips_fn, n_loops=n_loops)
tests/gpu_feedback_grad_check.py:98:            loss, _ = vosr.loss_fm_distill_rcgm_improved(m, lq, hq, z, model_tea=tea, n_loops=n_loops)
tests/gpu_feedback_grad_check.py:100:        loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, decode_fn, lpips_fn, n_loops=n_loops,
tests/gpu_feedback_grad_check.py:111:def check(m, label, n_loops_list, extra_names):
tests/gpu_feedback_grad_check.py:114:        for n_loops in n_loops_list:
tests/gpu_feedback_grad_check.py:115:            terms = terms_for(loss_set, m, n_loops)
tests/gpu_feedback_grad_check.py:121:                print(f'{label} set {loss_set} n_loops={n_loops} term {term}: '
tests/gpu_feedback_grad_check.py:123:                out += [(label, loss_set, n_loops, term, n) for n in miss]
tests/gpu_feedback_grad_check.py:129:# Un-looped control (never clears the autocast cache, by design): n_loops = 1 only.
tests/gpu_feedback_grad_check.py:143:      'the head (control, n_loops 1) and also to all feedback parameters (looped, every mode, n_loops 2-4), '
tests/test_looped.py:15:from vosr import VOSR, sample_n_loops
tests/test_looped.py:82:            assert torch.equal(f1(x, t, r, z, n_loops=n), ref)
tests/test_looped.py:94:        assert torch.equal(f1(x, t, r, z, n_loops=1), ref)
tests/test_looped.py:96:            assert (f1(x, t, r, z, n_loops=n) - ref).abs().max() > 1e-4
tests/test_looped.py:99:def test_n_loops_without_loop_fuse_raises():
tests/test_looped.py:103:        m0(x, t, r, z, n_loops=2)
tests/test_looped.py:105:        m0.forward_flexible(x, t, r, z, n_loops=2)
tests/test_looped.py:127:    out = m1(x, t, r, z, n_loops=3)
tests/test_looped.py:144:        _, passes = m1(x, t, r, z, n_loops=2, return_passes=True)
tests/test_looped.py:153:    out2 = m1(x, t, r, z, n_loops=2)  # pass 2 input = x0 + loop_fuse(h_prev of the 3-loop run)
tests/test_looped.py:166:        out = m1(x, t, r, z, n_loops=3)
tests/test_looped.py:174:    out, passes = m1(x, t, r, z, n_loops=3, return_passes=True)
tests/test_looped.py:181:            torch.testing.assert_close(passes["outputs"][k - 1], m1(x, t, r, z, n_loops=k))
tests/test_looped.py:184:def test_sample_onestep_explicit_noise_and_n_loops():
tests/test_looped.py:194:            calls.append(k.get("n_loops"))
tests/test_looped.py:200:    a = vosr.sample_onestep(Rec(m1), lq, venc_fea=z, n_steps=2, n_loops=3, noise=noise)
tests/test_looped.py:201:    b = vosr.sample_onestep(Rec(m1), lq, venc_fea=z, n_steps=2, n_loops=3, noise=noise.clone())
tests/test_looped.py:225:        self.log.append(k.get("n_loops", "absent"))
tests/test_looped.py:241:@pytest.mark.parametrize("n_loops", [1, 3])
tests/test_looped.py:242:def test_loss_sets_forward_backward_and_n_loops(loss_set, n_loops):
tests/test_looped.py:257:        loss, terms = vosr.loss_recon_onestep(s, lq, z, gt, decode_fn, lpips_fn, n_loops=n_loops)
tests/test_looped.py:261:        loss, _, terms = vosr.loss_fm_distill_rcgm_improved(s, lq, hq, z, model_tea=te, n_loops=n_loops, return_terms=True)
tests/test_looped.py:265:        loss, _, terms = vosr.loss_set_c(s, lq, hq, z, te, gt, decode_fn, lpips_fn, n_loops=n_loops, lambda_recon=0.5)
tests/test_looped.py:269:    assert s_log == [n_loops] * len(s_log)
tests/test_looped.py:270:    assert all(v == "absent" for v in t_log)        # teacher never gets n_loops
tests/test_looped.py:274:    if n_loops > 1:
tests/test_looped.py:297:                                      lambda zl: dec(zl / 0.18215), lpips_fn, n_loops=1)
tests/test_looped.py:302:    assert student.loop_fuse.weight.grad is None   # unused at n_loops == 1
tests/test_looped.py:309:    a = [sample_n_loops(42, s, 4) for s in range(4000)]
tests/test_looped.py:310:    b = [sample_n_loops(42, s, 4) for s in range(4000)]
tests/test_looped.py:319:    assert [sample_n_loops(43, s, 4) for s in range(200)] != a[:200]
tests/test_looped.py:320:    assert all(sample_n_loops(42, s, 1) == 1 for s in range(50))
tests/test_looped.py:324:# ---------------- DDP: loop_fuse unused on n_loops == 1 steps ----------------
tests/test_looped.py:338:            n = sample_n_loops(42, step, 2)  # same on every rank
tests/test_looped.py:340:            m(x, t, r, z, n_loops=n).square().mean().backward()
tests/test_looped.py:353:    seq = [sample_n_loops(42, s, 2) for s in range(4)]
tests/test_looped.py:381:            assert torch.equal(f(x, t, r, z, n_loops=n), ref)
tests/test_looped.py:393:        assert torch.equal(m_rms(x, t, r, z, n_loops=1), m_none(x, t, r, z, n_loops=1))
tests/test_looped.py:395:            assert (m_rms(x, t, r, z, n_loops=n) - m_none(x, t, r, z, n_loops=n)).abs().max() > 1e-4
tests/test_looped.py:397:        _, p = m_rms(x, t, r, z, n_loops=2, return_passes=True)
tests/test_looped.py:411:    m(x, t, r, z, n_loops=3).square().mean().backward()
tests/test_looped.py:480:    for v in ("", "/some/checkpoint-00002500"):
tests/test_looped.py:489:    rec = T.resume_event(2500, "/r/checkpoints/checkpoint-00002500", 4, 8, args)
tests/test_looped.py:493:    assert "unix_time" in rec and rec["resume_path"].endswith("checkpoint-00002500")
tests/test_looped.py:583:            assert torch.equal(f(x, t, r, z, n_loops=n), ref)
tests/test_looped.py:595:        assert torch.equal(f(x, t, r, z, n_loops=1), ref)
tests/test_looped.py:597:            assert (f(x, t, r, z, n_loops=n) - ref).abs().max() > 1e-4
tests/test_looped.py:608:        _, passes = m(x, t, r, z, n_loops=3, return_passes=True)
tests/test_looped.py:622:    out = m(x, t, r, z, n_loops=3)
tests/test_looped.py:630:        _, passes = m(x, t, r, z, n_loops=2, return_passes=True)
tests/test_looped.py:634:    out2 = m(x, t, r, z, n_loops=2)
tests/test_looped.py:648:        out = m(x, t, r, z, n_loops=3)
tests/test_looped.py:650:    out, passes = m(x, t, r, z, n_loops=3, return_passes=True)
tests/test_looped.py:656:            torch.testing.assert_close(passes["outputs"][k - 1], m(x, t, r, z, n_loops=k))
tests/test_looped.py:659:def _reference_hidden_loop(m, x, t, r, z, n_loops):
tests/test_looped.py:666:    for _ in range(n_loops):
tests/test_looped.py:683:            assert torch.equal(m(x, t, r, z, n_loops=n), _reference_hidden_loop(m, x, t, r, z, n))
tests/test_looped.py:753:                                                       [torch.randn(2, 16, 32)], model_tea=tea, n_loops=3, return_terms=True)
tests/test_looped.py:799:@pytest.mark.parametrize("n_loops", [2, 3, 4])
tests/test_looped.py:800:def test_autocast_bf16_all_gradients_present(mode, norm, n_loops):
tests/test_looped.py:804:        out = m(x, t, r, z, n_loops=n_loops)
tests/test_looped.py:810:        assert grad_ok(g), (mode, norm, n_loops, n)
tests/test_looped.py:818:@pytest.mark.parametrize("n_loops", [3, 4])
tests/test_looped.py:819:def test_autocast_gradients_match_fp32_direction(n_loops):
tests/test_looped.py:829:                out = m(x, t, r, z, n_loops=n_loops)
tests/test_looped.py:831:            out = m(x, t, r, z, n_loops=n_loops)
tests/test_looped.py:840:@pytest.mark.parametrize("n_loops", [3, 4])
tests/test_looped.py:841:def test_loss_sets_under_autocast_train_feedback(loss_set, n_loops):
tests/test_looped.py:852:            loss, _ = vosr.loss_recon_onestep(m, lq, z, gt, decode_fn, lpips_fn, n_loops=n_loops)
tests/test_looped.py:854:            loss, _ = vosr.loss_fm_distill_rcgm_improved(m, lq, hq, z, model_tea=tea, n_loops=n_loops)
tests/test_looped.py:856:            loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, decode_fn, lpips_fn, n_loops=n_loops)
tests/test_looped.py:860:        assert grad_ok(g), (loss_set, n_loops, n)
tests/test_looped.py:869:    for n_loops in (2, 3, 4):
tests/test_looped.py:873:            out = m(x, t, r, z, n_loops=n_loops)
tests/test_looped.py:878:                bad.append((mode, norm, n_loops, n))
tests/test_looped.py:907:def _set_c_terms(m, n_loops, seed=0, tea_seed=1):
tests/test_looped.py:931:        loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, lambda zl: dec(zl / 0.18215), lpips_fn, n_loops=n_loops,
tests/test_looped.py:947:def _set_c_isolated_missing(mode, norm, n_loops):
tests/test_looped.py:950:    terms = _set_c_terms(m, n_loops)
tests/test_looped.py:962:@pytest.mark.parametrize("n_loops", [2, 3, 4])
tests/test_looped.py:963:def test_set_c_each_term_trains_every_module(mode, norm, n_loops):
tests/test_looped.py:964:    bad = _set_c_isolated_missing(mode, norm, n_loops)
tests/test_looped.py:969:@pytest.mark.parametrize("n_loops", [1, 2, 3, 4])
tests/test_looped.py:971:def test_gradient_call_is_self_contained(mode, norm, n_loops, pre):
tests/test_looped.py:987:                    m(x2, t2, r2, z2, n_loops=pre_n)
tests/test_looped.py:988:                    m.forward_flexible(x2, t2, r2, z2, n_loops=1)
tests/test_looped.py:989:            out = m(x, t, r, z, n_loops=n_loops)
tests/test_looped.py:1021:    class NoLoops(nn.Module):  # upstream forward has no n_loops argument
tests/test_looped.py:1026:        def forward(self, *a, n_loops=1, **k):
tests/test_looped.py:1027:            assert n_loops == 1
tests/test_looped.py:1056:    for n_loops in (2, 3, 4):
tests/test_looped.py:1057:        b = T._set_c_isolated_missing(mode, norm, n_loops)
tests/test_looped.py:1059:            bad[(mode, norm, n_loops)] = b
tests/test_looped.py:1095:def test_sample_n_loops_min_depth():
tests/test_looped.py:1096:    base = [sample_n_loops(42, s, 4) for s in range(2000)]
tests/test_looped.py:1098:    assert base == [sample_n_loops(42, s, 4, 1) for s in range(2000)]
tests/test_looped.py:1100:    m2 = [sample_n_loops(42, s, 4, 2) for s in range(2000)]
tests/test_looped.py:1101:    assert m2 == [sample_n_loops(42, s, 4, 2) for s in range(2000)] and set(m2) == {2, 3, 4}
tests/test_looped.py:1104:    assert all(sample_n_loops(7, s, 3, 3) == 3 for s in range(20))
tests/test_looped.py:1154:        n = sample_n_loops(42, step, 4, 2)
tests/test_looped.py:1162:                loss, _ = vosr.loss_recon_onestep(m, lq, z, gt, lambda zl: dec(zl / 0.18215), lpips_fn, n_loops=n)
tests/test_looped.py:1164:                loss, _ = vosr.loss_fm_distill_rcgm_improved(m, lq, hq, z, model_tea=tea, n_loops=n)
tests/test_looped.py:1188:        out1_fp32 = m(x, t, r, z, n_loops=1)
tests/test_looped.py:1190:            out1_bf16 = m(x, t, r, z, n_loops=1)
tests/test_looped.py:1200:        assert torch.equal(m(x, t, r, z, n_loops=1), out1_fp32)
tests/test_looped.py:1202:            assert torch.equal(m(x, t, r, z, n_loops=1), out1_bf16)
tests/test_looped.py:1203:        assert not torch.equal(m(x, t, r, z, n_loops=2), out1_fp32)
tests/test_looped.py:1216:@pytest.mark.parametrize("n_loops", [2, 3, 4])
tests/test_looped.py:1218:def test_frozen_backbone_gradient_reaches_feedback(mode, n_loops, amp):
tests/test_looped.py:1223:        out = m(x, t, r, z, n_loops=n_loops)
tests/test_looped.py:1236:    out = m(x, t, r, z, n_loops=1)
tests/test_looped.py:1256:            ddp(x, t, r, z, n_loops=sample_n_loops(42, step, 4, 2)).square().mean().backward()
tests/test_looped.py:1291:        cfg["pretrained_ckpt"] = "/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/x/clean_weights/ema_model.safetensors"
tests/test_looped.py:1315:def _unrolled_reference(m, x, t, r, z, n_loops, n_grad):
tests/test_looped.py:1322:    first = n_loops - (n_loops if n_grad == "all" else min(n_grad, n_loops))
tests/test_looped.py:1325:    for k in range(n_loops):
tests/test_looped.py:1338:            if k < n_loops - 1 and m.loop_embed is not None:
tests/test_looped.py:1353:@pytest.mark.parametrize("n_loops", [2, 3, 4])
tests/test_looped.py:1354:def test_grad_passes_match_unrolled_reference(mode, norm, n_grad, n_loops):
tests/test_looped.py:1357:    out = m(x, t, r, z, n_loops=n_loops)
tests/test_looped.py:1358:    ref = _unrolled_reference(m, x, t, r, z, n_loops, n_grad)
tests/test_looped.py:1366:    if n_loops >= 2:
tests/test_looped.py:1367:        g1 = _all_grads(m, _unrolled_reference(m, x, t, r, z, n_loops, 1))
tests/test_looped.py:1406:@pytest.mark.parametrize("n_loops", [1, 2, 3, 4])
tests/test_looped.py:1408:def test_grad_passes_one_matches_legacy_implementation(legacy_lightningdit, mode, norm, n_loops, explicit):
tests/test_looped.py:1426:                    m(x2, t2, r2, z2, n_loops=3)
tests/test_looped.py:1427:            res = m(x, t, r, z, n_loops=n_loops, return_passes=rp)
tests/test_looped.py:1471:@pytest.mark.parametrize("n_loops", [2, 3, 4])
tests/test_looped.py:1472:def test_grad_passes_bf16_match_uncached_autocast(mode, norm, n_grad, n_loops):
tests/test_looped.py:1480:        out = m(x, t, r, z, n_loops=n_loops)
tests/test_looped.py:1483:        out_nc = m(x, t, r, z, n_loops=n_loops)
tests/test_looped.py:1493:    g32 = _all_grads(m, m(x, t, r, z, n_loops=n_loops))
tests/test_looped.py:1507:            assert torch.equal(m(x, t, r, z, n_loops=n), ref)
tests/test_looped.py:1508:            assert torch.equal(m.forward_flexible(x, t, r, z, n_loops=n), ref_f)
tests/test_looped.py:1509:    out = m(x, t, r, z, n_loops=3)                     # with grad: same value too
tests/test_looped.py:1519:    m(x, t, r, z, n_loops=3)
tests/test_looped.py:1523:        out = m(x, t, r, z, n_loops=3)
tests/test_looped.py:1525:    _, passes = m(x, t, r, z, n_loops=3, return_passes=True)
tests/test_looped.py:1538:def _set_c_isolated_missing_n(mode, norm, n_loops, n_grad):
tests/test_looped.py:1541:    terms = _set_c_terms(m, n_loops)
tests/test_looped.py:1552:@pytest.mark.parametrize("n_loops", [2, 3, 4])
tests/test_looped.py:1553:def test_grad_passes_two_set_c_each_term_trains_every_module(mode, norm, n_loops):
tests/test_looped.py:1554:    bad = _set_c_isolated_missing_n(mode, norm, n_loops, 2)
tests/test_looped.py:1559:@pytest.mark.parametrize("n_loops", [1, 2, 3, 4])
tests/test_looped.py:1561:def test_grad_passes_two_call_is_self_contained(mode, norm, n_loops, pre):
tests/test_looped.py:1571:                    m(x2, t2, r2, z2, n_loops=pre_n)
tests/test_looped.py:1572:            out = m(x, t, r, z, n_loops=n_loops)
tests/test_looped.py:1592:            loss, _ = vosr.loss_recon_onestep(m, lq, z, gt, lambda zl: dec(zl / 0.18215), lpips_fn, n_loops=4)
tests/test_looped.py:1594:            loss, _ = vosr.loss_fm_distill_rcgm_improved(m, lq, hq, z, model_tea=tea, n_loops=4)

exec
/bin/bash -lc "sed -n '60,135p' train_vosr_distill.py | nl -ba -v60; sed -n '330,475p' train_vosr_distill.py | nl -ba -v330; sed -n '490,570p' train_vosr_distill.py | nl -ba -v490; sed -n '780,825p' train_vosr_distill.py | nl -ba -v780; sed -n '965,1045p' train_vosr_distill.py | nl -ba -v965; sed -n '1135,1175p' train_vosr_distill.py | nl -ba -v1135" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
    60	                
    61	                v_len = v.shape[1]
    62	                target_len = target_model_state[k].shape[1]
    63	                dim = v.shape[-1]
    64	                
    65	                src_size = int(math.sqrt(v_len))
    66	                tgt_size = int(math.sqrt(target_len))
    67	                
    68	                v_img = v.reshape(1, src_size, src_size, dim).permute(0, 3, 1, 2)
    69	                v_img = torch.nn.functional.interpolate(
    70	                    v_img, size=(tgt_size, tgt_size), mode='bicubic', align_corners=False
    71	                )
    72	                v = v_img.permute(0, 2, 3, 1).reshape(1, tgt_size * tgt_size, dim)
    73	            
    74	            if "rope" in k or "freqs_cos" in k or "freqs_sin" in k:
    75	                continue
    76	                
    77	            new_state_dict[k] = v
    78	        else:
    79	            if accelerator.is_main_process:
    80	                print(f"[{model_name}] Skipping key {k} (not in current model)")
    81	
    82	    msg = target_model.load_state_dict(new_state_dict, strict=False)
    83	    if accelerator.is_main_process:
    84	        print(f"[{model_name}] Loaded weights. Missing keys: {len(msg.missing_keys)}")
    85	    skipped = [k for k in state_dict if k not in target_model_state]
    86	    return msg, skipped
    87	         
    88	
    89	def _resolve_ckpt_dir(weight_file_path):
    90	    """
    91	    Given a weight file like .../checkpoint-00010000/clean_weights/ema_model.safetensors,
    92	    walk up to find the checkpoint-XXXXXXXX directory and parse global_step.
    93	    Returns: (ckpt_dir, global_step)  or  (None, 0).
    94	    """
    95	    cur = os.path.abspath(weight_file_path)
    96	    for _ in range(5):
    97	        cur = os.path.dirname(cur)
    98	        basename = os.path.basename(cur)
    99	        if basename.startswith("checkpoint-"):
   100	            try:
   101	                step = int(basename.split("-")[-1])
   102	            except ValueError:
   103	                step = 0
   104	            return cur, step
   105	    return None, 0
   106	
   107	
   108	def find_latest_checkpoint(args):
   109	    """
   110	    Resolve checkpoint path and parse global step.
   111	    - If args.resume_ckpt is a .safetensors / .pth file, trace up to find
   112	      the checkpoint-XXXXXXXX directory for accelerator.load_state().
   113	    - Otherwise auto-discover the latest checkpoint directory.
   114	    Returns: (resume_dir, global_step)
   115	    """
   116	    checkpoint_dir = f"{args.output_dir}/checkpoints"
   117	    resume_ckpt = args.resume_ckpt
   118	
   119	    if resume_ckpt is not None and resume_ckpt != "":
   120	        if os.path.isfile(resume_ckpt):
   121	            ckpt_dir, step = _resolve_ckpt_dir(resume_ckpt)
   122	            if ckpt_dir is not None:
   123	                print(f"resume_ckpt file: {resume_ckpt} -> checkpoint dir: {ckpt_dir} (Step {step})")
   124	                return ckpt_dir, step
   125	            else:
   126	                raise ValueError(
   127	                    f"Cannot locate checkpoint-XXXXXXXX directory from: {resume_ckpt}"
   128	                )
   129	        elif os.path.isdir(resume_ckpt):
   130	            try:
   131	                step = int(os.path.basename(os.path.normpath(resume_ckpt)).split("-")[-1])
   132	            except ValueError:
   133	                step = 0
   134	            return resume_ckpt, step
   135	        else:
   330	            line = line.strip()
   331	            if not line or line.startswith("#"):
   332	                continue
   333	            parts = [x.strip() for x in line.split(",")]
   334	            if len(parts) == 1:
   335	                dataset_path, repeat = parts[0], 1
   336	            elif len(parts) == 2:
   337	                dataset_path, repeat = parts[0], int(parts[1])
   338	            else:
   339	                raise ValueError(f"Invalid line format: {line}")
   340	            txt_paths.append(dataset_path)
   341	            probs.append(repeat)
   342	    return txt_paths, probs
   343	
   344	
   345	LOOPED_DEFAULTS = dict(loss_set='B', loop=False, loop_max_depth=4, lambda_recon=0.5,
   346	                       inloop_eval=True, step_log=None, save_full_state=True,
   347	                       loop_state_norm='none', loop_fuse_lr_mult=1.0, strict_init=False, loop_feedback='hidden',
   348	                       train_feedback_only=False, loop_min_depth=1, loop_grad_passes=1)
   349	PRETRAINED_PLACEHOLDER = '__SET_AT_LAUNCH__'  # configs whose pretrained_ckpt must come from --set
   350	
   351	ROPE_BUFFERS = {'feat_rope.freqs_cos', 'feat_rope.freqs_sin'}  # skipped by the loader on purpose
   352	
   353	
   354	FEEDBACK_PREFIXES = ('loop_fuse.', 'loop_embed.')  # parameters of the loop feedback modules
   355	
   356	
   357	def feedback_keys(loop, loop_feedback='hidden'):
   358	    """State-dict keys of the feedback modules a student built with (loop, loop_feedback) has."""
   359	    if not loop:
   360	        return set()
   361	    keys = set()
   362	    if loop_feedback in ('hidden', 'both'):
   363	        keys |= {'loop_fuse.weight', 'loop_fuse.bias'}
   364	    if loop_feedback in ('hq', 'both'):
   365	        keys |= {'loop_embed.proj.weight', 'loop_embed.proj.bias'}
   366	    return keys
   367	
   368	
   369	def check_strict_init(missing_keys, unexpected_keys, skipped_keys, loop, loop_feedback='hidden'):
   370	    """strict_init: a looped student misses exactly its feedback modules' keys, a control misses
   371	    nothing (rope buffers excluded); no unexpected or skipped keys in either case."""
   372	    missing = set(missing_keys) - ROPE_BUFFERS
   373	    expected = feedback_keys(loop, loop_feedback)
   374	    if missing != expected or unexpected_keys or skipped_keys:
   375	        raise ValueError(f"strict_init: pretrained load mismatch: missing={sorted(missing)} expected={sorted(expected)} "
   376	                         f"unexpected={list(unexpected_keys)} skipped={list(skipped_keys)}")
   377	
   378	
   379	def check_resume_ckpt(args):
   380	    """Our configs (strict_init) must auto-resume: upstream appends '_resume' to exp_name whenever
   381	    resume_ckpt is not None, which silently moves the output directory."""
   382	    if args.strict_init and getattr(args, 'resume_ckpt', None) is not None:
   383	        raise ValueError("resume_ckpt is set (adds '_resume' to the output dir). To resume, leave resume_ckpt "
   384	                         "unset and rerun the identical command: the latest checkpoint is found automatically.")
   385	
   386	
   387	def resume_event(step, resume_path, num_processes, local_batch_size, args):
   388	    return {"resumed_from_step": int(step), "resume_path": str(resume_path), "unix_time": time.time(),
   389	            "time": time.strftime('%Y-%m-%d %H:%M:%S %Z'), "num_processes": int(num_processes),
   390	            "local_batch_size": int(local_batch_size), "train_batch_size": args.train_batch_size,
   391	            "gradient_accumulation_steps": args.gradient_accumulation_steps,
   392	            "global_batch_per_optimizer_step": int(local_batch_size) * int(num_processes) * args.gradient_accumulation_steps}
   393	
   394	
   395	def step_log_terms(step_terms, reduce_mean):
   396	    """Mean of each logged term over this process's accumulation micro-batches, then over processes
   397	    (reduce_mean: one collective on a stacked, detached tensor; called on every rank)."""
   398	    keys = list(step_terms[0])
   399	    local = torch.stack([torch.stack([d[k].detach().float() for d in step_terms]).mean() for k in keys])
   400	    return dict(zip(keys, reduce_mean(local).tolist()))
   401	
   402	
   403	def check_loop_config(args):
   404	    """Fail loudly on inconsistent loop keys (train_feedback_only, loop_min_depth, placeholder ckpt)."""
   405	    if not 1 <= args.loop_min_depth <= args.loop_max_depth:
   406	        raise ValueError(f"need 1 <= loop_min_depth ({args.loop_min_depth}) <= loop_max_depth ({args.loop_max_depth})")
   407	    if args.loop_min_depth != 1 and not args.loop:
   408	        raise ValueError("loop_min_depth != 1 requires loop: true")
   409	    lgp = args.loop_grad_passes
   410	    if not (lgp == 'all' or (isinstance(lgp, int) and not isinstance(lgp, bool) and lgp >= 1)):
   411	        raise ValueError(f"loop_grad_passes must be an int >= 1 or 'all', got {lgp!r}")
   412	    if lgp != 1 and not args.loop:
   413	        raise ValueError("loop_grad_passes other than 1 requires loop: true")
   414	    if args.train_feedback_only and not args.loop:
   415	        raise ValueError("train_feedback_only requires loop: true")
   416	    if args.train_feedback_only and args.loop_min_depth < 2:
   417	        raise ValueError("train_feedback_only requires loop_min_depth >= 2 (a 1-pass step has no trainable "
   418	                         "parameter in the graph)")
   419	    if PRETRAINED_PLACEHOLDER in str(getattr(args, 'pretrained_ckpt', '')):
   420	        raise ValueError(f"pretrained_ckpt is the placeholder {args.pretrained_ckpt!r}: pass "
   421	                         f"--set pretrained_ckpt=<control run clean weights> at launch")
   422	
   423	
   424	def freeze_all_but_feedback(model):
   425	    """train_feedback_only: only loop_fuse.* / loop_embed.* stay trainable."""
   426	    for n, p in model.named_parameters():
   427	        p.requires_grad_(n.startswith(FEEDBACK_PREFIXES))
   428	
   429	
   430	def optimizer_params(model, lr, loop_fuse_lr_mult=1.0, feedback_only=False):
   431	    """Parameters for the optimizer: model.parameters() exactly as upstream when the multiplier is 1,
   432	    else two groups with the feedback modules (loop_fuse.*, loop_embed.*) at lr * loop_fuse_lr_mult.
   433	    feedback_only: the feedback parameters only (one group at lr * loop_fuse_lr_mult)."""
   434	    if feedback_only:
   435	        fuse = [p for n, p in model.named_parameters() if n.startswith(FEEDBACK_PREFIXES)]
   436	        assert fuse, "train_feedback_only requires loop: true"
   437	        return [{'params': fuse, 'lr': lr * loop_fuse_lr_mult}]
   438	    if loop_fuse_lr_mult == 1.0:
   439	        return model.parameters()
   440	    fuse = [p for n, p in model.named_parameters() if n.startswith(FEEDBACK_PREFIXES)]
   441	    assert fuse, "loop_fuse_lr_mult != 1 requires loop: true"
   442	    rest = [p for n, p in model.named_parameters() if not n.startswith(FEEDBACK_PREFIXES)]
   443	    return [{'params': rest}, {'params': fuse, 'lr': lr * loop_fuse_lr_mult}]
   444	
   445	
   446	def main(config_path, overrides=()):
   447	    
   448	    
   449	    # Load configuration
   450	    import os
   451	    from argparse import Namespace
   452	    config = load_config(config_path)
   453	    for kv in overrides:  # --set key=value (value parsed as YAML)
   454	        k, v = kv.split('=', 1)
   455	        config[k] = yaml.safe_load(v)
   456	    for k, v in LOOPED_DEFAULTS.items():
   457	        config.setdefault(k, v)
   458	    assert config['loss_set'] in ('A', 'B', 'C'), config['loss_set']
   459	    args = Namespace(**config)
   460	    check_resume_ckpt(args)
   461	    check_loop_config(args)
   462	    args.report_to = normalize_report_to(getattr(args, "report_to", None))
   463	
   464	
   465	
   466	    if args.train_dataset_config is not None:
   467	        txt_paths, probs = load_dataset_config(args.train_dataset_config)
   468	        args.train_dataset_txt_paths_list = txt_paths
   469	        args.train_dataset_prob_paths_list = probs
   470	
   471	    weak_cond_strength_aelq = f'{args.weak_cond_strength_aelq_list[0]}-{args.weak_cond_strength_aelq_list[1]}'
   472	    cfg_param = f's{args.cfg_scale}-r{args.cfg_ratio}-wc{weak_cond_strength_aelq}'
   473	
   474	    if args.time_dist[0] == 'uniform':
   475	        td = 'uni'
   490	        f'_h{args.num_heads}'
   491	        f'_uw{args.u_weight}'
   492	        f'_cfg{cfg_param}'
   493	        f'_ts{args.t_start}e{args.t_end}'
   494	        f'_edr{args.encdim_ratio}'
   495	        f'_td{td}'
   496	        f'_type{args.dataset_type}'
   497	        f'_dist{args.distill_type}'
   498	        f"{resume}"
   499	        f"{args.suffix}"
   500	    )
   501	
   502	                    
   503	    print(f'===> expname is {args.exp_name}')
   504	
   505	    args.output_dir = os.path.join(args.output_dir, args.exp_name)
   506	    if args.step_log and not os.path.isabs(args.step_log):
   507	        args.step_log = os.path.join(args.output_dir, args.step_log)
   508	    
   509	    logging_out_dir = Path(args.output_dir, args.logging_dir)
   510	    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=str(args.logging_dir))
   511	
   512	    accelerator = Accelerator(
   513	            gradient_accumulation_steps=args.gradient_accumulation_steps,
   514	            mixed_precision=args.mixed_precision,
   515	            log_with=args.report_to,
   516	            project_config=accelerator_project_config,
   517	            # feedback modules are unused on n_loops == 1 steps: let DDP tolerate it (same n_loops on every rank).
   518	            kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)] if args.loop else None,
   519	        )
   520	
   521	    print(f'===> choose {len(args.layer_dinov2b_list)} layer fea for CA.')
   522	    venc = load_dinov2(args, device=accelerator.device)
   523	    print('===> loading vision encoder')
   524	    checkpoint_dir = f"{args.output_dir}/checkpoints"  # Stores saved model checkpoints
   525	    if accelerator.is_main_process:
   526	        if args.output_dir is not None:
   527	            os.makedirs(args.output_dir, exist_ok=True)
   528	        
   529	        args_dict = vars(args)
   530	        # Save to a JSON file
   531	        json_dir = os.path.join(args.output_dir, "args.json")
   532	        with open(json_dir, 'w') as f:
   533	            json.dump(args_dict, f, indent=4)
   534	        # checkpoint_dir = f"{args.output_dir}/checkpoints"  # Stores saved model checkpoints
   535	        os.makedirs(checkpoint_dir, exist_ok=True)
   536	        logger = create_logger(args.output_dir)
   537	        logger.info(f"Experiment directory created at {args.output_dir}")
   538	
   539	        iqa_lpips = pyiqa.create_metric('lpips', device='cuda')
   540	        iqa_musiq = pyiqa.create_metric('musiq', device='cuda')
   541	            
   542	    if args.ae_type == "qwen":
   543	        from models.qwenimage_vae2d import AutoencoderKLQwenImage2D
   544	        model_ae = AutoencoderKLQwenImage2D.from_pretrained(args.ae_path)
   545	    elif args.ae_type == "sd2":
   546	        from diffusers import AutoencoderKL
   547	        model_ae = AutoencoderKL.from_pretrained(args.ae_path, subfolder="vae")
   548	
   549	    model_ae = model_ae.to(accelerator.device)
   550	    model_ae.eval()
   551	    
   552	    # If passed along, set the training seed now.
   553	    
   554	    
   555	    if accelerator.is_main_process:
   556	        if args.output_dir is not None:
   557	            os.makedirs(args.output_dir, exist_ok=True)
   558	    
   559	    base_channel = 4 if args.ae_type == 'sd2' else 16
   560	
   561	    # Teacher: multi-step flow matching, same architecture as student, no auxiliary_time_cond
   562	    model_tea = None if args.loss_set == 'A' else LightningDiT(
   563	        input_size=args.resolution // 8,
   564	        patch_size=args.patch_size,
   565	        in_channels=2*base_channel,
   566	        out_channels=base_channel,
   567	        hidden_size=args.dim,
   568	        depth=args.depth,
   569	        num_heads=args.num_heads,
   570	        mlp_ratio=args.mlp_ratio,
   780	    )
   781	    
   782	
   783	    if args.use_ema:
   784	        ema = copy.deepcopy(model)
   785	        ema = ema.to(accelerator.device)
   786	        requires_grad(ema, False)
   787	        ema.eval()
   788	        accelerator.register_for_checkpointing(ema)
   789	
   790	    model, model_ae, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
   791	        model, model_ae, optimizer, train_dataloader, lr_scheduler
   792	    )
   793	
   794	    
   795	    
   796	    if resume_path:
   797	        global_step = current_step
   798	        if accelerator.is_main_process:
   799	            logger.info(f"Loading state from {resume_path}")
   800	        accelerator.load_state(resume_path)
   801	        if accelerator.is_main_process:
   802	            # Resume restarts the shuffled DataLoader / worker crop streams: the run is no longer
   803	            # sample-paired with its partner from this step on. Record it for the analysis.
   804	            with open(os.path.join(args.output_dir, "resume_events.jsonl"), "a") as f:
   805	                f.write(json.dumps(resume_event(current_step, resume_path, accelerator.num_processes, local_batch_size, args)) + "\n")
   806	            logger.warning(f"RESUMED at step {current_step}: data order/crops restart, so loop/control pairing is lost "
   807	                           f"from here (logged to resume_events.jsonl)")
   808	    elif args.pretrained_ckpt:
   809	        pretrained_path = args.pretrained_ckpt
   810	        if accelerator.is_main_process:
   811	            print(f'=======> Loading pretrained weights from {pretrained_path}')
   812	        
   813	        from safetensors.torch import load_file
   814	
   815	        if pretrained_path.endswith(".safetensors"):
   816	            state_dict = load_file(pretrained_path)
   817	        else:
   818	            state_dict = torch.load(pretrained_path, map_location="cpu")
   819	
   820	        unwrapped_model = accelerator.unwrap_model(model)
   821	        load_msg, skipped_keys = load_model_weights_with_interpolation(accelerator, unwrapped_model, state_dict, model_name="Main Model")
   822	        if args.strict_init:  # off by default: upstream configs load ms weights into the student (r_embedder missing)
   823	            check_strict_init(load_msg.missing_keys, load_msg.unexpected_keys, skipped_keys, args.loop, args.loop_feedback)
   824	
   825	        if args.use_ema:
   965	                    elif args.loss_set == 'C':
   966	                        assert args.distill_type == 'rcgm'
   967	                        loss, loss_backward, terms = vosr.loss_set_c(model, lq, hq, z, model_tea, hq_pix, decode_fn, lpips_loss_fn,
   968	                                                                     n_loops=n_loops, lambda_recon=args.lambda_recon)
   969	                    elif args.distill_type == 'shortcut':
   970	                        assert not args.loop, "looping is implemented for the rcgm loss only"
   971	                        loss, loss_backward = vosr.loss_fm_distill_shortcut_improved(model, lq, hq, z, model_tea=model_tea)
   972	                    elif args.distill_type == 'rcgm':
   973	                        loss, loss_backward, terms = vosr.loss_fm_distill_rcgm_improved(model, lq, hq, z, model_tea=model_tea,
   974	                                                                                         n_loops=n_loops, return_terms=True)
   975	                    else:
   976	                        raise ValueError(f"Invalid distill type: {args.distill_type}")
   977	                if args.step_log:
   978	                    step_terms.append({"loss": loss.detach(), **terms})
   979	
   980	                # Backward and optimize
   981	                accelerator.backward(loss_backward)
   982	                
   983	                if accelerator.sync_gradients and args.max_grad_norm > 0:
   984	                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
   985	                
   986	                optimizer.step()
   987	                optimizer.zero_grad(set_to_none=True)
   988	
   989	                if accelerator.sync_gradients:
   990	                    update_ema(ema, accelerator.unwrap_model(model), args.ema_decay)
   991	                    # update_ema(ema, model)
   992	                
   993	            # Checks if the accelerator has performed an optimization step behind the scenes
   994	            if accelerator.sync_gradients:
   995	                lr_scheduler.step()              
   996	                progress_bar.update(1)
   997	                if args.step_log:  # every rank joins the reduction; the main process writes
   998	                    terms_mean = step_log_terms(step_terms, lambda t: accelerator.reduce(t, reduction="mean"))
   999	                if args.step_log and accelerator.is_main_process:
  1000	                    rec = {"step": global_step, "n_loops": n_loops, **terms_mean}
  1001	                    now = time.time()
  1002	                    rec["sec_per_step"] = now - step_t0
  1003	                    rec["max_mem_alloc_gb"] = torch.cuda.max_memory_allocated() / 2**30
  1004	                    with open(args.step_log, "a") as f:
  1005	                        f.write(json.dumps(rec) + "\n")
  1006	                    step_t0 = now
  1007	                step_terms = []
  1008	                global_step += 1
  1009	                if global_step % args.checkpointing_steps == 0 and global_step > 0:
  1010	                    accelerator.wait_for_everyone()
  1011	                    gc.collect()
  1012	                    torch.cuda.empty_cache()
  1013	                    ckpt_dir = f"{checkpoint_dir}/checkpoint-{global_step:08d}"
  1014	                    
  1015	                    if args.save_full_state:
  1016	                        accelerator.save_state(ckpt_dir)
  1017	                    
  1018	                    if accelerator.is_main_process:
  1019	                        import threading
  1020	                        
  1021	                        unwrapped_model = accelerator.unwrap_model(model)
  1022	                        model_state_cpu = {k: v.cpu().clone() for k, v in unwrapped_model.state_dict().items()}
  1023	                        ema_state_cpu = {k: v.cpu().clone() for k, v in ema.state_dict().items()} if args.use_ema else None
  1024	                        
  1025	                        def save_clean_weights(model_state, ema_state, save_dir):
  1026	                            os.makedirs(save_dir, exist_ok=True)
  1027	                            clean_model_dir = f"{save_dir}/clean_weights"
  1028	                            os.makedirs(clean_model_dir, exist_ok=True)
  1029	                            
  1030	                            save_file(model_state, f"{clean_model_dir}/model.safetensors")
  1031	                            if ema_state is not None:
  1032	                                save_file(ema_state, f"{clean_model_dir}/ema_model.safetensors")
  1033	                        
  1034	                        save_thread = threading.Thread(
  1035	                            target=save_clean_weights, 
  1036	                            args=(model_state_cpu, ema_state_cpu, ckpt_dir),
  1037	                            daemon=False  # avoid thread killed mid-write on process exit
  1038	                        )
  1039	                        save_thread.start()
  1040	                        
  1041	                    accelerator.wait_for_everyone()
  1042	                    torch.cuda.empty_cache()
  1043	                if args.inloop_eval and global_step % args.inference_steps == 1 and global_step > 0:
  1044	                    if accelerator.is_main_process:   
  1045	                        model.eval()
  1135	                }
  1136	                progress_bar.set_postfix(**logs)
  1137	                
  1138	            if accelerator.is_main_process and global_step % 250 == 0:
  1139	                logs = {
  1140	                    "loss": loss.detach().item(), 
  1141	                    "lr": lr_scheduler.get_last_lr()[0], 
  1142	                    "v_loss": loss.item()
  1143	                }
  1144	                accelerator.log(logs, step=global_step)
  1145	
  1146	    gc.enable()
  1147	    gc.collect()
  1148	    
  1149	    # one_logger_callback_utils.on_train_end()            
  1150	    accelerator.wait_for_everyone()
  1151	    accelerator.end_training()
  1152	    # one_logger_callback_utils.on_app_end() 
  1153	
  1154	
  1155	if __name__ == '__main__':
  1156	    import argparse
  1157	    parser = argparse.ArgumentParser()
  1158	    parser.add_argument('--config', type=str, default='configs/train_yml/vosr_fm_256_tar.yml', help='Path to config file')
  1159	    parser.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='override config keys (YAML values)')
  1160	    args = parser.parse_args()
  1161	    
  1162	    main(args.config, args.set)

exec
/bin/bash -lc "for f in configs/looped/*.yml; do printf '%s: ' \""'${f##*/}"; sed -n '"'95,104p' \""'$f" | tr '"'\\n' ' '; echo; done" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
A_c1.yml: pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors distill_type: rcgm # shortcut, rcgm  # logging logging_dir: logs output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1 report_to: none    
A_fb_hq_frozen.yml: pretrained_ckpt: __SET_AT_LAUNCH__  # placeholder: --set pretrained_ckpt=<un-looped control clean weights> distill_type: rcgm # shortcut, rcgm  # logging logging_dir: logs output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_fb_hq_frozen report_to: none    
A_fb_rms_frozen.yml: pretrained_ckpt: __SET_AT_LAUNCH__  # placeholder: --set pretrained_ckpt=<un-looped control clean weights> distill_type: rcgm # shortcut, rcgm  # logging logging_dir: logs output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_fb_rms_frozen report_to: none    
A_loop.yml: pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors distill_type: rcgm # shortcut, rcgm  # logging logging_dir: logs output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop report_to: none    
A_loop_hq.yml: pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors distill_type: rcgm # shortcut, rcgm  # logging logging_dir: logs output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_hq report_to: none    
A_loop_rms.yml: pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors distill_type: rcgm # shortcut, rcgm  # logging logging_dir: logs output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms report_to: none    
A_loop_rms_bp2.yml: pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors distill_type: rcgm # shortcut, rcgm  # logging logging_dir: logs output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms_bp2 report_to: none    
A_loop_rms_lr3.yml: pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors distill_type: rcgm # shortcut, rcgm  # logging logging_dir: logs output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms_lr3 report_to: none    
B_c1.yml: pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors distill_type: rcgm # shortcut, rcgm  # logging logging_dir: logs output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/B_c1 report_to: none    
B_loop.yml: pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors distill_type: rcgm # shortcut, rcgm  # logging logging_dir: logs output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/B_loop report_to: none    
C_c1.yml: pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors distill_type: rcgm # shortcut, rcgm  # logging logging_dir: logs output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/C_c1 report_to: none    
C_loop.yml: pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors distill_type: rcgm # shortcut, rcgm  # logging logging_dir: logs output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/C_loop report_to: none    

exec
/bin/bash -lc "sed -n '1000,1048p' train_vosr_distill.py | nl -ba -v1000; sed -n '135,175p' train_vosr_distill.py | nl -ba -v135; sed -n '475,510p' train_vosr_distill.py | nl -ba -v475; sed -n '1125,1170p' train_vosr_distill.py | nl -ba -v1125; rg -n \""'^exp_name:|''^suffix:|''^resume_ckpt:|''^step_log:|''^save_full_state:|''^use_ema:" configs/looped/*.yml' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
  1000	                    rec = {"step": global_step, "n_loops": n_loops, **terms_mean}
  1001	                    now = time.time()
  1002	                    rec["sec_per_step"] = now - step_t0
  1003	                    rec["max_mem_alloc_gb"] = torch.cuda.max_memory_allocated() / 2**30
  1004	                    with open(args.step_log, "a") as f:
  1005	                        f.write(json.dumps(rec) + "\n")
  1006	                    step_t0 = now
  1007	                step_terms = []
  1008	                global_step += 1
  1009	                if global_step % args.checkpointing_steps == 0 and global_step > 0:
  1010	                    accelerator.wait_for_everyone()
  1011	                    gc.collect()
  1012	                    torch.cuda.empty_cache()
  1013	                    ckpt_dir = f"{checkpoint_dir}/checkpoint-{global_step:08d}"
  1014	                    
  1015	                    if args.save_full_state:
  1016	                        accelerator.save_state(ckpt_dir)
  1017	                    
  1018	                    if accelerator.is_main_process:
  1019	                        import threading
  1020	                        
  1021	                        unwrapped_model = accelerator.unwrap_model(model)
  1022	                        model_state_cpu = {k: v.cpu().clone() for k, v in unwrapped_model.state_dict().items()}
  1023	                        ema_state_cpu = {k: v.cpu().clone() for k, v in ema.state_dict().items()} if args.use_ema else None
  1024	                        
  1025	                        def save_clean_weights(model_state, ema_state, save_dir):
  1026	                            os.makedirs(save_dir, exist_ok=True)
  1027	                            clean_model_dir = f"{save_dir}/clean_weights"
  1028	                            os.makedirs(clean_model_dir, exist_ok=True)
  1029	                            
  1030	                            save_file(model_state, f"{clean_model_dir}/model.safetensors")
  1031	                            if ema_state is not None:
  1032	                                save_file(ema_state, f"{clean_model_dir}/ema_model.safetensors")
  1033	                        
  1034	                        save_thread = threading.Thread(
  1035	                            target=save_clean_weights, 
  1036	                            args=(model_state_cpu, ema_state_cpu, ckpt_dir),
  1037	                            daemon=False  # avoid thread killed mid-write on process exit
  1038	                        )
  1039	                        save_thread.start()
  1040	                        
  1041	                    accelerator.wait_for_everyone()
  1042	                    torch.cuda.empty_cache()
  1043	                if args.inloop_eval and global_step % args.inference_steps == 1 and global_step > 0:
  1044	                    if accelerator.is_main_process:   
  1045	                        model.eval()
  1046	                        lq_dir   = Path(args.test_lq_dir)
  1047	                        gt_dir   = Path(args.test_gt_dir)
  1048	
   135	        else:
   136	            print(f"resume_ckpt does not exist: {resume_ckpt}. Will try auto-discovery.")
   137	
   138	    elif os.path.exists(checkpoint_dir):
   139	        subdirs = [d for d in os.listdir(checkpoint_dir) if d.startswith("checkpoint-")]
   140	        if len(subdirs) > 0:
   141	            subdirs.sort(key=lambda x: int(x.split("-")[-1]))
   142	            latest_ckpt_name = subdirs[-1]
   143	            resume_path = os.path.join(checkpoint_dir, latest_ckpt_name)
   144	            
   145	            try:
   146	                ckpt_files = os.listdir(resume_path)
   147	                has_model_file = any(f in ckpt_files for f in ["pytorch_model.bin", "model.safetensors", "pytorch_model.bin.index.json"])
   148	                if not has_model_file:
   149	                    raise ValueError(f"Checkpoint directory missing model files: {resume_path}")
   150	                
   151	                global_step = int(latest_ckpt_name.split("-")[-1])
   152	                print(f"Found latest checkpoint: {resume_path} (Step {global_step})")
   153	                return resume_path, global_step
   154	            except (ValueError, Exception) as e:
   155	                if len(subdirs) >= 2:
   156	                    second_latest_ckpt_name = subdirs[-2]
   157	                    resume_path = os.path.join(checkpoint_dir, second_latest_ckpt_name)
   158	                    try:
   159	                        global_step = int(second_latest_ckpt_name.split("-")[-1])
   160	                        print(f"Latest checkpoint failed ({str(e)}). Using second-latest: {resume_path} (Step {global_step})")
   161	                        return resume_path, global_step
   162	                    except ValueError:
   163	                        global_step = 0
   164	                        print(f"Using second-latest checkpoint: {resume_path} (Step {global_step})")
   165	                        return resume_path, global_step
   166	                else:
   167	                    try:
   168	                        global_step = int(latest_ckpt_name.split("-")[-1])
   169	                    except ValueError:
   170	                        global_step = 0
   171	                    print(f"Warning: latest checkpoint validation failed ({str(e)}), still using: {resume_path} (Step {global_step})")
   172	                    return resume_path, global_step
   173	
   174	    return None, 0
   175	
   475	        td = 'uni'
   476	    elif args.time_dist[0] == 'lognorm':
   477	        td = f'ln_{args.time_dist[1]}_{args.time_dist[2]}'
   478	
   479	    resume = '_resume' if args.resume_ckpt is not None else ''
   480	
   481	    downsample_scale = 8
   482	    channel = 4 if args.ae_type == 'sd2' else 16
   483	    args.exp_name = (
   484	        f'ldit_distill_bs{args.train_batch_size*args.gradient_accumulation_steps:03d}'
   485	        f'_{args.ae_type}f{downsample_scale}c{channel}'
   486	        f'_size{args.resolution}'
   487	        f'_ps{args.patch_size}_psr1'
   488	        f'_d{args.dim}'
   489	        f'_b{args.depth}'
   490	        f'_h{args.num_heads}'
   491	        f'_uw{args.u_weight}'
   492	        f'_cfg{cfg_param}'
   493	        f'_ts{args.t_start}e{args.t_end}'
   494	        f'_edr{args.encdim_ratio}'
   495	        f'_td{td}'
   496	        f'_type{args.dataset_type}'
   497	        f'_dist{args.distill_type}'
   498	        f"{resume}"
   499	        f"{args.suffix}"
   500	    )
   501	
   502	                    
   503	    print(f'===> expname is {args.exp_name}')
   504	
   505	    args.output_dir = os.path.join(args.output_dir, args.exp_name)
   506	    if args.step_log and not os.path.isabs(args.step_log):
   507	        args.step_log = os.path.join(args.output_dir, args.step_log)
   508	    
   509	    logging_out_dir = Path(args.output_dir, args.logging_dir)
   510	    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=str(args.logging_dir))
  1125	                        model.train()
  1126	                    ###############################################################################
  1127	                    # End of added eval block                                                        #
  1128	                    ###############################################################################
  1129	
  1130	            if global_step % 50 == 0:
  1131	                logs = {
  1132	                    "loss": loss.detach().item(), 
  1133	                    "lr": lr_scheduler.get_last_lr()[0], 
  1134	                    "v_loss": loss.item()
  1135	                }
  1136	                progress_bar.set_postfix(**logs)
  1137	                
  1138	            if accelerator.is_main_process and global_step % 250 == 0:
  1139	                logs = {
  1140	                    "loss": loss.detach().item(), 
  1141	                    "lr": lr_scheduler.get_last_lr()[0], 
  1142	                    "v_loss": loss.item()
  1143	                }
  1144	                accelerator.log(logs, step=global_step)
  1145	
  1146	    gc.enable()
  1147	    gc.collect()
  1148	    
  1149	    # one_logger_callback_utils.on_train_end()            
  1150	    accelerator.wait_for_everyone()
  1151	    accelerator.end_training()
  1152	    # one_logger_callback_utils.on_app_end() 
  1153	
  1154	
  1155	if __name__ == '__main__':
  1156	    import argparse
  1157	    parser = argparse.ArgumentParser()
  1158	    parser.add_argument('--config', type=str, default='configs/train_yml/vosr_fm_256_tar.yml', help='Path to config file')
  1159	    parser.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='override config keys (YAML values)')
  1160	    args = parser.parse_args()
  1161	    
  1162	    main(args.config, args.set)
configs/looped/C_loop.yml:5:suffix: ''
configs/looped/C_loop.yml:53:use_ema: True
configs/looped/C_loop.yml:94:resume_ckpt: ~
configs/looped/C_loop.yml:115:step_log: step_log.jsonl
configs/looped/C_loop.yml:116:save_full_state: true
configs/looped/A_c1.yml:5:suffix: ''
configs/looped/A_c1.yml:53:use_ema: True
configs/looped/A_c1.yml:94:resume_ckpt: ~
configs/looped/A_c1.yml:115:step_log: step_log.jsonl
configs/looped/A_c1.yml:116:save_full_state: true
configs/looped/C_c1.yml:5:suffix: ''
configs/looped/C_c1.yml:53:use_ema: True
configs/looped/C_c1.yml:94:resume_ckpt: ~
configs/looped/C_c1.yml:115:step_log: step_log.jsonl
configs/looped/C_c1.yml:116:save_full_state: true
configs/looped/A_loop_hq.yml:5:suffix: ''
configs/looped/A_loop_hq.yml:53:use_ema: True
configs/looped/A_loop_hq.yml:94:resume_ckpt: ~
configs/looped/A_loop_hq.yml:116:step_log: step_log.jsonl
configs/looped/A_loop_hq.yml:117:save_full_state: true
configs/looped/B_loop.yml:5:suffix: ''
configs/looped/B_loop.yml:53:use_ema: True
configs/looped/B_loop.yml:94:resume_ckpt: ~
configs/looped/B_loop.yml:115:step_log: step_log.jsonl
configs/looped/B_loop.yml:116:save_full_state: true
configs/looped/A_loop_rms_lr3.yml:5:suffix: ''
configs/looped/A_loop_rms_lr3.yml:53:use_ema: True
configs/looped/A_loop_rms_lr3.yml:94:resume_ckpt: ~
configs/looped/A_loop_rms_lr3.yml:117:step_log: step_log.jsonl
configs/looped/A_loop_rms_lr3.yml:118:save_full_state: true
configs/looped/A_loop_rms_bp2.yml:5:suffix: ''
configs/looped/A_loop_rms_bp2.yml:53:use_ema: True
configs/looped/A_loop_rms_bp2.yml:94:resume_ckpt: ~
configs/looped/A_loop_rms_bp2.yml:117:step_log: step_log.jsonl
configs/looped/A_loop_rms_bp2.yml:118:save_full_state: true
configs/looped/A_loop_rms.yml:5:suffix: ''
configs/looped/A_loop_rms.yml:53:use_ema: True
configs/looped/A_loop_rms.yml:94:resume_ckpt: ~
configs/looped/A_loop_rms.yml:116:step_log: step_log.jsonl
configs/looped/A_loop_rms.yml:117:save_full_state: true
configs/looped/A_loop.yml:5:suffix: ''
configs/looped/A_loop.yml:53:use_ema: True
configs/looped/A_loop.yml:94:resume_ckpt: ~
configs/looped/A_loop.yml:115:step_log: step_log.jsonl
configs/looped/A_loop.yml:116:save_full_state: true
configs/looped/A_fb_rms_frozen.yml:5:suffix: ''
configs/looped/A_fb_rms_frozen.yml:53:use_ema: True
configs/looped/A_fb_rms_frozen.yml:94:resume_ckpt: ~
configs/looped/A_fb_rms_frozen.yml:118:step_log: step_log.jsonl
configs/looped/A_fb_rms_frozen.yml:119:save_full_state: true
configs/looped/B_c1.yml:5:suffix: ''
configs/looped/B_c1.yml:53:use_ema: True
configs/looped/B_c1.yml:94:resume_ckpt: ~
configs/looped/B_c1.yml:115:step_log: step_log.jsonl
configs/looped/B_c1.yml:116:save_full_state: true
configs/looped/A_fb_hq_frozen.yml:5:suffix: ''
configs/looped/A_fb_hq_frozen.yml:53:use_ema: True
configs/looped/A_fb_hq_frozen.yml:94:resume_ckpt: ~
configs/looped/A_fb_hq_frozen.yml:118:step_log: step_log.jsonl
configs/looped/A_fb_hq_frozen.yml:119:save_full_state: true

exec
/bin/bash -lc "rg -n -e \"add_argument\\('--ckpt\" -e 'add_argument\\(\"--ckpt' -e \"add_argument\\('--step\" -e 'add_argument\\(\"--step' -e \"add_argument\\('--weights\" -e \"def .*ckpt\" -e \"checkpoint-\" -e \"clean_weights\" -e \"default_tag\" -e \"tag =\" eval_looped.py looped_eval/*.py && nl -ba eval_looped.py | sed -n '1,260p' && nl -ba looped_eval/core.py | sed -n '1,220p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
looped_eval/pipeline.py:49:def resolve_checkpoint(ckpt, step=None, weights='ema'):
looped_eval/pipeline.py:53:    Run dir: <ckpt>/checkpoints/checkpoint-<step>/clean_weights/{ema_model|model}.safetensors, as
looped_eval/pipeline.py:54:    train_vosr_distill.py saves it (the older <ckpt>/checkpoint-<step>/ is also accepted), with
looped_eval/pipeline.py:65:        tag = f'{os.path.basename(ckpt)}_{weights}'
looped_eval/pipeline.py:67:        # the training script saves under <run>/checkpoints/checkpoint-XXXXXXXX/
looped_eval/pipeline.py:68:        cands = glob.glob(os.path.join(ckpt, 'checkpoints', 'checkpoint-*')) + glob.glob(os.path.join(ckpt, 'checkpoint-*'))
looped_eval/pipeline.py:71:        assert len(hits) == 1, f'expected one checkpoint-* dir for step {step} in {ckpt}, got {hits}'
looped_eval/pipeline.py:72:        path = os.path.join(hits[0], 'clean_weights', fname)
looped_eval/pipeline.py:75:        tag = f'{os.path.basename(os.path.dirname(ckpt))}_step{step}_{weights}'
eval_looped.py:210:    p.add_argument('--ckpt', required=True, help='released ckpt dir or a training run dir')
eval_looped.py:211:    p.add_argument('--step', type=int, default=None, help='checkpoint step (run dirs only)')
eval_looped.py:212:    p.add_argument('--weights', choices=['ema', 'raw'], default='ema')
eval_looped.py:349:    weight_path, args_json, tag = resolve_checkpoint(a.ckpt, a.step, a.weights)
eval_looped.py:350:    tag = a.tag or tag
     1	"""Looped VOSR evaluation: fixed-noise inference + in-memory metrics, resumable per unit.
     2	
     3	A unit is (checkpoint tag, dataset, seed, n_steps, n_loops, colour fix). Each finished unit has
     4	  <out_dir>/<tag>/<dataset>/<unit>.jsonl         one row per image
     5	  <out_dir>/<tag>/<dataset>/<unit>.summary.json  means + cost + manifest (written last = done marker)
     6	Both are written atomically. A unit whose summary exists is skipped only if its manifest (weights
     7	SHA-256, args.json SHA-256, dataset pair-list fingerprint, every output-affecting option, batch
     8	size and save_images; see COMPARED) equals the current one; any mismatch is an error. Summaries without a manifest (written before manifests
     9	existed) are "legacy" and are skipped only with --accept_legacy. Metric and diagnostic values must
    10	be finite, otherwise the unit fails and nothing is written.
    11	
    12	Example (released student, RealSR + ScreenSR, locked colour fix, three seeds):
    13	  CUDA_VISIBLE_DEVICES=6 python eval_looped.py --ckpt preset/ckpts/VOSR_0.5B_os --datasets realsr screensr
    14	"""
    15	import argparse
    16	import hashlib
    17	import json
    18	import math
    19	import os
    20	import time
    21	
    22	import numpy as np
    23	import torch
    24	from PIL import Image
    25	
    26	from looped_eval.pipeline import Pipeline, resolve_checkpoint, to_uint8, color_fix, COLOR_FIXES, backbone_check
    27	from looped_eval.data import DATASETS, dataset_pairs
    28	from looped_eval.noise import batch_noise, __doc__ as NOISE_DOC
    29	from looped_eval.metrics import Metrics, EVERY_SEED, FIRST_SEED_ONLY
    30	from looped_eval.mech import per_image_records, pixel_records, flat_values, mean_structure
    31	from looped_eval.text_regions import ANNOTATIONS, instances_for, polygon_mask, token_coverage
    32	from looped_eval.ocr_tair import TAIR_DATASETS, expected_files, image_dir_fingerprint
    33	
    34	
    35	def unit_name(seed, n_steps, n_loops, cf, limit=None):
    36	    return f'seed{seed}_steps{n_steps}_loops{n_loops}_{cf}' + (f'_first{limit}' if limit else '')
    37	
    38	
    39	def atomic_write(path, text):
    40	    tmp = f'{path}.tmp{os.getpid()}'
    41	    with open(tmp, 'w') as f:
    42	        f.write(text)
    43	    os.replace(tmp, path)
    44	
    45	
    46	def file_sha256(path, _cache={}):
    47	    st = os.stat(path)
    48	    key = (os.path.abspath(path), st.st_size, st.st_mtime_ns)  # hash each file version once
    49	    if key not in _cache:
    50	        h = hashlib.sha256()
    51	        with open(path, 'rb') as f:
    52	            for chunk in iter(lambda: f.read(1 << 24), b''):
    53	                h.update(chunk)
    54	        _cache[key] = h.hexdigest()
    55	    return _cache[key]
    56	
    57	
    58	def pairs_fingerprint(pairs, scale):
    59	    return hashlib.sha256(json.dumps([scale, pairs]).encode()).hexdigest()
    60	
    61	
    62	MANIFEST_VERSION = 2
    63	# Compared before a finished unit is skipped. Content hashes, not paths, identify the checkpoint,
    64	# args.json and pair list (paths are recorded as realpaths for information only). batch_size is
    65	# compared because the summary's latency/peak memory depend on it; save_images because raising
    66	# it on a finished unit would otherwise silently save nothing.
    67	COMPARED = ['weights_sha256', 'args_json_sha256', 'dataset', 'pairs_sha256', 'n_images', 'scale',
    68	            'limit', 'seed', 'n_steps', 'n_loops', 'color_fix', 'metrics', 'diagnostics', 'noise',
    69	            'batch_size', 'save_images', 'pixel_diagnostics', 'annotations_sha256', 'export_images']
    70	# Value assumed for a compared key that an older manifest does not have.
    71	MANIFEST_DEFAULTS = {'pixel_diagnostics': 0, 'annotations_sha256': None, 'export_images': False}
    72	# 'diagnostics' in the manifest: False, or the version of the diagnostic record set. Version 1
    73	# (recorded as True) had rel_dh/rel_du only; version 2 added looped_eval.mech's records; version 3
    74	# splits the latent correction statistics into all/text/nontext. A unit of an older version asked
    75	# for again with --diagnostics fails loudly instead of being skipped.
    76	DIAGNOSTICS_VERSION = 3
    77	
    78	
    79	def unit_manifest(a, weight_path, args_json, dataset, pairs, scale, seed, n_steps, n_loops, cf):
    80	    """Everything that determines a unit's recorded numbers and outputs."""
    81	    return {
    82	        'manifest_version': MANIFEST_VERSION,
    83	        'weights': os.path.realpath(weight_path), 'weights_sha256': file_sha256(weight_path),
    84	        'args_json': os.path.realpath(args_json), 'args_json_sha256': file_sha256(args_json),
    85	        'dataset': dataset, 'pairs_sha256': pairs_fingerprint(pairs, scale), 'n_images': len(pairs),
    86	        'scale': scale, 'limit': a.limit, 'seed': seed, 'n_steps': n_steps, 'n_loops': n_loops,
    87	        'color_fix': cf, 'metrics': EVERY_SEED + (FIRST_SEED_ONLY if seed == a.nr_extra_seed else []),
    88	        'diagnostics': DIAGNOSTICS_VERSION if (a.diagnostics and n_loops > 1) else False,
    89	        'pixel_diagnostics': a.pixel_diagnostics if (a.diagnostics and n_loops > 1) else 0,
    90	        # text regions used by the diagnostics: corrected annotations must not be silently skipped
    91	        'annotations_sha256': (file_sha256(ANNOTATIONS[dataset]) if (a.diagnostics and n_loops > 1
    92	                                                                       and dataset in ANNOTATIONS) else None),
    93	        'noise': NOISE_DOC.strip(),
    94	        'batch_size': a.batch_size, 'save_images': a.save_images if seed == 0 else 0,
    95	        'export_images': bool(a.export_images and seed == 0),
    96	        'backbone_check': a.backbone_check,  # recorded, not compared (does not change outputs)
    97	    }
    98	
    99	
   100	def unit_done(out_base, name, manifest, accept_legacy=False):
   101	    """False if not finished; True if finished with this manifest; raises on any mismatch."""
   102	    path = os.path.join(out_base, name + '.summary.json')
   103	    if not os.path.isfile(path):
   104	        return False
   105	    with open(path) as f:
   106	        summary = json.load(f)
   107	    old = summary.get('manifest')
   108	    if old is None:
   109	        if not accept_legacy:
   110	            raise SystemExit(f'{path}: finished unit is legacy (no manifest); pass --accept_legacy '
   111	                             f'to skip it, or use another --tag/--out_dir')
   112	        print(f'skip legacy unit (no manifest): {path}')
   113	        return True
   114	    keys = COMPARED
   115	    if 'manifest_version' not in old:  # version 1 (2026-12-11 ~20:25-20:45): no batch/save keys
   116	        if not accept_legacy:
   117	            raise SystemExit(f'{path}: finished unit has a version-1 manifest (save_images not '
   118	                             f'recorded); pass --accept_legacy to skip it, or use another --tag/--out_dir')
   119	        old = dict(old, batch_size=summary.get('batch_size'))
   120	        keys = [k for k in COMPARED if k != 'save_images']
   121	        print(f'skip version-1 unit (--accept_legacy; save_images not compared): {path}')
   122	    diff = [k for k in keys if old.get(k, MANIFEST_DEFAULTS.get(k)) != manifest.get(k)]
   123	    if diff:
   124	        raise SystemExit(f'{path}: finished unit has a different manifest for {diff}; '
   125	                         f'use another --tag/--out_dir (nothing was skipped or overwritten)')
   126	    ex = summary.get('export')
   127	    if ex and not os.path.isdir(ex['dir']):  # died between the summary write and the rename
   128	        part = ex['dir'] + '.partial'
   129	        if not (os.path.isdir(part) and image_dir_fingerprint(part, sorted(os.listdir(part))) == ex['sha256']):
   130	            raise SystemExit(f'{path}: its export {ex["dir"]} is missing and no matching .partial exists')
   131	        finish_export(ex)
   132	        print(f'finished interrupted export: {ex["dir"]}')
   133	    return True
   134	
   135	
   136	def check_finite(name, values):
   137	    bad = [v for v in values if not math.isfinite(v)]
   138	    if bad:
   139	        raise ValueError(f'non-finite {name} values {bad[:5]}: unit not recorded')
   140	
   141	
   142	def diagnostic_records(pipe, a, dataset, batch, idx, diag, hq_u8):
   143	    """Per-image loop diagnostics (looped_eval.mech) for one batch (one sampling step): rel_dh/rel_du,
   144	    latent-space correction stats vs the GT latent and feedback/anchor ratio (both with text/non-text
   145	    splits on annotated datasets) and, for images with index < --pixel_diagnostics, pixel-space
   146	    correction stats."""
   147	    B = len(batch)
   148	    z_gt = pipe.encode_hq(hq_u8)
   149	    inst = instances_for(dataset, [p[0] for p in batch])
   150	    masks = [polygon_mask(i, hq_u8[0].shape[0]) for i in inst] if inst is not None else None
   151	    assert len(diag['z_hat']) == 1, 'diagnostics are defined for one sampling step only'
   152	    cov = lat_cov = None
   153	    if masks is not None:
   154	        grid = int(round(diag['rho'][0][0].shape[1] ** 0.5))
   155	        cov = np.stack([token_coverage(m, grid).ravel() for m in masks])
   156	        lat_cov = np.stack([token_coverage(m, z_gt.shape[-1]) for m in masks])  # (B, h, w) latent cells
   157	    recs = per_image_records(diag, z_gt, cov, lat_cov)
   158	    for k in range(B):
   159	        recs[k]['rel_dh'] = [s[k] for s in diag['rel_dh']]  # [n_steps][K-1]
   160	        recs[k]['rel_du'] = [s[k] for s in diag['rel_du']]
   161	    sel = [k for k in range(B) if idx[k] < a.pixel_diagnostics]
   162	    if sel:
   163	        gt = torch.from_numpy(np.stack([hq_u8[k] for k in sel])).permute(0, 3, 1, 2).double() / 255.0
   164	        tm = torch.from_numpy(np.stack([masks[k] for k in sel]))[:, None].double() if masks is not None else None
   165	        for z_hat in diag['z_hat']:  # per sampling step
   166	            dec = [(pipe.decode(zk[sel].to(pipe.device)) * 0.5 + 0.5).double().cpu() for zk in z_hat]
   167	            for j, px in zip(sel, pixel_records(dec, gt, tm)):
   168	                recs[j].setdefault('pixel', []).append(px)
   169	    check_finite('diagnostic', flat_values(recs))
   170	    return recs
   171	
   172	
   173	def start_export(out_base, name):
   174	    """Export directory for a unit's full image set, written as <name>_export.partial and renamed when
   175	    complete, so an interrupted export never looks finished."""
   176	    final = os.path.join(out_base, name + '_export')
   177	    if os.path.exists(final):
   178	        raise SystemExit(f'{final} exists but its unit is not finished; move it away first')
   179	    os.makedirs(final + '.partial', exist_ok=True)
   180	    return final + '.partial'
   181	
   182	
   183	def check_export(partial, dataset, stems):
   184	    """Checks the exported names against what the TAIR coco json lists (all of them for a full unit,
   185	    a subset with --limit) and returns the export record stored in the unit summary: final directory,
   186	    image count and content hash (looped_eval.ocr_tair.image_dir_fingerprint). The OCR runners verify
   187	    this hash before scoring."""
   188	    have = sorted(os.listdir(partial))
   189	    assert have == sorted(s + '.png' for s in stems), f'{partial}: unexpected export contents'
   190	    if dataset in TAIR_DATASETS:
   191	        expected = expected_files(dataset)
   192	        assert set(have) <= set(expected), f'{partial}: names not in the TAIR coco json'
   193	        assert len(stems) < len(expected) or have == expected, f'{partial}: export incomplete vs coco json'
   194	    return {'dir': partial[:-len('.partial')], 'n_images': len(have), 'sha256': image_dir_fingerprint(partial, have)}
   195	
   196	
   197	def finish_export(export):
   198	    """Renames <dir>.partial into place: done AFTER the unit summary (with the hash) is written. If the
   199	    process dies in between, the next run finishes the rename (see unit_done)."""
   200	    os.replace(export['dir'] + '.partial', export['dir'])
   201	    return export['dir']
   202	
   203	
   204	def mean(xs):
   205	    return float(np.mean(xs)) if len(xs) else None
   206	
   207	
   208	def parse():
   209	    p = argparse.ArgumentParser()
   210	    p.add_argument('--ckpt', required=True, help='released ckpt dir or a training run dir')
   211	    p.add_argument('--step', type=int, default=None, help='checkpoint step (run dirs only)')
   212	    p.add_argument('--weights', choices=['ema', 'raw'], default='ema')
   213	    p.add_argument('--tag', default=None, help='override the checkpoint tag used in output paths')
   214	    p.add_argument('--datasets', nargs='+', default=['realsr', 'screensr'], choices=sorted(DATASETS))
   215	    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
   216	    p.add_argument('--n_steps', nargs='+', type=int, default=[1])
   217	    p.add_argument('--n_loops', nargs='+', type=int, default=[1])
   218	    p.add_argument('--color_fix', nargs='+', default=['adain'], choices=COLOR_FIXES,
   219	                   help='adain is the locked protocol (plan 11.4, stage 0 item 1)')
   220	    p.add_argument('--out_dir', default='/mnt/sdf/hyunbin/LoopedVOSR/eval')
   221	    p.add_argument('--batch_size', type=int, default=8)
   222	    p.add_argument('--device', default='cuda')
   223	    p.add_argument('--save_images', type=int, default=16, help='save first N outputs per unit (seed 0 only)')
   224	    p.add_argument('--export_images', action='store_true',
   225	                   help='seed 0 only: write ALL outputs of each unit as PNG, named as the TAIR ground-truth coco '
   226	                        'json expects (<stem>.png), into <unit>_export/ (for looped_eval.ocr_tair)')
   227	    p.add_argument('--nr_extra_seed', type=int, default=None,
   228	                   help='NIQE and MANIQA are computed only for this seed; default: first of --seeds; '
   229	                        '-1: never; any other value must be in --seeds')
   230	    p.add_argument('--diagnostics', action='store_true',
   231	                   help='looped ckpts, n_loops > 1: per-pass change, latent correction stats vs the GT latent, '
   232	                        'feedback/anchor ratio (looped_eval.mech)')
   233	    p.add_argument('--pixel_diagnostics', type=int, default=0,
   234	                   help='with --diagnostics: decoded pixel-space correction stats for the first N images')
   235	    p.add_argument('--assert_same_backbone', default=None, metavar='CONTROL_CKPT',
   236	                   help='fail unless every non-feedback tensor equals this checkpoint\'s bit for bit')
   237	    p.add_argument('--backbone_step', type=int, default=None, help='step of --assert_same_backbone (run dirs)')
   238	    p.add_argument('--backbone_weights', choices=['ema', 'raw'], default='ema')
   239	    p.add_argument('--limit', type=int, default=None, help='first N images only (debug/cross-check)')
   240	    p.add_argument('--accept_legacy', action='store_true',
   241	                   help='skip finished units that have no manifest instead of failing')
   242	    a = p.parse_args()
   243	    a.backbone_check = None
   244	    if a.pixel_diagnostics and not a.diagnostics:
   245	        p.error('--pixel_diagnostics needs --diagnostics')
   246	    if a.diagnostics and any(n != 1 for n in a.n_steps):
   247	        # with r = t_next > 0 the model's output is not a clean-latent estimate, so the correction
   248	        # statistics against the GT would be mislabelled: diagnostics are one-step only
   249	        p.error('--diagnostics needs --n_steps 1')
   250	    if any(s < 0 for s in a.seeds):
   251	        p.error(f'--seeds must be >= 0, got {a.seeds}')
   252	    if a.nr_extra_seed is None:
   253	        a.nr_extra_seed = a.seeds[0]
   254	    elif a.nr_extra_seed != -1 and a.nr_extra_seed not in a.seeds:
   255	        p.error(f'--nr_extra_seed {a.nr_extra_seed} is not in --seeds {a.seeds}')
   256	    return a
   257	
   258	
   259	def run_config(pipe, metrics, a, tag, dataset, pairs, scale, seed, n_steps, n_loops, cfs, manifests):
   260	    out_base = os.path.join(a.out_dir, tag, dataset)
nl: looped_eval/core.py: No such file or directory

exec
/bin/bash -lc "nl -ba looped_eval/pipeline.py | sed -n '1,125p'; nl -ba eval_looped.py | sed -n '335,385p'; find /mnt/sdf/hyunbin/LoopedVOSR/runs -maxdepth 3 -type f -name args.json -printf '%p\\n' 2>/dev/null | head -20; find /mnt/sdf/hyunbin/LoopedVOSR/runs -maxdepth 4 -type d -name 'checkpoint-*' -printf '%p\\n' 2>/dev/null | sort | tail -30" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	"""Released one-step inference path (inference_vosr_onestep.py, non-tiled branch) with fixed noise.
     2	
     3	Mirrors the released script step by step:
     4	  PIL bicubic resize of the LQ image by `scale` -> to_tensor*2-1 -> encode_dispatch (posterior mode,
     5	  no VAE tiling) -> DINOv2 features (released get_venc_features) -> one-step flow sampling ->
     6	  decode_dispatch with the light decoder -> ToPILImage quantisation (truncating, x*255 -> uint8)
     7	  -> colour fix (released wavelet_color_fix / adain_color_fix).
     8	The only change is that the initial noise is supplied (looped_eval.noise) instead of
     9	torch.randn_like on the global CUDA generator.
    10	"""
    11	import argparse
    12	import glob
    13	import hashlib
    14	import inspect
    15	import json
    16	import os
    17	import sys
    18	
    19	import numpy as np
    20	import torch
    21	from PIL import Image
    22	from safetensors import safe_open
    23	from safetensors.torch import load_file
    24	from torchvision import transforms
    25	
    26	VOSR_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    27	CKPT_ROOT = os.path.join(VOSR_ROOT, 'preset', 'ckpts')
    28	TORCH_CACHE = os.path.join(CKPT_ROOT, 'torch_cache')
    29	if VOSR_ROOT not in sys.path:
    30	    sys.path.insert(0, VOSR_ROOT)
    31	
    32	import inference_vosr_onestep as ref  # noqa: E402  (released helpers; sets a cwd-relative hub dir)
    33	from models.lightningdit import LightningDiT  # noqa: E402
    34	from models.light_decoder import LightDecoder  # noqa: E402
    35	from tiled_vae import encode_dispatch, decode_dispatch  # noqa: E402
    36	from vosr import VOSR  # noqa: E402
    37	from looped_eval.mech import replay_passes, feedback_ratio  # noqa: E402
    38	
    39	# The released script calls torch.hub.set_dir('preset/ckpts/torch_cache') relative to its cwd
    40	# (VOSR/). Point it at the same directory absolutely so DINOv2 and pyiqa weights resolve there
    41	# from any cwd. pyiqa reads torch.hub.get_dir() at import, so import pyiqa after this module.
    42	torch.hub.set_dir(TORCH_CACHE)
    43	
    44	COLOR_FIXES = ('wavelet', 'adain', 'nofix')
    45	
    46	
    47	# ----------------------------------------------------------------------------- checkpoints
    48	
    49	def resolve_checkpoint(ckpt, step=None, weights='ema'):
    50	    """Return (weight_path, args_json_path, tag).
    51	
    52	    Released dir: <ckpt>/checkpoints/ema_model.safetensors (+ <ckpt>/args.json); `step` must be None.
    53	    Run dir: <ckpt>/checkpoints/checkpoint-<step>/clean_weights/{ema_model|model}.safetensors, as
    54	    train_vosr_distill.py saves it (the older <ckpt>/checkpoint-<step>/ is also accepted), with
    55	    <ckpt>/args.json. <step> is matched numerically (any zero padding).
    56	    Default tag: released '<dir>_<weights>'; run '<parent of ckpt>_step<step>_<weights>'. Two config
    57	    dirs under one run name would share a tag; eval_looped's unit manifest then fails loudly.
    58	    """
    59	    ckpt = os.path.abspath(ckpt)
    60	    fname = {'ema': 'ema_model.safetensors', 'raw': 'model.safetensors'}[weights]
    61	    args_json = os.path.join(ckpt, 'args.json')
    62	    assert os.path.isfile(args_json), f'missing {args_json}'
    63	    if step is None:
    64	        path = os.path.join(ckpt, 'checkpoints', fname)
    65	        tag = f'{os.path.basename(ckpt)}_{weights}'
    66	    else:
    67	        # the training script saves under <run>/checkpoints/checkpoint-XXXXXXXX/
    68	        cands = glob.glob(os.path.join(ckpt, 'checkpoints', 'checkpoint-*')) + glob.glob(os.path.join(ckpt, 'checkpoint-*'))
    69	        hits = [d for d in cands
    70	                if d.rsplit('-', 1)[-1].isdigit() and int(d.rsplit('-', 1)[-1]) == step]
    71	        assert len(hits) == 1, f'expected one checkpoint-* dir for step {step} in {ckpt}, got {hits}'
    72	        path = os.path.join(hits[0], 'clean_weights', fname)
    73	        # <ckpt> is the training script's auto-named config dir (ldit_distill_...), identical across
    74	        # runs; the run name is its parent (e.g. runs/A_loop_rms/ldit_.../ -> A_loop_rms).
    75	        tag = f'{os.path.basename(os.path.dirname(ckpt))}_step{step}_{weights}'
    76	    assert os.path.isfile(path), f'missing weights {path}'
    77	    return path, args_json, tag
    78	
    79	
    80	def load_run_args(args_json):
    81	    """args.json as a Namespace, with the released script's inference defaults filled in."""
    82	    with open(args_json) as f:
    83	        a = argparse.Namespace(**json.load(f))
    84	    if getattr(a, 'auxiliary_time_cond', None) is None:  # released onestep script default
    85	        a.auxiliary_time_cond = True
    86	    a.auxiliary_time_cond = bool(a.auxiliary_time_cond)
    87	    a.posterior_mode = True  # released CLI default (--posterior_mode, BooleanOptionalAction, True)
    88	    a.vae_tile_size = 0      # released default: full-image VAE
    89	    a.ae_path = os.path.join(VOSR_ROOT, getattr(a, 'ae_path', 'preset/ckpts/stable-diffusion-2-1-base'))
    90	    return a
    91	
    92	
    93	def model_kwargs(args, auxiliary_time_cond=None, **extra):
    94	    """LightningDiT constructor arguments exactly as the released scripts pass them."""
    95	    base = 4 if args.ae_type == 'sd2' else 16
    96	    return dict(
    97	        input_size=args.resolution // 8, patch_size=args.patch_size,
    98	        in_channels=2 * base, out_channels=base, hidden_size=args.dim, depth=args.depth,
    99	        num_heads=args.num_heads, mlp_ratio=args.mlp_ratio, z_dims=args.enc_dim,
   100	        encdim_ratio=args.encdim_ratio,
   101	        auxiliary_time_cond=args.auxiliary_time_cond if auxiliary_time_cond is None else auxiliary_time_cond,
   102	        use_qknorm=args.use_qknorm, use_swiglu=args.use_swiglu, use_rope=args.use_rope,
   103	        use_rmsnorm=args.use_rmsnorm, wo_shift=args.wo_shift,
   104	        num_fused_layers=len(args.layer_dinov2b_list), **extra)
   105	
   106	
   107	# args.json keys containing 'loop': those that change the model -> LightningDiT ctor argument,
   108	# and those that only affect training. Any other 'loop' key is an error (it may change the model).
   109	LOOP_CTOR_KEYS = {'loop': 'loop_fuse', 'loop_state_norm': 'loop_state_norm', 'loop_feedback': 'loop_feedback'}
   110	LOOP_TRAIN_ONLY_KEYS = {'loop_max_depth', 'loop_min_depth', 'loop_grad_passes', 'loop_fuse_lr_mult', 'inloop_eval'}
   111	# Feedback modules a looped checkpoint carries, by loop_feedback mode (models/lightningdit.py).
   112	FEEDBACK_PREFIXES = {'hidden': {'loop_fuse.'}, 'hq': {'loop_embed.'}, 'both': {'loop_fuse.', 'loop_embed.'}}
   113	
   114	
   115	def feedback_mode_from_keys(state_dict):
   116	    """'hidden' | 'hq' | 'both' from the feedback-module keys present, or None if un-looped."""
   117	    present = {p for p in ('loop_fuse.', 'loop_embed.') if any(k.startswith(p) for k in state_dict)}
   118	    for mode, prefixes in FEEDBACK_PREFIXES.items():
   119	        if present == prefixes:
   120	            return mode
   121	    return None
   122	
   123	
   124	def loop_kwargs(args, weight_mode):
   125	    """Loop-related LightningDiT kwargs from args.json, checked against the weights' feedback mode.
   335	        if export_dir:
   336	            summary['export'] = check_export(export_dir[cf], dataset, [p[0] for p in pairs])
   337	        atomic_write(os.path.join(out_base, names[cf] + '.jsonl'),
   338	                     ''.join(json.dumps(r, allow_nan=False) + '\n' for r in rows[cf]))
   339	        atomic_write(os.path.join(out_base, names[cf] + '.summary.json'),
   340	                     json.dumps(summary, indent=1, allow_nan=False))
   341	        if export_dir:
   342	            finish_export(summary['export'])  # last: a finished export always has its summary and hash
   343	        print(f'DONE {tag}/{dataset}/{names[cf]}: ' +
   344	              ' '.join(f'{m}={v:.4f}' for m, v in summary['metrics'].items()), flush=True)
   345	
   346	
   347	def main():
   348	    a = parse()
   349	    weight_path, args_json, tag = resolve_checkpoint(a.ckpt, a.step, a.weights)
   350	    tag = a.tag or tag
   351	    if a.assert_same_backbone:
   352	        control_path = resolve_checkpoint(a.assert_same_backbone, a.backbone_step, a.backbone_weights)[0]
   353	        a.backbone_check = backbone_check(weight_path, control_path)  # raises on any difference
   354	        print(f'backbone identical to {control_path}: {a.backbone_check["n_tensors"]} tensors')
   355	    pipe = None
   356	    metrics = None
   357	    for dataset in a.datasets:
   358	        pairs, scale = dataset_pairs(dataset)
   359	        if a.limit:
   360	            pairs = pairs[:a.limit]
   361	        out_base = os.path.join(a.out_dir, tag, dataset)
   362	        for seed in a.seeds:
   363	            for n_steps in a.n_steps:
   364	                for n_loops in a.n_loops:
   365	                    manifests = {cf: unit_manifest(a, weight_path, args_json, dataset, pairs, scale,
   366	                                                   seed, n_steps, n_loops, cf) for cf in a.color_fix}
   367	                    cfs = [cf for cf in a.color_fix
   368	                           if not unit_done(out_base, unit_name(seed, n_steps, n_loops, cf, a.limit),
   369	                                            manifests[cf], a.accept_legacy)]
   370	                    if not cfs:
   371	                        print(f'skip (done): {tag}/{dataset} seed{seed} steps{n_steps} loops{n_loops}')
   372	                        continue
   373	                    if pipe is None:
   374	                        pipe = Pipeline(weight_path, args_json, a.device)
   375	                        pipe.weight_path = weight_path
   376	                        if any(L > 1 for L in a.n_loops) and not pipe.model.is_looped:
   377	                            raise SystemExit(f'n_loops > 1 requested but {weight_path} has no loop '
   378	                                             f'feedback module (loop_fuse.*/loop_embed.*)')
   379	                        metrics = Metrics(EVERY_SEED + FIRST_SEED_ONLY, a.device)
   380	                    run_config(pipe, metrics, a, tag, dataset, pairs, scale, seed, n_steps, n_loops, cfs,
   381	                               manifests)
   382	
   383	
   384	if __name__ == '__main__':
   385	    main()
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_A_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/args.json
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_C_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/args.json
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms_tryrun_gradbug/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/args.json
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_A_loop/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/args.json
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_C_loop_mb2/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/args.json
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_C_loop_mb4_chunk2_variant_not_kept/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/args.json
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/args.json
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_A_loop_try1_oom_mb8/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/args.json
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_tryrun_gradbug/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/args.json
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_B_loop_nocompile/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/args.json
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_B_loop_try1_oom/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/args.json
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_A_loop_rms/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/args.json
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_resume_B_loop/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/args.json
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_B_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/args.json
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_B_loop/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/args.json
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/checkpoints/checkpoint-00001000
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/checkpoints/checkpoint-00001500
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_B_loop/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/checkpoints/checkpoint-00000020
/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_resume_B_loop/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/checkpoints/checkpoint-00000002

exec
/bin/bash -lc "../env/bin/python - <<'PY'
import inspect, safetensors.torch, safetensors, os
print(safetensors.__version__)
print(inspect.getsource(safetensors.torch.save_file))
print(inspect.getsource(safetensors.torch.save))
print(safetensors.__file__)
PY
ldd ../env/lib/python*/site-packages/safetensors/_safetensors_rust*.so 2>/dev/null || true
rg -n \"def save_file|serialize_file\" ../env/lib/python*/site-packages/safetensors -g '*.py'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 822ms:
Traceback (most recent call last):
  File "<stdin>", line 1, in <module>
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/safetensors/torch.py", line 6, in <module>
    import torch
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/__init__.py", line 2016, in <module>
    from torch import _VF as _VF, functional as functional  # usort: skip
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/functional.py", line 7, in <module>
    import torch.nn.functional as F
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/nn/__init__.py", line 8, in <module>
    from torch.nn.modules import *  # usort: skip # noqa: F403
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/nn/modules/__init__.py", line 1, in <module>
    from .module import Module  # usort: skip
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/nn/modules/module.py", line 29, in <module>
    from torch.utils._python_dispatch import is_traceable_wrapper_subclass
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/__init__.py", line 8, in <module>
    from torch.utils import (
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/data/__init__.py", line 1, in <module>
    from torch.utils.data.dataloader import (
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/data/dataloader.py", line 21, in <module>
    import torch.utils.data.graph_settings
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/data/graph_settings.py", line 8, in <module>
    from torch.utils.data.datapipes.iter.sharding import (
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/data/datapipes/__init__.py", line 1, in <module>
    from torch.utils.data.datapipes import dataframe as dataframe, iter as iter, map as map
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/data/datapipes/dataframe/__init__.py", line 1, in <module>
    from torch.utils.data.datapipes.dataframe.dataframes import (
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/data/datapipes/dataframe/dataframes.py", line 4, in <module>
    from torch.utils.data.datapipes._decorator import functional_datapipe
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/data/datapipes/_decorator.py", line 7, in <module>
    from torch.utils.data.datapipes.datapipe import IterDataPipe, MapDataPipe
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/data/datapipes/datapipe.py", line 16, in <module>
    dill = import_dill()
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/_import_utils.py", line 36, in import_dill
    import dill
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/dill/__init__.py", line 33, in <module>
    from .session import (
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/dill/session.py", line 36, in <module>
    TEMPDIR = pathlib.PurePath(tempfile.gettempdir())
  File "/usr/lib/python3.10/tempfile.py", line 454, in gettempdir
    return _os.fsdecode(_gettempdir())
  File "/usr/lib/python3.10/tempfile.py", line 447, in _gettempdir
    tempdir = _get_default_tempdir()
  File "/usr/lib/python3.10/tempfile.py", line 362, in _get_default_tempdir
    raise FileNotFoundError(_errno.ENOENT,
FileNotFoundError: [Errno 2] No usable temporary directory found in ['/mnt/sdf/hyunbin/LoopedVOSR/.tmp', '/tmp', '/var/tmp', '/usr/tmp', '/mnt/sde/hyunbin/LoopedVOSR/VOSR']
	linux-vdso.so.1 (0x00007fffa831e000)
	libgcc_s.so.1 => /lib/x86_64-linux-gnu/libgcc_s.so.1 (0x00007f499f5ad000)
	librt.so.1 => /lib/x86_64-linux-gnu/librt.so.1 (0x00007f499f5a8000)
	libpthread.so.0 => /lib/x86_64-linux-gnu/libpthread.so.0 (0x00007f499f5a3000)
	libdl.so.2 => /lib/x86_64-linux-gnu/libdl.so.2 (0x00007f499f59e000)
	libc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f499f375000)
	/lib64/ld-linux-x86-64.so.2 (0x00007f499f6a6000)
../env/lib/python3.10/site-packages/safetensors/torch.py:8:from safetensors import deserialize, safe_open, serialize, serialize_file
../env/lib/python3.10/site-packages/safetensors/torch.py:255:def save_file(
../env/lib/python3.10/site-packages/safetensors/torch.py:286:    serialize_file(_flatten(tensors), filename, metadata=metadata)
../env/lib/python3.10/site-packages/safetensors/numpy.py:7:from safetensors import deserialize, safe_open, serialize, serialize_file
../env/lib/python3.10/site-packages/safetensors/numpy.py:47:def save_file(
../env/lib/python3.10/site-packages/safetensors/numpy.py:77:    serialize_file(flattened, filename, metadata=metadata)
../env/lib/python3.10/site-packages/safetensors/paddle.py:39:def save_file(
../env/lib/python3.10/site-packages/safetensors/mlx.py:39:def save_file(
../env/lib/python3.10/site-packages/safetensors/flax.py:40:def save_file(
../env/lib/python3.10/site-packages/safetensors/__init__.py:8:    serialize_file,
../env/lib/python3.10/site-packages/safetensors/tensorflow.py:39:def save_file(

exec
/bin/bash -lc "sed -n '880,1020p' train_vosr_distill.py | nl -ba -v880; sed -n '1020,1155p' train_vosr_distill.py | nl -ba -v1020; rg -n \"global_step|break\" train_vosr_distill.py | tail -80" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
   880	        logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
   881	        logger.info(f"  Total optimization steps = {args.max_train_steps}")
   882	        logger.info(f"  Number of processes (GPUs) = {accelerator.num_processes}")
   883	        logger.info(f"  Number of nodes = {accelerator.num_processes // 8 if accelerator.num_processes >= 8 else 1} (assuming 8 GPUs per node)")
   884	        logger.info(f"  Distributed type = {accelerator.distributed_type}")
   885	        logger.info(f"  ⚠️ DDP uses all-reduce for gradient synchronization")
   886	        logger.info(f"  ⚠️ If communication bandwidth is high, communication time can be hidden by computation")
   887	        logger.info(f" EXP = {args.exp_name}")
   888	    # Training variables
   889	    # global_step = 0
   890	    losses = 0.0
   891	    mse_losses = 0.0
   892	
   893	    # initial_global_step = 0
   894	    initial_global_step = global_step 
   895	
   896	    # Training loop
   897	    progress_bar = tqdm(
   898	        range(0, args.max_train_steps),
   899	        initial=initial_global_step,
   900	        desc="Steps",
   901	        # Only show the progress bar once on each machine.
   902	        disable=not accelerator.is_local_main_process,
   903	    )
   904	    progress_bar.set_description("Training")
   905	    epoch = 0
   906	    unwrapped_model_ae = accelerator.unwrap_model(model_ae)
   907	    
   908	    
   909	    unwrapped_venc = accelerator.unwrap_model(venc)
   910	    if args.ae_type == "qwen":
   911	        latents_mean = (
   912	            torch.tensor(unwrapped_model_ae.config.latents_mean)
   913	            .view(1, unwrapped_model_ae.config.z_dim, 1, 1)
   914	            .to(unwrapped_model_ae.device, unwrapped_model_ae.dtype)
   915	        )
   916	        latents_std = 1.0 / torch.tensor(unwrapped_model_ae.config.latents_std).view(1, unwrapped_model_ae.config.z_dim, 1, 1).to(
   917	            unwrapped_model_ae.device, unwrapped_model_ae.dtype
   918	        )
   919	
   920	    gc.disable()
   921	    step_terms, step_t0 = [], time.time()
   922	    
   923	    while global_step < args.max_train_steps:
   924	        epoch += 1
   925	        
   926	        if epoch > 1:
   927	            gc.collect()
   928	            torch.cuda.empty_cache()
   929	            
   930	        for batch in train_dataloader:
   931	
   932	            hq = batch["hq"].to(accelerator.device, non_blocking=True)
   933	            with torch.no_grad():
   934	                _, lq = degradation.degrade_process(hq, resize_bak=True)
   935	                hq, lq = hq*2-1, lq*2-1
   936	
   937	            with torch.no_grad():
   938	                with accelerator.autocast():
   939	                    raw_image = (0.5*lq + 0.5)*255 
   940	                    raw_image_ = preprocess_raw_image(raw_image, args)
   941	                    features, x_norm = unwrapped_venc.forward_with_features(raw_image_)
   942	                    z = [v for k, v in features.items() if k.startswith('layer_')]
   943	                    z[-1] = x_norm
   944	                    z = [z[i] for i in args.layer_dinov2b_list]
   945	                    
   946	            with accelerator.accumulate(model):
   947	                if global_step >= args.max_train_steps:
   948	                    break
   949	                    
   950	                hq_pix = hq  # ground-truth pixels in [-1, 1] (loss sets A/C)
   951	                n_loops = sample_n_loops(args.seed or 0, global_step, args.loop_max_depth, args.loop_min_depth) if args.loop else 1
   952	                with torch.no_grad():
   953	                    combined = torch.cat([lq, hq], dim=0)
   954	                    if args.ae_type == 'qwen':
   955	                        combined_latent = (unwrapped_model_ae.encode(combined).latent_dist.sample() - latents_mean) * latents_std
   956	                    elif args.ae_type == 'sd2':
   957	                        combined_latent = unwrapped_model_ae.encode(combined.to(unwrapped_model_ae.dtype)).latent_dist.sample() * unwrapped_model_ae.config.scaling_factor
   958	                    lq, hq = combined_latent.chunk(2, dim=0)
   959	                
   960	                terms = {}
   961	                with accelerator.autocast():
   962	                    if args.loss_set == 'A':
   963	                        loss, terms = vosr.loss_recon_onestep(model, lq, z, hq_pix, decode_fn, lpips_loss_fn, n_loops=n_loops)
   964	                        loss_backward = loss
   965	                    elif args.loss_set == 'C':
   966	                        assert args.distill_type == 'rcgm'
   967	                        loss, loss_backward, terms = vosr.loss_set_c(model, lq, hq, z, model_tea, hq_pix, decode_fn, lpips_loss_fn,
   968	                                                                     n_loops=n_loops, lambda_recon=args.lambda_recon)
   969	                    elif args.distill_type == 'shortcut':
   970	                        assert not args.loop, "looping is implemented for the rcgm loss only"
   971	                        loss, loss_backward = vosr.loss_fm_distill_shortcut_improved(model, lq, hq, z, model_tea=model_tea)
   972	                    elif args.distill_type == 'rcgm':
   973	                        loss, loss_backward, terms = vosr.loss_fm_distill_rcgm_improved(model, lq, hq, z, model_tea=model_tea,
   974	                                                                                         n_loops=n_loops, return_terms=True)
   975	                    else:
   976	                        raise ValueError(f"Invalid distill type: {args.distill_type}")
   977	                if args.step_log:
   978	                    step_terms.append({"loss": loss.detach(), **terms})
   979	
   980	                # Backward and optimize
   981	                accelerator.backward(loss_backward)
   982	                
   983	                if accelerator.sync_gradients and args.max_grad_norm > 0:
   984	                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
   985	                
   986	                optimizer.step()
   987	                optimizer.zero_grad(set_to_none=True)
   988	
   989	                if accelerator.sync_gradients:
   990	                    update_ema(ema, accelerator.unwrap_model(model), args.ema_decay)
   991	                    # update_ema(ema, model)
   992	                
   993	            # Checks if the accelerator has performed an optimization step behind the scenes
   994	            if accelerator.sync_gradients:
   995	                lr_scheduler.step()              
   996	                progress_bar.update(1)
   997	                if args.step_log:  # every rank joins the reduction; the main process writes
   998	                    terms_mean = step_log_terms(step_terms, lambda t: accelerator.reduce(t, reduction="mean"))
   999	                if args.step_log and accelerator.is_main_process:
  1000	                    rec = {"step": global_step, "n_loops": n_loops, **terms_mean}
  1001	                    now = time.time()
  1002	                    rec["sec_per_step"] = now - step_t0
  1003	                    rec["max_mem_alloc_gb"] = torch.cuda.max_memory_allocated() / 2**30
  1004	                    with open(args.step_log, "a") as f:
  1005	                        f.write(json.dumps(rec) + "\n")
  1006	                    step_t0 = now
  1007	                step_terms = []
  1008	                global_step += 1
  1009	                if global_step % args.checkpointing_steps == 0 and global_step > 0:
  1010	                    accelerator.wait_for_everyone()
  1011	                    gc.collect()
  1012	                    torch.cuda.empty_cache()
  1013	                    ckpt_dir = f"{checkpoint_dir}/checkpoint-{global_step:08d}"
  1014	                    
  1015	                    if args.save_full_state:
  1016	                        accelerator.save_state(ckpt_dir)
  1017	                    
  1018	                    if accelerator.is_main_process:
  1019	                        import threading
  1020	                        
  1020	                        
  1021	                        unwrapped_model = accelerator.unwrap_model(model)
  1022	                        model_state_cpu = {k: v.cpu().clone() for k, v in unwrapped_model.state_dict().items()}
  1023	                        ema_state_cpu = {k: v.cpu().clone() for k, v in ema.state_dict().items()} if args.use_ema else None
  1024	                        
  1025	                        def save_clean_weights(model_state, ema_state, save_dir):
  1026	                            os.makedirs(save_dir, exist_ok=True)
  1027	                            clean_model_dir = f"{save_dir}/clean_weights"
  1028	                            os.makedirs(clean_model_dir, exist_ok=True)
  1029	                            
  1030	                            save_file(model_state, f"{clean_model_dir}/model.safetensors")
  1031	                            if ema_state is not None:
  1032	                                save_file(ema_state, f"{clean_model_dir}/ema_model.safetensors")
  1033	                        
  1034	                        save_thread = threading.Thread(
  1035	                            target=save_clean_weights, 
  1036	                            args=(model_state_cpu, ema_state_cpu, ckpt_dir),
  1037	                            daemon=False  # avoid thread killed mid-write on process exit
  1038	                        )
  1039	                        save_thread.start()
  1040	                        
  1041	                    accelerator.wait_for_everyone()
  1042	                    torch.cuda.empty_cache()
  1043	                if args.inloop_eval and global_step % args.inference_steps == 1 and global_step > 0:
  1044	                    if accelerator.is_main_process:   
  1045	                        model.eval()
  1046	                        lq_dir   = Path(args.test_lq_dir)
  1047	                        gt_dir   = Path(args.test_gt_dir)
  1048	
  1049	                        sr_dir   = Path(args.output_dir, "sr", f"{global_step:08d}")
  1050	                        sr_dir.mkdir(parents=True, exist_ok=True)
  1051	
  1052	
  1053	                        lpips_sum, musiq_sum, n_img = 0.0, 0.0, 0
  1054	
  1055	                        with torch.no_grad():
  1056	                            for lq_path in sorted(lq_dir.glob("*.png")):
  1057	                                name = lq_path.stem
  1058	                                gt_path = gt_dir / f"{name}.png"
  1059	                                if not gt_path.exists():
  1060	                                    continue
  1061	
  1062	                                # lq_img = Image.open(lq_path).convert("RGB")
  1063	                                with Image.open(lq_path) as img:
  1064	                                    lq_img = img.convert("RGB")
  1065	                                if hasattr(args, 'test_upscale') and args.test_upscale > 1:
  1066	                                    w, h = lq_img.size
  1067	                                    lq_img = lq_img.resize((w * args.test_upscale, h * args.test_upscale), Image.LANCZOS)
  1068	
  1069	                                lq = to_tensor(lq_img).unsqueeze(0).to(accelerator.device)  # 0-1
  1070	                                lq = lq * 2.0 - 1.0                                                         # -1-1
  1071	
  1072	
  1073	                                with Image.open(gt_path) as img:
  1074	                                    rgb_img = img.convert("RGB")
  1075	                                    gt_01 = to_tensor(rgb_img).unsqueeze(0).to(accelerator.device)
  1076	                                # gt_m11 = gt_01 * 2.0 - 1.0                                                             # -1-1
  1077	
  1078	                                with accelerator.autocast():
  1079	                                    raw_image = (0.5*lq + 0.5)*255 
  1080	                                    raw_image_ = preprocess_raw_image(raw_image, args)
  1081	                                    features, x_norm = unwrapped_venc.forward_with_features(raw_image_)
  1082	                                    z = [v for k, v in features.items() if k.startswith('layer_')]
  1083	                                    z[-1] = x_norm
  1084	                                    z = [z[i] for i in args.layer_dinov2b_list]
  1085	
  1086	
  1087	                                if args.ae_type == 'qwen':
  1088	                                    lq = (unwrapped_model_ae.encode(lq).latent_dist.sample() - latents_mean) * latents_std
  1089	                                    sr_m11 = vosr.sample_onestep(ema, lq, n_steps=args.infer_steps, venc_fea=z)
  1090	                                    sr_m11 = sr_m11 / latents_std + latents_mean
  1091	                                    sr_m11 = unwrapped_model_ae.decode(sr_m11, return_dict=False)[0].clamp(-1, 1)
  1092	                                elif args.ae_type == 'sd2':
  1093	                                    lq = unwrapped_model_ae.encode(lq).latent_dist.sample() * unwrapped_model_ae.config.scaling_factor
  1094	                                    sr_m11 = vosr.sample_onestep(ema, lq, n_steps=args.infer_steps, venc_fea=z)
  1095	                                    sr_m11 = sr_m11 / unwrapped_model_ae.config.scaling_factor
  1096	                                    sr_m11 = unwrapped_model_ae.decode(sr_m11, return_dict=False)[0].clamp(-1, 1)
  1097	                                    
  1098	                                sr_01 = (sr_m11 + 1.0) / 2.0
  1099	                                sr_01 = sr_01.clamp(0, 1)
  1100	                                to_pil(sr_01.squeeze(0).cpu()).save(sr_dir / f"{name}.png")
  1101	                                sr_01 = (sr_01 * 255).clamp(0, 255).byte()  # uint8 [0, 255]
  1102	                                sr_01 = sr_01.float() / 255.0      # float [0, 1]
  1103	                                
  1104	                                lpips_sum += iqa_lpips(gt_01, sr_01.clip(0, 1))
  1105	                                musiq_sum += iqa_musiq(sr_01.clip(0, 1))
  1106	                                n_img += 1
  1107	
  1108	                        if n_img:
  1109	                            lpips_avg = lpips_sum.float().item() / n_img
  1110	                            musiq_avg = musiq_sum.float().item() / n_img
  1111	
  1112	                        logger.info(
  1113	                            f"[Eval @ step {global_step}] "
  1114	                            f"LPIPS: {lpips_avg:.4f}  "
  1115	                            f"MUSIQ: {musiq_avg:.4f}"
  1116	                        )
  1117	
  1118	                        accelerator.log(
  1119	                            {
  1120	                                "eval/lpips": lpips_avg,
  1121	                                "eval/musiq": musiq_avg,
  1122	                            },
  1123	                            step=global_step
  1124	                        )
  1125	                        model.train()
  1126	                    ###############################################################################
  1127	                    # End of added eval block                                                        #
  1128	                    ###############################################################################
  1129	
  1130	            if global_step % 50 == 0:
  1131	                logs = {
  1132	                    "loss": loss.detach().item(), 
  1133	                    "lr": lr_scheduler.get_last_lr()[0], 
  1134	                    "v_loss": loss.item()
  1135	                }
  1136	                progress_bar.set_postfix(**logs)
  1137	                
  1138	            if accelerator.is_main_process and global_step % 250 == 0:
  1139	                logs = {
  1140	                    "loss": loss.detach().item(), 
  1141	                    "lr": lr_scheduler.get_last_lr()[0], 
  1142	                    "v_loss": loss.item()
  1143	                }
  1144	                accelerator.log(logs, step=global_step)
  1145	
  1146	    gc.enable()
  1147	    gc.collect()
  1148	    
  1149	    # one_logger_callback_utils.on_train_end()            
  1150	    accelerator.wait_for_everyone()
  1151	    accelerator.end_training()
  1152	    # one_logger_callback_utils.on_app_end() 
  1153	
  1154	
  1155	if __name__ == '__main__':
92:    walk up to find the checkpoint-XXXXXXXX directory and parse global_step.
93:    Returns: (ckpt_dir, global_step)  or  (None, 0).
114:    Returns: (resume_dir, global_step)
151:                global_step = int(latest_ckpt_name.split("-")[-1])
152:                print(f"Found latest checkpoint: {resume_path} (Step {global_step})")
153:                return resume_path, global_step
159:                        global_step = int(second_latest_ckpt_name.split("-")[-1])
160:                        print(f"Latest checkpoint failed ({str(e)}). Using second-latest: {resume_path} (Step {global_step})")
161:                        return resume_path, global_step
163:                        global_step = 0
164:                        print(f"Using second-latest checkpoint: {resume_path} (Step {global_step})")
165:                        return resume_path, global_step
168:                        global_step = int(latest_ckpt_name.split("-")[-1])
170:                        global_step = 0
171:                    print(f"Warning: latest checkpoint validation failed ({str(e)}), still using: {resume_path} (Step {global_step})")
172:                    return resume_path, global_step
202:    Prevents metadata like 'base_name' from breaking accelerate.
704:    global_step = 0
797:        global_step = current_step
830:        global_step = 0
834:        global_step = 0
889:    # global_step = 0
893:    # initial_global_step = 0
894:    initial_global_step = global_step 
899:        initial=initial_global_step,
923:    while global_step < args.max_train_steps:
947:                if global_step >= args.max_train_steps:
948:                    break
951:                n_loops = sample_n_loops(args.seed or 0, global_step, args.loop_max_depth, args.loop_min_depth) if args.loop else 1
1000:                    rec = {"step": global_step, "n_loops": n_loops, **terms_mean}
1008:                global_step += 1
1009:                if global_step % args.checkpointing_steps == 0 and global_step > 0:
1013:                    ckpt_dir = f"{checkpoint_dir}/checkpoint-{global_step:08d}"
1043:                if args.inloop_eval and global_step % args.inference_steps == 1 and global_step > 0:
1049:                        sr_dir   = Path(args.output_dir, "sr", f"{global_step:08d}")
1113:                            f"[Eval @ step {global_step}] "
1123:                            step=global_step
1130:            if global_step % 50 == 0:
1138:            if accelerator.is_main_process and global_step % 250 == 0:
1144:                accelerator.log(logs, step=global_step)

codex
Two concrete failure classes are emerging: the watcher can remain “healthy” while blind to `nvidia-smi`, and `wait_runs log N` uses a zero-based training record as though it were a completed-step count. I’m checking boundary races and whether the release-session behavior affects only torchrun or also independent per-card jobs.
exec
/bin/bash -lc 'for f in project/scripts/*.sh project/scripts/pilot/*.sh project/scripts/tests/*.sh; do bash -n "$f" || exit; done; echo BASH_N_OK; command -v shellcheck || true; ps --help all 2>/dev/null | rg -n "session|--sid|-s" | head -30; cat /proc/sys/kernel/pid_max; git log --oneline --decorate -5; git show --stat --oneline d0efde2' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
BASH_N_OK
7: -a                   all with tty, except session leaders
9: -d                   all except session leaders
18: -g, --group <group>  session or effective group name
23: -s, --sid <session>  session id
29:    a comma-separated list e.g. '-u root,nobody' or
30:    a blank-separated list e.g. '-p 123 4567'
69:  k,    --sort        specify sort order as: [+|-]key[,[+|-]key[,...]]
4194304
d0efde2 (HEAD -> looped) Pilot scripts: GPU jobs require a live yield watcher; waiter no longer needs resume state and reports a dead watcher; pruner skips a latest checkpoint that is still open; ad-hoc GPU job wrapper
9a33fc5 Borrowed-GPU yield watcher, shared ours() definition, job marker
12a8ab4 Pruner: keep only clean_weights/ of 1000-step checkpoints older than the latest complete one
eb19e8d (origin/wip, origin/main) handoff: state at pickup, lipforcing's /mnt/sde cap, tracking schedule, disk budget
3349a22 Pilot wrapper scripts: GPU checks, launch, wait, tracking evaluation queue
d0efde2 Pilot scripts: GPU jobs require a live yield watcher; waiter no longer needs resume state and reports a dead watcher; pruner skips a latest checkpoint that is still open; ad-hoc GPU job wrapper
 project/scripts/pilot/env.sh          |  5 +++++
 project/scripts/pilot/gpu_checks.sh   |  1 +
 project/scripts/pilot/gpu_job.sh      | 17 +++++++++++++++++
 project/scripts/pilot/launch_train.sh |  1 +
 project/scripts/pilot/track_eval.sh   |  1 +
 project/scripts/pilot/track_wave.sh   |  1 +
 project/scripts/pilot/wait_runs.sh    | 18 +++++++++++-------
 project/scripts/prune_ckpts.sh        |  2 +-
 project/scripts/tests/test_yield.sh   |  6 ++++++
 9 files changed, 44 insertions(+), 8 deletions(-)

exec
/bin/bash -lc "rg -n \"prune_ckpts|yield_watch|release_gpus|wait_runs|launch_train|INF-\" project/reviews project/HANDOFF.md -g '*.md' -g '*.txt' | head -300" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
project/HANDOFF.md:15:- **Pilot wrapper scripts** in `project/scripts/pilot/` (`env.sh`, `gpu_checks.sh`, `launch_train.sh`, `track_eval.sh`, `track_wave.sh`, `wait_runs.sh`). They only call the reviewed commands below with the options written here; they were not sent to Codex. After each launch, compare the run's `args.json` with its config.
project/HANDOFF.md:46:| Still running | `prune_ckpts.sh watch 120` (PID 3372497, CPU only): deletes a step-ending-in-500 checkpoint once the next 1000-step one is complete. Harmless; `kill 3372497` stops it; restart with `setsid nohup ./prune_ckpts.sh watch 120 >> logs/prune.log 2>&1 &` from `/mnt/sde/hyunbin/LoopedVOSR` |
project/HANDOFF.md:48:The old paths `/mnt/sde/hyunbin/LoopedVOSR/{plan.md,reviews,release_gpus.sh,prune_ckpts.sh}` are symlinks into `VOSR/project/`.
project/HANDOFF.md:52:1. **`lipforcing` has full priority on GPUs and storage, always.** It is another Claude session of the same user (`ListAgents`, then `SendMessage` to `lipforcing`). Before any GPU launch: confirm the cards are empty, tell it which cards you take and for how long. When it asks for a card: `/mnt/sde/hyunbin/LoopedVOSR/release_gpus.sh <indices|all>`, check `nvidia-smi`, and reply with a one-line confirmation that those cards show no processes; it launches only after that. On first contact after this handoff, tell it this session's name, since it will address its all-clear to `looped_sr`.
project/HANDOFF.md:54:   **The GPUs are borrowed and our runs have no priority at all (user, 2026-12-12).** Preemption by another user of the machine is likely. When a process that is not ours appears on a card we hold: yield that card at once (kill our whole run on it, never their process) and do not restage the run. My reading, told to the user and not corrected: the preempted run is never relaunched, on that card or any other; its checkpoints so far are kept and evaluated; the taken card stays off-limits until its user leaves; the run's other cards return to the remaining queue. `project/scripts/yield_watch.sh` does the yielding automatically (polls every few seconds, logs to `/mnt/sdf/hyunbin/LoopedVOSR/logs/yield_events.log`) and **must be running before any GPU job starts**; the pilot scripts refuse to start a GPU job without its fresh heartbeat. Start every GPU job through a pilot script (`launch_train.sh`, `track_eval.sh`, `track_wave.sh`, `gpu_checks.sh`, or `gpu_job.sh <gpu> <log> <command...>` for anything else, including the OCR runners), so that it carries the `LOOPEDVOSR_JOB=1` marker; an unmarked process of ours on a card would be taken for another user's. Tell the user when a run has been preempted.
project/HANDOFF.md:56:4. **Checkpoints:** save every 500 steps (`--set checkpointing_steps=500`). As a run progresses (user, 2026-12-12): only the latest complete checkpoint keeps its optimizer/resume state; older checkpoints that are not multiples of 1000 are deleted; older 1000-step ones keep only `clean_weights/`. `prune_ckpts.sh watch` does this and is pre-approved; no need to ask per run. Evaluate only 1000-step checkpoints.
project/HANDOFF.md:79:The wrappers in `project/scripts/pilot/` run the steps below: `gpu_checks.sh g g g g` (step 2, the four scripts in parallel), `launch_train.sh <config> <run> <cards> <port> [key=value ...]` (step 3), `wait_runs.sh <log|ckpt> <step> <runs...>` (one line when the runs reach a step, stall, or a foreign process appears on a GPU), `track_eval.sh` and `track_wave.sh <jobs-file> <gpus...>` (step 4).
project/HANDOFF.md:81:1. **Coordinate.** Confirm all cards are empty, message `lipforcing` (rule 1). Make sure `yield_watch.sh` and `prune_ckpts.sh watch` are running (table above).
project/reviews/gate2_feedback_r2_out.md:3914:-rwxrwxr-x   1 cvlab20 cvlab20  3042 Dec 11 20:56 prune_ckpts.sh
project/reviews/gate2_feedback_r2_out.md:3915:-rwxrwxr-x   1 cvlab20 cvlab20  3113 Dec 11 21:02 release_gpus.sh
project/reviews/gate2_feedback_r2_out.md:4373:- `prune_ckpts.sh watch` enforces this. It deletes by explicit file name and `rmdir`, never recursively, skips anything a running process has open, and leaves unexpected contents in place. Log: `logs/prune.log`.
project/reviews/gate2_eval_r1_out.md:6117:/mnt/sde/hyunbin/LoopedVOSR/release_gpus.sh:24:    case "$cmd" in *env/bin/python*|*torchrun*|*eval_looped.py*|*train_vosr_distill.py*|*stage0/*) return 0 ;; esac ;;
project/reviews/gate2_infra_r1_prompt.md:5:- `project/scripts/prune_ckpts.sh` (checkpoint cleaner)
project/reviews/gate2_infra_r1_prompt.md:6:- `project/scripts/ours.sh`, `project/scripts/release_gpus.sh`, `project/scripts/yield_watch.sh` (yielding GPUs)
project/reviews/gate2_infra_r1_prompt.md:7:- `project/scripts/pilot/env.sh`, `gpu_checks.sh`, `launch_train.sh`, `track_eval.sh`, `track_wave.sh`, `wait_runs.sh`, `gpu_job.sh` (wrappers around already reviewed Python commands)
project/reviews/gate2_infra_r1_prompt.md:16:**Borrowed GPUs (user ruling).** The machine is shared, all users run under one unix account, and our jobs have no priority. If a process that is not ours appears on a GPU that one of our jobs holds, our job on that card must be killed within seconds (the whole run, because a multi-GPU run dies as one), the other process must never be signalled, and the run is never restarted. Because a killed run is never restarted, a false alarm costs a run of several hours for good. `yield_watch.sh` runs detached for the whole pilot and does this; `wait_runs.sh` wakes the operator when it has happened. A process counts as ours by the rules in `ours.sh`; the pilot scripts that start GPU jobs export `LOOPEDVOSR_JOB=1`, which the OCR spotter subprocesses (other conda environments) inherit.
project/reviews/gate2_infra_r1_prompt.md:18:**Wrappers.** `launch_train.sh` starts one training run detached with `torchrun`, always with `checkpointing_steps=500`, with the output folder overridden when the run name differs from the config name, and with any further `key=value` overrides. `track_eval.sh` runs the fixed tracking evaluation of one checkpoint; `track_wave.sh` spreads a job list over cards; `wait_runs.sh` blocks until runs reach a step, stall, a yield happens, or the watcher dies.
project/reviews/gate2_infra_r1_prompt.md:25:2. **Yield watcher and release:** any way a process that is not ours on one of our cards is missed or acted on late; any way a process that is not ours is signalled; any way one of our own processes is classified as not ours, or a run is killed with no other user's process on its card; any way the kill leaves part of a multi-GPU run alive on the card. Check the session logic of `release_gpus.sh` against how `launch_train.sh` (setsid nohup torchrun), `gpu_checks.sh` and `track_wave.sh` start their processes.
project/reviews/gate2_infra_r1_prompt.md:26:3. **Wrappers:** any way `launch_train.sh` starts a run whose configuration differs from what its arguments say; any way `track_eval.sh` evaluates a different checkpoint, weights file or setting than its arguments say; any way `wait_runs.sh` reports REACHED too early, or never.
project/reviews/gate2_infra_r1_prompt.md:33:For each finding: an identifier (INF-01, ...), severity (blocker, major, minor), the file and lines, the sequence of events that triggers it, and the smallest fix. Say explicitly which of the four areas you checked and found sound.
project/reviews/gate2_feedback_r1_out.md:439:   315	- `prune_ckpts.sh watch` enforces this. It deletes by explicit file name and `rmdir`, never recursively, skips anything a running process has open, and leaves unexpected contents in place. Log: `logs/prune.log`.
project/reviews/gate2_infra_r1_out.md:17:- `project/scripts/prune_ckpts.sh` (checkpoint cleaner)
project/reviews/gate2_infra_r1_out.md:18:- `project/scripts/ours.sh`, `project/scripts/release_gpus.sh`, `project/scripts/yield_watch.sh` (yielding GPUs)
project/reviews/gate2_infra_r1_out.md:19:- `project/scripts/pilot/env.sh`, `gpu_checks.sh`, `launch_train.sh`, `track_eval.sh`, `track_wave.sh`, `wait_runs.sh`, `gpu_job.sh` (wrappers around already reviewed Python commands)
project/reviews/gate2_infra_r1_out.md:28:**Borrowed GPUs (user ruling).** The machine is shared, all users run under one unix account, and our jobs have no priority. If a process that is not ours appears on a GPU that one of our jobs holds, our job on that card must be killed within seconds (the whole run, because a multi-GPU run dies as one), the other process must never be signalled, and the run is never restarted. Because a killed run is never restarted, a false alarm costs a run of several hours for good. `yield_watch.sh` runs detached for the whole pilot and does this; `wait_runs.sh` wakes the operator when it has happened. A process counts as ours by the rules in `ours.sh`; the pilot scripts that start GPU jobs export `LOOPEDVOSR_JOB=1`, which the OCR spotter subprocesses (other conda environments) inherit.
project/reviews/gate2_infra_r1_out.md:30:**Wrappers.** `launch_train.sh` starts one training run detached with `torchrun`, always with `checkpointing_steps=500`, with the output folder overridden when the run name differs from the config name, and with any further `key=value` overrides. `track_eval.sh` runs the fixed tracking evaluation of one checkpoint; `track_wave.sh` spreads a job list over cards; `wait_runs.sh` blocks until runs reach a step, stall, a yield happens, or the watcher dies.
project/reviews/gate2_infra_r1_out.md:37:2. **Yield watcher and release:** any way a process that is not ours on one of our cards is missed or acted on late; any way a process that is not ours is signalled; any way one of our own processes is classified as not ours, or a run is killed with no other user's process on its card; any way the kill leaves part of a multi-GPU run alive on the card. Check the session logic of `release_gpus.sh` against how `launch_train.sh` (setsid nohup torchrun), `gpu_checks.sh` and `track_wave.sh` start their processes.
project/reviews/gate2_infra_r1_out.md:38:3. **Wrappers:** any way `launch_train.sh` starts a run whose configuration differs from what its arguments say; any way `track_eval.sh` evaluates a different checkpoint, weights file or setting than its arguments say; any way `wait_runs.sh` reports REACHED too early, or never.
project/reviews/gate2_infra_r1_out.md:45:For each finding: an identifier (INF-01, ...), severity (blocker, major, minor), the file and lines, the sequence of events that triggers it, and the smallest fix. Say explicitly which of the four areas you checked and found sound.
project/reviews/gate2_infra_r1_out.md:64: project/scripts/pilot/launch_train.sh    |  33 +++++++++
project/reviews/gate2_infra_r1_out.md:67: project/scripts/pilot/wait_runs.sh       |  56 ++++++++++++++++
project/reviews/gate2_infra_r1_out.md:68: project/scripts/prune_ckpts.sh           | 112 ++++++++++++++++++++++---------
project/reviews/gate2_infra_r1_out.md:69: project/scripts/release_gpus.sh          |  46 ++++++-------
project/reviews/gate2_infra_r1_out.md:73: project/scripts/yield_watch.sh           |  74 ++++++++++++++++++++
project/reviews/gate2_infra_r1_out.md:79:A	project/scripts/pilot/launch_train.sh
project/reviews/gate2_infra_r1_out.md:82:A	project/scripts/pilot/wait_runs.sh
project/reviews/gate2_infra_r1_out.md:83:M	project/scripts/prune_ckpts.sh
project/reviews/gate2_infra_r1_out.md:84:M	project/scripts/release_gpus.sh
project/reviews/gate2_infra_r1_out.md:88:A	project/scripts/yield_watch.sh
project/reviews/gate2_infra_r1_out.md:93:project/scripts/pilot/launch_train.sh
project/reviews/gate2_infra_r1_out.md:96:project/scripts/pilot/wait_runs.sh
project/reviews/gate2_infra_r1_out.md:97:project/scripts/prune_ckpts.sh
project/reviews/gate2_infra_r1_out.md:98:project/scripts/release_gpus.sh
project/reviews/gate2_infra_r1_out.md:102:project/scripts/yield_watch.sh
project/reviews/gate2_infra_r1_out.md:121:    15	- **Pilot wrapper scripts** in `project/scripts/pilot/` (`env.sh`, `gpu_checks.sh`, `launch_train.sh`, `track_eval.sh`, `track_wave.sh`, `wait_runs.sh`). They only call the reviewed commands below with the options written here; they were not sent to Codex. After each launch, compare the run's `args.json` with its config.
project/reviews/gate2_infra_r1_out.md:146:    40	| Still running | `prune_ckpts.sh watch 120` (PID 3372497, CPU only): deletes a step-ending-in-500 checkpoint once the next 1000-step one is complete. Harmless; `kill 3372497` stops it; restart with `setsid nohup ./prune_ckpts.sh watch 120 >> logs/prune.log 2>&1 &` from `/mnt/sde/hyunbin/LoopedVOSR` |
project/reviews/gate2_infra_r1_out.md:148:    42	The old paths `/mnt/sde/hyunbin/LoopedVOSR/{plan.md,reviews,release_gpus.sh,prune_ckpts.sh}` are symlinks into `VOSR/project/`.
project/reviews/gate2_infra_r1_out.md:152:    46	1. **`lipforcing` has full priority on GPUs and storage, always.** It is another Claude session of the same user (`ListAgents`, then `SendMessage` to `lipforcing`). Before any GPU launch: confirm the cards are empty, tell it which cards you take and for how long. When it asks for a card: `/mnt/sde/hyunbin/LoopedVOSR/release_gpus.sh <indices|all>`, check `nvidia-smi`, and reply with a one-line confirmation that those cards show no processes; it launches only after that. On first contact after this handoff, tell it this session's name, since it will address its all-clear to `looped_sr`.
project/reviews/gate2_infra_r1_out.md:178:    72	The wrappers in `project/scripts/pilot/` run the steps below: `gpu_checks.sh g g g g` (step 2, the four scripts in parallel), `launch_train.sh <config> <run> <cards> <port> [key=value ...]` (step 3), `wait_runs.sh <log|ckpt> <step> <runs...>` (one line when the runs reach a step, stall, or a foreign process appears on a GPU), `track_eval.sh` and `track_wave.sh <jobs-file> <gpus...>` (step 4).
project/reviews/gate2_infra_r1_out.md:231:+# Sourced by release_gpus.sh and yield_watch.sh: the one definition of "a LoopedVOSR process".
project/reviews/gate2_infra_r1_out.md:272:+require_watcher() {  # borrowed-GPU rule: a GPU job starts only while yield_watch.sh is alive
project/reviews/gate2_infra_r1_out.md:273:+  local hb=$LOGS/yield_watch.heartbeat
project/reviews/gate2_infra_r1_out.md:275:+  echo "yield_watch.sh is not running (no fresh $hb); start it before any GPU job"; exit 3
project/reviews/gate2_infra_r1_out.md:313:+# marked as ours for yield_watch.sh / release_gpus.sh, and only while the yield watcher is alive.
project/reviews/gate2_infra_r1_out.md:328:diff --git a/project/scripts/pilot/launch_train.sh b/project/scripts/pilot/launch_train.sh
project/reviews/gate2_infra_r1_out.md:332:+++ b/project/scripts/pilot/launch_train.sh
project/reviews/gate2_infra_r1_out.md:336:+# usage: launch_train.sh <config-name> <run-name> <cards, e.g. 0,1,2,3> <master_port> [key=value ...]
project/reviews/gate2_infra_r1_out.md:436:diff --git a/project/scripts/pilot/wait_runs.sh b/project/scripts/pilot/wait_runs.sh
project/reviews/gate2_infra_r1_out.md:440:+++ b/project/scripts/pilot/wait_runs.sh
project/reviews/gate2_infra_r1_out.md:444:+# usage: wait_runs.sh <log|ckpt> <step> <run-name> [<run-name> ...]
project/reviews/gate2_infra_r1_out.md:450:+#   YIELD_EVENT <newest YIELD line of $LOGS/yield_events.log>   (yield_watch.sh killed one of our jobs)
project/reviews/gate2_infra_r1_out.md:451:+#   WATCHER_DEAD   (yield_watch.sh's heartbeat is older than 90 seconds)
project/reviews/gate2_infra_r1_out.md:492:+  hb=$LOGS/yield_watch.heartbeat
project/reviews/gate2_infra_r1_out.md:494:+    echo "WATCHER_DEAD (no fresh $hb): restart yield_watch.sh"; exit 5
project/reviews/gate2_infra_r1_out.md:498:diff --git a/project/scripts/prune_ckpts.sh b/project/scripts/prune_ckpts.sh
project/reviews/gate2_infra_r1_out.md:500:--- a/project/scripts/prune_ckpts.sh
project/reviews/gate2_infra_r1_out.md:501:+++ b/project/scripts/prune_ckpts.sh
project/reviews/gate2_infra_r1_out.md:522: # usage: prune_ckpts.sh once          # one pass over all runs
project/reviews/gate2_infra_r1_out.md:523: #        prune_ckpts.sh watch [secs]  # repeat every [secs] (default 120)
project/reviews/gate2_infra_r1_out.md:524: #        DRY_RUN=1 prune_ckpts.sh once
project/reviews/gate2_infra_r1_out.md:650:diff --git a/project/scripts/release_gpus.sh b/project/scripts/release_gpus.sh
project/reviews/gate2_infra_r1_out.md:652:--- a/project/scripts/release_gpus.sh
project/reviews/gate2_infra_r1_out.md:653:+++ b/project/scripts/release_gpus.sh
project/reviews/gate2_infra_r1_out.md:661: # usage: release_gpus.sh all        # everything of ours, every card
project/reviews/gate2_infra_r1_out.md:662: #        release_gpus.sh 0 3        # only our processes that hold GPU 0 or GPU 3
project/reviews/gate2_infra_r1_out.md:663:+#        DRY_RUN=1 release_gpus.sh 3   # print the targets, signal nothing
project/reviews/gate2_infra_r1_out.md:765:+# CPU-only test of prune_ckpts.sh on fake run trees of tiny files under .tmp/prune_test_<pid>/.
project/reviews/gate2_infra_r1_out.md:770:+P=$(dirname "$(dirname "$(readlink -f "$0")")")/prune_ckpts.sh
project/reviews/gate2_infra_r1_out.md:865:+# CPU-only test of yield_watch.sh (+ release_gpus.sh, ours.sh) and of wait_runs.sh's YIELD_EVENT exit.
project/reviews/gate2_infra_r1_out.md:882:+watch_once() { LOGS_OVERRIDE=$T/logs_$1 "$S/yield_watch.sh" --once 1; }   # watch_once <case>
project/reviews/gate2_infra_r1_out.md:889:+    for f in yield_events.log yield_watch.log yield_watch.heartbeat; do rm -f -- "$T/logs_$c/$f"; done
project/reviews/gate2_infra_r1_out.md:938:+  'all_alive $ALL && [ "$(grep -c "nvidia-smi failed" "$T/logs_smi_fail/yield_watch.log")" = 1 ] && [ -e "$T/logs_smi_fail/yield_watch.heartbeat" ] && [ ! -s "$T/logs_smi_fail/yield_events.log" ]'
project/reviews/gate2_infra_r1_out.md:946:+touch "$T/logs_wait/yield_watch.heartbeat"   # wait_runs.sh needs a live watcher (fresh heartbeat)
project/reviews/gate2_infra_r1_out.md:948:+LOGS_OVERRIDE=$T/logs_wait timeout 60 "$S/pilot/wait_runs.sh" log 999999 no_such_run_yield_test > "$T/wr.out" 2>&1; rc=$?
project/reviews/gate2_infra_r1_out.md:950:+check "wait_runs.sh exits 4 with YIELD_EVENT when the yield log grows" \
project/reviews/gate2_infra_r1_out.md:953:+rm -f -- "$T/logs_wait/yield_watch.heartbeat"
project/reviews/gate2_infra_r1_out.md:954:+LOGS_OVERRIDE=$T/logs_wait timeout 60 "$S/pilot/wait_runs.sh" log 999999 no_such_run_yield_test > "$T/wr.out" 2>&1; rc=$?
project/reviews/gate2_infra_r1_out.md:955:+check "wait_runs.sh exits 5 with WATCHER_DEAD when the watcher's heartbeat is missing" \
project/reviews/gate2_infra_r1_out.md:960:diff --git a/project/scripts/yield_watch.sh b/project/scripts/yield_watch.sh
project/reviews/gate2_infra_r1_out.md:964:+++ b/project/scripts/yield_watch.sh
project/reviews/gate2_infra_r1_out.md:969:+# card is killed (release_gpus.sh <idx>: its whole session, since a multi-GPU run dies as one) and is
project/reviews/gate2_infra_r1_out.md:975:+# output of release_gpus.sh); the watcher's own messages to $LOGS/yield_watch.log; every poll
project/reviews/gate2_infra_r1_out.md:976:+# touches $LOGS/yield_watch.heartbeat.
project/reviews/gate2_infra_r1_out.md:978:+# usage: setsid nohup yield_watch.sh [poll-seconds, default 5] > /dev/null 2>&1 &   # forever
project/reviews/gate2_infra_r1_out.md:979:+#        yield_watch.sh --once [poll-seconds]   # one decision: two polls, poll-seconds apart
project/reviews/gate2_infra_r1_out.md:980:+#        DRY_RUN=1 yield_watch.sh ...           # log "DRY YIELD" lines, kill nothing
project/reviews/gate2_infra_r1_out.md:992:+say() { echo "[$(kst) KST] $*" >> "$LOGS/yield_watch.log"; }
project/reviews/gate2_infra_r1_out.md:1018:+  DRY_RUN=$DRY "$HERE/release_gpus.sh" "$idx" >> "$EV" 2>&1
project/reviews/gate2_infra_r1_out.md:1024:+  touch "$LOGS/yield_watch.heartbeat"
project/reviews/gate2_infra_r1_out.md:1044:/bin/bash -lc 'nl -ba project/scripts/prune_ckpts.sh && git show 6645601:project/scripts/prune_ckpts.sh | nl -ba' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_infra_r1_out.md:1059:    14	# usage: prune_ckpts.sh once          # one pass over all runs
project/reviews/gate2_infra_r1_out.md:1060:    15	#        prune_ckpts.sh watch [secs]  # repeat every [secs] (default 120)
project/reviews/gate2_infra_r1_out.md:1061:    16	#        DRY_RUN=1 prune_ckpts.sh once
project/reviews/gate2_infra_r1_out.md:1169:    10	# usage: prune_ckpts.sh once          # one pass over all runs
project/reviews/gate2_infra_r1_out.md:1170:    11	#        prune_ckpts.sh watch [secs]  # repeat every [secs] (default 120)
project/reviews/gate2_infra_r1_out.md:1171:    12	#        DRY_RUN=1 prune_ckpts.sh once
project/reviews/gate2_infra_r1_out.md:1230:/bin/bash -lc 'nl -ba project/scripts/ours.sh && nl -ba project/scripts/release_gpus.sh && nl -ba project/scripts/yield_watch.sh' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_infra_r1_out.md:1232:     1	# Sourced by release_gpus.sh and yield_watch.sh: the one definition of "a LoopedVOSR process".
project/reviews/gate2_infra_r1_out.md:1256:     5	# usage: release_gpus.sh all        # everything of ours, every card
project/reviews/gate2_infra_r1_out.md:1257:     6	#        release_gpus.sh 0 3        # only our processes that hold GPU 0 or GPU 3
project/reviews/gate2_infra_r1_out.md:1258:     7	#        DRY_RUN=1 release_gpus.sh 3   # print the targets, signal nothing
project/reviews/gate2_infra_r1_out.md:1316:     4	# card is killed (release_gpus.sh <idx>: its whole session, since a multi-GPU run dies as one) and is
project/reviews/gate2_infra_r1_out.md:1322:    10	# output of release_gpus.sh); the watcher's own messages to $LOGS/yield_watch.log; every poll
project/reviews/gate2_infra_r1_out.md:1323:    11	# touches $LOGS/yield_watch.heartbeat.
project/reviews/gate2_infra_r1_out.md:1325:    13	# usage: setsid nohup yield_watch.sh [poll-seconds, default 5] > /dev/null 2>&1 &   # forever
project/reviews/gate2_infra_r1_out.md:1326:    14	#        yield_watch.sh --once [poll-seconds]   # one decision: two polls, poll-seconds apart
project/reviews/gate2_infra_r1_out.md:1327:    15	#        DRY_RUN=1 yield_watch.sh ...           # log "DRY YIELD" lines, kill nothing
project/reviews/gate2_infra_r1_out.md:1339:    27	say() { echo "[$(kst) KST] $*" >> "$LOGS/yield_watch.log"; }
project/reviews/gate2_infra_r1_out.md:1365:    53	  DRY_RUN=$DRY "$HERE/release_gpus.sh" "$idx" >> "$EV" 2>&1
project/reviews/gate2_infra_r1_out.md:1371:    59	  touch "$LOGS/yield_watch.heartbeat"
project/reviews/gate2_infra_r1_out.md:1404:     2	# CPU-only test of prune_ckpts.sh on fake run trees of tiny files under .tmp/prune_test_<pid>/.
project/reviews/gate2_infra_r1_out.md:1409:     7	P=$(dirname "$(dirname "$(readlink -f "$0")")")/prune_ckpts.sh
project/reviews/gate2_infra_r1_out.md:1499:     2	# CPU-only test of yield_watch.sh (+ release_gpus.sh, ours.sh) and of wait_runs.sh's YIELD_EVENT exit.
project/reviews/gate2_infra_r1_out.md:1516:    19	watch_once() { LOGS_OVERRIDE=$T/logs_$1 "$S/yield_watch.sh" --once 1; }   # watch_once <case>
project/reviews/gate2_infra_r1_out.md:1523:    26	    for f in yield_events.log yield_watch.log yield_watch.heartbeat; do rm -f -- "$T/logs_$c/$f"; done
project/reviews/gate2_infra_r1_out.md:1572:    75	  'all_alive $ALL && [ "$(grep -c "nvidia-smi failed" "$T/logs_smi_fail/yield_watch.log")" = 1 ] && [ -e "$T/logs_smi_fail/yield_watch.heartbeat" ] && [ ! -s "$T/logs_smi_fail/yield_events.log" ]'
project/reviews/gate2_infra_r1_out.md:1580:    83	touch "$T/logs_wait/yield_watch.heartbeat"   # wait_runs.sh needs a live watcher (fresh heartbeat)
project/reviews/gate2_infra_r1_out.md:1582:    85	LOGS_OVERRIDE=$T/logs_wait timeout 60 "$S/pilot/wait_runs.sh" log 999999 no_such_run_yield_test > "$T/wr.out" 2>&1; rc=$?
project/reviews/gate2_infra_r1_out.md:1584:    87	check "wait_runs.sh exits 4 with YIELD_EVENT when the yield log grows" \
project/reviews/gate2_infra_r1_out.md:1587:    90	rm -f -- "$T/logs_wait/yield_watch.heartbeat"
project/reviews/gate2_infra_r1_out.md:1588:    91	LOGS_OVERRIDE=$T/logs_wait timeout 60 "$S/pilot/wait_runs.sh" log 999999 no_such_run_yield_test > "$T/wr.out" 2>&1; rc=$?
project/reviews/gate2_infra_r1_out.md:1589:    92	check "wait_runs.sh exits 5 with WATCHER_DEAD when the watcher's heartbeat is missing" \
project/reviews/gate2_infra_r1_out.md:1614:    16	require_watcher() {  # borrowed-GPU rule: a GPU job starts only while yield_watch.sh is alive
project/reviews/gate2_infra_r1_out.md:1615:    17	  local hb=$LOGS/yield_watch.heartbeat
project/reviews/gate2_infra_r1_out.md:1617:    19	  echo "yield_watch.sh is not running (no fresh $hb); start it before any GPU job"; exit 3
project/reviews/gate2_infra_r1_out.md:1645:     3	# marked as ours for yield_watch.sh / release_gpus.sh, and only while the yield watcher is alive.
project/reviews/gate2_infra_r1_out.md:1660:FILE:project/scripts/pilot/launch_train.sh
project/reviews/gate2_infra_r1_out.md:1663:     3	# usage: launch_train.sh <config-name> <run-name> <cards, e.g. 0,1,2,3> <master_port> [key=value ...]
project/reviews/gate2_infra_r1_out.md:1753:FILE:project/scripts/pilot/wait_runs.sh
project/reviews/gate2_infra_r1_out.md:1756:     3	# usage: wait_runs.sh <log|ckpt> <step> <run-name> [<run-name> ...]
project/reviews/gate2_infra_r1_out.md:1762:     9	#   YIELD_EVENT <newest YIELD line of $LOGS/yield_events.log>   (yield_watch.sh killed one of our jobs)
project/reviews/gate2_infra_r1_out.md:1763:    10	#   WATCHER_DEAD   (yield_watch.sh's heartbeat is older than 90 seconds)
project/reviews/gate2_infra_r1_out.md:1804:    51	  hb=$LOGS/yield_watch.heartbeat
project/reviews/gate2_infra_r1_out.md:1806:    53	    echo "WATCHER_DEAD (no fresh $hb): restart yield_watch.sh"; exit 5
project/reviews/gate2_infra_r1_out.md:1812:/bin/bash -lc 'for f in project/scripts/pilot/gpu_checks.sh project/scripts/pilot/gpu_job.sh project/scripts/pilot/launch_train.sh project/scripts/pilot/track_eval.sh project/scripts/pilot/track_wave.sh project/scripts/pilot/wait_runs.sh; do echo FILE:$f; nl -ba "$f"; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
project/reviews/gate2_infra_r1_out.md:1840:     3	# marked as ours for yield_watch.sh / release_gpus.sh, and only while the yield watcher is alive.
project/reviews/gate2_infra_r1_out.md:1855:FILE:project/scripts/pilot/launch_train.sh
project/reviews/gate2_infra_r1_out.md:1858:     3	# usage: launch_train.sh <config-name> <run-name> <cards, e.g. 0,1,2,3> <master_port> [key=value ...]
project/reviews/gate2_infra_r1_out.md:1948:FILE:project/scripts/pilot/wait_runs.sh
project/reviews/gate2_infra_r1_out.md:1951:     3	# usage: wait_runs.sh <log|ckpt> <step> <run-name> [<run-name> ...]
project/reviews/gate2_infra_r1_out.md:1957:     9	#   YIELD_EVENT <newest YIELD line of $LOGS/yield_events.log>   (yield_watch.sh killed one of our jobs)
project/reviews/gate2_infra_r1_out.md:1958:    10	#   WATCHER_DEAD   (yield_watch.sh's heartbeat is older than 90 seconds)
project/reviews/gate2_infra_r1_out.md:1999:    51	  hb=$LOGS/yield_watch.heartbeat
project/reviews/gate2_infra_r1_out.md:2001:    53	    echo "WATCHER_DEAD (no fresh $hb): restart yield_watch.sh"; exit 5
project/reviews/gate2_infra_r1_out.md:4025:Two concrete failure classes are emerging: the watcher can remain “healthy” while blind to `nvidia-smi`, and `wait_runs log N` uses a zero-based training record as though it were a completed-step count. I’m checking boundary races and whether the release-session behavior affects only torchrun or also independent per-card jobs.
project/reviews/gate2_infra_r1_out.md:4047: project/scripts/pilot/launch_train.sh |  1 +
project/reviews/gate2_infra_r1_out.md:4050: project/scripts/pilot/wait_runs.sh    | 18 +++++++++++-------
project/reviews/gate2_infra_r1_out.md:4051: project/scripts/prune_ckpts.sh        |  2 +-
project/reviews/gate2_bptt_r1_out.md:102:**State when the GPUs went to lipforcing (21:10 KST):** nothing of ours on any GPU. Control `A_c1` stopped at step 1936 with checkpoints 1000 and 1500 (2-GPU layout, resumed twice). `prune_ckpts.sh watch` may still be running (CPU only, harmless).
project/reviews/gate2_bptt_r1_out.md:106:1. Confirm all eight cards are empty (`nvidia-smi`), then tell the `lipforcing` session which cards we take and for how long. It keeps full priority: on any release request run `release_gpus.sh <indices|all>` and confirm.
project/reviews/gate2_bptt_r1_out.md:124:- **Layout:** the repository root is the VOSR code tree. The plan, the review log and the server scripts live under `project/`; the old paths `/mnt/sde/hyunbin/LoopedVOSR/{plan.md,reviews,release_gpus.sh,prune_ckpts.sh}` are symlinks into it.
project/reviews/gate2_bptt_r2_out.md:3607:**State when the GPUs went to lipforcing (21:10 KST):** nothing of ours on any GPU. Control `A_c1` stopped at step 1936 with checkpoints 1000 and 1500 (2-GPU layout, resumed twice). `prune_ckpts.sh watch` may still be running (CPU only, harmless).
project/reviews/gate2_bptt_r2_out.md:3611:1. Confirm all eight cards are empty (`nvidia-smi`), then tell the `lipforcing` session which cards we take and for how long. It keeps full priority: on any release request run `release_gpus.sh <indices|all>` and confirm.
project/reviews/gate2_bptt_r2_out.md:3629:- **Layout:** the repository root is the VOSR code tree. The plan, the review log and the server scripts live under `project/`; the old paths `/mnt/sde/hyunbin/LoopedVOSR/{plan.md,reviews,release_gpus.sh,prune_ckpts.sh}` are symlinks into it.
project/reviews/gate2_ocr_r1_out.md:2459:   400	**State when the GPUs went to lipforcing (21:10 KST):** nothing of ours on any GPU. Control `A_c1` stopped at step 1936 with checkpoints 1000 and 1500 (2-GPU layout, resumed twice). `prune_ckpts.sh watch` may still be running (CPU only, harmless).
project/reviews/gate2_ocr_r1_out.md:2463:   404	1. Confirm all eight cards are empty (`nvidia-smi`), then tell the `lipforcing` session which cards we take and for how long. It keeps full priority: on any release request run `release_gpus.sh <indices|all>` and confirm.
project/reviews/gate2_ocr_r1_out.md:2481:   422	- **Layout:** the repository root is the VOSR code tree. The plan, the review log and the server scripts live under `project/`; the old paths `/mnt/sde/hyunbin/LoopedVOSR/{plan.md,reviews,release_gpus.sh,prune_ckpts.sh}` are symlinks into it.
project/reviews/gate2_ocr_r1_out.md:8975:project/scripts/release_gpus.sh:4:# Python environment (/mnt/sde/hyunbin/LoopedVOSR/env/bin/...), i.e. our own jobs.
project/reviews/gate2_diag_r1_out.md:1818:   315	- `prune_ckpts.sh watch` enforces this. It deletes by explicit file name and `rmdir`, never recursively, skips anything a running process has open, and leaves unexpected contents in place. Log: `logs/prune.log`.
project/reviews/gate2_diag_r1_out.md:3617:   422	- **Layout:** the repository root is the VOSR code tree. The plan, the review log and the server scripts live under `project/`; the old paths `/mnt/sde/hyunbin/LoopedVOSR/{plan.md,reviews,release_gpus.sh,prune_ckpts.sh}` are symlinks into it.
project/reviews/gate2_frozen_r1_out.md:11212:  3914	-rwxrwxr-x   1 cvlab20 cvlab20  3042 Dec 11 20:56 prune_ckpts.sh
project/reviews/gate2_frozen_r1_out.md:11213:  3915	-rwxrwxr-x   1 cvlab20 cvlab20  3113 Dec 11 21:02 release_gpus.sh
project/reviews/gate2_frozen_r1_out.md:11671:  4373	- `prune_ckpts.sh watch` enforces this. It deletes by explicit file name and `rmdir`, never recursively, skips anything a running process has open, and leaves unexpected contents in place. Log: `logs/prune.log`.
project/reviews/gate2_frozen_r1_out.md:13477:422-- **Layout:** the repository root is the VOSR code tree. The plan, the review log and the server scripts live under `project/`; the old paths `/mnt/sde/hyunbin/LoopedVOSR/{plan.md,reviews,release_gpus.sh,prune_ckpts.sh}` are symlinks into it.
project/reviews/gate2_frozen_r1_out.md:30860:   400	**State when the GPUs went to lipforcing (21:10 KST):** nothing of ours on any GPU. Control `A_c1` stopped at step 1936 with checkpoints 1000 and 1500 (2-GPU layout, resumed twice). `prune_ckpts.sh watch` may still be running (CPU only, harmless).
project/reviews/gate2_frozen_r1_out.md:30864:   404	1. Confirm all eight cards are empty (`nvidia-smi`), then tell the `lipforcing` session which cards we take and for how long. It keeps full priority: on any release request run `release_gpus.sh <indices|all>` and confirm.
project/reviews/gate2_frozen_r1_out.md:30882:   422	- **Layout:** the repository root is the VOSR code tree. The plan, the review log and the server scripts live under `project/`; the old paths `/mnt/sde/hyunbin/LoopedVOSR/{plan.md,reviews,release_gpus.sh,prune_ckpts.sh}` are symlinks into it.

exec
/bin/bash -lc "git status --short && git rev-parse HEAD && sed -n '44,62p' project/HANDOFF.md | nl -ba -v44 && git diff -- project/HANDOFF.md && stat -c '%y %s %n' project/HANDOFF.md project/reviews/gate2_infra_r1_out.md" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
 M project/HANDOFF.md
?? project/reviews/gate2_infra_r1_out.md
?? project/reviews/gate2_infra_r1_prompt.md
d0efde239d31e20bab20c797bb74926faa183c79
    44	| TAIR OCR setup (the user's, do not modify) | `/mnt/nvme1n1/hyunbin/TAIR_eval` (also reachable as `/mnt/dataset1/hyunbin/TAIR_eval` through a symlink created 2026-12-12); envs `TESTR_tair`, `abcnet_tair` |
    45	| Review prompts and outputs | `project/reviews/` |
    46	| Still running | `prune_ckpts.sh watch 120` (PID 3372497, CPU only): deletes a step-ending-in-500 checkpoint once the next 1000-step one is complete. Harmless; `kill 3372497` stops it; restart with `setsid nohup ./prune_ckpts.sh watch 120 >> logs/prune.log 2>&1 &` from `/mnt/sde/hyunbin/LoopedVOSR` |
    47	
    48	The old paths `/mnt/sde/hyunbin/LoopedVOSR/{plan.md,reviews,release_gpus.sh,prune_ckpts.sh}` are symlinks into `VOSR/project/`.
    49	
    50	### Standing rules (all from the user)
    51	
    52	1. **`lipforcing` has full priority on GPUs and storage, always.** It is another Claude session of the same user (`ListAgents`, then `SendMessage` to `lipforcing`). Before any GPU launch: confirm the cards are empty, tell it which cards you take and for how long. When it asks for a card: `/mnt/sde/hyunbin/LoopedVOSR/release_gpus.sh <indices|all>`, check `nvidia-smi`, and reply with a one-line confirmation that those cards show no processes; it launches only after that. On first contact after this handoff, tell it this session's name, since it will address its all-clear to `looped_sr`.
    53	2. **GPUs:** when lipforcing does not need them, use all eight, four cards per run (confirmed 2026-12-12). Give one run several GPUs to finish it faster in preference to many runs in parallel. Never put a job on a card that has someone else's process.
    54	   **The GPUs are borrowed and our runs have no priority at all (user, 2026-12-12).** Preemption by another user of the machine is likely. When a process that is not ours appears on a card we hold: yield that card at once (kill our whole run on it, never their process) and do not restage the run. My reading, told to the user and not corrected: the preempted run is never relaunched, on that card or any other; its checkpoints so far are kept and evaluated; the taken card stays off-limits until its user leaves; the run's other cards return to the remaining queue. `project/scripts/yield_watch.sh` does the yielding automatically (polls every few seconds, logs to `/mnt/sdf/hyunbin/LoopedVOSR/logs/yield_events.log`) and **must be running before any GPU job starts**; the pilot scripts refuse to start a GPU job without its fresh heartbeat. Start every GPU job through a pilot script (`launch_train.sh`, `track_eval.sh`, `track_wave.sh`, `gpu_checks.sh`, or `gpu_job.sh <gpu> <log> <command...>` for anything else, including the OCR runners), so that it carries the `LOOPEDVOSR_JOB=1` marker; an unmarked process of ours on a card would be taken for another user's. Tell the user when a run has been preempted.
    55	3. **Disk:** `/mnt/sde` is nearly full; keep LoopedVOSR there under 35 GB (now 21 GB) and write only code and small logs. All run outputs, checkpoints and evaluation outputs go to `/mnt/sdf/hyunbin/LoopedVOSR/`. The root disk, `/tmp` and home are 100% full: always export `TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp`, and keep caches under `/mnt/sde/hyunbin/LoopedVOSR`. Host RAM: stay under about 100 GB while lipforcing trains.
    56	4. **Checkpoints:** save every 500 steps (`--set checkpointing_steps=500`). As a run progresses (user, 2026-12-12): only the latest complete checkpoint keeps its optimizer/resume state; older checkpoints that are not multiples of 1000 are deleted; older 1000-step ones keep only `clean_weights/`. `prune_ckpts.sh watch` does this and is pre-approved; no need to ask per run. Evaluate only 1000-step checkpoints.
    57	5. **Deleting:** recursive `rm` is blocked by the user's settings. Delete by explicit file name and `rmdir`, after listing the targets, and ask first for anything not already covered by rule 4.
    58	6. **Git:** repo-local identity `paulcho98`; push through the SSH alias `github.com-paulcho`. The machine's global git identity and `gh` logins belong to other people: never use `gh`, and fetch public repos with `-c credential.helper= -c credential.https://github.com.helper=`. No attribution trailers. Commit each reviewed change as its own commit; `main` holds reviewed work, `wip` backs up everything.
    59	7. **Process (from `~/.claude` profile D):** this session (Fable) plans and arbitrates; nontrivial code goes to an Opus subagent; Codex reviews before the code runs. What worked here: one commit per piece, a review prompt file under `project/reviews/` naming that commit, dispatched with `setsid nohup env CODEX_HOME=/mnt/nvme1n1/hyunbin/codex_hb codex exec -m gpt-5.6-sol -c model_reasoning_effort="xhigh" -s read-only --skip-git-repo-check - < PROMPT > OUT 2>&1 &` from `/mnt/sde/hyunbin/LoopedVOSR`, plus a background waiter that greps OUT for a line starting with a verdict token unique to that round. Write prompt files with the file-writing tool, not a shell heredoc: a shell hook rejects commands whose text contains words such as "truncate". Treat findings as evidence: verify, fix real ones, rebut wrong ones. Do not spend rounds on hardening against tampering or files changing mid-run (user feedback).
    60	8. **Reporting:** the user asked for a report after the pilot, or earlier if a stop rule fires (plan 8, as amended in 11.4). Mark anything from an unreviewed or interrupted run as such.
    61	
    62	### Decisions already made by the user (do not re-ask)
diff --git a/project/HANDOFF.md b/project/HANDOFF.md
index 1e8f703..5715710 100644
--- a/project/HANDOFF.md
+++ b/project/HANDOFF.md
@@ -13,8 +13,14 @@ Found by the session that picked this up (2026-12-12 17:15–17:50 KST, CPU only
 - **CPU tests:** 471 passed (all five files).
 - **Lipforcing's cap after the all-clear: add nothing to `/mnt/sde`** (about 65 GiB will be free there). The pilot scripts therefore use `TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp`.
 - **Pilot wrapper scripts** in `project/scripts/pilot/` (`env.sh`, `gpu_checks.sh`, `launch_train.sh`, `track_eval.sh`, `track_wave.sh`, `wait_runs.sh`). They only call the reviewed commands below with the options written here; they were not sent to Codex. After each launch, compare the run's `args.json` with its config.
-- **Tracking evaluations cannot share a card with training:** set A at 4 images per card peaks at 40 GB of 48 GB. With two 4-card runs per wave no card is free, so the 1000-step tracking evaluations of a wave run in the gap after it, spread over all 8 cards (`track_wave.sh`). During a wave, watch the training loss by pass count in `step_log.jsonl`. Wave 4 runs `A_loop_rms_bp2` alone; its 4 free cards take the step-5000 evaluations. `A_loop_rms_lr3` runs only if cards would otherwise idle.
-- **Disk budget on `/mnt/sdf` (539 GB free):** one checkpoint is 12 GB (8.1 GB resume state, 3.9 GB clean weights), so a finished 5,000-step run holds 60 GB. Set A's seven runs need 420 GB; sets B and C another 240 GB, which does not fit. Asked the user (2026-12-12 17:50) whether the resume state of the 1000–4000 checkpoints of a finished run may be deleted once its step-5000 checkpoint is complete (27.6 GB per run instead of 60). **No answer yet; do not delete without one.**
+- **Tracking evaluations cannot share a card with training:** set A at 4 images per card peaks at 40 GB of 48 GB. With two 4-card runs per wave no card is free, so the 1000-step tracking evaluations of a wave run in the gap after it, spread over all 8 cards (`track_wave.sh`; job list for wave 1 at `/mnt/sdf/hyunbin/LoopedVOSR/logs/track/jobs_wave1.txt`). During a wave, watch the training loss by pass count in `step_log.jsonl`. Wave 4 runs `A_loop_rms_bp2` alone; its 4 free cards take the step-5000 evaluations. `A_loop_rms_lr3` runs only if cards would otherwise idle.
+- **Disk on `/mnt/sdf` (539 GB free):** one checkpoint is 12 GB (8.1 GB resume state, 3.9 GB clean weights). With the cleaning rule below a finished 5,000-step run holds about 28 GB, so all eleven pilot runs fit.
+
+User rulings of 2026-12-12, about 18:00 KST (also in the standing rules below):
+
+- **Layout confirmed: four cards per run, two runs at a time on all eight.** I had offered two cards per run with two cards left free; the user chose four.
+- **Borrowed GPUs:** our runs have no priority at all. If another user's process lands on a card we hold, yield at once and never restage the run.
+- **Checkpoint cleaning:** delete every optimizer/resume state except the latest as runs progress.
 
 ### What is established
 
@@ -44,9 +50,10 @@ The old paths `/mnt/sde/hyunbin/LoopedVOSR/{plan.md,reviews,release_gpus.sh,prun
 ### Standing rules (all from the user)
 
 1. **`lipforcing` has full priority on GPUs and storage, always.** It is another Claude session of the same user (`ListAgents`, then `SendMessage` to `lipforcing`). Before any GPU launch: confirm the cards are empty, tell it which cards you take and for how long. When it asks for a card: `/mnt/sde/hyunbin/LoopedVOSR/release_gpus.sh <indices|all>`, check `nvidia-smi`, and reply with a one-line confirmation that those cards show no processes; it launches only after that. On first contact after this handoff, tell it this session's name, since it will address its all-clear to `looped_sr`.
-2. **GPUs:** when lipforcing does not need them, use all eight. Give one run several GPUs to finish it faster in preference to many runs in parallel. Never put a job on a card that has someone else's process.
+2. **GPUs:** when lipforcing does not need them, use all eight, four cards per run (confirmed 2026-12-12). Give one run several GPUs to finish it faster in preference to many runs in parallel. Never put a job on a card that has someone else's process.
+   **The GPUs are borrowed and our runs have no priority at all (user, 2026-12-12).** Preemption by another user of the machine is likely. When a process that is not ours appears on a card we hold: yield that card at once (kill our whole run on it, never their process) and do not restage the run. My reading, told to the user and not corrected: the preempted run is never relaunched, on that card or any other; its checkpoints so far are kept and evaluated; the taken card stays off-limits until its user leaves; the run's other cards return to the remaining queue. `project/scripts/yield_watch.sh` does the yielding automatically (polls every few seconds, logs to `/mnt/sdf/hyunbin/LoopedVOSR/logs/yield_events.log`) and **must be running before any GPU job starts**; the pilot scripts refuse to start a GPU job without its fresh heartbeat. Start every GPU job through a pilot script (`launch_train.sh`, `track_eval.sh`, `track_wave.sh`, `gpu_checks.sh`, or `gpu_job.sh <gpu> <log> <command...>` for anything else, including the OCR runners), so that it carries the `LOOPEDVOSR_JOB=1` marker; an unmarked process of ours on a card would be taken for another user's. Tell the user when a run has been preempted.
 3. **Disk:** `/mnt/sde` is nearly full; keep LoopedVOSR there under 35 GB (now 21 GB) and write only code and small logs. All run outputs, checkpoints and evaluation outputs go to `/mnt/sdf/hyunbin/LoopedVOSR/`. The root disk, `/tmp` and home are 100% full: always export `TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp`, and keep caches under `/mnt/sde/hyunbin/LoopedVOSR`. Host RAM: stay under about 100 GB while lipforcing trains.
-4. **Checkpoints:** save every 500 steps (`--set checkpointing_steps=500`), keep only the 1000-step ones (the pruner does this). Evaluate only 1000-step checkpoints.
+4. **Checkpoints:** save every 500 steps (`--set checkpointing_steps=500`). As a run progresses (user, 2026-12-12): only the latest complete checkpoint keeps its optimizer/resume state; older checkpoints that are not multiples of 1000 are deleted; older 1000-step ones keep only `clean_weights/`. `prune_ckpts.sh watch` does this and is pre-approved; no need to ask per run. Evaluate only 1000-step checkpoints.
 5. **Deleting:** recursive `rm` is blocked by the user's settings. Delete by explicit file name and `rmdir`, after listing the targets, and ask first for anything not already covered by rule 4.
 6. **Git:** repo-local identity `paulcho98`; push through the SSH alias `github.com-paulcho`. The machine's global git identity and `gh` logins belong to other people: never use `gh`, and fetch public repos with `-c credential.helper= -c credential.https://github.com.helper=`. No attribution trailers. Commit each reviewed change as its own commit; `main` holds reviewed work, `wip` backs up everything.
 7. **Process (from `~/.claude` profile D):** this session (Fable) plans and arbitrates; nontrivial code goes to an Opus subagent; Codex reviews before the code runs. What worked here: one commit per piece, a review prompt file under `project/reviews/` naming that commit, dispatched with `setsid nohup env CODEX_HOME=/mnt/nvme1n1/hyunbin/codex_hb codex exec -m gpt-5.6-sol -c model_reasoning_effort="xhigh" -s read-only --skip-git-repo-check - < PROMPT > OUT 2>&1 &` from `/mnt/sde/hyunbin/LoopedVOSR`, plus a background waiter that greps OUT for a line starting with a verdict token unique to that round. Write prompt files with the file-writing tool, not a shell heredoc: a shell hook rejects commands whose text contains words such as "truncate". Treat findings as evidence: verify, fix real ones, rebut wrong ones. Do not spend rounds on hardening against tampering or files changing mid-run (user feedback).
@@ -71,7 +78,7 @@ PY=/mnt/sde/hyunbin/LoopedVOSR/env/bin
 
 The wrappers in `project/scripts/pilot/` run the steps below: `gpu_checks.sh g g g g` (step 2, the four scripts in parallel), `launch_train.sh <config> <run> <cards> <port> [key=value ...]` (step 3), `wait_runs.sh <log|ckpt> <step> <runs...>` (one line when the runs reach a step, stall, or a foreign process appears on a GPU), `track_eval.sh` and `track_wave.sh <jobs-file> <gpus...>` (step 4).
 
-1. **Coordinate.** Confirm all cards are empty, message `lipforcing` (rule 1).
+1. **Coordinate.** Confirm all cards are empty, message `lipforcing` (rule 1). Make sure `yield_watch.sh` and `prune_ckpts.sh watch` are running (table above).
 2. **GPU checks, one card, about 10 minutes. All must pass before any looped run.** None of these has ever run on a GPU.
    - `CUDA_VISIBLE_DEVICES=<g> $PY/python tests/gpu_feedback_grad_check.py` (gradient fix on CUDA with compile on; looped modes and the un-looped control; sets A, B, C)
    - `CUDA_VISIBLE_DEVICES=<g> $PY/python tests/gpu_zero_fuse_equiv.py` (zero-feedback equivalence in every mode)
2026-12-12 17:55:55.286223226 +0900 18281 project/HANDOFF.md
2026-12-12 18:00:13.175382365 +0900 304039 project/reviews/gate2_infra_r1_out.md

exec
/bin/bash -lc "if [ -f /mnt/sdf/hyunbin/LoopedVOSR/logs/track/jobs_wave1.txt ]; then nl -ba /mnt/sdf/hyunbin/LoopedVOSR/logs/track/jobs_wave1.txt; fi; find /mnt/sdf/hyunbin/LoopedVOSR/logs/track -maxdepth 1 -type f -printf '%f\\n' 2>/dev/null | sort | head -50; ps -eo pid,ppid,sid,stat,args | rg 'yield_watch|prune_ckpts' || true" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	# wave 1 tracking: looped jobs first (long), then the control
     2	A_loop_rms 5000 raw looped
     3	A_loop_rms 5000 ema looped
     4	A_loop_rms 4000 raw looped
     5	A_loop_rms 4000 ema looped
     6	A_loop_rms 3000 raw looped
     7	A_loop_rms 3000 ema looped
     8	A_loop_rms 2000 raw looped
     9	A_loop_rms 2000 ema looped
    10	A_loop_rms 1000 raw looped
    11	A_loop_rms 1000 ema looped
    12	A_c1_pilot 5000 raw control
    13	A_c1_pilot 5000 ema control
    14	A_c1_pilot 4000 raw control
    15	A_c1_pilot 4000 ema control
    16	A_c1_pilot 3000 raw control
    17	A_c1_pilot 3000 ema control
    18	A_c1_pilot 2000 raw control
    19	A_c1_pilot 2000 ema control
    20	A_c1_pilot 1000 raw control
    21	A_c1_pilot 1000 ema control
jobs_wave1.txt
      1       0       1 Ss   codex-linux-sandbox --sandbox-policy-cwd /mnt/sde/hyunbin/LoopedVOSR --command-cwd /mnt/sde/hyunbin/LoopedVOSR/VOSR --permission-profile {"type":"managed","file_system":{"type":"restricted","entries":[{"path":{"type":"special","value":{"kind":"root"}},"access":"read"}]},"network":"restricted"} --apply-seccomp-then-exec -- /bin/bash -lc if [ -f /mnt/sdf/hyunbin/LoopedVOSR/logs/track/jobs_wave1.txt ]; then nl -ba /mnt/sdf/hyunbin/LoopedVOSR/logs/track/jobs_wave1.txt; fi; find /mnt/sdf/hyunbin/LoopedVOSR/logs/track -maxdepth 1 -type f -printf '%f\n' 2>/dev/null | sort | head -50; ps -eo pid,ppid,sid,stat,args | rg 'yield_watch|prune_ckpts' || true
      2       1       1 S    /bin/bash -lc if [ -f /mnt/sdf/hyunbin/LoopedVOSR/logs/track/jobs_wave1.txt ]; then nl -ba /mnt/sdf/hyunbin/LoopedVOSR/logs/track/jobs_wave1.txt; fi; find /mnt/sdf/hyunbin/LoopedVOSR/logs/track -maxdepth 1 -type f -printf '%f\n' 2>/dev/null | sort | head -50; ps -eo pid,ppid,sid,stat,args | rg 'yield_watch|prune_ckpts' || true
     11       2       1 R    rg yield_watch|prune_ckpts

exec
/bin/bash -lc 'd=$(find /mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1 -type f -name step_log.jsonl -print -quit 2>/dev/null); if [ -n "$d" ]; then echo "$d"; head -2 "$d"; tail -3 "$d"; fi; find /mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1 -maxdepth 4 -type d -name '"'checkpoint-*' -printf '%f\\n' 2>/dev/null | sort; git show --format=fuller --no-patch d0efde2; git show 3349a22:project/scripts/pilot/wait_runs.sh | nl -ba | sed -n '1,80p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/ldit_distill_bs032_sd2f8c4_size512_ps2_psr1_d1024_b28_h16_uw1.0_cfgs0.5-r0.1-wc0.05-0.25_ts0e1_edr3_tduni_typetxt_distrcgm/step_log.jsonl
{"step": 0, "n_loops": 1, "loss": 0.815865159034729, "recon_mse": 0.035925157368183136, "recon_lpips": 0.38997000455856323, "sec_per_step": 42.46156620979309, "max_mem_alloc_gb": 36.23887634277344}
{"step": 1, "n_loops": 1, "loss": 0.8885139226913452, "recon_mse": 0.041051268577575684, "recon_lpips": 0.42373132705688477, "sec_per_step": 3.3123908042907715, "max_mem_alloc_gb": 39.87148475646973}
{"step": 1934, "n_loops": 1, "loss": 0.6073927879333496, "recon_mse": 0.02213107794523239, "recon_lpips": 0.2926308512687683, "sec_per_step": 3.7219066619873047, "max_mem_alloc_gb": 39.88876819610596}
{"step": 1935, "n_loops": 1, "loss": 0.6812540292739868, "recon_mse": 0.025306906551122665, "recon_lpips": 0.32797354459762573, "sec_per_step": 3.6374564170837402, "max_mem_alloc_gb": 39.88876819610596}
{"step": 1936, "n_loops": 1, "loss": 0.660652756690979, "recon_mse": 0.030357317999005318, "recon_lpips": 0.31514772772789, "sec_per_step": 3.631258726119995, "max_mem_alloc_gb": 39.88876819610596}
checkpoint-00001000
checkpoint-00001500
commit d0efde239d31e20bab20c797bb74926faa183c79
Author:     paulcho98 <paul.hyunbin@gmail.com>
AuthorDate: Sat Dec 12 17:54:42 2026 +0900
Commit:     paulcho98 <paul.hyunbin@gmail.com>
CommitDate: Sat Dec 12 17:54:42 2026 +0900

    Pilot scripts: GPU jobs require a live yield watcher; waiter no longer needs resume state and reports a dead watcher; pruner skips a latest checkpoint that is still open; ad-hoc GPU job wrapper
     1	#!/usr/bin/env bash
     2	# Block until the named runs reach a step, or something needs attention. Prints ONE line and exits.
     3	# usage: wait_runs.sh <log|ckpt> <step> <run-name> [<run-name> ...]
     4	#   log  N: every run's step_log.jsonl has reached step N
     5	#   ckpt N: every run's checkpoint-N is completely written (sizes stable)
     6	# Lines printed:
     7	#   REACHED <mode> <N>: <run>=<last step> ...
     8	#   STALLED <run> last_step=<n> (no step logged for 15 minutes; crash or hang)
     9	#   FOREIGN_GPU_PROCESS <pid> <cmd>   (a process that is not LoopedVOSR's holds GPU memory)
    10	set -u
    11	. "$(dirname "$(readlink -f "$0")")/env.sh"
    12	MODE=$1; N=$2; shift 2
    13	last_step() {  # last step in a run's step log, or -1
    14	  local f; f=$(run_dir "$1")/step_log.jsonl
    15	  [ -s "$f" ] && tail -n 1 "$f" | sed -n 's/.*"step": *\([0-9]*\).*/\1/p' || echo -1
    16	}
    17	log_age() {  # seconds since the step log (or, before it exists, the launch log) was written
    18	  local f; f=$(run_dir "$1")/step_log.jsonl; [ -e "$f" ] || f=$RUNS/$1/launch.log
    19	  [ -e "$f" ] && echo $(( $(date +%s) - $(stat -c %Y "$f") )) || echo 0
    20	}
    21	ckpt_done() {
    22	  local d; d=$(run_dir "$1")/checkpoints/checkpoint-$(printf %08d "$N")
    23	  [ -s "$d/clean_weights/ema_model.safetensors" ] && [ -s "$d/clean_weights/model.safetensors" ] && [ -s "$d/optimizer.bin" ] || return 1
    24	  local s1 s2
    25	  s1=$(stat -c %s "$d/optimizer.bin" "$d/clean_weights/ema_model.safetensors" "$d/clean_weights/model.safetensors" | tr '\n' ' ')
    26	  sleep 20
    27	  s2=$(stat -c %s "$d/optimizer.bin" "$d/clean_weights/ema_model.safetensors" "$d/clean_weights/model.safetensors" | tr '\n' ' ')
    28	  [ "$s1" = "$s2" ]
    29	}
    30	while true; do
    31	  all=1; summary=""
    32	  for r in "$@"; do
    33	    s=$(last_step "$r"); s=${s:--1}; summary="$summary $r=$s"
    34	    if [ "$MODE" = ckpt ]; then ckpt_done "$r" || all=0; else [ "$s" -ge "$N" ] || all=0; fi
    35	  done
    36	  [ $all -eq 1 ] && { echo "REACHED $MODE $N:$summary"; exit 0; }
    37	  for r in "$@"; do
    38	    s=$(last_step "$r"); s=${s:--1}
    39	    if [ "$MODE" = ckpt ] && ckpt_done "$r"; then continue; fi
    40	    if [ "$MODE" = log ] && [ "$s" -ge "$N" ]; then continue; fi
    41	    [ "$(log_age "$r")" -gt 900 ] && { echo "STALLED $r last_step=$s"; exit 1; }
    42	  done
    43	  for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
    44	    cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null)
    45	    case "$cmd" in ""|*/mnt/sde/hyunbin/LoopedVOSR/env/bin/*) ;; *) echo "FOREIGN_GPU_PROCESS $pid ${cmd:0:160}"; exit 3 ;; esac
    46	  done
    47	  sleep 60
    48	done

codex
I’ve completed the cross-check against the actual training counter, checkpoint write order, and the planned wave-1 job list. The cleaner’s safeguards hold; the substantive issues are in watcher liveness/detection, per-card session isolation, and wrapper boundary conditions.
exec
/bin/bash -lc 'git diff --exit-code d0efde2 -- project/scripts >/dev/null; rc=$?; echo scripts_diff_from_review_commit=$rc; git status --short -- project/scripts project/HANDOFF.md; git diff --numstat d0efde2 -- project/scripts' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
scripts_diff_from_review_commit=0
 M project/HANDOFF.md

codex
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
