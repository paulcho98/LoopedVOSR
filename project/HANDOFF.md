# Looped VOSR — handoff

Read this first. Then `project/plan.md` section 11 (11.11 onward for results, 11.13 for the gradient bug, 11.16–11.17 for the current design and protocol). The newest block here is the authoritative current state; older blocks go below it.

---

## State at Sun 2026-12-13 22:45 KST

**Set A pilot is running.** Lipforcing gave its all-clear at 02:50 KST; this session did not act on it until the user came back at 22:30 KST (about 20 hours of idle cards lost). GPUs 0 and 1 hold another project's model servers (COOK-E, `/mnt/nvme1n1/jinlovespho/COOK-E`); not ours, do not touch. We use GPUs 2–7, so **only one 4-card run fits at a time** (user: four cards per run).

- **GPU checks: all pass** (2026-12-13 22:30–22:40). Zero-feedback equivalence (every mode), `assert_equivalence --loop_feedback hq` and `both` (bit-exact), and `gpu_feedback_grad_check.py` (78/78 cases, CUDA, compile on; the script first ran out of memory because a loop variable kept the previous case's graph alive; fixed in the test, commit after `b379e7b`).
- **Smoke runs, one card, 20 steps, `TORCH_LOGS=recompiles`:** no recompile-limit hit (recompiles only in the first 30 s). `A_loop_hq` 4 per card: 7.0–8.7 s per step, peak 40.0 GB. `A_loop_rms_bp2` 2 per card: 7.3–10.7 s, peak 30.8 GB.
- **Running:** `A_c1_pilot` on GPUs 2–5 since 22:30 KST, about 2.0 s per step, so step 5000 about 01:20 KST Monday. `yield_watch.sh` running. `prune_ckpts.sh watch` running.
- **GPUs 6–7 lent to the `pix` session (2026-12-14 about 00:00 KST)** for a timing test and a 9-hour overnight run. The tracking queue (`queue_track.sh`) is stopped so nothing of ours starts there; restart it (`setsid nohup project/scripts/pilot/queue_track.sh > /mnt/sdf/hyunbin/LoopedVOSR/logs/queue_track.out 2>&1 &` from `VOSR/`) when pix says it is done. Done before the stop: control steps 1000 and 2000, raw and EMA. Every 1000-step checkpoint keeps its clean weights, so the deferred evaluations lose nothing.
- **Arbitrary-scale SR preparation (2026-12-14): done, Gate 2 passed.** Brief: `/mnt/sde/hyunbin/LoopedVOSR/LoopedVOSR_ASR_implementation_handoff.md`. Code: isolated clone `/mnt/sdf/hyunbin/LoopedVOSR/asr_prep/asr_20261214_opus`, branch `asr-prep`, base `a6382bb`, head `b09ca11` (40 files, about +10.7k lines; only `train_vosr_distill.py`, `vosr.py`, `dataloaders/realesrgan_gpu.py` touched among existing files, all opt-in). Runbook, inventory and pending list: `ASR_PREP_REPORT.md` at the clone root. Codex `gpt-6.3-astra` xhigh, 7 rounds (`/mnt/sdf/hyunbin/LoopedVOSR/asr_prep/reviews/gate2_asr_r*`): PASS at round 6, round 7 confirmed the last fix; two cosmetic minors left in the Python API of the emergency recovery helper (R7-01, R7-02). Not merged into this checkout, nothing launched. Pending before any launch: DIV2K train and Flickr2K are not on the machine; GPU-only checks listed in the report. The user decides after the pilot.
- **GPU cap from 2026-12-14 08:45 (user, relayed by the `pix` session): 4 GPUs in total, never 6 or 7, even when idle.** Both queues now take cards only from 2–5 (`CANDIDATES`, `TRACK_CARDS`). The training queue was restarted at 08:26 with `WAIT_FIRST=A_loop PORT_BASE=29640` so it first waits for the running `A_loop`, then launches the frozen runs and `A_loop_rms_bp2`. Consequence: tracking evaluations no longer have a spare card and can only run between training runs or after set A.
- **First looping results (2026-12-14 12:13, plan 11.19, tracking subset only):** at step 5000 the RMS-normalised loop gains +0.03 dB PSNR over 1 pass and over the control (almost all at 1→2, flat to 16 passes) with no LPIPS/DISTS gain; output feedback (`A_loop_hq`) is inert; the plain loop is harmful. The queue resumed at 12:13 with `A_fb_rms_frozen`, then `A_fb_hq_frozen`, `A_loop_rms_bp2`. Remaining tracking (raw/EMA at 1000–4000, the frozen runs, bp2) and the full step-5000 protocol run after set A.
- **Extension (user, 2026-12-15): `A_loop_rms` to 15,000 steps on GPUs 2–5** (`project/scripts/pilot/extend_pair.sh`, log `/mnt/sdf/hyunbin/LoopedVOSR/logs/extend_pair.out`). Resumed from its full step-5000 state at 03:34, about 2.2 s per step, done about 09:40. The user does not need the control now: `A_c1_pilot` was started first, then stopped by hand at step 5071, before writing any new checkpoint. Its step-5000 full state is intact, so it can later resume from exactly 5000 with the same reseed (seed + 5000) and still see the same data as the looped run: `PAIRS=A_c1:A_c1_pilot extend_pair.sh`. Both runs log the resume in `resume_events.jsonl`. Tracking evaluation of 6000–15000 after training.
- **Set A finished (2026-12-14 21:51), all 7 runs, no preemption; tracking and trend evaluations finished 2026-12-15 01:21 (plan 11.19-11.21).** No GPU job of ours is running. Pending user decision: whether to extend the `A_c1_pilot` / `A_loop_rms` pair (the only rising signal), run the full protocol on a subset, or move on (sets B/C, or the arbitrary-scale experiment).
- **Queues (`project/scripts/pilot/queue_train.sh`, `queue_track.sh`, outputs in `/mnt/sdf/hyunbin/LoopedVOSR/logs/queue_{train,track}.out`):** after the control, each of `A_loop_rms`, `A_loop_hq`, `A_loop`, `A_fb_rms_frozen`, `A_fb_hq_frozen` (from the control's step-5000 EMA), `A_loop_rms_bp2` starts on the first 4 free cards among 2–7 when the previous one ends; a yielded run is not restaged. Tracking evaluations (raw and EMA, every 1000 steps) run on the free cards as checkpoints appear. About 3 hours per run, so set A ends about Mon 2026-12-14 19:00 KST if nothing is preempted. `A_loop_rms_lr3` is not queued. To stop a queue: kill its PID (`pgrep -af queue_`).

## Earlier: state at Sat 2026-12-12 18:25 KST

**Nothing of ours is running on any GPU, and nothing may start until the `lipforcing` session sends its all-clear.** Its reply of Sat 2026-12-12 17:15 KST to the new session: run at iteration 412 of 600, healthy; ends about Sun 2026-12-13 01:30–02:00 KST; its evaluation then uses GPUs 0–5 for about 30 minutes; all-clear around **02:30–03:00 KST Sunday**. Until then all 8 GPUs stay with it. The current session kept the name `looped_sr`, so the all-clear reaches it; a session with another name must message lipforcing. Lipforcing agreed to the plan (one card for checks, then all eight) and knows of no further GPU job of its own after its evaluation. The code is complete, reviewed and pushed. No valid result about looping exists yet.

Found by the session that picked this up (2026-12-12 17:15–17:50 KST, CPU only):

- **CPU tests:** 471 passed (all five files).
- **Lipforcing's cap after the all-clear: add nothing to `/mnt/sde`** (about 65 GiB will be free there). The pilot scripts therefore use `TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp`.
- **Run-time scripts** in `project/scripts/` (cleaner `prune_ckpts.sh`, yielding `yield_watch.sh` / `release_gpus.sh` / `ours.sh`) and `project/scripts/pilot/` (`env.sh`, `gpu_checks.sh`, `launch_train.sh`, `track_eval.sh`, `track_wave.sh`, `wait_runs.sh`, `gpu_job.sh`), with CPU tests in `project/scripts/tests/`. Reviewed by Codex in two rounds (plan 11.18). None has run against a real GPU job yet. After each launch, compare the run's `args.json` with its config.
- **Tracking evaluations cannot share a card with training:** set A at 4 images per card peaks at 40 GB of 48 GB. With two 4-card runs per wave no card is free, so the 1000-step tracking evaluations of a wave run in the gap after it, spread over all 8 cards (`track_wave.sh`; job list for wave 1 at `/mnt/sdf/hyunbin/LoopedVOSR/logs/track/jobs_wave1.txt`). During a wave, watch the training loss by pass count in `step_log.jsonl`. Wave 4 runs `A_loop_rms_bp2` alone; its 4 free cards take the step-5000 evaluations. `A_loop_rms_lr3` runs only if cards would otherwise idle.
- **Disk on `/mnt/sdf` (539 GB free):** one checkpoint is 12 GB (8.1 GB resume state, 3.9 GB clean weights). With the cleaning rule below a finished 5,000-step run holds about 28 GB, so all eleven pilot runs fit.

User rulings of 2026-12-12, about 18:00 KST (also in the standing rules below):

- **Layout confirmed: four cards per run, two runs at a time on all eight.** I had offered two cards per run with two cards left free; the user chose four.
- **Borrowed GPUs:** our runs have no priority at all. If another user's process lands on a card we hold, yield at once and never restage the run.
- **Checkpoint cleaning:** delete every optimizer/resume state except the latest as runs progress.

### What is established

- The released student `VOSR_0.5B_os` reproduces the paper on RealSR and ScreenSR with **AdaIN colour fix, light decoder, PSNR/SSIM on Y of BT.601 YCbCr**. These settings are locked for every evaluation (plan 11.7).
- Fine-tuning alone (loss set A on SA-Text) moves the released student from PSNR 22.95 / LPIPS 0.254 to about 24.8 / 0.21 on 300 SA-Text lv2 images within 500–1,500 steps. This is the control `A_c1` and it is valid.
- The two looped try-runs of 2026-12-11 are **invalid** (feedback layer trained only on 2-pass steps, plan 11.13). Their checkpoints are deleted; logs and evaluations are kept under `*_tryrun_gradbug` names.
- Stage 0 on the released student: output forms in the last 4–5 of 28 blocks; student within 0.3–0.6 dB of its 25-step teacher (little headroom for set B); more sampling steps make it worse.

### What exists on disk

| Thing | Where |
|---|---|
| Repository (this tree) | `/mnt/sde/hyunbin/LoopedVOSR/VOSR`, branch `looped`, pushed to `main` and `wip` of `git@github.com-paulcho:paulcho98/LoopedVOSR.git` (private), all at `03ed324` plus this file |
| Pristine upstream checkout | `/mnt/sde/hyunbin/LoopedVOSR/VOSR_upstream` (worktree at `upstream-base`, VOSR `516f292`) |
| Python environment | `/mnt/sde/hyunbin/LoopedVOSR/env/bin/python` (uv venv, VOSR's pinned requirements, basicsr import patched) |
| Model weights | `VOSR/preset/ckpts/` (student, teacher, SD2.1 VAE, light decoder, DINOv2, pyiqa and VGG weights) |
| Training data | `/mnt/nvme1n1/unit_dataset/satext/train` (105,328 images); list at `/mnt/sde/hyunbin/LoopedVOSR/data/satext_train_list.txt` |
| Benchmarks | plan 11.1 (SA-Text lv1–3, Real-Text, RealSR, ScreenSR) |
| Run outputs | `/mnt/sdf/hyunbin/LoopedVOSR/runs/` — `A_c1` (control, stopped at step 1936, checkpoints 1000 and 1500, 2-GPU layout, resumed twice, unpaired) |
| Evaluation outputs | `/mnt/sdf/hyunbin/LoopedVOSR/eval/` (try-run results are legacy units without manifests) |
| TAIR OCR setup (the user's, do not modify) | `/mnt/nvme1n1/hyunbin/TAIR_eval` (also reachable as `/mnt/dataset1/hyunbin/TAIR_eval` through a symlink created 2026-12-12); envs `TESTR_tair`, `abcnet_tair` |
| Review prompts and outputs | `project/reviews/` |
| Still running | `prune_ckpts.sh watch 120` (PID 1074216, CPU only, started 2026-12-12 18:20 KST; log `/mnt/sdf/hyunbin/LoopedVOSR/logs/prune.log`): applies the checkpoint rule (standing rule 4). `kill 1074216` stops it; restart from `/mnt/sde/hyunbin/LoopedVOSR` with `setsid nohup ./prune_ckpts.sh watch 120 >> /mnt/sdf/hyunbin/LoopedVOSR/logs/prune.log 2>&1 &` |
| To start before the first GPU job | `yield_watch.sh` (standing rule 2), not started yet so that it does not poll `nvidia-smi` during lipforcing's run: `setsid nohup /mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/yield_watch.sh > /dev/null 2>&1 &`. Heartbeat `/mnt/sdf/hyunbin/LoopedVOSR/logs/yield_watch.heartbeat`, events `.../logs/yield_events.log`, its own messages `.../logs/yield_watch.log`. The pilot scripts refuse to start a GPU job without a fresh heartbeat. |

The old paths `/mnt/sde/hyunbin/LoopedVOSR/{plan.md,reviews,release_gpus.sh,prune_ckpts.sh}` are symlinks into `VOSR/project/`.

### Standing rules (all from the user)

1. **`lipforcing` has full priority on GPUs and storage, always.** It is another Claude session of the same user (`ListAgents`, then `SendMessage` to `lipforcing`). Before any GPU launch: confirm the cards are empty, tell it which cards you take and for how long. When it asks for a card: `/mnt/sde/hyunbin/LoopedVOSR/release_gpus.sh <indices|all>`, check `nvidia-smi`, and reply with a one-line confirmation that those cards show no processes; it launches only after that. On first contact after this handoff, tell it this session's name, since it will address its all-clear to `looped_sr`.
2. **GPUs:** when lipforcing does not need them, use all eight, four cards per run (confirmed 2026-12-12). Give one run several GPUs to finish it faster in preference to many runs in parallel. Never put a job on a card that has someone else's process.
   **The GPUs are borrowed and our runs have no priority at all (user, 2026-12-12).** Preemption by another user of the machine is likely. When a process that is not ours appears on a card we hold: yield that card at once (kill our whole run on it, never their process) and do not restage the run. My reading, told to the user and not corrected: the preempted run is never relaunched, on that card or any other; its checkpoints so far are kept and evaluated; the taken card stays off-limits until its user leaves; the run's other cards return to the remaining queue. `project/scripts/yield_watch.sh` does the yielding automatically (polls every few seconds, logs to `/mnt/sdf/hyunbin/LoopedVOSR/logs/yield_events.log`) and **must be running before any GPU job starts**; the pilot scripts refuse to start a GPU job without its fresh heartbeat. Start every GPU job through a pilot script (`launch_train.sh`, `track_eval.sh`, `track_wave.sh`, `gpu_checks.sh`, or `gpu_job.sh <gpu> <log> <command...>` for anything else, including the OCR runners), so that it carries the `LOOPEDVOSR_JOB=1` marker; an unmarked process of ours on a card would be taken for another user's. Tell the user when a run has been preempted.
3. **Disk:** `/mnt/sde` is nearly full; keep LoopedVOSR there under 35 GB (now 21 GB) and write only code and small logs. All run outputs, checkpoints and evaluation outputs go to `/mnt/sdf/hyunbin/LoopedVOSR/`. The root disk, `/tmp` and home are 100% full: always export `TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp`, and keep caches under `/mnt/sde/hyunbin/LoopedVOSR`. Host RAM: stay under about 100 GB while lipforcing trains.
4. **Checkpoints:** save every 500 steps (`--set checkpointing_steps=500`). As a run progresses (user, 2026-12-12): only the latest complete checkpoint keeps its optimizer/resume state; older checkpoints that are not multiples of 1000 are deleted; older 1000-step ones keep only `clean_weights/`. `prune_ckpts.sh watch` does this and is pre-approved; no need to ask per run. Evaluate only 1000-step checkpoints.
5. **Deleting:** recursive `rm` is blocked by the user's settings. Delete by explicit file name and `rmdir`, after listing the targets, and ask first for anything not already covered by rule 4.
6. **Git:** repo-local identity `paulcho98`; push through the SSH alias `github.com-paulcho`. The machine's global git identity and `gh` logins belong to other people: never use `gh`, and fetch public repos with `-c credential.helper= -c credential.https://github.com.helper=`. No attribution trailers. Commit each reviewed change as its own commit; `main` holds reviewed work, `wip` backs up everything.
7. **Process (from `~/.claude` profile D):** this session (Fable) plans and arbitrates; nontrivial code goes to an Opus subagent; Codex reviews before the code runs. What worked here: one commit per piece, a review prompt file under `project/reviews/` naming that commit, dispatched (since 2026-12-14, user request: Astra 6.3, which needs Codex CLI 0.177.4; installed privately, the shared global 0.175.0 is untouched) with `setsid nohup env CODEX_HOME=/mnt/nvme1n1/hyunbin/codex_hb /mnt/sdf/hyunbin/tools/codex-0.177.4/node_modules/.bin/codex exec -m gpt-6.3-astra -c model_reasoning_effort="xhigh" -s read-only --skip-git-repo-check - < PROMPT > OUT 2>&1 &` from `/mnt/sde/hyunbin/LoopedVOSR`, plus a background waiter that greps OUT for a line starting with a verdict token unique to that round. Write prompt files with the file-writing tool, not a shell heredoc: a shell hook rejects commands whose text contains words such as "truncate". Treat findings as evidence: verify, fix real ones, rebut wrong ones. Do not spend rounds on hardening against tampering or files changing mid-run (user feedback).
8. **Reporting:** the user asked for a report after the pilot, or earlier if a stop rule fires (plan 8, as amended in 11.4). Mark anything from an unreviewed or interrupted run as such.

### Decisions already made by the user (do not re-ask)

- Training data: SA-Text train with VOSR's own on-the-fly degradation.
- Deciding benchmarks: SA-Text lv1–3 and Real-Text; RealSR and ScreenSR secondary; seven image metrics; three noise seeds.
- OCR: secondary analysis only, outside the decision rule. Spotting with the TAIR protocol (TESTR and ABCNet v2), headline end-to-end F without lexicon plus detection F; for TESTR on Real-Text report the protocol's number (headline) and the one restricted to the 847 images. Recognition inside ground-truth regions with ABCNet v2's recogniser.
- The design changes from the external review (plan 11.16): frozen-control-plus-feedback is the central experiment; two-pass gradient is an ablation; HQ − LQ residual feedback, feedback shuffling and the observation-consistency analysis are deferred.

### Next steps, in order, once lipforcing gives the all-clear

All commands run from `/mnt/sde/hyunbin/LoopedVOSR/VOSR` with (this is what `project/scripts/pilot/env.sh` sets):

```bash
export PYTHONPATH=. TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
       TORCH_HOME=$PWD/preset/ckpts/torch_cache HF_HOME=/mnt/sde/hyunbin/LoopedVOSR/.hf_cache WANDB_MODE=disabled
PY=/mnt/sde/hyunbin/LoopedVOSR/env/bin
```

The wrappers in `project/scripts/pilot/` run the steps below: `gpu_checks.sh g g g g` (step 2, the four scripts in parallel), `launch_train.sh <config> <run> <cards> <port> [key=value ...]` (step 3), `wait_runs.sh <log|ckpt> <step> <runs...>` (prints one line and exits when the runs reach a step, stall, a yield has happened, or the yield watcher has died; use `ckpt 5000` for the end of a wave), `track_eval.sh` and `track_wave.sh <jobs-file> <gpus...>` (step 4).

1. **Coordinate.** Confirm all cards are empty, message `lipforcing` (rule 1). Make sure `yield_watch.sh` and `prune_ckpts.sh watch` are running (table above).
2. **GPU checks, one card, about 10 minutes. All must pass before any looped run.** None of these has ever run on a GPU.
   - `CUDA_VISIBLE_DEVICES=<g> $PY/python tests/gpu_feedback_grad_check.py` (gradient fix on CUDA with compile on; looped modes and the un-looped control; sets A, B, C)
   - `CUDA_VISIBLE_DEVICES=<g> $PY/python tests/gpu_zero_fuse_equiv.py` (zero-feedback equivalence in every mode)
   - `CUDA_VISIBLE_DEVICES=<g> $PY/python stage0/assert_equivalence.py --loop_feedback hq` and again with `both`
   - a few steps of `A_loop_hq` and of `A_loop_rms_bp2` on one card with `TORCH_LOGS=recompiles` (`--set max_train_steps=20 train_batch_size=<per-card> gradient_accumulation_steps=<32/per-card> output_dir=/mnt/sdf/hyunbin/LoopedVOSR/runs/smoke_<name>`): no recompile-limit hit; note step time and peak memory (set A fits 4 images per card with one gradient pass; the two-pass config uses 2).
3. **Set A stage.** Four cards per run, same seed, uninterrupted, so each looped arm is paired with the fresh control (a resumed run loses pairing; `resume_events.jsonl` records resumes). Launch:
   `CUDA_VISIBLE_DEVICES=a,b,c,d setsid nohup $PY/torchrun --nproc_per_node=4 --master_port <unique, not 29500> train_vosr_distill.py --config configs/looped/<name>.yml --set checkpointing_steps=500 > /mnt/sdf/hyunbin/LoopedVOSR/runs/<name>/launch.log 2>&1 &`
   Do not trust `$!` after `setsid`; find the rank PIDs with `nvidia-smi`. To resume, rerun the identical command.
   - Wave 1: `A_c1` into a NEW output folder (`--set output_dir=/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1_pilot`; the existing `runs/A_c1` is the unpaired try-run) and `A_loop_rms`.
   - Wave 2: `A_loop_hq` and `A_loop` (plain).
   - Wave 3, after the fresh control reaches step 5000: `A_fb_rms_frozen` and `A_fb_hq_frozen`, each with `--set pretrained_ckpt=<A_c1_pilot run dir>/checkpoints/checkpoint-00005000/clean_weights/ema_model.safetensors`.
   - Wave 4: `A_loop_rms_bp2`; `A_loop_rms_lr3` if cards are free.
   About 3.5 hours per pair at 5,000 steps (measured: about 2.4–2.7 s per step on four cards for set A).
4. **Tracking at each 1000-step checkpoint** (300 SA-Text lv2 images, both raw and EMA weights):
   `CUDA_VISIBLE_DEVICES=<g> $PY/python eval_looped.py --ckpt <run>/ldit_distill_* --step <N> --weights raw --datasets satext_lv2 --seeds 0 --n_steps 1 --n_loops 1 2 4 8 16 --color_fix adain --out_dir /mnt/sdf/hyunbin/LoopedVOSR/eval --nr_extra_seed -1 --limit 300 --diagnostics`
   (`--ckpt` is the inner `ldit_distill_*` folder that holds `args.json`; controls take `--n_loops 1` and no `--diagnostics`; frozen runs add `--assert_same_backbone <control ckpt dir> --backbone_step 5000 --backbone_weights ema`.) Then `python -m looped_eval.analyze --tag <tag> [--control <control tag>] --datasets satext_lv2 --seeds 0`. Watch three things: the per-interval gains (1→2, 2→4, 4→8, 8→16), the correction diagnostics `r`, `a`, `G`, and the feedback magnitude `rho`. Extend a pair beyond 5,000 steps only if these are still rising.
5. **At step 5000:** the locked full protocol (four deciding sets, seeds 0 1 2, defaults of `eval_looped.py`), then `--export_images` for seed 0 at 1, 2, 4, 8 passes and the OCR runners:
   - spotting: `python -m looped_eval.ocr_tair` for `testr` and `abcnet` (never two jobs of one spotter in the same output folder);
   - **first** run the region recogniser's agreement gate on a full SA-Text level and on Real-Text: `python -m looped_eval.ocr_abcnet --images <unit>_export --dataset <ds> --gpu <g> --out <dir> --agreement_with <abcnet spotting result.json>`; it exits non-zero if agreement on matched instances is below 0.80 or the region reader is right on fewer than 0.90 of the instances the protocol read correctly. Use no region number before it passes;
   - `python -m looped_eval.ocr_analyze --a <1-pass result> --b <K-pass result>`.
   This will be the first end-to-end run of both OCR runners; check `--help` of each for exact options.
6. **Choose the feedback variant** for loss sets B and C from the set A stage, then `B_c1`, `B_loop`, `C_c1`, `C_loop` (per card: B 8 images, C 2 with accumulation; step times in plan 11.8 and the implementer's table in `reviews/`).
7. **Redo with reviewed code before quoting:** `stage0/teacher_gap.py` (default weak strength is now 0.1), `stage0/block_probe.py` (with adain), and the released student on Real-Text and SA-Text lv3 (`--accept_legacy` for the units already written).
8. **Report to the user** after the pilot.

### Tests (CPU, no GPU needed)

```bash
cd /mnt/sde/hyunbin/LoopedVOSR/VOSR
CUDA_VISIBLE_DEVICES="" TORCHDYNAMO_DISABLE=1 OMP_NUM_THREADS=8 PYTHONPATH=. ../env/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_looped.py tests/test_eval_core.py tests/test_eval_mech.py tests/test_eval_ocr.py tests/test_eval_abcnet.py
```

Last results (2026-12-12 17:35 KST): 471 passed in 5 minutes (all five files together).

### Things a new session should know that are easy to miss

- The Opus implementer threads of the previous session do not survive; brief new ones from the code, the tests and this file.
- `train_batch_size` in the configs is the GLOBAL batch per micro-step (divided by the number of processes). The global batch of 32 comes from per-card batch × cards × accumulation.
- `torch.compile` must stay on: with it disabled the looped set B runs out of memory at 8 per card.
- Correction diagnostics are valid for one-step sampling only (`--diagnostics` refuses anything else).
- ABCNet v2 region reads on CPU are smoke tests only (its CPU sampling code omits a half-pixel shift the CUDA path applies).
- A looped model clears the autocast cache at the start of each gradient call and before its first gradient-carrying pass; the un-looped control never does and is bit-identical to upstream. Any new parametrised module used inside the loop must be covered by the autocast gradient tests.
- Before making the repository public: add change notices to the three modified upstream files (Apache-2.0) and remove server paths and scheduling notes from `plan.md` and the review transcripts. The repository was briefly public on 2026-12-12.
