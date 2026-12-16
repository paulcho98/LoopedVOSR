# Looped VOSR — handoff

Read this file first, then `project/plan.md` sections 11.19–11.22 for the results and 11.16 for the design. This file is the authoritative current state; plan section 11 is the running log; git history has every earlier version of this file.

---

## State at Wed 2026-12-16 13:35 KST (no work of ours since 2026-12-15 16:07; only GPU-reservation notes changed)

### In one paragraph

Set A (loss = pixel MSE + 2 × LPIPS-VGG on the one-step output, SA-Text, 5,000 updates, batch 32) is finished for all seven arms, and the best arm (`A_loop_rms`) has been extended to 15,000 updates. **Looping is a real but practically negligible effect at ×4.** The RMS-normalised hidden-state loop gains +0.072 dB PSNR [+0.054, +0.092] from 1 to 4 passes at step 15,000 (it was +0.037 dB at step 5,000), with LPIPS −0.0013, DISTS unchanged, about 85% of it at the second pass. Since step 5,000 the gain has risen steadily at about +0.0035 dB per 1,000 updates (it rose four to five times faster before step 5,000; an earlier version of this file said it slows after 10,000, which is true of the feedback size but not of the gain; plan 11.22). Output (clean-latent) feedback trained end to end is inert; the plain unnormalised loop is harmful; gradient through two passes adds nothing; feedback trained alone on a frozen backbone gives a small perceptual gain (LPIPS −0.0016) that plateaus. A check across degradation levels on the step-15,000 checkpoint (plan 11.23) shows the gain from extra passes moving in opposite directions as the input gets worse: PSNR +0.124 / +0.072 / +0.043 dB at lv1 / lv2 / lv3, LPIPS +0.0012 / +0.0013 / +0.0035, with DISTS and MUSIQ moving only at lv3; still small everywhere. Two follow-up checks (plan 11.24): saved images show that what the loop adds on hard inputs is texture and repeated structure (one facade turns from a smear into a window grid by pass 4), not corrected characters; on a 300-image Real-Text subset the second pass improves LPIPS by 0.0036 while PSNR falls 0.05 dB, and passes 3 and 4 give part of it back. A zero-shot test of the same checkpoint at seven magnifications and at 1024 output (plan 11.25, run 14:49–16:07 on GPU 0 with the reviewed arbitrary-scale evaluator after a parity gate) shows: on clean bicubic inputs the gain from extra passes is present at every magnification and five to six times larger in LPIPS at ×16 than at ×4 (still about 2% of the one-pass value, +0.10 to +0.26 dB); on realistically degraded inputs it does not grow and turns negative at ×16; passes 3 and 4 add nothing anywhere; at 1024 output extra passes make results worse. All numbers are on tracking subsets (300 SA-Text images per level, one noise seed); the full decision protocol was not run (user: not worth it until something shows a meaningful change). No decision about next steps has been made.

### What is running now (nothing of ours on any GPU since 16:07)

| Job | Cards | Ends about | Output |
|---|---|---|---|
| `yield_watch.sh` (CPU) | — | keeps running | `logs/yield_events.log` |
| `prune_ckpts.sh watch 120` (CPU, PID 1074216) | — | keeps running | `logs/prune.log` |

All paths in this file below `/mnt/sdf/hyunbin/LoopedVOSR/` unless absolute. The last evaluations (lv3, lv1 and raw 7000 on GPU 5; raw 9000 on GPU 4; lv3 with all images saved and the Real-Text subset on GPU 0; then the zero-shot scale test on GPU 0, 14:49–16:07) finished without preemption. Card 7 was used with the user's explicit permission ("if we have GPUs free use one"); the standing cap is 4 GPUs (rule 2).

**Preemption, 2026-12-15 11:04:** another session's training (`dev.py`, from another Claude scratchpad) started on GPUs 2 and 7 while our raw-trend evaluations ran there; `yield_watch.sh` stopped our two jobs (raw 6000 and raw 13000, each left with 1 of 3 units) and never touched theirs. As the rule says, they are not restaged: the raw trend will lack 6000 and 13000 (EMA, the primary weights, is complete for every step). Raw 8000, 10000, 12000, 14000 and 15000 are complete. Source of those jobs (looked up read-only at the user's request, nothing touched): a Claude Code session of the machine's other user `jinlovespho` (config `/home/cvlab20/claude_pho_cfg`, project `/mnt/nvme1n1/jinlovespho/26_fall_class/Project3`, tmux `tfo`, started 10:39), running a course-project sweep (`/tmp/claude-1001/s/363133299109/scratchpad/dev.py`, short training runs: GPT-2 or GPT-2-medium fine-tuned on ELI5, then a vision-language model trained on 900 instruction examples with 100 held out; 5–25 GB, 1–4 minutes per run, 14 runs in three waves by 11:17) launched with `CUDA_VISIBLE_DEVICES=<n> nohup` on any card, including ones we hold. It is not in `ListAgents`, so it cannot be messaged; more waves are possible. The earlier `looped_sr` session (the one that wrote this file until 11:06) was stopped by the user; this session is the only writer now.

**GPU allowance (user): GPU 5 only since 2026-12-15 11:27; at 12:50 the user named GPU 0 for the two follow-up checks in the table above.** Treat each as a one-off: a new job goes only on the card the user last named for it; cards 6 and 7 are `vsr`'s. The difficulty check (does the gain from extra passes grow as the input gets worse: lv1, lv2, lv3 on the same step-15000 checkpoint) was approved by the user, ran on card 5 from 11:28 to 11:56 (`logs/track/chain_gpu5_1215.sh`) and is written up in plan 11.23. It is the evidence for the open decision on the arbitrary-scale experiment (open decision 3). `--pixel_diagnostics 300` ran on a GPU for the first time there and worked.

**Still to do from this session:** nothing. The raw-weight trend is in plan 11.22 (6000 and 13000 missing, preempted); the EMA trend is complete for every 1,000 steps.

### Results so far (details in plan 11.19–11.25)

Gain from 1 to 4 passes on the same checkpoint, EMA weights, tracking subset, positive = better:

| Run | Step | PSNR | LPIPS | DISTS | Note |
|---|---|---|---|---|---|
| `A_loop_rms` (hidden, RMS-normalised) | 5000 | +0.037 dB [+0.026, +0.050] | +0.0004 | −0.0003 | at 1 pass equals the control |
| `A_loop_rms` | 15000 | +0.072 dB [+0.054, +0.092] | +0.0013 [+0.0007, +0.0020] | +0.0002 | 1→2 alone +0.061; 4→8 zero; steady +0.0035 dB per 1,000 updates since 5k |
| `A_loop_rms`, lv1 (lighter input) | 15000 | +0.124 dB [+0.097, +0.153] | +0.0012 [+0.0004, +0.0018] | +0.0001 | later passes still add PSNR (2→4 +0.025) |
| `A_loop_rms`, lv3 (heavier input) | 15000 | +0.043 dB [+0.027, +0.060] | +0.0035 [+0.0020, +0.0055] | +0.0009 [+0.0002, +0.0017] | MUSIQ +0.24; typical image LPIPS +0.002; text regions gain twice the rest at pass 2 |
| `A_loop_rms`, Real-Text first 300 | 15000 | −0.070 dB [−0.106, −0.036] | +0.0030 [+0.0006, +0.0053] | +0.0001 | best at 2 passes (LPIPS +0.0036); passes 3–4 slightly worse |
| `A_loop_rms_bp2` (gradient through 2 passes) | 5000 | +0.031 dB | +0.0006 | −0.0002 | no better than last-pass gradient; first exit −0.023 dB vs control |
| `A_loop_hq` (clean-latent feedback) | 5000 | +0.003 dB | −0.0002 | 0 | inert (feedback 2% of the anchor) |
| `A_loop` (plain hidden) | 5000 | −0.017 dB | −0.0015 | −0.0026 | harmful; raw weights worsen with training |
| `A_fb_rms_frozen` (feedback only, backbone = control) | 5000 | +0.008 dB | +0.0016 [+0.0010, +0.0023] | +0.0010 | plateaus after step 4000 |
| `A_fb_hq_frozen` | 5000 | −0.014 dB | +0.0011 | +0.0009 | still creeping up slowly |

Scale: fine-tuning alone (released → control at step 5000) is +1.96 dB / LPIPS −0.054 on the same subset. The looping gains are 1–3% of that. The plan's decision rule (11.4: LPIPS and DISTS better by more than 2 seed SDs on 3 of 4 deciding sets, PSNR not down, MUSIQ down ≤ 1) is very unlikely to be met by any arm; it was not formally evaluated.

Base model (released `VOSR_0.5B_os`, 1 step, adain): `eval/VOSR_0.5B_os_ema/<dataset>/` (RealSR, ScreenSR, SA-Text lv1–3 full sets; Real-Text never finished) and `eval/C0_released/satext_lv2/` (the 300-image subset).

### Where to see results

- Write-up: `project/plan.md` 11.19 (step 5000, three end-to-end loops), 11.20 (frozen runs), 11.21 (trend 1000–5000, all runs), 11.22 (extension to 15000, with the raw-weight trend), 11.23 (lv1 / lv2 / lv3 on the step-15000 checkpoint), 11.24 (saved lv3 images and a Real-Text subset; image sheets in `eval/analysis/figs/`), 11.25 (zero-shot test at seven magnifications and at 1024 output; scripts and runbook in `project/scripts/zeroshot/`, data, units, analysis and image sheets in `eval/zeroshot_scale/`). Also on GitHub `paulcho98/LoopedVOSR`, `project/plan.md`.
- Per-unit outputs: `eval/<run>_step<N>_<ema|raw>/satext_lv2/seed0_steps1_loops<K>_adain_first300{.summary.json,.jsonl,_images/}`; the summary has means and the per-pass diagnostics (`r`, `a`, `G`, `rho`).
- Paired gains with 95% cluster-bootstrap intervals: `eval/analysis/<run>_s<step>_<ema|raw>.{txt,json}`.
- Training curves: `runs/<run>/ldit_*/step_log.jsonl` (one line per update: loss terms, pass count, step time).
- Explainer page of the architecture, training and runs: https://claude.ai/artifact/MtQrYScz1Bp3VRNm53Je3o (results section holds only the step-5000 numbers).

### Open decisions (the user's; do not act without an answer)

1. **What next for looping at ×4.** Options discussed: stop set A here and record looping as "active but negligible"; run the full protocol (four sets, three seeds, about 10 card-hours per looped arm) only on `A_loop_rms` step 15000 and the control; extend the control `A_c1_pilot` to 15,000 for the total-gain comparison (`PAIRS=A_c1:A_c1_pilot project/scripts/pilot/extend_pair.sh`; it resumes from its intact full step-5000 state and sees the same data as the looped extension); a parameter-matched single-pass adapter as the control for the frozen runs (plan 11.16; not built).
2. **Loss sets B and C** (distillation; plan 6 / 11.14): not started. Configs exist (`configs/looped/{B,C}_{c1,loop}.yml`). Given set A's result, worth asking whether they are still wanted. Assistant's view, corrected 2026-12-15 14:25: set B has little headroom (the one-step student already matches its teacher, plan 11.11); that argument does not cover set C, which keeps the model in the generative regime that set A left (MUSIQ about 74 to 69). Since what the loop adds is texture (plan 11.24), which the pixel-MSE term of set A penalises, set C at ×4 is the already-built test of whether a different loss lets the loop do more; it needs `loop_state_norm: rms` in `C_loop.yml` first and two training runs. Not decided.
3. **Arbitrary-scale SR experiment** (user's brief `/mnt/sde/hyunbin/LoopedVOSR/LoopedVOSR_ASR_implementation_handoff.md`): code prepared and passed Codex Gate 2 (below); blocked on the DF2K training data (DIV2K train HR and Flickr2K are not on the machine; the user said not to download) and on the user's go-ahead after reading the pilot. Evidence gathered 2026-12-15 (plan 11.23, 11.24 and 11.25; on Real-Text the perceptual gain is at pass 2 only and PSNR falls; zero-shot, the gain grows at ×16 only on clean bicubic inputs, never beyond the second pass, and the loop hurts at 1024 output): on harder inputs the perceptual gain from extra passes rises and the PSNR gain falls, so the check was not flat; the brief's primary readout (pass 2 to pass 4, ×8 against ×4) rests on a late-pass gain that is +0.011 dB at ×4, and should move to a perceptual readout at pass 2 and pass 4 if the experiment runs. Assistant's recommendation given to the user: at most a 5,000-step go/no-go pilot (about 63 GB of disk for both arms, four cards for 3 + 4–5 hours or one card for about four times that), never the 20,000-step run first. Not decided.
4. **Disk:** `/mnt/sdf` had 76 GB free at 10:40 (98% full; other users write there too). Our runs hold about 230 GB. If space is needed, ask before deleting (rule 5). Candidates: the 1000-step `model.safetensors` (raw) or whole `clean_weights/` of finished arms that will not be evaluated again, the smoke-run folders (`runs/smoke_*`, about 16 GB), or keeping only the feedback weights of the frozen runs.

### Arbitrary-scale SR preparation (done, not merged, nothing launched)

Isolated clone `asr_prep/asr_20261214_opus`, branch `asr-prep`, base `a6382bb`, head `b09ca11` (40 files; only `train_vosr_distill.py`, `vosr.py`, `dataloaders/realesrgan_gpu.py` touched among existing files, all opt-in). Configs `ASR_c1` / `ASR_loop_rms`, variable-scale data path (×2–8, ×5.1–5.5 held out), planning command, manifest-driven evaluation with exact target sizes, paired analysis with source-level bootstrap; 235 tests plus the 471 legacy tests pass. Runbook, data inventory and the GPU-only checks still pending: `ASR_PREP_REPORT.md` at the clone root. Review: Codex `gpt-6.3-astra` xhigh, 7 rounds, prompts and outputs in `asr_prep/reviews/`; PASS at round 6, round 7 confirmed the last fix; two cosmetic minors left in the Python API of the emergency recovery helper.

### Standing rules (all from the user)

1. **`lipforcing` has full priority on GPUs and storage, always.** Another Claude session of the same user (`ListAgents`, then `SendMessage`). It sent its all-clear on 2026-12-13 and said no further job was planned; it will name card indices and wait for confirmation if it needs any. On a request: `/mnt/sde/hyunbin/LoopedVOSR/release_gpus.sh <indices|all>`, check `nvidia-smi`, reply with a one-line confirmation. This session is named `looped_sr`.
2. **GPUs are borrowed; our runs have no priority at all.**
   - **Cap: 4 GPUs in total, GPUs 2–5** (user, relayed by the `pix` session, 2026-12-14 08:45; never lifted for training). The user allowed more cards for evaluation twice (all eight on 2026-12-14 evening; one extra card on 2026-12-15). Treat each such permission as one-off.
   - **Four cards per training run** (user, confirmed twice).
   - **Preemption:** if a process that is not ours appears on a card we hold, our job there is killed at once (never theirs) and **never restaged**. `project/scripts/yield_watch.sh` does this automatically and must be running before any GPU job; the pilot scripts refuse to start without its fresh heartbeat (`logs/yield_watch.heartbeat`). Start every GPU job through a pilot script so it carries the `LOOPEDVOSR_JOB=1` marker. Restart the watcher with `setsid nohup /mnt/sde/hyunbin/LoopedVOSR/VOSR/project/scripts/yield_watch.sh > /dev/null 2>&1 &`.
   - Other sessions of the user (`pix`, `FlashVSR latency baseline setup`, `vsr`) announce their use of cards 6–7 and 0–1; acknowledge, stay off those cards. `vsr` (VSR backbone pilot, `/mnt/sdf/hyunbin/vsr_baselines`) asked on 2026-12-15 11:00 whether card 6 was free for a 15-minute inference; answered that we hold and plan nothing there, that `yield_watch.sh` only ever kills our own job on a card we hold, and that a third session's job (`dev.py`, cards 0, 1, 6) had just started on it. Card 6 is not ours to grant. At 11:03 `vsr` asked instead for **card 3** (owner's suggestion) for one 10–15 minute FlashVSR inference under 36 GB, starting about 11:25–11:35; agreed, since nothing of ours is on it or planned. At 11:15 `vsr` withdrew that: the user assigned it **cards 6 and 7** for two 15-minute inference jobs, so card 3 is ours again and we stay off 6 and 7. At 12:55 `vsr` announced three short inference checks on **cards 2 and 3** (user's instruction), starting about 13:25–13:35 for roughly 45 minutes; acknowledged. `vsr` reported at 13:42 that it had finished and that both cards are free again. This does not widen our allowance: a new job still goes only on the card the user names for it. At 14:27 `vsr` announced that the user assigned **cards 2 and 3 to two VSR training runs tonight** (about 8.5 hours, starting late afternoon or early evening); acknowledged; **keep off 2 and 3 until `vsr` says they are free** (the `vsr` session is being cleared and a fresh one will message again). `vsr` started on both cards at about 15:00 and said at 16:15 that a second stage follows automatically, so **cards 2 and 3 stay occupied until about midday 2026-12-16** (12:00–13:00); gaps of a few minutes between its stages are not free time. At 20:15 `vsr` reported that the user also assigned it **cards 0 and 1**: the VSR pilot uses **cards 0 to 3 until about midday 2026-12-16**, with jobs on all four. At 23:20 `vsr` reported that the user added **cards 4 and 5** (it quotes the user as "let's use 6" and reads that as six cards): the VSR pilot uses **cards 0 to 5 until about midday 2026-12-16**, with jobs starting on 4 and 5 around 01:00. **Released:** `vsr` reported on 2026-12-16 at 13:28 that all its GPU work is finished and it holds no card. At that time cards 0 to 3 were empty and cards 4 to 7 were in use by another user's jobs (`/mnt/sde/seokyeong/3d-validation`, since 08:44). No reservation by `vsr` stands any more; a new job of ours still goes only on cards the user names, after checking `nvidia-smi`.
3. **Disk:** `/mnt/sde` (nearly full, lipforcing asked us to add nothing there): code and small logs only; LoopedVOSR uses 21 GB there. All outputs, temp files and run-time logs go to `/mnt/sdf/hyunbin/LoopedVOSR/` (`TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp`). Host RAM under about 100 GB.
4. **Checkpoints:** save every 500 steps; only the latest complete checkpoint keeps its optimizer/resume state; older non-1000 ones are deleted; older 1000-step ones keep `clean_weights/` only. `prune_ckpts.sh watch` does this, pre-approved. Evaluate only 1000-step checkpoints.
5. **Deleting:** recursive `rm` is blocked; delete by explicit file name and `rmdir`, after listing; ask first for anything not covered by rule 4.
6. **Git:** repo-local identity `paulcho98`, push through the SSH alias `github.com-paulcho` to `main` and `wip`; never `gh`; no attribution trailers.
7. **Process:** nontrivial code goes to an Opus subagent; Codex reviews before code that produces numbers runs. **Reviewer: `gpt-6.3-astra` at xhigh** (user, 2026-12-14), which needs Codex CLI 0.177.4, installed privately (the shared global 0.175.0 is untouched): `setsid nohup env CODEX_HOME=/mnt/nvme1n1/hyunbin/codex_hb /mnt/sdf/hyunbin/tools/codex-0.177.4/node_modules/.bin/codex exec -m gpt-6.3-astra -c model_reasoning_effort="xhigh" -s read-only --skip-git-repo-check - < PROMPT > OUT 2>&1 &`, plus a waiter grepping OUT for a verdict token unique to that round. Write prompts with the file tool (a shell hook rejects words like "truncate"). Findings are evidence: verify, fix, rebut. Infrastructure scripts get at most 2 rounds; skip tamper-hardening (user feedback).
8. **Evaluation budget (user, 2026-12-14):** do not run the full protocol for everything by default; evaluate on the tracking subset first and run the full protocol only where something shows a meaningful change.
9. **Reporting:** the user checks in often with "where are we at"; answer with state, numbers and what runs next. Report any preemption.

### Decisions already made by the user (do not re-ask)

- Training data: SA-Text train with VOSR's own on-the-fly degradation. Deciding benchmarks: SA-Text lv1–3 and Real-Text; RealSR and ScreenSR secondary; seven metrics; three noise seeds.
- OCR: secondary only (TAIR protocol: TESTR and ABCNet v2; region recognition with ABCNet v2), never part of the decision rule. Not yet run.
- Design (plan 11.16): frozen-control-plus-feedback is the central experiment; two-pass gradient is an ablation; HQ − LQ residual feedback, feedback shuffling and the observation-consistency analysis are deferred.
- Extension: only `A_loop_rms` to 15,000 (done); the control was not needed "at the moment".
- No dataset downloads for the arbitrary-scale experiment.

### Run inventory (`runs/`, all set A, 4 GPUs, seed 42)

| Run | Steps | Kept | Notes |
|---|---|---|---|
| `A_c1_pilot` | 5000 (+71 discarded) | clean weights 1000–4000; full state 5000 | fresh control; resumable from 5000 |
| `A_loop_rms` | 15000 | clean weights 1000–14000; full state 15000 | resumed once at 5000 (`resume_events.jsonl`) |
| `A_loop_hq`, `A_loop`, `A_loop_rms_bp2` | 5000 | clean 1000–4000; full 5000 | |
| `A_fb_rms_frozen`, `A_fb_hq_frozen` | 5000 | clean 1000–4000; full 5000 | backbone = `A_c1_pilot` step-5000 EMA, verified bit for bit at evaluation |
| `A_c1` | 1936 | 1000 (slim), 1500 | 2026-12-11 try-run control, unpaired |
| `*_tryrun_gradbug` | — | logs only | invalid (plan 11.13) |
| `smoke_*`, `upstream_timing` | — | small | smoke tests |

### Scripts (`project/scripts/`, run from `/mnt/sde/hyunbin/LoopedVOSR/VOSR`)

- `pilot/launch_train.sh <config> <run> <cards> <port> [key=value ...]`: launch or resume (identical command resumes from the latest full checkpoint; reseeds with seed + step).
- `pilot/extend_pair.sh` (`PAIRS=cfg:run ...`, `STEPS`, `CARDS`): resume runs to a longer length one at a time.
- `pilot/queue_train.sh`: the set-A queue (finished).
- `pilot/track_eval.sh <gpu> <run> <step> <raw|ema> <kind> [control-run]`: one tracking evaluation; kinds `control`, `looped`, `frozen` (1–16 passes), `looped3`, `frozen3` (1/2/4 passes), `fullc:<ds>`, `fulll:<ds>`, `fullf:<ds>` (full protocol on one dataset).
- `pilot/track_wave.sh <jobs-file> <gpus...>`: one worker per card over a job list; `track_wave.sh --worker <gpu> <queue>` adds a worker to a running queue.
- `pilot/eval_after.sh <run> <step> <jobs> <gpus...>`, `pilot/gap_eval.sh`, `pilot/attach_workers.sh`: start evaluations when a run finishes.
- `pilot/wait_runs.sh <log|ckpt> <step> <runs...>`: one line when runs reach a step, stall, are yielded, or the watcher dies.
- `pilot/gpu_job.sh <gpu> <log> <cmd...>`: any other GPU job (OCR runners etc.) with the marker.
- `yield_watch.sh`, `release_gpus.sh`, `ours.sh`, `prune_ckpts.sh`: rules 2 and 4. CPU tests in `scripts/tests/`.
- Analysis: `python -m looped_eval.analyze --root /mnt/sdf/hyunbin/LoopedVOSR/eval --tag <run>_step<N>_<w> [--control <tag>] --datasets satext_lv2 --seeds 0 --limit 300 --out <json>`.
- Pitfall: `pgrep -f <name>` inside a shell command matches that shell's own text; kill by PID taken from `ps -eo pid,cmd | grep '[n]ame'`.

### Things easy to miss

- `train_batch_size` in configs is the global batch per micro-step; 32 = 4 per card × 4 cards × 2 accumulation.
- `torch.compile` must stay on (looped set B runs out of memory without it).
- Correction diagnostics are valid for one-step sampling only.
- Evaluations run about 12 min (1/2/4 passes) to 50 min (1–16 passes) each on a quiet machine, twice that when 8 run at once under heavy host load.
- The GPU gradient check (`tests/gpu_feedback_grad_check.py`) passes (78/78) after a test-only memory fix.
- **`args.json` is overwritten on resume** (verified 2026-12-15). `A_loop_rms` units up to step 5000 carry `args_json_sha256` `f13e4af5…`, units from 6000 on `fac9eb02…`; `A_c1_pilot`'s current `args.json` (`270fe853…`, `max_train_steps` 15000 from the stopped extension) no longer matches its step-5000 units (`d71fbebc…`). `analyze.py` requires one identity per side, so any new evaluation of those checkpoints (another dataset, more seeds) must go under a fresh `--tag` or it will not combine with the existing units.
- **`B_loop.yml` and `C_loop.yml` have no `loop_state_norm` line**, so they would run the plain unnormalised loop, the arm that was harmful in set A. Set `rms` before any set B or C run.
- `--pixel_diagnostics` (pixel-space text / non-text diagnostics) is implemented in `eval_looped.py` but `track_eval.sh` never passes it; every unit so far has `pixel_diagnostics: 0`.
- The Antigravity session continued through 2026-12-15 14:16 as a running discussion with the user (it reads this session's transcript); the zero-shot magnification and output-size test it proposed was run with changes (plan 11.25). The arbitrary-scale clone's evaluator has now run on a GPU and passed a parity gate against the main evaluator; its ignored `preset/ckpts/` holds symlinks to the main tree's model and metric weights. Two outside reviews exist and are not otherwise tracked here: a code and plan audit of 2026-12-14 (`/mnt/sde/hyunbin/LoopedVOSR/LoopedVOSR_comprehensive_review.md`, findings R-01 to R-14; R-05, R-10 and R-12 are the three items above and are still open) and an Antigravity review of the results of 2026-12-15 10:26 (conversation `53e53c18-5b9a-4157-a4fd-514f650873a8` under `~/.gemini/antigravity-cli/brain/`). Checked against the files on 2026-12-15: its numbers reproduce; its text-region and `A_loop_hq` "fan-in" leads are weaker than stated (per-image text advantage about 2 SE at the second pass, zero at later passes; equal latent gain did not show up in pixels for `A_loop_hq`).
- Before making the repository public: add change notices to the three modified upstream files (Apache-2.0) and remove server paths and scheduling notes from `plan.md` and the review transcripts.

## History (condensed; full detail in plan 11 and git log)

- 2026-12-11: plan, Codex Gate 1, VOSR reproduced (11.7), stage 0 (11.11), try-runs invalidated by the autocast gradient bug (11.13), feedback variants reviewed (11.14).
- 2026-12-12: external design review (11.16), additions built and reviewed (11.17), run-time scripts and borrowed-GPU rulings (11.18); lipforcing held all GPUs.
- 2026-12-13/14: GPU checks passed; set A run in a queue on GPUs 2–5 (6–7 lent to pix, then a 4-GPU cap); arbitrary-scale SR prepared and reviewed in an isolated clone; reviewer switched to `gpt-6.3-astra`.
- 2026-12-14/15: tracking and trend evaluations of all seven arms (11.19–11.21); `A_loop_rms` extended to 15,000 and evaluated (11.22).
