OpenAI Codex v0.175.0
--------
workdir: /mnt/sde/hyunbin/LoopedVOSR
model: gpt-5.6-sol
provider: openai
approval: on-request
sandbox: read-only
reasoning effort: xhigh
reasoning summaries: none
session id: 01a26571-df2c-7e50-b9a3-f726b779e461
--------
user
You are the independent, adversarial code reviewer for the "Looped VOSR" experiment, feedback-feature review, round 3 (confirmation of the completed gradient fix). Verify against the code on disk; do not take the author's word for anything.

Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (upstream = HEAD 516f292; nothing committed). Your earlier reports: /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md and gate2_feedback_r2_out.md (final answers near the end). In round 2 you marked FB-01 PARTIAL: the pre-final cache clear fixed the feedback modules, but in loss set C the reconstruction call that follows set B's no-grad rollouts reused graph-less cached casts of the student's prefix modules (x_embedder, t_embedder, r_embedder, t_block, mlp_ca), losing that term's gradient to them for n_loops >= 2. You also said the set-C test did not isolate the term and the GPU check script would have missed it.

Author's response:
- New `LightningDiT._fresh_autocast_casts()`, called as the first statement of both `forward` and `forward_flexible`, before any prefix module. It calls `torch.clear_autocast_cache()` only when the model has a feedback module (`loop_fuse` or `loop_embed`), gradients are enabled and autocast is active; it applies at every n_loops including 1. The pre-final clear is kept. Claim: together they make every gradient call of a looped model self-contained.
- The un-looped control is deliberately left exactly as upstream (no clear ever). Argument: a model with no feedback module never runs a non-final pass and never clears; in sets A, B and C its first use inside the autocast context is a gradient call (the teacher is frozen, and autocast never caches leaves that do not require grad), so graph-bearing casts are cached first and every later call reuses them.
- Tests added in `tests/test_looped.py` (134 pass): (1) set C through the real `vosr.loss_set_c` with each term isolated (A, u, v) for hidden (none and rms), hq, both at n_loops 2/3/4, asserting non-zero gradients for every prefix module, block weights, the head and every feedback weight and bias (r_embedder exempt for the v term where r = t); (2) a self-contained-call test: gradients after a prior no-grad use of the model in the same autocast context equal the call-alone gradients bit-for-bit, for modes x n_loops 1..4 x three kinds of prior use; (3) the un-looped control over the set-C sequence gives losses and per-term gradients bit-identical to `git show HEAD:models/lightningdit.py`; (4) the set-C isolation check with torch.compile on (CPU inductor, subprocess). Negative controls: with the entry clear stubbed out, all set-C isolation tests and all self-contained tests with a prior use fail.
- `tests/gpu_feedback_grad_check.py` rewritten (not run; no GPU): real teacher, light decoder, LPIPS-VGG, the real loss functions for sets A, B, C in training order at n_loops 2/3/4 in each mode, bf16 autocast with compile on, each term isolated, asserting non-zero gradients for all prefix modules, a mid-stack block, the head and every feedback weight and bias.

Your tasks:
1. FB-01: now RESOLVED, PARTIAL or NOT RESOLVED? Quote file:line. Probe it yourself if you can (CPU bf16 eager and compiled; CUDA if available). Try to break the "self-contained gradient call" claim: any call order the training code can produce (sets A, B, C; n_loops 1 to 4; three feedback modes; gradient accumulation across micro-batches inside or across autocast contexts; DDP), any parametrised student module that can still be used with a graph-less cached cast in a gradient call, including modules used between the entry clear and the pre-final clear, and the last pass's use of prefix-derived tensors (x0, c, c0, DINOv2 tokens) that were computed before the pre-final clear.
2. The un-looped control: is the argument that it never needs the clear correct for every call order in this project (sets A, B, C as configured, with a teacher)? Is its behaviour still bit-identical to upstream?
3. Regressions: values, RNG, default-path identity, zero-init equivalence, memory or recompilation risks that could fail a real run (the looped model now clears the cache on every gradient call).
4. Tests and the rewritten GPU script: meaningful, and correct on reading?
5. New BLOCKER/MAJOR issues only. No new minors or style points.

Format: FB-01 status with evidence; "Control"; "Regressions"; "Tests"; "New issues" (say "none" where there are none). Finish with a final line that begins with the token `G2F-R3-VERDICT-D4M6:` followed by a space and exactly one word, PASS or FINDINGS. PASS means FB-01 is RESOLVED and there are no new BLOCKER/MAJOR issues.

warning: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.
codex
I’ll verify the implementation, training call order, prior reports, and tests directly from disk, then run focused CPU bf16 probes in eager and compiled modes. No available skill fits this repository audit, so I’m proceeding with a direct adversarial review.
exec
/bin/bash -lc 'git status --short && git rev-parse HEAD && rg -n "FB-01|G2F-R2|PARTIAL|clear_autocast|fresh_autocast|forward_flexible|loss_set_[abc]" /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md models/lightningdit.py vosr.py tests/test_looped.py tests/gpu_feedback_grad_check.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
 A configs/looped/A_c1.yml
 A configs/looped/A_loop.yml
 A configs/looped/A_loop_hq.yml
 A configs/looped/A_loop_rms.yml
 A configs/looped/A_loop_rms_lr3.yml
 A configs/looped/B_c1.yml
 A configs/looped/B_loop.yml
 A configs/looped/C_c1.yml
 A configs/looped/C_loop.yml
 A configs/looped/satext_train_dataset.txt
 A eval_looped.py
 A looped_eval/__init__.py
 A looped_eval/data.py
 A looped_eval/metrics.py
 A looped_eval/noise.py
 A looped_eval/pipeline.py
 A looped_eval/summarize.py
 M models/lightningdit.py
 A stage0/assert_equivalence.py
 A stage0/block_probe.py
 A stage0/common.py
 A stage0/crosscheck_upstream.py
 A stage0/repeat_skip.py
 A stage0/repro_variants.py
 A stage0/teacher_gap.py
 A tests/gpu_feedback_grad_check.py
 A tests/gpu_zero_fuse_equiv.py
 A tests/test_eval_core.py
 A tests/test_looped.py
 A tools/make_satext_list.py
 M train_vosr_distill.py
 M vosr.py
516f292b99cf23c76fdc33351e86dc4f97711fe8
tests/gpu_feedback_grad_check.py:1:"""GPU check for FB-01 (not collected by pytest; run first when GPUs return).
tests/gpu_feedback_grad_check.py:99:        loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, decode_fn, lpips_fn, n_loops=n_loops,
models/lightningdit.py:530:        self._fresh_autocast_casts()
models/lightningdit.py:547:    def _fresh_autocast_casts(self):
models/lightningdit.py:554:            torch.clear_autocast_cache()
models/lightningdit.py:578:        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
models/lightningdit.py:600:                torch.clear_autocast_cache()
models/lightningdit.py:660:    def forward_flexible(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
models/lightningdit.py:667:        assert H == W, "forward_flexible currently only supports square inputs"
models/lightningdit.py:671:        self._fresh_autocast_casts()
vosr.py:301:    def loss_set_c(self, model, lq, hq, z, model_tea, gt_pix, decode_fn, lpips_fn, n_loops=1, lambda_recon=0.5):
tests/test_looped.py:73:        f0 = m0.forward_flexible if flexible else m0.forward
tests/test_looped.py:74:        f1 = m1.forward_flexible if flexible else m1.forward
tests/test_looped.py:87:        f1 = m1.forward_flexible if flexible else m1.forward
tests/test_looped.py:100:        m0.forward_flexible(x, t, r, z, n_loops=2)
tests/test_looped.py:260:        loss, _, terms = vosr.loss_set_c(s, lq, hq, z, te, gt, decode_fn, lpips_fn, n_loops=n_loops, lambda_recon=0.5)
tests/test_looped.py:373:        ref = (m0.forward_flexible if flexible else m0)(x, t, r, z)
tests/test_looped.py:374:        f = m_rms.forward_flexible if flexible else m_rms
tests/test_looped.py:575:        ref = (m0.forward_flexible if flexible else m0)(x, t, r, z)
tests/test_looped.py:576:        f = m.forward_flexible if flexible else m
tests/test_looped.py:588:        f = m.forward_flexible if flexible else m
tests/test_looped.py:709:        assert torch.equal(m.forward_flexible(x, t, r, z), mu.forward_flexible(x, t, r, z))
tests/test_looped.py:741:def test_loss_set_b_with_hq_feedback_runs():
tests/test_looped.py:772:# ---------------- FB-01: bf16 autocast weight-cast cache vs. no-grad earlier passes ----------------
tests/test_looped.py:851:            loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, decode_fn, lpips_fn, n_loops=n_loops)
tests/test_looped.py:894:# ---------------- FB-01 round 2: every gradient call self-contained (entry clear) ----------------
tests/test_looped.py:903:    """Run set C through the real vosr.loss_set_c inside one bf16 autocast context; return the graph-
tests/test_looped.py:926:        loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, lambda zl: dec(zl / 0.18215), lpips_fn, n_loops=n_loops,
tests/test_looped.py:983:                    m.forward_flexible(x2, t2, r2, z2, n_loops=1)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:15:Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (upstream = HEAD 516f292; nothing committed). Your round-1 report: /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md (final answer near the end). It had one finding, FB-01 (BLOCKER): under bf16 autocast the eager feedback modules (`loop_fuse`, `loop_embed`) receive no gradient when n_loops >= 3, because autocast caches the cast of their weights on first use under no_grad in a non-final pass and the final pass reuses the cached, graph-less cast. The project lead reproduced it independently (eager mode: also block weights for n_loops >= 2; with torch.compile on: only the feedback modules).
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:18:- Fix at the model level, in `LightningDiT._loop_blocks_and_head` (`models/lightningdit.py`): immediately before the final pass of a multi-pass call, when gradients were enabled at entry and autocast is active (CUDA or CPU), call `torch.clear_autocast_cache()`, so the final pass re-casts every weight it touches with a graph. The default path (n_loops == 1, or no grad, or no autocast) is untouched.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:26:1. FB-01: is the fix present, correct and complete? Quote file:line. Mark RESOLVED, PARTIAL or NOT RESOLVED. Probe it yourself if you can (CPU bf16 autocast, eager and compiled). Check specifically:
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:35:Format: FB-01 status with evidence; "Regressions"; "Tests"; "New issues" (say "none" where there are none). Finish with a final line that begins with the token `G2F-R2-VERDICT-W7J4:` followed by a space and exactly one word, PASS or FINDINGS. PASS means FB-01 is RESOLVED and there are no new BLOCKER/MAJOR issues.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:191:+        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:213:+                torch.clear_autocast_cache()
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:241:-    def forward_flexible(self, x, t, r=None, z=None):
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:242:+    def forward_flexible(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:251:         assert H == W, "forward_flexible currently only supports square inputs"
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:283:+"""GPU check for FB-01 (not collected by pytest; run first when GPUs return): the released VOSR_0.5B_os
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:339:+n_loops in {1,2,4,8}, through forward and forward_flexible, fp32 and bf16 autocast. Exits non-zero on failure.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:388:+                ref_flex = m0.forward_flexible(x, t, r, z).float()
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:391:+                    df = (m1.forward_flexible(x, t, r, z, n_loops=n).float() - ref_flex).abs().max().item()
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:392:+                    print(f'{mode} {dtype_name} n_loops={n}: max|diff| forward={d:.3e} forward_flexible={df:.3e} (|ref| max {ref.abs().max().item():.3f})')
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:394:+                                 for name, v in (('forward', d), ('forward_flexible', df)) if v != 0]
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:478:+        f0 = m0.forward_flexible if flexible else m0.forward
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:479:+        f1 = m1.forward_flexible if flexible else m1.forward
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:492:+        f1 = m1.forward_flexible if flexible else m1.forward
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:505:+        m0.forward_flexible(x, t, r, z, n_loops=2)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:665:+        loss, _, terms = vosr.loss_set_c(s, lq, hq, z, te, gt, decode_fn, lpips_fn, n_loops=n_loops, lambda_recon=0.5)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:778:+        ref = (m0.forward_flexible if flexible else m0)(x, t, r, z)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:779:+        f = m_rms.forward_flexible if flexible else m_rms
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:980:+        ref = (m0.forward_flexible if flexible else m0)(x, t, r, z)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:981:+        f = m.forward_flexible if flexible else m
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:993:+        f = m.forward_flexible if flexible else m
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:1114:+        assert torch.equal(m.forward_flexible(x, t, r, z), mu.forward_flexible(x, t, r, z))
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:1146:+def test_loss_set_b_with_hq_feedback_runs():
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:1177:+# ---------------- FB-01: bf16 autocast weight-cast cache vs. no-grad earlier passes ----------------
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:1256:+            loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, decode_fn, lpips_fn, n_loops=n_loops)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:1323:1. Correctness of `hq`/`both`: is z_t the right slice of the input for every caller (training losses in vosr.py for sets A, B, C; `sample_onestep` with n_steps > 1; the evaluation pipeline; `forward` and `forward_flexible`)? Is t broadcast per sample correctly, with the right dtype under bf16 autocast? Is the head for non-final passes really gradient-free, and can gradient leak into earlier passes through z_hat, x0, c or the detached inputs? Does the last pass keep every gradient path it should have (x_embedder, time embedders, DINOv2 projection, loop_embed, loop_fuse)? Any shape, channel-count or patch-size assumption that breaks for `forward_flexible` at non-default resolution?
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:1332:Quote file:line. No style, naming or refactoring remarks. For each finding: id (FB-01, ...), severity (BLOCKER = wrong numbers or a broken arm; MAJOR = likely to mislead or fail in a real run; MINOR = worth fixing, does not change conclusions), evidence, a concrete failure scenario, and the smallest fix. Most severe first. Under "Verified correct", one line each for the important things you checked and found right. Under "Regressions against previously passed behaviour" say "none" or list them.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:1613:### FB-01 — BLOCKER — bf16 autocast silently drops feedback gradients at depths 3–4
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:1652:FB-01 also invalidates the earlier hidden-training gradient conclusion: under production bf16, `loop_fuse` receives no gradient on depth-3/4 steps. No state-dict, output, RNG, head-count, evaluation, or manifest regression was found.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:1659:### FB-01 — BLOCKER — bf16 autocast silently drops feedback gradients at depths 3–4
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:1698:FB-01 also invalidates the earlier hidden-training gradient conclusion: under production bf16, `loop_fuse` receives no gradient on depth-3/4 steps. No state-dict, output, RNG, head-count, evaluation, or manifest regression was found.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:1939:   568	        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:1961:   590	                torch.clear_autocast_cache()
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:2021:   650	    def forward_flexible(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:2028:   657	        assert H == W, "forward_flexible currently only supports square inputs"
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:2402:   301	    def loss_set_c(self, model, lq, hq, z, model_tea, gt_pix, decode_fn, lpips_fn, n_loops=1, lambda_recon=0.5):
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:2452:vosr.py:301:    def loss_set_c(self, model, lq, hq, z, model_tea, gt_pix, decode_fn, lpips_fn, n_loops=1, lambda_recon=0.5):
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:2495:train_vosr_distill.py:927:                        loss, loss_backward, terms = vosr.loss_set_c(model, lq, hq, z, model_tea, hq_pix, decode_fn, lpips_loss_fn,
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:2913:   568	        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:2935:   590	                torch.clear_autocast_cache()
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:2995:   650	    def forward_flexible(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3002:   657	        assert H == W, "forward_flexible currently only supports square inputs"
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3108:   927	                        loss, loss_backward, terms = vosr.loss_set_c(model, lq, hq, z, model_tea, hq_pix, decode_fn, lpips_loss_fn,
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3333:   301	    def loss_set_c(self, model, lq, hq, z, model_tea, gt_pix, decode_fn, lpips_fn, n_loops=1, lambda_recon=0.5):
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3350:/bin/bash -lc "rg -n \"autocast|clear_autocast|cosine|gradient|grad_check|loss_set|compile|dynamo|negative|cache\" tests/test_looped.py && nl -ba tests/test_looped.py | sed -n '560,895p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3358:260:        loss, _, terms = vosr.loss_set_c(s, lq, hq, z, te, gt, decode_fn, lpips_fn, n_loops=n_loops, lambda_recon=0.5)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3363:741:def test_loss_set_b_with_hq_feedback_runs():
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3364:772:# ---------------- FB-01: bf16 autocast weight-cast cache vs. no-grad earlier passes ----------------
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3373:851:            loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, decode_fn, lpips_fn, n_loops=n_loops)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3394:   575	        ref = (m0.forward_flexible if flexible else m0)(x, t, r, z)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3395:   576	        f = m.forward_flexible if flexible else m
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3407:   588	        f = m.forward_flexible if flexible else m
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3528:   709	        assert torch.equal(m.forward_flexible(x, t, r, z), mu.forward_flexible(x, t, r, z))
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3560:   741	def test_loss_set_b_with_hq_feedback_runs():
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3591:   772	# ---------------- FB-01: bf16 autocast weight-cast cache vs. no-grad earlier passes ----------------
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3670:   851	            loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, decode_fn, lpips_fn, n_loops=n_loops)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3713:/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 python -c \"import torch; print('torch', torch.__version__, 'cuda_available', torch.cuda.is_available(), 'bf16_cpu_autocast', hasattr(torch, 'clear_autocast_cache'))\" && PYTHONDONTWRITEBYTECODE=1 TORCHDYNAMO_DISABLE=1 PYTHONPATH=. pytest -q tests/test_looped.py -k 'autocast_bf16_all_gradients_present or autocast_gradients_match_fp32_direction or loss_sets_under_autocast_train_feedback' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3719:    import torch; print('torch', torch.__version__, 'cuda_available', torch.cuda.is_available(), 'bf16_cpu_autocast', hasattr(torch, 'clear_autocast_cache'))
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:3781:/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 python -c \"import torch; print('torch', torch.__version__, 'cuda_available', torch.cuda.is_available(), 'clear_cache', hasattr(torch, 'clear_autocast_cache'))\" && PYTHONDONTWRITEBYTECODE=1 TORCHDYNAMO_DISABLE=1 PYTHONPATH=. pytest -q tests/test_looped.py -k 'autocast_bf16_all_gradients_present or autocast_gradients_match_fp32_direction or loss_sets_under_autocast_train_feedback' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:4438:   260	        loss, _, terms = vosr.loss_set_c(s, lq, hq, z, te, gt, decode_fn, lpips_fn, n_loops=n_loops, lambda_recon=0.5)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:4489:   772	# ---------------- FB-01: bf16 autocast weight-cast cache vs. no-grad earlier passes ----------------
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:4568:   851	            loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, decode_fn, lpips_fn, n_loops=n_loops)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5305:/bin/bash -lc "rg -n \"clear_autocast_cache|monkeypatch.*clear|stub|negative control\" tests models . -g '*.py'; git diff --unified=30 models/lightningdit.py | sed -n '200,360p'; git diff --no-index /dev/null tests/test_looped.py | tail -n 160" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5307:models/lightningdit.py:590:                torch.clear_autocast_cache()
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5312:./models/lightningdit.py:590:                torch.clear_autocast_cache()
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5389:+        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5411:+                torch.clear_autocast_cache()
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5471:-    def forward_flexible(self, x, t, r=None, z=None):
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5472:+    def forward_flexible(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5485:+def test_loss_set_b_with_hq_feedback_runs():
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5516:+# ---------------- FB-01: bf16 autocast weight-cast cache vs. no-grad earlier passes ----------------
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5595:+            loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, decode_fn, lpips_fn, n_loops=n_loops)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5659:    87	        f1 = m1.forward_flexible if flexible else m1.forward
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5672:   100	        m0.forward_flexible(x, t, r, z, n_loops=2)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5743:     1	"""GPU check for FB-01 (not collected by pytest; run first when GPUs return): the released VOSR_0.5B_os
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5793:     3	n_loops in {1,2,4,8}, through forward and forward_flexible, fp32 and bf16 autocast. Exits non-zero on failure.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5842:    52	                ref_flex = m0.forward_flexible(x, t, r, z).float()
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5845:    55	                    df = (m1.forward_flexible(x, t, r, z, n_loops=n).float() - ref_flex).abs().max().item()
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5846:    56	                    print(f'{mode} {dtype_name} n_loops={n}: max|diff| forward={d:.3e} forward_flexible={df:.3e} (|ref| max {ref.abs().max().item():.3f})')
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5848:    58	                                 for name, v in (('forward', d), ('forward_flexible', df)) if v != 0]
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5966:orig=torch.clear_autocast_cache
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5967:torch.clear_autocast_cache=lambda:None
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:5969:torch.clear_autocast_cache=orig
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:6007:## FB-01 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:6016:- Stubbing out `clear_autocast_cache()` made both feedback gradients disappear.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:6039:The smallest robust model-level correction is an additional cache clear at the beginning of every grad-enabled autocast `forward`/`forward_flexible`, before any prefix module, while retaining the pre-final clear for multi-pass calls.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:6068:None separate from the incomplete FB-01 fix.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:6070:G2F-R2-VERDICT-W7J4: FINDINGS
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:6073:## FB-01 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:6082:- Stubbing out `clear_autocast_cache()` made both feedback gradients disappear.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:6105:The smallest robust model-level correction is an additional cache clear at the beginning of every grad-enabled autocast `forward`/`forward_flexible`, before any prefix module, while retaining the pre-final clear for multi-pass calls.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:6134:None separate from the incomplete FB-01 fix.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md:6136:G2F-R2-VERDICT-W7J4: FINDINGS
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:27:1. Correctness of `hq`/`both`: is z_t the right slice of the input for every caller (training losses in vosr.py for sets A, B, C; `sample_onestep` with n_steps > 1; the evaluation pipeline; `forward` and `forward_flexible`)? Is t broadcast per sample correctly, with the right dtype under bf16 autocast? Is the head for non-final passes really gradient-free, and can gradient leak into earlier passes through z_hat, x0, c or the detached inputs? Does the last pass keep every gradient path it should have (x_embedder, time embedders, DINOv2 projection, loop_embed, loop_fuse)? Any shape, channel-count or patch-size assumption that breaks for `forward_flexible` at non-default resolution?
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:36:Quote file:line. No style, naming or refactoring remarks. For each finding: id (FB-01, ...), severity (BLOCKER = wrong numbers or a broken arm; MAJOR = likely to mislead or fail in a real run; MINOR = worth fixing, does not change conclusions), evidence, a concrete failure scenario, and the smallest fix. Most severe first. Under "Verified correct", one line each for the important things you checked and found right. Under "Regressions against previously passed behaviour" say "none" or list them.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:341:   217	- [x] **Forward pass and function names:** as section 4 describes. `inference_vosr_onestep.py` replaces `model.forward` with `forward_flexible`, so the loop must live in one routine that both call.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:666:2933:### EV-01 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:669:2971:### EV-04 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:671:2991:### EV-06 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:675:3014:### EV-01 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:678:3052:### EV-04 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:680:3072:### EV-06 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:685:2106:### EV-01 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:688:2144:### EV-04 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:690:2164:### EV-06 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:694:2187:### EV-01 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:697:2225:### EV-04 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:699:2245:### EV-06 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:703:3420:### EV-01 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:705:3438:### EV-06 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:710:3469:### EV-01 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:712:3487:### EV-06 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:722:2912:### EV-01 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:724:2930:### EV-06 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:729:2961:### EV-01 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:731:2979:### EV-06 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:736:3031:### EV-01 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:739:3069:### EV-04 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:741:3089:### EV-06 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:745:3112:### EV-01 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:748:3150:### EV-04 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:750:3170:### EV-06 — PARTIAL
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:882:+        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:927:-    def forward_flexible(self, x, t, r=None, z=None):
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:928:+    def forward_flexible(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:937:         assert H == W, "forward_flexible currently only supports square inputs"
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:1244:+                        loss, loss_backward, terms = vosr.loss_set_c(model, lq, hq, z, model_tea, hq_pix, decode_fn, lpips_loss_fn,
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:1389:+    def loss_set_c(self, model, lq, hq, z, model_tea, gt_pix, decode_fn, lpips_fn, n_loops=1, lambda_recon=0.5):
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:2005:   564	        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:2082:   641	    def forward_flexible(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:2089:   648	        assert H == W, "forward_flexible currently only supports square inputs"
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:2447:   301	    def loss_set_c(self, model, lq, hq, z, model_tea, gt_pix, decode_fn, lpips_fn, n_loops=1, lambda_recon=0.5):
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:3361:   927	                        loss, loss_backward, terms = vosr.loss_set_c(model, lq, hq, z, model_tea, hq_pix, decode_fn, lpips_loss_fn,
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:5012:   927	                        loss, loss_backward, terms = vosr.loss_set_c(model, lq, hq, z, model_tea, hq_pix, decode_fn, lpips_loss_fn,
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:5181:tests/test_looped.py:100:        m0.forward_flexible(x, t, r, z, n_loops=2)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:5204:tests/test_looped.py:260:        loss, _, terms = vosr.loss_set_c(s, lq, hq, z, te, gt, decode_fn, lpips_fn, n_loops=n_loops, lambda_recon=0.5)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:5660:   187	        self.model.forward = self.model.forward_flexible  # as the released script
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:6082:    62	    looped.forward = looped.forward_flexible
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:6188:    73	        f0 = m0.forward_flexible if flexible else m0.forward
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:6189:    74	        f1 = m1.forward_flexible if flexible else m1.forward
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:6202:    87	        f1 = m1.forward_flexible if flexible else m1.forward
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:6215:   100	        m0.forward_flexible(x, t, r, z, n_loops=2)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:6376:   260	        loss, _, terms = vosr.loss_set_c(s, lq, hq, z, te, gt, decode_fn, lpips_fn, n_loops=n_loops, lambda_recon=0.5)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:6489:   373	        ref = (m0.forward_flexible if flexible else m0)(x, t, r, z)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:6490:   374	        f = m_rms.forward_flexible if flexible else m_rms
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:6702:   575	        ref = (m0.forward_flexible if flexible else m0)(x, t, r, z)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:6703:   576	        f = m.forward_flexible if flexible else m
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:6715:   588	        f = m.forward_flexible if flexible else m
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:6836:   709	        assert torch.equal(m.forward_flexible(x, t, r, z), mu.forward_flexible(x, t, r, z))
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:6868:   741	def test_loss_set_b_with_hq_feedback_runs():
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:7006:   398	    plain.forward = plain.forward_flexible
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:7115:   507	    hq_model.forward = hq_model.forward_flexible
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:7120:   512	        plain.forward = plain.forward_flexible
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:7289:   575	        ref = (m0.forward_flexible if flexible else m0)(x, t, r, z)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:7290:   576	        f = m.forward_flexible if flexible else m
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:7302:   588	        f = m.forward_flexible if flexible else m
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:7511:/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r4_out.md:2837:15:Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (upstream = HEAD 516f292, nothing committed on top). Scope (new files): `eval_looped.py`, `looped_eval/*.py`, `stage0/*.py`, `tests/test_eval_core.py`. Your earlier reports: /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md and gate2_eval_r2_out.md (final answers near the end of each file). In round 2 you marked EV-02, EV-03 and EV-05 RESOLVED and EV-01, EV-04, EV-06 PARTIAL.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:7692:./vosr.py:301:    def loss_set_c(self, model, lq, hq, z, model_tea, gt_pix, decode_fn, lpips_fn, n_loops=1, lambda_recon=0.5):
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:7726:./tests/gpu_zero_fuse_equiv.py:47:                df = (m1.forward_flexible(x, t, r, z, n_loops=n).float() - ref_flex).abs().max().item()
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:7727:./tests/gpu_zero_fuse_equiv.py:48:                print(f'{dtype_name} n_loops={n}: max|diff| forward={d:.3e} forward_flexible={df:.3e} (|ref| max {ref.abs().max().item():.3f})')
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:7728:./tests/gpu_zero_fuse_equiv.py:49:                failures += [f'{dtype_name} n_loops={n} {name} max|diff|={v:.3e}' for name, v in (('forward', d), ('forward_flexible', df)) if v != 0]
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:7781:./tests/test_looped.py:100:        m0.forward_flexible(x, t, r, z, n_loops=2)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:7799:./tests/test_looped.py:260:        loss, _, terms = vosr.loss_set_c(s, lq, hq, z, te, gt, decode_fn, lpips_fn, n_loops=n_loops, lambda_recon=0.5)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:7858:./models/lightningdit.py:564:        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:7866:./models/lightningdit.py:641:    def forward_flexible(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:8443:36:Quote file:line. No style, naming or refactoring remarks. For each finding: id (FB-01, ...), severity (BLOCKER = wrong numbers or a broken arm; MAJOR = likely to mislead or fail in a real run; MINOR = worth fixing, does not change conclusions), evidence, a concrete failure scenario, and the smallest fix. Most severe first. Under "Verified correct", one line each for the important things you checked and found right. Under "Regressions against previously passed behaviour" say "none" or list them.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:8603:        out = m.forward_flexible(x, t, r, z, n_loops=3)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:8626:            _, passes = m.forward_flexible(x, t, r, z, n_loops=3, return_passes=True)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:8659: with torch.autocast('cpu',dtype=torch.bfloat16): out=m.forward_flexible(x,t,r,z,n_loops=3); loss=out.float().square().mean()
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:8691:/bin/bash -lc "rg -n \"def clear_autocast_cache|clear_autocast_cache\" /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch | head -30
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:8698:rg -n "clear_autocast_cache" /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/__init__.py /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/amp /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/cuda/amp | head -40' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:8711:/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/amp/autocast_mode.py:364:            torch.clear_autocast_cache()
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:8819:   364	            torch.clear_autocast_cache()
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:8977:### FB-01 — BLOCKER — bf16 autocast silently drops feedback gradients at depths 3–4
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:9016:FB-01 also invalidates the earlier hidden-training gradient conclusion: under production bf16, `loop_fuse` receives no gradient on depth-3/4 steps. No state-dict, output, RNG, head-count, evaluation, or manifest regression was found.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:9023:### FB-01 — BLOCKER — bf16 autocast silently drops feedback gradients at depths 3–4
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:9062:FB-01 also invalidates the earlier hidden-training gradient conclusion: under production bf16, `loop_fuse` receives no gradient on depth-3/4 steps. No state-dict, output, RNG, head-count, evaluation, or manifest regression was found.

exec
/bin/bash -lc "nl -ba models/lightningdit.py | sed -n '470,710p'; nl -ba vosr.py | sed -n '230,350p'; nl -ba train_vosr_distill.py | sed -n '850,960p'; tail -n 145 /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md; git diff --unified=45 HEAD -- models/lightningdit.py vosr.py train_vosr_distill.py" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
   470	        # self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
   471	
   472	        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
   473	        w = self.x_embedder.proj.weight.data
   474	        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
   475	        nn.init.constant_(self.x_embedder.proj.bias, 0)
   476	
   477	        # Initialize label embedding table:
   478	        # nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)
   479	
   480	        # Initialize timestep embedding MLP:
   481	        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
   482	        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
   483	        if self.auxiliary_time_cond:
   484	            nn.init.normal_(self.r_embedder.mlp[0].weight, std=0.02)
   485	            nn.init.normal_(self.r_embedder.mlp[2].weight, std=0.02)
   486	
   487	
   488	        nn.init.normal_(self.t_block[1].weight, std=0.02)
   489	
   490	        # Zero-out output layers:
   491	        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
   492	        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
   493	        nn.init.constant_(self.final_layer.linear.weight, 0)
   494	        nn.init.constant_(self.final_layer.linear.bias, 0)
   495	
   496	    def unpatchify(self, x):
   497	        """
   498	        x: (N, T, patch_size**2 * C)
   499	        imgs: (N, H, W, C)
   500	        """
   501	        c = self.out_channels
   502	        p = self.x_embedder.patch_size[0]
   503	        h = w = int(x.shape[1] ** 0.5)
   504	        assert h * w == x.shape[1]
   505	
   506	        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
   507	        x = torch.einsum('nhwpqc->nchpwq', x)
   508	        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
   509	        return imgs
   510	
   511	    def enable_fused_attn(self):
   512	        for block in self.blocks:
   513	            block.attn.fused_attn = True
   514	            block.cross_attn.fused_attn = True
   515	            
   516	    
   517	    def disable_fused_attn(self):
   518	        for block in self.blocks:
   519	            block.attn.fused_attn = False
   520	            block.cross_attn.fused_attn = False
   521	
   522	    def forward(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
   523	        """
   524	        Forward pass of LightningDiT.
   525	        x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
   526	        t: (N,) tensor of diffusion timesteps
   527	        r: (N,) tensor of auxiliary timesteps (shortcut endpoint)
   528	        """
   529	
   530	        self._fresh_autocast_casts()
   531	        x_in = x
   532	        x = self.x_embedder(x)
   533	        t_raw = t                                                        # (N,) save raw timestep
   534	        t = self.t_embedder(t)                                          # (N, D)
   535	        r = self.r_embedder(r)*(t_raw-r).unsqueeze(-1) if self.r_embedder is not None else 0    # (N, D)
   536	        c = t + r                                                        # (N, D)
   537	
   538	        c0 = self.t_block(c)
   539	
   540	        if self.z_dims is not None:
   541	            z = z[0]
   542	            z = self.layer_norm(z)  
   543	            z = self.mlp_ca(z)  
   544	
   545	        return self._loop_blocks_and_head(x, c0, c, z, self.feat_rope, n_loops, return_passes, x_in, t_raw)
   546	
   547	    def _fresh_autocast_casts(self):
   548	        """Looped models only: a gradient call under autocast starts from an empty autocast cast cache.
   549	        Autocast caches the low-precision cast of a weight at its first use in the autocast context, also
   550	        under no_grad (earlier no-grad calls, e.g. RCGM rollouts, or earlier loop passes); reusing such a
   551	        graph-less cast in a gradient call would cut that weight out of backward. Values are unchanged."""
   552	        if ((self.loop_fuse is not None or self.loop_embed is not None)
   553	                and torch.is_grad_enabled() and _autocast_active()):
   554	            torch.clear_autocast_cache()
   555	
   556	    def _loop_state(self, h, eps=1e-6):
   557	        if self.loop_state_norm == 'rms':
   558	            hf = h.float()
   559	            return (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(h.dtype)
   560	        return h
   561	
   562	    def _feedback(self, h, u_prev, x_in, t_raw):
   563	        """Added to the anchor on pass k > 1, from pass k-1's hidden state h and head output u_prev."""
   564	        f = None
   565	        if self.loop_fuse is not None:
   566	            f = self.loop_fuse(self._loop_state(h))
   567	        if self.loop_embed is not None:
   568	            # Clean-latent estimate z_t - t * u_prev, z_t = noisy-latent half of the input cat([lq, z_t]).
   569	            # Deliberately t, not (t - r): it is always an estimate of the clean latent, also for calls with
   570	            # r > 0 or r = t; at the one-step point (t=1, r=0) it equals z_t - (t - r) * u.
   571	            z_t = x_in[:, -self.out_channels:]
   572	            z_hat = z_t - t_raw.reshape(-1, 1, 1, 1).to(z_t.dtype) * u_prev
   573	            e = self.loop_embed(z_hat)
   574	            f = e if f is None else f + e
   575	        return f
   576	
   577	    def _loop_blocks_and_head(self, x0, c0, c, z, feat_rope, n_loops=1, return_passes=False, x_in=None, t_raw=None):
   578	        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
   579	        anchor tokens x0 (pass k>1 input: x0 + feedback from pass k-1, see _feedback); head on the
   580	        last pass (and, without gradient, on earlier passes when the feedback or return_passes needs it).
   581	        Only the last pass carries gradient; an enclosing no_grad is respected."""
   582	        n_loops = int(n_loops)
   583	        if n_loops < 1:
   584	            raise ValueError(f"n_loops must be >= 1, got {n_loops}")
   585	        if n_loops > 1 and self.loop_fuse is None and self.loop_embed is None:
   586	            raise ValueError("n_loops > 1 requires a model built with loop_fuse=True")
   587	        use_checkpoint = self.use_checkpoint
   588	        grad_enabled = torch.is_grad_enabled()
   589	        hidden, outputs = [], []
   590	        h = u_prev = None
   591	        for k in range(n_loops):
   592	            last = (k == n_loops - 1)
   593	            # Non-last passes see detached inputs: numerically identical, and they then hit the same
   594	            # torch.compile graphs as other no-grad calls (requires_grad is part of the guards).
   595	            xa, ca, za = (x0, c0, z) if last else (x0.detach(), c0.detach(), _detach(z))
   596	            if last and k > 0 and grad_enabled and _autocast_active():
   597	                # Autocast caches the low-precision cast of a weight at its first use inside the autocast
   598	                # context, also under no_grad. Casts made in the earlier (no-grad) passes carry no graph;
   599	                # reusing them here would cut those weights out of backward. Re-cast for the last pass.
   600	                torch.clear_autocast_cache()
   601	            with torch.set_grad_enabled(grad_enabled and last):
   602	                x = xa if h is None else xa + self._feedback(h, u_prev, x_in, t_raw)
   603	                for block in self.blocks:
   604	                    if use_checkpoint:
   605	                        x = checkpoint(block, x, ca, za, feat_rope, use_reentrant=True)
   606	                    else:
   607	                        x = block(x, ca, za, feat_rope)
   608	                h = x
   609	                if last:
   610	                    x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
   611	                    out = self.unpatchify(x)                  # (N, out_channels, H, W)
   612	                elif self.loop_embed is not None or return_passes:
   613	                    with torch.no_grad():
   614	                        u_prev = self.unpatchify(self.final_layer(h, c.detach())).detach()
   615	                if return_passes:
   616	                    hidden.append(h.detach())
   617	                    outputs.append(out.detach() if last else u_prev)
   618	        if return_passes:
   619	            return out, {"hidden": hidden, "outputs": outputs}
   620	        return out
   621	    
   622	    def _get_dynamic_rope(self, hw_seq_len, device, dtype):
   623	        """
   624	        Dynamically generate RoPE for variable-size inputs.
   625	
   626	        Args:
   627	            hw_seq_len: patch grid side length (H // patch_size)
   628	            device: target device
   629	            dtype: target dtype
   630	        Returns:
   631	            A temporary RoPE forward callable.
   632	        """
   633	        if not self.use_rope:
   634	            return None
   635	
   636	        half_head_dim = self.hidden_size // self.num_heads // 2
   637	        pt_seq_len = self.x_embedder.img_size[0] // self.patch_size
   638	
   639	        from einops import repeat
   640	        theta = 10000
   641	        freqs = 1. / (theta ** (torch.arange(0, half_head_dim, 2, device=device)[:(half_head_dim // 2)].float() / half_head_dim))
   642	
   643	        t = torch.arange(hw_seq_len, device=device).float() / hw_seq_len * pt_seq_len
   644	
   645	        freqs = torch.einsum('..., f -> ... f', t, freqs)
   646	        freqs = repeat(freqs, '... n -> ... (n r)', r=2)
   647	
   648	        from .pos_embed import broadcat
   649	        freqs = broadcat((freqs[:, None, :], freqs[None, :, :]), dim=-1)
   650	
   651	        freqs_cos = freqs.cos().view(-1, freqs.shape[-1]).to(dtype)
   652	        freqs_sin = freqs.sin().view(-1, freqs.shape[-1]).to(dtype)
   653	
   654	        def dynamic_rope_fn(t_input):
   655	            from .pos_embed import rotate_half
   656	            return t_input * freqs_cos + rotate_half(t_input) * freqs_sin
   657	
   658	        return dynamic_rope_fn
   659	
   660	    def forward_flexible(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
   661	        """
   662	        Forward pass that supports variable input sizes.
   663	        Unlike the standard forward, this dynamically generates RoPE
   664	        to accommodate the current input resolution.
   665	        """
   666	        N, C, H, W = x.shape
   667	        assert H == W, "forward_flexible currently only supports square inputs"
   668	
   669	        current_hw_seq_len = H // self.patch_size
   670	
   671	        self._fresh_autocast_casts()
   672	        x_in = x
   673	        x = self.x_embedder(x)   # (N, T, D)
   674	        t_raw = t   
   675	        t = self.t_embedder(t)                                          # (N, D)
   676	        r = self.r_embedder(r)*(t_raw-r).unsqueeze(-1) if self.r_embedder is not None else 0    # (N, D)
   677	        c = t + r                                                        # (N, D)
   678	
   679	        c0 = self.t_block(c)
   680	
   681	        if self.z_dims is not None and z is not None:
   682	            z = z[0]
   683	            z = self.layer_norm(z)  
   684	            z = self.mlp_ca(z)
   685	
   686	        if self.use_rope:
   687	            train_hw_seq_len = self.x_embedder.img_size[0] // self.patch_size
   688	            if current_hw_seq_len != train_hw_seq_len:
   689	                feat_rope = self._get_dynamic_rope(current_hw_seq_len, x.device, x.dtype)
   690	            else:
   691	                feat_rope = self.feat_rope
   692	        else:
   693	            feat_rope = None
   694	
   695	        return self._loop_blocks_and_head(x, c0, c, z, feat_rope, n_loops, return_passes, x_in, t_raw)
   696	
   697	  
   698	
   699	def interpolate_pos_embed_2d(pos_embed, new_size, old_size):
   700	    """
   701	    Interpolate 2D positional embeddings via bicubic resize.
   702	    pos_embed: [1, old_H*old_W, D]
   703	    new_size: (new_H, new_W)
   704	    old_size: (old_H, old_W)
   705	    """
   706	    if new_size == old_size:
   707	        return pos_embed
   708	
   709	    old_H, old_W = old_size
   710	    new_H, new_W = new_size
   230	                dt = t_step_ - t_next_
   231	
   232	                torch.cuda.set_rng_state(rng_state)
   233	                inp_step = torch.cat([lq_mixed, z_cur], dim=1)
   234	                v_step = model(inp_step, t=t_step_.reshape(-1), r=t_next_.reshape(-1), z=z_mixed, n_loops=n_loops)
   235	
   236	                z_cur = z_cur - dt * v_step
   237	                Ft_tar = Ft_tar + v_step * dt
   238	
   239	            d = (t_ - r_).clamp(min=1e-6)
   240	            near_mask = (t_ < (r_ + delta + 1e-6))
   241	            cof_l = torch.where(near_mask, torch.ones_like(t_), d / delta)
   242	            cof_r = torch.where(near_mask, 1.0 / d, torch.ones_like(t_) / delta)
   243	
   244	            correction = (u_current.detach() * cof_l - Ft_tar * cof_r) - v
   245	            correction = correction.clamp(min=-1.0, max=1.0)
   246	            rcgm_target = u_current.detach() - correction
   247	
   248	        u_loss = ((u_current - stopgrad(rcgm_target)) ** 2).mean()
   249	        return u_loss
   250	
   251	    def loss_fm_distill_rcgm_improved(self, model, lq, hq, z=None, model_tea=None, n_loops=1, return_terms=False):
   252	        B, device = hq.size(0), hq.device
   253	        DELTA_T = getattr(self.args, 'rcgm_delta_t', 0.01)
   254	        RCGM_N = getattr(self.args, 'rcgm_n_steps', 2)
   255	        t, r = self.sample_t_r_v1(B, device)
   256	        t_ = rearrange(t, "b -> b 1 1 1")
   257	        r_ = rearrange(r, "b -> b 1 1 1")
   258	
   259	        cond_strength_aelq = torch.sigmoid(torch.randn(B, device=device) * self.args.cond_strength_aelq_list[1] + self.args.cond_strength_aelq_list[0])
   260	        cond_strength_aelq = rearrange(cond_strength_aelq, "b -> b 1 1 1")
   261	
   262	        eps = torch.randn_like(lq)
   263	        _, lq_weak, lq_noised, lq_mixed, z_weak, z_noised, z_mixed = self._prepare_cfg_conditions_distill(B, device, lq, z, cond_strength_aelq)
   264	
   265	        z_t = (1 - t_) * hq + t_ * eps
   266	        v_target = eps - hq
   267	        inp_mixed = torch.cat([lq_mixed, z_t], dim=1)
   268	
   269	        v = self._teacher_target(model, model_tea, t, t_, lq_noised, lq_weak, z_t, z_noised, z_weak, z_mixed, v_target)
   270	
   271	        rng_state = torch.cuda.get_rng_state()
   272	        v_current = model(inp_mixed, t=t, r=t, z=z_mixed, n_loops=n_loops)
   273	        v_loss = ((v_current - v) ** 2).mean()
   274	
   275	        u_loss = self._rcgm_consistency(model, rng_state, inp_mixed, lq_mixed, z_t, z_mixed, t, r, t_, r_, v, DELTA_T, RCGM_N, n_loops=n_loops)
   276	
   277	        loss = v_loss + self.u_weight * u_loss
   278	        if return_terms:
   279	            return loss, loss, {"v_loss": v_loss.detach(), "u_loss": u_loss.detach()}
   280	        return loss, loss
   281	
   282	    def loss_recon_onestep(self, model, lq, z, gt_pix, decode_fn, lpips_fn, n_loops=1, lpips_weight=2.0):
   283	        """Loss set A: one-step sample at (t=1, r=0) from the clean LQ latent and full DINOv2
   284	        features (as at inference), decoded by the frozen decoder; pixel MSE + lpips_weight * LPIPS.
   285	        decode_fn: latent (model scale) -> pixels in [-1, 1]; gt_pix in [-1, 1];
   286	        lpips_fn takes two images in [0, 1]."""
   287	        B, device = lq.size(0), lq.device
   288	        eps = torch.randn_like(lq)
   289	        t = torch.ones(B, device=device)
   290	        r = torch.zeros(B, device=device)
   291	        u = model(torch.cat([lq, eps], dim=1), t=t, r=r, z=z, n_loops=n_loops)
   292	        z_hat = eps - u                                   # = sample_onestep with n_steps=1
   293	        with torch.autocast(device_type=device.type, enabled=False):
   294	            pred = decode_fn(z_hat.float())               # [-1, 1], not clamped (keeps gradient)
   295	            gt = gt_pix.float()
   296	            mse = ((pred - gt) ** 2).mean()
   297	            lp = lpips_fn(((pred + 1) / 2).clamp(0, 1), ((gt + 1) / 2).clamp(0, 1)).mean()
   298	        loss = mse + lpips_weight * lp
   299	        return loss, {"recon_mse": mse.detach(), "recon_lpips": lp.detach()}
   300	
   301	    def loss_set_c(self, model, lq, hq, z, model_tea, gt_pix, decode_fn, lpips_fn, n_loops=1, lambda_recon=0.5):
   302	        """Loss set C: released RCGM distillation loss (set B) + lambda_recon * set A, the A term
   303	        from one extra student call at (1, 0) with the same n_loops."""
   304	        loss_b, _, terms = self.loss_fm_distill_rcgm_improved(model, lq, hq, z, model_tea=model_tea, n_loops=n_loops, return_terms=True)
   305	        loss_a, terms_a = self.loss_recon_onestep(model, lq, z, gt_pix, decode_fn, lpips_fn, n_loops=n_loops)
   306	        loss = loss_b + lambda_recon * loss_a
   307	        terms.update(terms_a)
   308	        terms.update({"loss_b": loss_b.detach(), "loss_a": loss_a.detach()})
   309	        return loss, loss, terms
   310	
   311	    
   312	
   313	    # ──────────────────── Sampling ──────────────────── #
   314	
   315	    @torch.no_grad()
   316	    def sample_onestep(self, model, lq, venc_fea=None, n_steps: int = 8, schedule: str = "linear", n_loops: int = 1, noise=None):
   317	        B, device = lq.size(0), lq.device
   318	        z = torch.randn_like(lq) if noise is None else noise.to(device=lq.device, dtype=lq.dtype)
   319	
   320	        if schedule == "linear":
   321	            t_seq = torch.linspace(1., 0., n_steps + 1, device=device)
   322	        elif schedule == "cosine":
   323	            t_seq = torch.cos(torch.linspace(0, np.pi / 2, n_steps + 1, device=device))
   324	        else:
   325	            raise ValueError("schedule must be 'linear' or 'cosine'")
   326	
   327	        for i in range(n_steps):
   328	            t_cur, t_next = t_seq[i], t_seq[i + 1]
   329	            inp = torch.cat([lq, z], dim=1)
   330	            u = model(inp, t_cur.repeat(B), t_next.repeat(B), venc_fea, n_loops=n_loops)
   331	            z = z - (t_cur - t_next) * u
   332	
   333	        return z
   334	
   335	    
   336	
   337	    @torch.no_grad()
   338	    def sample_multistep_fm(self, model, lq, venc_fea=None, n_steps: int = 25, schedule: str = "linear", noise=None):
   339	        B, device = lq.size(0), lq.device
   340	
   341	        eps = torch.randn_like(lq) if noise is None else noise.to(device=lq.device, dtype=lq.dtype)
   342	
   343	        # CFG condition preparation (cfg_ratio > 0 always)
   344	        weak_cond_strength_aelq = (self.args.weak_cond_strength_aelq_list[0] + self.args.weak_cond_strength_aelq_list[1]) / 2.
   345	        lq_weak = self.interpolate(lq, torch.zeros_like(lq), weak_cond_strength_aelq, self.interp_type)
   346	
   347	        # weak_cond_strength_venc=0 => venc_fea_weak is zeros; cond_strength_venc=1 => venc_fea unchanged
   348	        if isinstance(venc_fea, (list, tuple)):
   349	            venc_fea_weak = [torch.zeros_like(fea) for fea in venc_fea]
   350	        else:
   850	    losses = 0.0
   851	    mse_losses = 0.0
   852	
   853	    # initial_global_step = 0
   854	    initial_global_step = global_step 
   855	
   856	    # Training loop
   857	    progress_bar = tqdm(
   858	        range(0, args.max_train_steps),
   859	        initial=initial_global_step,
   860	        desc="Steps",
   861	        # Only show the progress bar once on each machine.
   862	        disable=not accelerator.is_local_main_process,
   863	    )
   864	    progress_bar.set_description("Training")
   865	    epoch = 0
   866	    unwrapped_model_ae = accelerator.unwrap_model(model_ae)
   867	    
   868	    
   869	    unwrapped_venc = accelerator.unwrap_model(venc)
   870	    if args.ae_type == "qwen":
   871	        latents_mean = (
   872	            torch.tensor(unwrapped_model_ae.config.latents_mean)
   873	            .view(1, unwrapped_model_ae.config.z_dim, 1, 1)
   874	            .to(unwrapped_model_ae.device, unwrapped_model_ae.dtype)
   875	        )
   876	        latents_std = 1.0 / torch.tensor(unwrapped_model_ae.config.latents_std).view(1, unwrapped_model_ae.config.z_dim, 1, 1).to(
   877	            unwrapped_model_ae.device, unwrapped_model_ae.dtype
   878	        )
   879	
   880	    gc.disable()
   881	    step_terms, step_t0 = [], time.time()
   882	    
   883	    while global_step < args.max_train_steps:
   884	        epoch += 1
   885	        
   886	        if epoch > 1:
   887	            gc.collect()
   888	            torch.cuda.empty_cache()
   889	            
   890	        for batch in train_dataloader:
   891	
   892	            hq = batch["hq"].to(accelerator.device, non_blocking=True)
   893	            with torch.no_grad():
   894	                _, lq = degradation.degrade_process(hq, resize_bak=True)
   895	                hq, lq = hq*2-1, lq*2-1
   896	
   897	            with torch.no_grad():
   898	                with accelerator.autocast():
   899	                    raw_image = (0.5*lq + 0.5)*255 
   900	                    raw_image_ = preprocess_raw_image(raw_image, args)
   901	                    features, x_norm = unwrapped_venc.forward_with_features(raw_image_)
   902	                    z = [v for k, v in features.items() if k.startswith('layer_')]
   903	                    z[-1] = x_norm
   904	                    z = [z[i] for i in args.layer_dinov2b_list]
   905	                    
   906	            with accelerator.accumulate(model):
   907	                if global_step >= args.max_train_steps:
   908	                    break
   909	                    
   910	                hq_pix = hq  # ground-truth pixels in [-1, 1] (loss sets A/C)
   911	                n_loops = sample_n_loops(args.seed or 0, global_step, args.loop_max_depth) if args.loop else 1
   912	                with torch.no_grad():
   913	                    combined = torch.cat([lq, hq], dim=0)
   914	                    if args.ae_type == 'qwen':
   915	                        combined_latent = (unwrapped_model_ae.encode(combined).latent_dist.sample() - latents_mean) * latents_std
   916	                    elif args.ae_type == 'sd2':
   917	                        combined_latent = unwrapped_model_ae.encode(combined.to(unwrapped_model_ae.dtype)).latent_dist.sample() * unwrapped_model_ae.config.scaling_factor
   918	                    lq, hq = combined_latent.chunk(2, dim=0)
   919	                
   920	                terms = {}
   921	                with accelerator.autocast():
   922	                    if args.loss_set == 'A':
   923	                        loss, terms = vosr.loss_recon_onestep(model, lq, z, hq_pix, decode_fn, lpips_loss_fn, n_loops=n_loops)
   924	                        loss_backward = loss
   925	                    elif args.loss_set == 'C':
   926	                        assert args.distill_type == 'rcgm'
   927	                        loss, loss_backward, terms = vosr.loss_set_c(model, lq, hq, z, model_tea, hq_pix, decode_fn, lpips_loss_fn,
   928	                                                                     n_loops=n_loops, lambda_recon=args.lambda_recon)
   929	                    elif args.distill_type == 'shortcut':
   930	                        assert not args.loop, "looping is implemented for the rcgm loss only"
   931	                        loss, loss_backward = vosr.loss_fm_distill_shortcut_improved(model, lq, hq, z, model_tea=model_tea)
   932	                    elif args.distill_type == 'rcgm':
   933	                        loss, loss_backward, terms = vosr.loss_fm_distill_rcgm_improved(model, lq, hq, z, model_tea=model_tea,
   934	                                                                                         n_loops=n_loops, return_terms=True)
   935	                    else:
   936	                        raise ValueError(f"Invalid distill type: {args.distill_type}")
   937	                if args.step_log:
   938	                    step_terms.append({"loss": loss.detach(), **terms})
   939	
   940	                # Backward and optimize
   941	                accelerator.backward(loss_backward)
   942	                
   943	                if accelerator.sync_gradients and args.max_grad_norm > 0:
   944	                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
   945	                
   946	                optimizer.step()
   947	                optimizer.zero_grad(set_to_none=True)
   948	
   949	                if accelerator.sync_gradients:
   950	                    update_ema(ema, accelerator.unwrap_model(model), args.ema_decay)
   951	                    # update_ema(ema, model)
   952	                
   953	            # Checks if the accelerator has performed an optimization step behind the scenes
   954	            if accelerator.sync_gradients:
   955	                lr_scheduler.step()              
   956	                progress_bar.update(1)
   957	                if args.step_log:  # every rank joins the reduction; the main process writes
   958	                    terms_mean = step_log_terms(step_terms, lambda t: accelerator.reduce(t, reduction="mean"))
   959	                if args.step_log and accelerator.is_main_process:
   960	                    rec = {"step": global_step, "n_loops": n_loops, **terms_mean}
tea=T.LightningDiT(**{**T.KW,\"auxiliary_time_cond\":False}).requires_grad_(False)
v=T._vosr(); dec,lp=T._decoder_and_lpips()
lq,hq,z=torch.randn(2,4,8,8),torch.randn(2,4,8,8),[torch.randn(2,16,32)]
gt=torch.rand(2,3,16,16)*2-1
with T._bf16():
 lb,_=v.loss_fm_distill_rcgm_improved(m,lq,hq,z,model_tea=tea,n_loops=3)
 la,_=v.loss_recon_onestep(m,lq,z,gt,lambda q:dec(q/.18215),lp,n_loops=3)
la.backward()
ns=[\"x_embedder.proj.weight\",\"t_embedder.mlp.0.weight\",\"r_embedder.mlp.0.weight\",\"t_block.1.weight\",\"mlp_ca.fc1.weight\",\"blocks.0.attn.qkv.weight\",\"final_layer.linear.weight\",\"loop_fuse.weight\",\"loop_embed.proj.weight\"]
print({n:(m.get_parameter(n).grad is not None and bool(m.get_parameter(n).grad.abs().sum())) for n in ns})
'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 7966ms:
{'x_embedder.proj.weight': False, 't_embedder.mlp.0.weight': False, 'r_embedder.mlp.0.weight': False, 't_block.1.weight': False, 'mlp_ca.fc1.weight': False, 'blocks.0.attn.qkv.weight': True, 'final_layer.linear.weight': True, 'loop_fuse.weight': True, 'loop_embed.proj.weight': True}

codex
## FB-01 — PARTIAL

The fix is present at [models/lightningdit.py:586](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:586)-[590](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:590). It correctly clears graph-less casts before the final pass.

Direct validation succeeded:

- CPU bf16 eager: all feedback modes and `n_loops=2/3/4` received feedback, block, embedder and head gradients.
- CPU bf16 compiled test passed.
- CUDA bf16 eager tiny-model probe passed for all modes and depths.
- Stubbing out `clear_autocast_cache()` made both feedback gradients disappear.
- Clearing the cache did not invalidate an earlier call’s graph: after a later call cleared the cache, backward through only the earlier output still produced every expected gradient.

However, the fix is incomplete for the real set-C call sequence. Student prefix modules execute before the clear at [models/lightningdit.py:530](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:530)-[542](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:542). Set C executes all of set B and its no-grad rollouts before set A at [vosr.py:304](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:304)-[305](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:305); those rollouts are at [vosr.py:217](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:217)-[237](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:237).

For `n_loops=2/3/4`, the rollouts leave graph-less cached casts for the next set-A call’s prefix. The later clear is too late. Backpropagating only the set-A term after the exact set-B sequence produced:

```text
x_embedder.proj.weight      False
t_embedder.mlp.0.weight     False
r_embedder.mlp.0.weight     False
t_block.1.weight            False
mlp_ca.fc1.weight           False
blocks.0.attn.qkv.weight    True
final_layer.linear.weight   True
loop_fuse.weight            True
loop_embed.proj.weight      True
```

This reproduced under CPU bf16 eager, CPU compiled, and CUDA bf16 eager. The affine `layer_norm` parameter survives because LayerNorm is not autocast-cast, but the DINO MLP projection does not.

Thus set C silently omits the reconstruction-loss gradient for the input, time, auxiliary-time, conditioning-block and DINO projection weights. Aggregate gradients still exist from set B, masking the defect. This leaves the original BLOCKER only partially resolved.

The smallest robust model-level correction is an additional cache clear at the beginning of every grad-enabled autocast `forward`/`forward_flexible`, before any prefix module, while retaining the pre-final clear for multi-pass calls.

The existing condition is true for every production multi-pass gradient call: training enters autocast at [train_vosr_distill.py:921](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:921), accumulation does not disable gradients, and `k > 0` holds for depths 2–4. Its problem is placement, not a false condition. Depth 1 is safe in the current teacher-backed A/B/C ordering.

## Regressions

No numerical, RNG, or graph-lifetime regression was found:

- The `n_loops=1`, no-grad and non-autocast paths do not execute the clear.
- The upstream bit-identity test passed.
- With nonzero feedback, bf16 output was bit-identical with and without the clear, and RNG state was unchanged.
- HQ’s non-final head runs before the clear at [models/lightningdit.py:602](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:602)-[604](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:604), so its graph-less casts are removed before the final head.
- No Dynamo/Inductor recompilation concern was found; clearing the autocast cache does not clear compiled graphs.

Multiple live gradient calls can retain separate bf16 cast copies after each eviction—potentially roughly 1 GB per additional full 0.5B-model copy. Set C has three gradient calls, but its recorded 34.9 GB peak on 48 GB cards leaves substantial headroom. This should still be remeasured on the full GPU run, but it is not presently a separate major issue.

## Tests

The added tests are meaningful: the full eager suite passed `72/72`, the CPU inductor subprocess passed, and the negative control independently failed as expected.

The gap is [tests/test_looped.py:834](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:834)-[855](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:855): the set-C assertion checks aggregate gradients only for feedback, block and head weights. Set B supplies those gradients even when set A loses its prefix contribution. It neither isolates `loss_a` nor checks the prefix parameters.

The GPU scripts have no fatal reading error, but:

- [gpu_feedback_grad_check.py:35](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/gpu_feedback_grad_check.py:35)-[43](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/gpu_feedback_grad_check.py:43) tests single calls only, checks feedback weights but not biases, and omits the real A/B/C call ordering and most prefix modules. It would miss this defect.
- [gpu_zero_fuse_equiv.py:47](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/gpu_zero_fuse_equiv.py:47) runs wholly under `no_grad`, so it validly checks inference/zero-init equivalence but never exercises the new clear condition.

## New issues

None separate from the incomplete FB-01 fix.

G2F-R2-VERDICT-W7J4: FINDINGS
tokens used
108,201
## FB-01 — PARTIAL

The fix is present at [models/lightningdit.py:586](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:586)-[590](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:590). It correctly clears graph-less casts before the final pass.

Direct validation succeeded:

- CPU bf16 eager: all feedback modes and `n_loops=2/3/4` received feedback, block, embedder and head gradients.
- CPU bf16 compiled test passed.
- CUDA bf16 eager tiny-model probe passed for all modes and depths.
- Stubbing out `clear_autocast_cache()` made both feedback gradients disappear.
- Clearing the cache did not invalidate an earlier call’s graph: after a later call cleared the cache, backward through only the earlier output still produced every expected gradient.

However, the fix is incomplete for the real set-C call sequence. Student prefix modules execute before the clear at [models/lightningdit.py:530](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:530)-[542](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:542). Set C executes all of set B and its no-grad rollouts before set A at [vosr.py:304](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:304)-[305](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:305); those rollouts are at [vosr.py:217](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:217)-[237](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:237).

For `n_loops=2/3/4`, the rollouts leave graph-less cached casts for the next set-A call’s prefix. The later clear is too late. Backpropagating only the set-A term after the exact set-B sequence produced:

```text
x_embedder.proj.weight      False
t_embedder.mlp.0.weight     False
r_embedder.mlp.0.weight     False
t_block.1.weight            False
mlp_ca.fc1.weight           False
blocks.0.attn.qkv.weight    True
final_layer.linear.weight   True
loop_fuse.weight            True
loop_embed.proj.weight      True
```

This reproduced under CPU bf16 eager, CPU compiled, and CUDA bf16 eager. The affine `layer_norm` parameter survives because LayerNorm is not autocast-cast, but the DINO MLP projection does not.

Thus set C silently omits the reconstruction-loss gradient for the input, time, auxiliary-time, conditioning-block and DINO projection weights. Aggregate gradients still exist from set B, masking the defect. This leaves the original BLOCKER only partially resolved.

The smallest robust model-level correction is an additional cache clear at the beginning of every grad-enabled autocast `forward`/`forward_flexible`, before any prefix module, while retaining the pre-final clear for multi-pass calls.

The existing condition is true for every production multi-pass gradient call: training enters autocast at [train_vosr_distill.py:921](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:921), accumulation does not disable gradients, and `k > 0` holds for depths 2–4. Its problem is placement, not a false condition. Depth 1 is safe in the current teacher-backed A/B/C ordering.

## Regressions

No numerical, RNG, or graph-lifetime regression was found:

- The `n_loops=1`, no-grad and non-autocast paths do not execute the clear.
- The upstream bit-identity test passed.
- With nonzero feedback, bf16 output was bit-identical with and without the clear, and RNG state was unchanged.
- HQ’s non-final head runs before the clear at [models/lightningdit.py:602](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:602)-[604](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:604), so its graph-less casts are removed before the final head.
- No Dynamo/Inductor recompilation concern was found; clearing the autocast cache does not clear compiled graphs.

Multiple live gradient calls can retain separate bf16 cast copies after each eviction—potentially roughly 1 GB per additional full 0.5B-model copy. Set C has three gradient calls, but its recorded 34.9 GB peak on 48 GB cards leaves substantial headroom. This should still be remeasured on the full GPU run, but it is not presently a separate major issue.

## Tests

The added tests are meaningful: the full eager suite passed `72/72`, the CPU inductor subprocess passed, and the negative control independently failed as expected.

The gap is [tests/test_looped.py:834](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:834)-[855](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:855): the set-C assertion checks aggregate gradients only for feedback, block and head weights. Set B supplies those gradients even when set A loses its prefix contribution. It neither isolates `loss_a` nor checks the prefix parameters.

The GPU scripts have no fatal reading error, but:

- [gpu_feedback_grad_check.py:35](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/gpu_feedback_grad_check.py:35)-[43](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/gpu_feedback_grad_check.py:43) tests single calls only, checks feedback weights but not biases, and omits the real A/B/C call ordering and most prefix modules. It would miss this defect.
- [gpu_zero_fuse_equiv.py:47](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/gpu_zero_fuse_equiv.py:47) runs wholly under `no_grad`, so it validly checks inference/zero-init equivalence but never exercises the new clear condition.

## New issues

None separate from the incomplete FB-01 fix.

G2F-R2-VERDICT-W7J4: FINDINGS
diff --git a/models/lightningdit.py b/models/lightningdit.py
index 9fc2020..606528e 100644
--- a/models/lightningdit.py
+++ b/models/lightningdit.py
@@ -286,365 +286,455 @@ class LightningDiTBlock(nn.Module):
             #     act_layer=approx_gelu,
             #     drop=0
             # )
 
             self.cross_attn = MultiHeadCrossAttention(d_model=hidden_size, num_heads=num_heads, qk_norm=use_qknorm)
             # self.cross_attn = MultiHeadCrossAttention(d_model=hidden_size, num_heads=num_heads, qk_norm=use_qknorm, **block_kwargs)
 
     @torch.compile
     def forward(self, x, c, z=None, feat_rope=None):
         B, N, C = x.shape
 
         shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
             self.scale_shift_table[None] + c.reshape(B, 6, -1)
         ).chunk(6, dim=1)
 
         x = x + gate_msa * self.attn(modulate_adasin(self.norm1(x), shift_msa, scale_msa), rope=feat_rope)
         if self.z_dims is not None:
             x = x + self.cross_attn(x, z)
         x = x + gate_mlp * self.mlp(modulate_adasin(self.norm2(x), shift_mlp, scale_mlp))
 
         return x
 
 class FinalLayer(nn.Module):
     """
     The final layer of LightningDiT.
     """
     def __init__(self, hidden_size, patch_size, out_channels, use_rmsnorm=False):
         super().__init__()
         if not use_rmsnorm:
             self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
         else:
             self.norm_final = RMSNorm(hidden_size)
         self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
         self.adaLN_modulation = nn.Sequential(
             nn.SiLU(),
             nn.Linear(hidden_size, 2 * hidden_size, bias=True)
         )
     @torch.compile
     def forward(self, x, c):
         shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
         x = modulate(self.norm_final(x), shift, scale)
         x = self.linear(x)
         return x
 
 
+def _detach(z):
+    return z.detach() if torch.is_tensor(z) else z
+
+
+def _autocast_active():
+    return torch.is_autocast_enabled('cuda') or torch.is_autocast_enabled('cpu')
+
+
 class LightningDiT(nn.Module):
     """
     Diffusion model with a Transformer backbone.
     """
     def __init__(
         self,
         input_size=32,
         patch_size=2,
         in_channels=32,
         out_channels=32,
         hidden_size=1152,
         depth=28,
         num_heads=16,
         mlp_ratio=4.0,
         learn_sigma=False,
         use_qknorm=False,
         use_swiglu=False,
         use_rope=False,
         use_rmsnorm=False,
         wo_shift=False,
         use_checkpoint=False,
         z_dims=None,
         encdim_ratio=2, 
         num_fused_layers=1,
         auxiliary_time_cond=False,
+        loop_fuse=False,
+        loop_state_norm='none',
+        loop_feedback='hidden',
     ):
         super().__init__()
         self.learn_sigma = learn_sigma
         self.in_channels = in_channels  # lq + zt
         self.out_channels = out_channels
         self.patch_size = patch_size
         self.num_heads = num_heads
         self.use_rope = use_rope
         self.use_rmsnorm = use_rmsnorm
         self.depth = depth
         self.hidden_size = hidden_size
         self.use_checkpoint = use_checkpoint
         self.x_embedder = PatchEmbed(input_size, patch_size, self.in_channels, hidden_size, bias=True, strict_img_size=False)
         self.t_embedder = TimestepEmbedder(hidden_size)
         num_patches = self.x_embedder.num_patches
         # Will use fixed sin-cos embedding:
         # self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)
 
         # use rotary position encoding, borrow from EVA
         if self.use_rope:
             half_head_dim = hidden_size // num_heads // 2
             hw_seq_len = input_size // patch_size
             self.feat_rope = VisionRotaryEmbeddingFast(
                 dim=half_head_dim,
                 pt_seq_len=hw_seq_len,
             )
         else:
             self.feat_rope = None
 
         self.t_block = nn.Sequential(
             nn.SiLU(),
             nn.Linear(hidden_size, 6 * hidden_size, bias=True)
         )
 
         self.blocks = nn.ModuleList([
             LightningDiTBlock(hidden_size, 
                      num_heads, 
                      mlp_ratio=mlp_ratio, 
                      use_qknorm=use_qknorm, 
                      use_swiglu=use_swiglu, 
                      use_rmsnorm=use_rmsnorm,
                      wo_shift=wo_shift,
                      z_dims=z_dims,
                      num_fused_layers=num_fused_layers,
                      encdim_ratio=encdim_ratio,
                      ) for _ in range(depth)
         ])
         self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels, use_rmsnorm=use_rmsnorm)
 
         self.z_dims = z_dims
         if self.z_dims is not None:
             self.num_fused_layers = num_fused_layers
             # self.layer_weights = nn.Parameter(torch.zeros(num_fused_layers))
             approx_gelu = lambda: nn.GELU(approximate="tanh")
             self.layer_norm = nn.LayerNorm(self.z_dims)
             self.mlp_ca = Mlp(
                 in_features=self.z_dims,
                 hidden_features=hidden_size * encdim_ratio,
                 out_features=hidden_size,
                 act_layer=approx_gelu,
                 drop=0
             )
             
         self.auxiliary_time_cond = auxiliary_time_cond
         if auxiliary_time_cond:
             self.r_embedder = TimestepEmbedder(hidden_size)
         else:
             self.r_embedder = None
 
+        # Looping: zero-initialised Linear(D, D) that feeds the previous pass's final hidden
+        # state back into the anchor tokens. Absent by default (exactly upstream).
+        # loop_feedback (only with loop_fuse=True, which enables looping): 'hidden' feeds the last hidden
+        # state through loop_fuse; 'hq' feeds the previous pass's clean-latent estimate through loop_embed
+        # (a patch embedding of the latent); 'both' adds the two. All feedback modules are zero-initialised.
+        assert loop_feedback in ('hidden', 'hq', 'both'), loop_feedback
+        assert loop_fuse or loop_feedback == 'hidden', "loop_feedback other than 'hidden' requires loop_fuse=True"
+        self.loop_feedback = loop_feedback
+        self.loop_fuse = nn.Linear(hidden_size, hidden_size) if loop_fuse and loop_feedback != 'hq' else None
+        self.loop_embed = (PatchEmbed(input_size, patch_size, out_channels, hidden_size, bias=True, strict_img_size=False)
+                           if loop_fuse and loop_feedback != 'hidden' else None)
+        # 'rms': fed-back state is RMS-normalised per token (no parameters) before loop_fuse.
+        assert loop_state_norm in ('none', 'rms'), loop_state_norm
+        self.loop_state_norm = loop_state_norm
+
         self.initialize_weights()
+        if self.loop_fuse is not None:
+            nn.init.zeros_(self.loop_fuse.weight)
+            nn.init.zeros_(self.loop_fuse.bias)
+        if self.loop_embed is not None:
+            nn.init.zeros_(self.loop_embed.proj.weight)
+            nn.init.zeros_(self.loop_embed.proj.bias)
 
     def initialize_weights(self):
         # Initialize transformer layers:
         def _basic_init(module):
             if isinstance(module, nn.Linear):
                 torch.nn.init.xavier_uniform_(module.weight)
                 if module.bias is not None:
                     nn.init.constant_(module.bias, 0)
         self.apply(_basic_init)
 
         # Initialize (and freeze) pos_embed by sin-cos embedding:
         # pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
         # self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
 
         # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
         w = self.x_embedder.proj.weight.data
         nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
         nn.init.constant_(self.x_embedder.proj.bias, 0)
 
         # Initialize label embedding table:
         # nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)
 
         # Initialize timestep embedding MLP:
         nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
         nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
         if self.auxiliary_time_cond:
             nn.init.normal_(self.r_embedder.mlp[0].weight, std=0.02)
             nn.init.normal_(self.r_embedder.mlp[2].weight, std=0.02)
 
 
         nn.init.normal_(self.t_block[1].weight, std=0.02)
 
         # Zero-out output layers:
         nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
         nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
         nn.init.constant_(self.final_layer.linear.weight, 0)
         nn.init.constant_(self.final_layer.linear.bias, 0)
 
     def unpatchify(self, x):
         """
         x: (N, T, patch_size**2 * C)
         imgs: (N, H, W, C)
         """
         c = self.out_channels
         p = self.x_embedder.patch_size[0]
         h = w = int(x.shape[1] ** 0.5)
         assert h * w == x.shape[1]
 
         x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
         x = torch.einsum('nhwpqc->nchpwq', x)
         imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
         return imgs
 
     def enable_fused_attn(self):
         for block in self.blocks:
             block.attn.fused_attn = True
             block.cross_attn.fused_attn = True
             
     
     def disable_fused_attn(self):
         for block in self.blocks:
             block.attn.fused_attn = False
             block.cross_attn.fused_attn = False
 
-    def forward(self, x, t, r=None, z=None):
+    def forward(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
         """
         Forward pass of LightningDiT.
         x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
         t: (N,) tensor of diffusion timesteps
         r: (N,) tensor of auxiliary timesteps (shortcut endpoint)
         """
 
-        use_checkpoint = self.use_checkpoint
+        self._fresh_autocast_casts()
+        x_in = x
         x = self.x_embedder(x)
         t_raw = t                                                        # (N,) save raw timestep
         t = self.t_embedder(t)                                          # (N, D)
         r = self.r_embedder(r)*(t_raw-r).unsqueeze(-1) if self.r_embedder is not None else 0    # (N, D)
         c = t + r                                                        # (N, D)
 
         c0 = self.t_block(c)
 
         if self.z_dims is not None:
             z = z[0]
             z = self.layer_norm(z)  
             z = self.mlp_ca(z)  
 
-        for block in self.blocks:
-            if use_checkpoint:
-                x = checkpoint(block, x, c0, z, self.feat_rope, use_reentrant=True)
-            else:
-                x = block(x, c0, z, self.feat_rope)
-
-        x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
-        x = self.unpatchify(x)                   # (N, out_channels, H, W)
-
-        return x
+        return self._loop_blocks_and_head(x, c0, c, z, self.feat_rope, n_loops, return_passes, x_in, t_raw)
+
+    def _fresh_autocast_casts(self):
+        """Looped models only: a gradient call under autocast starts from an empty autocast cast cache.
+        Autocast caches the low-precision cast of a weight at its first use in the autocast context, also
+        under no_grad (earlier no-grad calls, e.g. RCGM rollouts, or earlier loop passes); reusing such a
+        graph-less cast in a gradient call would cut that weight out of backward. Values are unchanged."""
+        if ((self.loop_fuse is not None or self.loop_embed is not None)
+                and torch.is_grad_enabled() and _autocast_active()):
+            torch.clear_autocast_cache()
+
+    def _loop_state(self, h, eps=1e-6):
+        if self.loop_state_norm == 'rms':
+            hf = h.float()
+            return (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(h.dtype)
+        return h
+
+    def _feedback(self, h, u_prev, x_in, t_raw):
+        """Added to the anchor on pass k > 1, from pass k-1's hidden state h and head output u_prev."""
+        f = None
+        if self.loop_fuse is not None:
+            f = self.loop_fuse(self._loop_state(h))
+        if self.loop_embed is not None:
+            # Clean-latent estimate z_t - t * u_prev, z_t = noisy-latent half of the input cat([lq, z_t]).
+            # Deliberately t, not (t - r): it is always an estimate of the clean latent, also for calls with
+            # r > 0 or r = t; at the one-step point (t=1, r=0) it equals z_t - (t - r) * u.
+            z_t = x_in[:, -self.out_channels:]
+            z_hat = z_t - t_raw.reshape(-1, 1, 1, 1).to(z_t.dtype) * u_prev
+            e = self.loop_embed(z_hat)
+            f = e if f is None else f + e
+        return f
+
+    def _loop_blocks_and_head(self, x0, c0, c, z, feat_rope, n_loops=1, return_passes=False, x_in=None, t_raw=None):
+        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
+        anchor tokens x0 (pass k>1 input: x0 + feedback from pass k-1, see _feedback); head on the
+        last pass (and, without gradient, on earlier passes when the feedback or return_passes needs it).
+        Only the last pass carries gradient; an enclosing no_grad is respected."""
+        n_loops = int(n_loops)
+        if n_loops < 1:
+            raise ValueError(f"n_loops must be >= 1, got {n_loops}")
+        if n_loops > 1 and self.loop_fuse is None and self.loop_embed is None:
+            raise ValueError("n_loops > 1 requires a model built with loop_fuse=True")
+        use_checkpoint = self.use_checkpoint
+        grad_enabled = torch.is_grad_enabled()
+        hidden, outputs = [], []
+        h = u_prev = None
+        for k in range(n_loops):
+            last = (k == n_loops - 1)
+            # Non-last passes see detached inputs: numerically identical, and they then hit the same
+            # torch.compile graphs as other no-grad calls (requires_grad is part of the guards).
+            xa, ca, za = (x0, c0, z) if last else (x0.detach(), c0.detach(), _detach(z))
+            if last and k > 0 and grad_enabled and _autocast_active():
+                # Autocast caches the low-precision cast of a weight at its first use inside the autocast
+                # context, also under no_grad. Casts made in the earlier (no-grad) passes carry no graph;
+                # reusing them here would cut those weights out of backward. Re-cast for the last pass.
+                torch.clear_autocast_cache()
+            with torch.set_grad_enabled(grad_enabled and last):
+                x = xa if h is None else xa + self._feedback(h, u_prev, x_in, t_raw)
+                for block in self.blocks:
+                    if use_checkpoint:
+                        x = checkpoint(block, x, ca, za, feat_rope, use_reentrant=True)
+                    else:
+                        x = block(x, ca, za, feat_rope)
+                h = x
+                if last:
+                    x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
+                    out = self.unpatchify(x)                  # (N, out_channels, H, W)
+                elif self.loop_embed is not None or return_passes:
+                    with torch.no_grad():
+                        u_prev = self.unpatchify(self.final_layer(h, c.detach())).detach()
+                if return_passes:
+                    hidden.append(h.detach())
+                    outputs.append(out.detach() if last else u_prev)
+        if return_passes:
+            return out, {"hidden": hidden, "outputs": outputs}
+        return out
     
     def _get_dynamic_rope(self, hw_seq_len, device, dtype):
         """
         Dynamically generate RoPE for variable-size inputs.
 
         Args:
             hw_seq_len: patch grid side length (H // patch_size)
             device: target device
             dtype: target dtype
         Returns:
             A temporary RoPE forward callable.
         """
         if not self.use_rope:
             return None
 
         half_head_dim = self.hidden_size // self.num_heads // 2
         pt_seq_len = self.x_embedder.img_size[0] // self.patch_size
 
         from einops import repeat
         theta = 10000
         freqs = 1. / (theta ** (torch.arange(0, half_head_dim, 2, device=device)[:(half_head_dim // 2)].float() / half_head_dim))
 
         t = torch.arange(hw_seq_len, device=device).float() / hw_seq_len * pt_seq_len
 
         freqs = torch.einsum('..., f -> ... f', t, freqs)
         freqs = repeat(freqs, '... n -> ... (n r)', r=2)
 
         from .pos_embed import broadcat
         freqs = broadcat((freqs[:, None, :], freqs[None, :, :]), dim=-1)
 
         freqs_cos = freqs.cos().view(-1, freqs.shape[-1]).to(dtype)
         freqs_sin = freqs.sin().view(-1, freqs.shape[-1]).to(dtype)
 
         def dynamic_rope_fn(t_input):
             from .pos_embed import rotate_half
             return t_input * freqs_cos + rotate_half(t_input) * freqs_sin
 
         return dynamic_rope_fn
 
-    def forward_flexible(self, x, t, r=None, z=None):
+    def forward_flexible(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
         """
         Forward pass that supports variable input sizes.
         Unlike the standard forward, this dynamically generates RoPE
         to accommodate the current input resolution.
         """
-        use_checkpoint = self.use_checkpoint
-
         N, C, H, W = x.shape
         assert H == W, "forward_flexible currently only supports square inputs"
 
         current_hw_seq_len = H // self.patch_size
 
+        self._fresh_autocast_casts()
+        x_in = x
         x = self.x_embedder(x)   # (N, T, D)
         t_raw = t   
         t = self.t_embedder(t)                                          # (N, D)
         r = self.r_embedder(r)*(t_raw-r).unsqueeze(-1) if self.r_embedder is not None else 0    # (N, D)
         c = t + r                                                        # (N, D)
 
         c0 = self.t_block(c)
 
         if self.z_dims is not None and z is not None:
             z = z[0]
             z = self.layer_norm(z)  
             z = self.mlp_ca(z)
 
         if self.use_rope:
             train_hw_seq_len = self.x_embedder.img_size[0] // self.patch_size
             if current_hw_seq_len != train_hw_seq_len:
                 feat_rope = self._get_dynamic_rope(current_hw_seq_len, x.device, x.dtype)
             else:
                 feat_rope = self.feat_rope
         else:
             feat_rope = None
 
-        for block in self.blocks:
-            if use_checkpoint:
-                x = checkpoint(block, x, c0, z, feat_rope, use_reentrant=True)
-            else:
-                x = block(x, c0, z, feat_rope)
-
-        x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
-        x = self.unpatchify(x)                    # (N, out_channels, H, W)
-
-        return x
+        return self._loop_blocks_and_head(x, c0, c, z, feat_rope, n_loops, return_passes, x_in, t_raw)
 
   
 
 def interpolate_pos_embed_2d(pos_embed, new_size, old_size):
     """
     Interpolate 2D positional embeddings via bicubic resize.
     pos_embed: [1, old_H*old_W, D]
     new_size: (new_H, new_W)
     old_size: (old_H, old_W)
     """
     if new_size == old_size:
         return pos_embed
 
     old_H, old_W = old_size
     new_H, new_W = new_size
     D = pos_embed.shape[-1]
 
     pos_embed_2d = pos_embed.reshape(1, old_H, old_W, D).permute(0, 3, 1, 2)
 
     pos_embed_new = F.interpolate(
         pos_embed_2d,
         size=(new_H, new_W),
         mode='bicubic',
         align_corners=False
     )
 
     pos_embed_new = pos_embed_new.permute(0, 2, 3, 1).reshape(1, new_H * new_W, D)
 
     return pos_embed_new
 
 def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
     """
     grid_size: int of the grid height and width
     return:
     pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
     """
     grid_h = np.arange(grid_size, dtype=np.float32)
     grid_w = np.arange(grid_size, dtype=np.float32)
     grid = np.meshgrid(grid_w, grid_h)  # here w goes first
     grid = np.stack(grid, axis=0)
 
     grid = grid.reshape([2, 1, grid_size, grid_size])
     pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
     if cls_token and extra_tokens > 0:
         pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
diff --git a/train_vosr_distill.py b/train_vosr_distill.py
index 820c12f..4b996a4 100644
--- a/train_vosr_distill.py
+++ b/train_vosr_distill.py
@@ -1,129 +1,131 @@
 import os
 import yaml
 import copy, glob
 import logging
 from collections import OrderedDict
 from tqdm import tqdm
 from models.lightningdit import LightningDiT
 from pathlib import Path
-from vosr import VOSR
+from vosr import VOSR, sample_n_loops
 from datasets import load_dataset
 from dataloaders.realsr_dataset import TxtPairDataset
 import gc
 
 
 import torch, timm
 from torch.utils.data import DataLoader
 from torchvision.utils import make_grid, save_image
 from accelerate import Accelerator
 from accelerate.logging import get_logger
-from accelerate.utils import DistributedType, ProjectConfiguration, set_seed
+from accelerate.utils import DistributedType, ProjectConfiguration, set_seed, DistributedDataParallelKwargs
 from safetensors.torch import save_file
 from diffusers.optimization import get_scheduler
 from diffusers.utils import check_min_version, make_image_grid
 my_torch_cache_root = 'preset/ckpts/torch_cache'
 os.makedirs(my_torch_cache_root, exist_ok=True)
 torch.hub.set_dir(my_torch_cache_root)
 import torchvision
 from torchvision import transforms
 from torchvision.transforms import Normalize
 from PIL import Image
-import math, json
+import math, json, time
 from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
 import pyiqa
 import os, random
 import numpy as np
 from dataloaders.realesrgan_gpu import RealESRGAN_degradation
 
 import os
 import logging
 
 
 torch.set_float32_matmul_precision("high")  # PyTorch 2.x
 torch.backends.cuda.matmul.allow_tf32 = True
 torch.backends.cudnn.allow_tf32 = True
 torch.backends.cudnn.benchmark = True
 torch.backends.cudnn.deterministic = False
 
 if hasattr(torch, '_C') and hasattr(torch._C, '_cuda_setDeviceAllocator'):
     os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
 
 def load_model_weights_with_interpolation(accelerator, target_model, state_dict, model_name="model"):
     target_model_state = target_model.state_dict()
     new_state_dict = {}
     
     for k, v in state_dict.items():
         if k in target_model_state:
             if "pos_embed" in k and v.shape != target_model_state[k].shape:
                 if accelerator.is_main_process:
                     print(f"[{model_name}] Resizing {k} from {v.shape} to {target_model_state[k].shape}")
                 
                 v_len = v.shape[1]
                 target_len = target_model_state[k].shape[1]
                 dim = v.shape[-1]
                 
                 src_size = int(math.sqrt(v_len))
                 tgt_size = int(math.sqrt(target_len))
                 
                 v_img = v.reshape(1, src_size, src_size, dim).permute(0, 3, 1, 2)
                 v_img = torch.nn.functional.interpolate(
                     v_img, size=(tgt_size, tgt_size), mode='bicubic', align_corners=False
                 )
                 v = v_img.permute(0, 2, 3, 1).reshape(1, tgt_size * tgt_size, dim)
             
             if "rope" in k or "freqs_cos" in k or "freqs_sin" in k:
                 continue
                 
             new_state_dict[k] = v
         else:
             if accelerator.is_main_process:
                 print(f"[{model_name}] Skipping key {k} (not in current model)")
 
     msg = target_model.load_state_dict(new_state_dict, strict=False)
     if accelerator.is_main_process:
         print(f"[{model_name}] Loaded weights. Missing keys: {len(msg.missing_keys)}")
+    skipped = [k for k in state_dict if k not in target_model_state]
+    return msg, skipped
          
 
 def _resolve_ckpt_dir(weight_file_path):
     """
     Given a weight file like .../checkpoint-00010000/clean_weights/ema_model.safetensors,
     walk up to find the checkpoint-XXXXXXXX directory and parse global_step.
     Returns: (ckpt_dir, global_step)  or  (None, 0).
     """
     cur = os.path.abspath(weight_file_path)
     for _ in range(5):
         cur = os.path.dirname(cur)
         basename = os.path.basename(cur)
         if basename.startswith("checkpoint-"):
             try:
                 step = int(basename.split("-")[-1])
             except ValueError:
                 step = 0
             return cur, step
     return None, 0
 
 
 def find_latest_checkpoint(args):
     """
     Resolve checkpoint path and parse global step.
     - If args.resume_ckpt is a .safetensors / .pth file, trace up to find
       the checkpoint-XXXXXXXX directory for accelerator.load_state().
     - Otherwise auto-discover the latest checkpoint directory.
     Returns: (resume_dir, global_step)
     """
     checkpoint_dir = f"{args.output_dir}/checkpoints"
     resume_ckpt = args.resume_ckpt
 
     if resume_ckpt is not None and resume_ckpt != "":
         if os.path.isfile(resume_ckpt):
             ckpt_dir, step = _resolve_ckpt_dir(resume_ckpt)
             if ckpt_dir is not None:
                 print(f"resume_ckpt file: {resume_ckpt} -> checkpoint dir: {ckpt_dir} (Step {step})")
                 return ckpt_dir, step
             else:
                 raise ValueError(
                     f"Cannot locate checkpoint-XXXXXXXX directory from: {resume_ckpt}"
                 )
         elif os.path.isdir(resume_ckpt):
             try:
                 step = int(os.path.basename(os.path.normpath(resume_ckpt)).split("-")[-1])
@@ -296,267 +298,372 @@ def load_dinov2(args, device):
         
         return features, x_norm[:, 1:]
     
     import types
     encoder.forward_with_features = types.MethodType(forward_with_features, encoder)
 
     encoder = encoder.to(device)
     encoder.eval()
 
     return encoder
 
 
 def preprocess_raw_image(x, args):
     x = x / 255.
     x = torch.nn.functional.interpolate(x, args.dinov2_size, mode='bicubic').clip(0., 1.)
     x = Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)(x)
     return x
 
 
 def load_config(config_path):
     with open(config_path, 'r') as f:
         config = yaml.safe_load(f)
     return config
 
 
 def load_dataset_config(path):
     txt_paths = []
     probs = []
     with open(path, "r") as f:
         for line in f:
             line = line.strip()
             if not line or line.startswith("#"):
                 continue
             parts = [x.strip() for x in line.split(",")]
             if len(parts) == 1:
                 dataset_path, repeat = parts[0], 1
             elif len(parts) == 2:
                 dataset_path, repeat = parts[0], int(parts[1])
             else:
                 raise ValueError(f"Invalid line format: {line}")
             txt_paths.append(dataset_path)
             probs.append(repeat)
     return txt_paths, probs
 
 
-def main(config_path):
+LOOPED_DEFAULTS = dict(loss_set='B', loop=False, loop_max_depth=4, lambda_recon=0.5,
+                       inloop_eval=True, step_log=None, save_full_state=True,
+                       loop_state_norm='none', loop_fuse_lr_mult=1.0, strict_init=False, loop_feedback='hidden')
+
+ROPE_BUFFERS = {'feat_rope.freqs_cos', 'feat_rope.freqs_sin'}  # skipped by the loader on purpose
+
+
+FEEDBACK_PREFIXES = ('loop_fuse.', 'loop_embed.')  # parameters of the loop feedback modules
+
+
+def feedback_keys(loop, loop_feedback='hidden'):
+    """State-dict keys of the feedback modules a student built with (loop, loop_feedback) has."""
+    if not loop:
+        return set()
+    keys = set()
+    if loop_feedback in ('hidden', 'both'):
+        keys |= {'loop_fuse.weight', 'loop_fuse.bias'}
+    if loop_feedback in ('hq', 'both'):
+        keys |= {'loop_embed.proj.weight', 'loop_embed.proj.bias'}
+    return keys
+
+
+def check_strict_init(missing_keys, unexpected_keys, skipped_keys, loop, loop_feedback='hidden'):
+    """strict_init: a looped student misses exactly its feedback modules' keys, a control misses
+    nothing (rope buffers excluded); no unexpected or skipped keys in either case."""
+    missing = set(missing_keys) - ROPE_BUFFERS
+    expected = feedback_keys(loop, loop_feedback)
+    if missing != expected or unexpected_keys or skipped_keys:
+        raise ValueError(f"strict_init: pretrained load mismatch: missing={sorted(missing)} expected={sorted(expected)} "
+                         f"unexpected={list(unexpected_keys)} skipped={list(skipped_keys)}")
+
+
+def check_resume_ckpt(args):
+    """Our configs (strict_init) must auto-resume: upstream appends '_resume' to exp_name whenever
+    resume_ckpt is not None, which silently moves the output directory."""
+    if args.strict_init and getattr(args, 'resume_ckpt', None) is not None:
+        raise ValueError("resume_ckpt is set (adds '_resume' to the output dir). To resume, leave resume_ckpt "
+                         "unset and rerun the identical command: the latest checkpoint is found automatically.")
+
+
+def resume_event(step, resume_path, num_processes, local_batch_size, args):
+    return {"resumed_from_step": int(step), "resume_path": str(resume_path), "unix_time": time.time(),
+            "time": time.strftime('%Y-%m-%d %H:%M:%S %Z'), "num_processes": int(num_processes),
+            "local_batch_size": int(local_batch_size), "train_batch_size": args.train_batch_size,
+            "gradient_accumulation_steps": args.gradient_accumulation_steps,
+            "global_batch_per_optimizer_step": int(local_batch_size) * int(num_processes) * args.gradient_accumulation_steps}
+
+
+def step_log_terms(step_terms, reduce_mean):
+    """Mean of each logged term over this process's accumulation micro-batches, then over processes
+    (reduce_mean: one collective on a stacked, detached tensor; called on every rank)."""
+    keys = list(step_terms[0])
+    local = torch.stack([torch.stack([d[k].detach().float() for d in step_terms]).mean() for k in keys])
+    return dict(zip(keys, reduce_mean(local).tolist()))
+
+
+def optimizer_params(model, lr, loop_fuse_lr_mult=1.0):
+    """Parameters for the optimizer: model.parameters() exactly as upstream when the multiplier is 1,
+    else two groups with the feedback modules (loop_fuse.*, loop_embed.*) at lr * loop_fuse_lr_mult."""
+    if loop_fuse_lr_mult == 1.0:
+        return model.parameters()
+    fuse = [p for n, p in model.named_parameters() if n.startswith(FEEDBACK_PREFIXES)]
+    assert fuse, "loop_fuse_lr_mult != 1 requires loop: true"
+    rest = [p for n, p in model.named_parameters() if not n.startswith(FEEDBACK_PREFIXES)]
+    return [{'params': rest}, {'params': fuse, 'lr': lr * loop_fuse_lr_mult}]
+
+
+def main(config_path, overrides=()):
     
     
     # Load configuration
     import os
     from argparse import Namespace
     config = load_config(config_path)
+    for kv in overrides:  # --set key=value (value parsed as YAML)
+        k, v = kv.split('=', 1)
+        config[k] = yaml.safe_load(v)
+    for k, v in LOOPED_DEFAULTS.items():
+        config.setdefault(k, v)
+    assert config['loss_set'] in ('A', 'B', 'C'), config['loss_set']
     args = Namespace(**config)
+    check_resume_ckpt(args)
     args.report_to = normalize_report_to(getattr(args, "report_to", None))
 
 
 
     if args.train_dataset_config is not None:
         txt_paths, probs = load_dataset_config(args.train_dataset_config)
         args.train_dataset_txt_paths_list = txt_paths
         args.train_dataset_prob_paths_list = probs
 
     weak_cond_strength_aelq = f'{args.weak_cond_strength_aelq_list[0]}-{args.weak_cond_strength_aelq_list[1]}'
     cfg_param = f's{args.cfg_scale}-r{args.cfg_ratio}-wc{weak_cond_strength_aelq}'
 
     if args.time_dist[0] == 'uniform':
         td = 'uni'
     elif args.time_dist[0] == 'lognorm':
         td = f'ln_{args.time_dist[1]}_{args.time_dist[2]}'
 
     resume = '_resume' if args.resume_ckpt is not None else ''
 
     downsample_scale = 8
     channel = 4 if args.ae_type == 'sd2' else 16
     args.exp_name = (
         f'ldit_distill_bs{args.train_batch_size*args.gradient_accumulation_steps:03d}'
         f'_{args.ae_type}f{downsample_scale}c{channel}'
         f'_size{args.resolution}'
         f'_ps{args.patch_size}_psr1'
         f'_d{args.dim}'
         f'_b{args.depth}'
         f'_h{args.num_heads}'
         f'_uw{args.u_weight}'
         f'_cfg{cfg_param}'
         f'_ts{args.t_start}e{args.t_end}'
         f'_edr{args.encdim_ratio}'
         f'_td{td}'
         f'_type{args.dataset_type}'
         f'_dist{args.distill_type}'
         f"{resume}"
         f"{args.suffix}"
     )
 
                     
     print(f'===> expname is {args.exp_name}')
 
     args.output_dir = os.path.join(args.output_dir, args.exp_name)
+    if args.step_log and not os.path.isabs(args.step_log):
+        args.step_log = os.path.join(args.output_dir, args.step_log)
     
     logging_out_dir = Path(args.output_dir, args.logging_dir)
     accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=str(args.logging_dir))
 
     accelerator = Accelerator(
             gradient_accumulation_steps=args.gradient_accumulation_steps,
             mixed_precision=args.mixed_precision,
             log_with=args.report_to,
             project_config=accelerator_project_config,
+            # feedback modules are unused on n_loops == 1 steps: let DDP tolerate it (same n_loops on every rank).
+            kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)] if args.loop else None,
         )
 
     print(f'===> choose {len(args.layer_dinov2b_list)} layer fea for CA.')
     venc = load_dinov2(args, device=accelerator.device)
     print('===> loading vision encoder')
     checkpoint_dir = f"{args.output_dir}/checkpoints"  # Stores saved model checkpoints
     if accelerator.is_main_process:
         if args.output_dir is not None:
             os.makedirs(args.output_dir, exist_ok=True)
         
         args_dict = vars(args)
         # Save to a JSON file
         json_dir = os.path.join(args.output_dir, "args.json")
         with open(json_dir, 'w') as f:
             json.dump(args_dict, f, indent=4)
         # checkpoint_dir = f"{args.output_dir}/checkpoints"  # Stores saved model checkpoints
         os.makedirs(checkpoint_dir, exist_ok=True)
         logger = create_logger(args.output_dir)
         logger.info(f"Experiment directory created at {args.output_dir}")
 
         iqa_lpips = pyiqa.create_metric('lpips', device='cuda')
         iqa_musiq = pyiqa.create_metric('musiq', device='cuda')
             
     if args.ae_type == "qwen":
         from models.qwenimage_vae2d import AutoencoderKLQwenImage2D
         model_ae = AutoencoderKLQwenImage2D.from_pretrained(args.ae_path)
     elif args.ae_type == "sd2":
         from diffusers import AutoencoderKL
         model_ae = AutoencoderKL.from_pretrained(args.ae_path, subfolder="vae")
 
     model_ae = model_ae.to(accelerator.device)
     model_ae.eval()
     
     # If passed along, set the training seed now.
     
     
     if accelerator.is_main_process:
         if args.output_dir is not None:
             os.makedirs(args.output_dir, exist_ok=True)
     
     base_channel = 4 if args.ae_type == 'sd2' else 16
 
     # Teacher: multi-step flow matching, same architecture as student, no auxiliary_time_cond
-    model_tea = LightningDiT(
+    model_tea = None if args.loss_set == 'A' else LightningDiT(
         input_size=args.resolution // 8,
         patch_size=args.patch_size,
         in_channels=2*base_channel,
         out_channels=base_channel,
         hidden_size=args.dim,
         depth=args.depth,
         num_heads=args.num_heads,
         mlp_ratio=args.mlp_ratio,
         z_dims=args.enc_dim,
         encdim_ratio=args.encdim_ratio,
         auxiliary_time_cond=False,
         use_qknorm=args.use_qknorm,
         use_swiglu=args.use_swiglu,
         use_rope=args.use_rope,
         use_rmsnorm=args.use_rmsnorm,
         wo_shift=args.wo_shift,
         num_fused_layers=len(args.layer_dinov2b_list), 
     )
 
     tea_ckpt_path = getattr(args, 'teacher_ckpt', None)
-    if tea_ckpt_path is not None:
+    if tea_ckpt_path is not None and model_tea is not None:
         from safetensors.torch import load_file as _load_file
         if tea_ckpt_path.endswith(".safetensors"):
             tea_state_dict = _load_file(tea_ckpt_path)
         else:
             tea_state_dict = torch.load(tea_ckpt_path, map_location="cpu")
         load_model_weights_with_interpolation(accelerator, model_tea, tea_state_dict, model_name="Teacher Model")
         if accelerator.is_main_process:
             print(f'=======> Loaded teacher weights from {tea_ckpt_path}')
     
-    model_tea = model_tea.to(accelerator.device)
-    model_tea.eval()
-    requires_grad(model_tea, False)
+    if model_tea is not None:
+        model_tea = model_tea.to(accelerator.device)
+        model_tea.eval()
+        requires_grad(model_tea, False)
 
-    if accelerator.is_main_process:
+    if accelerator.is_main_process and model_tea is not None:
         tea_total_params = sum(p.numel() for p in model_tea.parameters())
         logger.info(f"===========> Teacher parameters: {tea_total_params} ({tea_total_params / 1e9:.3f} B)")
 
     # Student: with auxiliary_time_cond
     model = LightningDiT(
         input_size=args.resolution // 8,
         patch_size=args.patch_size,
         in_channels=2*base_channel,
         out_channels=base_channel,
         hidden_size=args.dim,
         depth=args.depth,
         num_heads=args.num_heads,
         mlp_ratio=args.mlp_ratio,
         z_dims=args.enc_dim,
         encdim_ratio=args.encdim_ratio,
         auxiliary_time_cond=True,
         use_qknorm=args.use_qknorm,
         use_swiglu=args.use_swiglu,
         use_rope=args.use_rope,
         use_rmsnorm=args.use_rmsnorm,
         wo_shift=args.wo_shift,
         num_fused_layers=len(args.layer_dinov2b_list), 
+        loop_fuse=args.loop,
+        loop_state_norm=args.loop_state_norm,
+        loop_feedback=args.loop_feedback,
     )
 
+    # Sets A/C: frozen light decoder (as in inference_vosr_onestep.py) and LPIPS-VGG loss.
+    # Built before set_seed, so their init-time RNG draws do not affect data/noise pairing.
+    decode_fn = lpips_loss_fn = None
+    if args.loss_set in ('A', 'C'):
+        assert args.ae_type == 'sd2', "loss sets A/C use the SD2 light decoder"
+        from models.light_decoder import LightDecoder
+        lw_ckpt = torch.load(getattr(args, 'lwdecoder_path', 'preset/ckpts/sd21_lwdecoder.pth'), map_location="cpu")
+        dec_config = lw_ckpt["config"]
+        light_decoder = LightDecoder(
+            in_channels=dec_config["in_channels"],
+            out_channels=dec_config["out_channels"],
+            block_out_channels=tuple(dec_config["block_out_channels"]),
+            layers_per_block=dec_config["layers_per_block"],
+        )
+        light_decoder.load_state_dict(lw_ckpt["model_state_dict"])
+        light_decoder = light_decoder.to(accelerator.device).eval()
+        requires_grad(light_decoder, False)
+        ae_scaling_factor = model_ae.config.scaling_factor
+        decode_fn = lambda zl: light_decoder(zl / ae_scaling_factor)  # same as tiled_vae.decode_latent, without clamp
+        lpips_loss_fn = pyiqa.create_metric('lpips-vgg', device=accelerator.device, as_loss=True)
+        lpips_loss_fn.eval()
+        requires_grad(lpips_loss_fn, False)
+
     total_params = sum(p.numel() for p in model.parameters())
     total_params_in_billion = total_params / 1e9
     if accelerator.is_main_process:
         logger.info(f"===========> Student parameters: {total_params} ({total_params_in_billion:.3f} B)")
 
     model.train()
 
     def unwrap_model(model):
         model = accelerator.unwrap_model(model)
         return model
 
     # Optimizer creation
-    params_to_optimize = model.parameters()
+    params_to_optimize = optimizer_params(model, args.learning_rate, args.loop_fuse_lr_mult)
 
     if args.use_8bit_adam:
         try:
             import bitsandbytes as bnb
         except ImportError:
             raise ImportError(
                 "To use 8-bit Adam, please install the bitsandbytes library: `pip install bitsandbytes`."
             )
 
         optimizer_class = bnb.optim.AdamW8bit
     else:
         optimizer_class = torch.optim.AdamW
 
     optimizer = optimizer_class(
             params_to_optimize,
             lr=args.learning_rate,
             betas=(args.adam_beta1, args.adam_beta2),
             weight_decay=args.adam_weight_decay,
             eps=args.adam_epsilon,
         )
 
     lr_scheduler = get_scheduler(
         args.lr_scheduler,
         optimizer=optimizer,
         num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
         num_training_steps=args.max_train_steps * accelerator.num_processes,
         num_cycles=args.lr_num_cycles,
         # power=args.lr_power,
     )
 
     weight_dtype = torch.float32
     if accelerator.mixed_precision == "fp16":
         weight_dtype = torch.float16
     elif accelerator.mixed_precision == "bf16":
         weight_dtype = torch.bfloat16
 
     degradation = RealESRGAN_degradation('params_realsr.yml', device=accelerator.device)
     
 
     global_step = 0
 
     resume_path, current_step = find_latest_checkpoint(args)
     
     if args.seed is not None:
         seed_to_use = args.seed + current_step
@@ -609,104 +716,113 @@ def main(config_path):
             prefetch_factor=4,
             collate_fn=filter_collate_fn,
         )
     
     
 
     if accelerator.is_main_process:
         # logger.info(f"Dataset contains {len(train_dataset):,} images")
         to_tensor = transforms.ToTensor()             # [0,1]
         to_pil    = transforms.ToPILImage()
 
 
     vosr = VOSR(
         u_weight=args.u_weight,
         time_dist=args.time_dist,
         cfg_ratio=args.cfg_ratio,
         cfg_scale=args.cfg_scale,
         interp_type=args.interp_type,
         a=args.a,
         b=args.b,
         accelerator=accelerator,
         t_start=args.t_start,
         t_end=args.t_end,
         args=args
     )
     
 
     if args.use_ema:
         ema = copy.deepcopy(model)
         ema = ema.to(accelerator.device)
         requires_grad(ema, False)
         ema.eval()
         accelerator.register_for_checkpointing(ema)
 
     model, model_ae, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
         model, model_ae, optimizer, train_dataloader, lr_scheduler
     )
 
     
     
     if resume_path:
         global_step = current_step
         if accelerator.is_main_process:
             logger.info(f"Loading state from {resume_path}")
         accelerator.load_state(resume_path)
+        if accelerator.is_main_process:
+            # Resume restarts the shuffled DataLoader / worker crop streams: the run is no longer
+            # sample-paired with its partner from this step on. Record it for the analysis.
+            with open(os.path.join(args.output_dir, "resume_events.jsonl"), "a") as f:
+                f.write(json.dumps(resume_event(current_step, resume_path, accelerator.num_processes, local_batch_size, args)) + "\n")
+            logger.warning(f"RESUMED at step {current_step}: data order/crops restart, so loop/control pairing is lost "
+                           f"from here (logged to resume_events.jsonl)")
     elif args.pretrained_ckpt:
         pretrained_path = args.pretrained_ckpt
         if accelerator.is_main_process:
             print(f'=======> Loading pretrained weights from {pretrained_path}')
         
         from safetensors.torch import load_file
 
         if pretrained_path.endswith(".safetensors"):
             state_dict = load_file(pretrained_path)
         else:
             state_dict = torch.load(pretrained_path, map_location="cpu")
 
         unwrapped_model = accelerator.unwrap_model(model)
-        load_model_weights_with_interpolation(accelerator, unwrapped_model, state_dict, model_name="Main Model")
+        load_msg, skipped_keys = load_model_weights_with_interpolation(accelerator, unwrapped_model, state_dict, model_name="Main Model")
+        if args.strict_init:  # off by default: upstream configs load ms weights into the student (r_embedder missing)
+            check_strict_init(load_msg.missing_keys, load_msg.unexpected_keys, skipped_keys, args.loop, args.loop_feedback)
 
         if args.use_ema:
             if accelerator.is_main_process:
                 print("=======> Re-initializing EMA from loaded model weights")
             ema.load_state_dict(unwrapped_model.state_dict())
 
         global_step = 0
         if accelerator.is_main_process:
             print("=======> Optimizer and Scheduler reset. Global step set to 0.")
     else:
         global_step = 0
         
     if accelerator.is_main_process and args.report_to is not None:
         tracker_config = vars(copy.deepcopy(args))
         
         for key, value in tracker_config.items():
             if isinstance(value, list):
                 tracker_config[key] = str(value)
 
         init_kwargs = {}
         if report_to_wandb(args.report_to):
             wandb_id_file = os.path.join(args.output_dir, "wandb_id.txt")
             wandb_id = None
 
             if os.path.exists(wandb_id_file):
                 with open(wandb_id_file, 'r') as f:
                     wandb_id = f.read().strip()
                 print(f"=======> Resuming WandB run with ID: {wandb_id}")
 
             if wandb_id is None or wandb_id == "":
                 import uuid
                 wandb_id = uuid.uuid4().hex
                 os.makedirs(args.output_dir, exist_ok=True)
                 with open(wandb_id_file, 'w') as f:
                     f.write(wandb_id)
                 print(f"=======> Created new WandB run with ID: {wandb_id}")
 
             init_kwargs["wandb"] = {
                 "name": f"{args.exp_name}",
                 "dir": args.output_dir,
                 "id": wandb_id,
                 "resume": "allow"
             }
 
         accelerator.init_trackers(
@@ -720,186 +836,213 @@ def main(config_path):
     if accelerator.is_main_process:
         logger.info("***** Running training *****")
         logger.info(f"  Instantaneous batch size per device = {local_batch_size}")
         logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
         logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
         logger.info(f"  Total optimization steps = {args.max_train_steps}")
         logger.info(f"  Number of processes (GPUs) = {accelerator.num_processes}")
         logger.info(f"  Number of nodes = {accelerator.num_processes // 8 if accelerator.num_processes >= 8 else 1} (assuming 8 GPUs per node)")
         logger.info(f"  Distributed type = {accelerator.distributed_type}")
         logger.info(f"  ⚠️ DDP uses all-reduce for gradient synchronization")
         logger.info(f"  ⚠️ If communication bandwidth is high, communication time can be hidden by computation")
         logger.info(f" EXP = {args.exp_name}")
     # Training variables
     # global_step = 0
     losses = 0.0
     mse_losses = 0.0
 
     # initial_global_step = 0
     initial_global_step = global_step 
 
     # Training loop
     progress_bar = tqdm(
         range(0, args.max_train_steps),
         initial=initial_global_step,
         desc="Steps",
         # Only show the progress bar once on each machine.
         disable=not accelerator.is_local_main_process,
     )
     progress_bar.set_description("Training")
     epoch = 0
     unwrapped_model_ae = accelerator.unwrap_model(model_ae)
     
     
     unwrapped_venc = accelerator.unwrap_model(venc)
     if args.ae_type == "qwen":
         latents_mean = (
             torch.tensor(unwrapped_model_ae.config.latents_mean)
             .view(1, unwrapped_model_ae.config.z_dim, 1, 1)
             .to(unwrapped_model_ae.device, unwrapped_model_ae.dtype)
         )
         latents_std = 1.0 / torch.tensor(unwrapped_model_ae.config.latents_std).view(1, unwrapped_model_ae.config.z_dim, 1, 1).to(
             unwrapped_model_ae.device, unwrapped_model_ae.dtype
         )
 
     gc.disable()
+    step_terms, step_t0 = [], time.time()
     
     while global_step < args.max_train_steps:
         epoch += 1
         
         if epoch > 1:
             gc.collect()
             torch.cuda.empty_cache()
             
         for batch in train_dataloader:
 
             hq = batch["hq"].to(accelerator.device, non_blocking=True)
             with torch.no_grad():
                 _, lq = degradation.degrade_process(hq, resize_bak=True)
                 hq, lq = hq*2-1, lq*2-1
 
             with torch.no_grad():
                 with accelerator.autocast():
                     raw_image = (0.5*lq + 0.5)*255 
                     raw_image_ = preprocess_raw_image(raw_image, args)
                     features, x_norm = unwrapped_venc.forward_with_features(raw_image_)
                     z = [v for k, v in features.items() if k.startswith('layer_')]
                     z[-1] = x_norm
                     z = [z[i] for i in args.layer_dinov2b_list]
                     
             with accelerator.accumulate(model):
                 if global_step >= args.max_train_steps:
                     break
                     
+                hq_pix = hq  # ground-truth pixels in [-1, 1] (loss sets A/C)
+                n_loops = sample_n_loops(args.seed or 0, global_step, args.loop_max_depth) if args.loop else 1
                 with torch.no_grad():
                     combined = torch.cat([lq, hq], dim=0)
                     if args.ae_type == 'qwen':
                         combined_latent = (unwrapped_model_ae.encode(combined).latent_dist.sample() - latents_mean) * latents_std
                     elif args.ae_type == 'sd2':
                         combined_latent = unwrapped_model_ae.encode(combined.to(unwrapped_model_ae.dtype)).latent_dist.sample() * unwrapped_model_ae.config.scaling_factor
                     lq, hq = combined_latent.chunk(2, dim=0)
                 
+                terms = {}
                 with accelerator.autocast():
-                    if args.distill_type == 'shortcut':
+                    if args.loss_set == 'A':
+                        loss, terms = vosr.loss_recon_onestep(model, lq, z, hq_pix, decode_fn, lpips_loss_fn, n_loops=n_loops)
+                        loss_backward = loss
+                    elif args.loss_set == 'C':
+                        assert args.distill_type == 'rcgm'
+                        loss, loss_backward, terms = vosr.loss_set_c(model, lq, hq, z, model_tea, hq_pix, decode_fn, lpips_loss_fn,
+                                                                     n_loops=n_loops, lambda_recon=args.lambda_recon)
+                    elif args.distill_type == 'shortcut':
+                        assert not args.loop, "looping is implemented for the rcgm loss only"
                         loss, loss_backward = vosr.loss_fm_distill_shortcut_improved(model, lq, hq, z, model_tea=model_tea)
                     elif args.distill_type == 'rcgm':
-                        loss, loss_backward = vosr.loss_fm_distill_rcgm_improved(model, lq, hq, z, model_tea=model_tea)
+                        loss, loss_backward, terms = vosr.loss_fm_distill_rcgm_improved(model, lq, hq, z, model_tea=model_tea,
+                                                                                         n_loops=n_loops, return_terms=True)
                     else:
                         raise ValueError(f"Invalid distill type: {args.distill_type}")
+                if args.step_log:
+                    step_terms.append({"loss": loss.detach(), **terms})
 
                 # Backward and optimize
                 accelerator.backward(loss_backward)
                 
                 if accelerator.sync_gradients and args.max_grad_norm > 0:
                     accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                 
                 optimizer.step()
                 optimizer.zero_grad(set_to_none=True)
 
                 if accelerator.sync_gradients:
                     update_ema(ema, accelerator.unwrap_model(model), args.ema_decay)
                     # update_ema(ema, model)
                 
             # Checks if the accelerator has performed an optimization step behind the scenes
             if accelerator.sync_gradients:
                 lr_scheduler.step()              
                 progress_bar.update(1)
+                if args.step_log:  # every rank joins the reduction; the main process writes
+                    terms_mean = step_log_terms(step_terms, lambda t: accelerator.reduce(t, reduction="mean"))
+                if args.step_log and accelerator.is_main_process:
+                    rec = {"step": global_step, "n_loops": n_loops, **terms_mean}
+                    now = time.time()
+                    rec["sec_per_step"] = now - step_t0
+                    rec["max_mem_alloc_gb"] = torch.cuda.max_memory_allocated() / 2**30
+                    with open(args.step_log, "a") as f:
+                        f.write(json.dumps(rec) + "\n")
+                    step_t0 = now
+                step_terms = []
                 global_step += 1
                 if global_step % args.checkpointing_steps == 0 and global_step > 0:
                     accelerator.wait_for_everyone()
                     gc.collect()
                     torch.cuda.empty_cache()
                     ckpt_dir = f"{checkpoint_dir}/checkpoint-{global_step:08d}"
                     
-                    accelerator.save_state(ckpt_dir)
+                    if args.save_full_state:
+                        accelerator.save_state(ckpt_dir)
                     
                     if accelerator.is_main_process:
                         import threading
                         
                         unwrapped_model = accelerator.unwrap_model(model)
                         model_state_cpu = {k: v.cpu().clone() for k, v in unwrapped_model.state_dict().items()}
                         ema_state_cpu = {k: v.cpu().clone() for k, v in ema.state_dict().items()} if args.use_ema else None
                         
                         def save_clean_weights(model_state, ema_state, save_dir):
                             os.makedirs(save_dir, exist_ok=True)
                             clean_model_dir = f"{save_dir}/clean_weights"
                             os.makedirs(clean_model_dir, exist_ok=True)
                             
                             save_file(model_state, f"{clean_model_dir}/model.safetensors")
                             if ema_state is not None:
                                 save_file(ema_state, f"{clean_model_dir}/ema_model.safetensors")
                         
                         save_thread = threading.Thread(
                             target=save_clean_weights, 
                             args=(model_state_cpu, ema_state_cpu, ckpt_dir),
                             daemon=False  # avoid thread killed mid-write on process exit
                         )
                         save_thread.start()
                         
                     accelerator.wait_for_everyone()
                     torch.cuda.empty_cache()
-                if global_step % args.inference_steps == 1 and global_step > 0:
+                if args.inloop_eval and global_step % args.inference_steps == 1 and global_step > 0:
                     if accelerator.is_main_process:   
                         model.eval()
                         lq_dir   = Path(args.test_lq_dir)
                         gt_dir   = Path(args.test_gt_dir)
 
                         sr_dir   = Path(args.output_dir, "sr", f"{global_step:08d}")
                         sr_dir.mkdir(parents=True, exist_ok=True)
 
 
                         lpips_sum, musiq_sum, n_img = 0.0, 0.0, 0
 
                         with torch.no_grad():
                             for lq_path in sorted(lq_dir.glob("*.png")):
                                 name = lq_path.stem
                                 gt_path = gt_dir / f"{name}.png"
                                 if not gt_path.exists():
                                     continue
 
                                 # lq_img = Image.open(lq_path).convert("RGB")
                                 with Image.open(lq_path) as img:
                                     lq_img = img.convert("RGB")
                                 if hasattr(args, 'test_upscale') and args.test_upscale > 1:
                                     w, h = lq_img.size
                                     lq_img = lq_img.resize((w * args.test_upscale, h * args.test_upscale), Image.LANCZOS)
 
                                 lq = to_tensor(lq_img).unsqueeze(0).to(accelerator.device)  # 0-1
                                 lq = lq * 2.0 - 1.0                                                         # -1-1
 
 
                                 with Image.open(gt_path) as img:
                                     rgb_img = img.convert("RGB")
                                     gt_01 = to_tensor(rgb_img).unsqueeze(0).to(accelerator.device)
                                 # gt_m11 = gt_01 * 2.0 - 1.0                                                             # -1-1
 
                                 with accelerator.autocast():
                                     raw_image = (0.5*lq + 0.5)*255 
                                     raw_image_ = preprocess_raw_image(raw_image, args)
                                     features, x_norm = unwrapped_venc.forward_with_features(raw_image_)
                                     z = [v for k, v in features.items() if k.startswith('layer_')]
                                     z[-1] = x_norm
                                     z = [z[i] for i in args.layer_dinov2b_list]
 
 
                                 if args.ae_type == 'qwen':
                                     lq = (unwrapped_model_ae.encode(lq).latent_dist.sample() - latents_mean) * latents_std
@@ -931,48 +1074,49 @@ def main(config_path):
                             f"LPIPS: {lpips_avg:.4f}  "
                             f"MUSIQ: {musiq_avg:.4f}"
                         )
 
                         accelerator.log(
                             {
                                 "eval/lpips": lpips_avg,
                                 "eval/musiq": musiq_avg,
                             },
                             step=global_step
                         )
                         model.train()
                     ###############################################################################
                     # End of added eval block                                                        #
                     ###############################################################################
 
             if global_step % 50 == 0:
                 logs = {
                     "loss": loss.detach().item(), 
                     "lr": lr_scheduler.get_last_lr()[0], 
                     "v_loss": loss.item()
                 }
                 progress_bar.set_postfix(**logs)
                 
             if accelerator.is_main_process and global_step % 250 == 0:
                 logs = {
                     "loss": loss.detach().item(), 
                     "lr": lr_scheduler.get_last_lr()[0], 
                     "v_loss": loss.item()
                 }
                 accelerator.log(logs, step=global_step)
 
     gc.enable()
     gc.collect()
     
     # one_logger_callback_utils.on_train_end()            
     accelerator.wait_for_everyone()
     accelerator.end_training()
     # one_logger_callback_utils.on_app_end() 
 
 
 if __name__ == '__main__':
     import argparse
     parser = argparse.ArgumentParser()
     parser.add_argument('--config', type=str, default='configs/train_yml/vosr_fm_256_tar.yml', help='Path to config file')
+    parser.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='override config keys (YAML values)')
     args = parser.parse_args()
     
-    main(args.config)
+    main(args.config, args.set)
diff --git a/vosr.py b/vosr.py
index 1dacc0a..0089e72 100644
--- a/vosr.py
+++ b/vosr.py
@@ -1,57 +1,63 @@
 import torch
 import torch.nn as nn
 from einops import rearrange
 import numpy as np
 import random
 import torch.distributions as D
 
 
 def _beta_ratio(size, alpha: float, beta: float, device="cpu"):
     return D.Beta(alpha, beta).sample(size).to(device)
 
 
+def sample_n_loops(seed, step, max_depth):
+    """Loop count for one optimizer step: uniform on 1..max_depth, seeded by (seed, step) only.
+    Uses its own generator, so it never touches the global python/numpy/torch RNG."""
+    return int(np.random.default_rng([int(seed), int(step)]).integers(1, int(max_depth) + 1))
+
+
 def stopgrad(x):
     return x.detach().clone()
 
 
 def _zero_like(x):
     """Create zero tensor(s) matching x, which can be Tensor or list of Tensors."""
     if isinstance(x, (list, tuple)):
         return [torch.zeros_like(xi) for xi in x]
     return torch.zeros_like(x)
 
 
 def _set_indices(x, indices, src):
     """x[indices] = src[indices] for Tensor or list of Tensors."""
     if isinstance(x, (list, tuple)):
         for i in range(len(x)):
             x[i][indices] = src[i][indices]
     else:
         x[indices] = src[indices]
 
 
 class VOSR(nn.Module):
     def __init__(
         self,
         time_dist        = ['lognorm', -0.4, 1.0],
         cfg_ratio        = 0.10,
         cfg_scale        = 2.0,
         interp_type      = 'lin',
         u_weight         = 1,
         a = 1.0,
         b = 1.0,
         accelerator = None,
         t_start:                float = 0.0,
         t_end:                  float = 1.0,
         args=None,
     ):
         super().__init__()
         self.time_dist   = time_dist
         self.interp_type = interp_type
         self.cfg_ratio   = cfg_ratio
         self.cfg_scale   = cfg_scale
         self.args = args
         self.u_weight = u_weight
         self.device = accelerator.device
         self.a = a
         self.b = b
@@ -161,189 +167,220 @@ class VOSR(nn.Module):
 
         v = eps - hq
         v_current = model(inp, t, z=z_mixed)
         v_error = v_current - v
         loss = (v_error ** 2).mean()
         return loss, loss
 
     def loss_fm_distill_shortcut_improved(self, model, lq, hq, z=None, model_tea=None):
         B, device = hq.size(0), hq.device
         t, r = self.sample_t_r_v1(B, device)
         t_ = rearrange(t, "b -> b 1 1 1")
         r_ = rearrange(r, "b -> b 1 1 1")
 
         cond_strength_aelq = torch.sigmoid(torch.randn(B, device=device) * self.args.cond_strength_aelq_list[1] + self.args.cond_strength_aelq_list[0])
         cond_strength_aelq = rearrange(cond_strength_aelq, "b -> b 1 1 1")
 
         eps = torch.randn_like(lq)
         _, lq_weak, lq_noised, lq_mixed, z_weak, z_noised, z_mixed = self._prepare_cfg_conditions_distill(B, device, lq, z, cond_strength_aelq)
 
         z_t = (1 - t_) * hq + t_ * eps
         v_target = eps - hq
         inp_mixed = torch.cat([lq_mixed, z_t], dim=1)
 
         v = self._teacher_target(model, model_tea, t, t_, lq_noised, lq_weak, z_t, z_noised, z_weak, z_mixed, v_target)
 
         v_current = model(inp_mixed, t=t, r=t, z=z_mixed)
         v_loss = ((v_current - v) ** 2).mean()
 
         with torch.no_grad():
             s = (t + r) / 2
             inp_i = torch.cat([lq_mixed, z_t], dim=1)
             v1 = model(inp_i, t=t, r=s, z=z_mixed)
 
             z_s = z_t - (t_-r_)/2*v1
             inp_i = torch.cat([lq_mixed, z_s], dim=1)
             v2 = model(inp_i, t=s, r=r, z=z_mixed)
 
             integral_approx = (v1 + v2) / 2
 
         u_current = model(inp_mixed, t, r, z_mixed)
         u_loss = ((u_current - stopgrad(integral_approx)) ** 2).mean()
 
         loss = v_loss + self.u_weight * u_loss
         return loss, loss
 
-    def _rcgm_consistency(self, model, rng_state, inp_mixed, lq_mixed, z_t, z_mixed, t, r, t_, r_, v, DELTA_T, RCGM_N):
+    def _rcgm_consistency(self, model, rng_state, inp_mixed, lq_mixed, z_t, z_mixed, t, r, t_, r_, v, DELTA_T, RCGM_N, n_loops=1):
         """Compute RCGM consistency loss."""
         torch.cuda.set_rng_state(rng_state)
-        u_current = model(inp_mixed, t=t, r=r, z=z_mixed)
+        u_current = model(inp_mixed, t=t, r=r, z=z_mixed, n_loops=n_loops)
 
         with torch.no_grad():
             delta = DELTA_T
             t_m_ = (t_ - delta).clamp(min=r_)
             actual_delta = t_ - t_m_
             z_t_m = z_t - v * actual_delta
 
             z_cur = z_t_m
             Ft_tar = torch.zeros_like(z_t)
             for step_i in range(RCGM_N):
                 frac_start = step_i / RCGM_N
                 frac_end = (step_i + 1) / RCGM_N
                 t_step_ = t_m_ * (1 - frac_start) + r_ * frac_start
                 t_next_ = t_m_ * (1 - frac_end) + r_ * frac_end
                 dt = t_step_ - t_next_
 
                 torch.cuda.set_rng_state(rng_state)
                 inp_step = torch.cat([lq_mixed, z_cur], dim=1)
-                v_step = model(inp_step, t=t_step_.reshape(-1), r=t_next_.reshape(-1), z=z_mixed)
+                v_step = model(inp_step, t=t_step_.reshape(-1), r=t_next_.reshape(-1), z=z_mixed, n_loops=n_loops)
 
                 z_cur = z_cur - dt * v_step
                 Ft_tar = Ft_tar + v_step * dt
 
             d = (t_ - r_).clamp(min=1e-6)
             near_mask = (t_ < (r_ + delta + 1e-6))
             cof_l = torch.where(near_mask, torch.ones_like(t_), d / delta)
             cof_r = torch.where(near_mask, 1.0 / d, torch.ones_like(t_) / delta)
 
             correction = (u_current.detach() * cof_l - Ft_tar * cof_r) - v
             correction = correction.clamp(min=-1.0, max=1.0)
             rcgm_target = u_current.detach() - correction
 
         u_loss = ((u_current - stopgrad(rcgm_target)) ** 2).mean()
         return u_loss
 
-    def loss_fm_distill_rcgm_improved(self, model, lq, hq, z=None, model_tea=None):
+    def loss_fm_distill_rcgm_improved(self, model, lq, hq, z=None, model_tea=None, n_loops=1, return_terms=False):
         B, device = hq.size(0), hq.device
         DELTA_T = getattr(self.args, 'rcgm_delta_t', 0.01)
         RCGM_N = getattr(self.args, 'rcgm_n_steps', 2)
         t, r = self.sample_t_r_v1(B, device)
         t_ = rearrange(t, "b -> b 1 1 1")
         r_ = rearrange(r, "b -> b 1 1 1")
 
         cond_strength_aelq = torch.sigmoid(torch.randn(B, device=device) * self.args.cond_strength_aelq_list[1] + self.args.cond_strength_aelq_list[0])
         cond_strength_aelq = rearrange(cond_strength_aelq, "b -> b 1 1 1")
 
         eps = torch.randn_like(lq)
         _, lq_weak, lq_noised, lq_mixed, z_weak, z_noised, z_mixed = self._prepare_cfg_conditions_distill(B, device, lq, z, cond_strength_aelq)
 
         z_t = (1 - t_) * hq + t_ * eps
         v_target = eps - hq
         inp_mixed = torch.cat([lq_mixed, z_t], dim=1)
 
         v = self._teacher_target(model, model_tea, t, t_, lq_noised, lq_weak, z_t, z_noised, z_weak, z_mixed, v_target)
 
         rng_state = torch.cuda.get_rng_state()
-        v_current = model(inp_mixed, t=t, r=t, z=z_mixed)
+        v_current = model(inp_mixed, t=t, r=t, z=z_mixed, n_loops=n_loops)
         v_loss = ((v_current - v) ** 2).mean()
 
-        u_loss = self._rcgm_consistency(model, rng_state, inp_mixed, lq_mixed, z_t, z_mixed, t, r, t_, r_, v, DELTA_T, RCGM_N)
+        u_loss = self._rcgm_consistency(model, rng_state, inp_mixed, lq_mixed, z_t, z_mixed, t, r, t_, r_, v, DELTA_T, RCGM_N, n_loops=n_loops)
 
         loss = v_loss + self.u_weight * u_loss
+        if return_terms:
+            return loss, loss, {"v_loss": v_loss.detach(), "u_loss": u_loss.detach()}
         return loss, loss
 
+    def loss_recon_onestep(self, model, lq, z, gt_pix, decode_fn, lpips_fn, n_loops=1, lpips_weight=2.0):
+        """Loss set A: one-step sample at (t=1, r=0) from the clean LQ latent and full DINOv2
+        features (as at inference), decoded by the frozen decoder; pixel MSE + lpips_weight * LPIPS.
+        decode_fn: latent (model scale) -> pixels in [-1, 1]; gt_pix in [-1, 1];
+        lpips_fn takes two images in [0, 1]."""
+        B, device = lq.size(0), lq.device
+        eps = torch.randn_like(lq)
+        t = torch.ones(B, device=device)
+        r = torch.zeros(B, device=device)
+        u = model(torch.cat([lq, eps], dim=1), t=t, r=r, z=z, n_loops=n_loops)
+        z_hat = eps - u                                   # = sample_onestep with n_steps=1
+        with torch.autocast(device_type=device.type, enabled=False):
+            pred = decode_fn(z_hat.float())               # [-1, 1], not clamped (keeps gradient)
+            gt = gt_pix.float()
+            mse = ((pred - gt) ** 2).mean()
+            lp = lpips_fn(((pred + 1) / 2).clamp(0, 1), ((gt + 1) / 2).clamp(0, 1)).mean()
+        loss = mse + lpips_weight * lp
+        return loss, {"recon_mse": mse.detach(), "recon_lpips": lp.detach()}
+
+    def loss_set_c(self, model, lq, hq, z, model_tea, gt_pix, decode_fn, lpips_fn, n_loops=1, lambda_recon=0.5):
+        """Loss set C: released RCGM distillation loss (set B) + lambda_recon * set A, the A term
+        from one extra student call at (1, 0) with the same n_loops."""
+        loss_b, _, terms = self.loss_fm_distill_rcgm_improved(model, lq, hq, z, model_tea=model_tea, n_loops=n_loops, return_terms=True)
+        loss_a, terms_a = self.loss_recon_onestep(model, lq, z, gt_pix, decode_fn, lpips_fn, n_loops=n_loops)
+        loss = loss_b + lambda_recon * loss_a
+        terms.update(terms_a)
+        terms.update({"loss_b": loss_b.detach(), "loss_a": loss_a.detach()})
+        return loss, loss, terms
+
     
 
     # ──────────────────── Sampling ──────────────────── #
 
     @torch.no_grad()
-    def sample_onestep(self, model, lq, venc_fea=None, n_steps: int = 8, schedule: str = "linear"):
+    def sample_onestep(self, model, lq, venc_fea=None, n_steps: int = 8, schedule: str = "linear", n_loops: int = 1, noise=None):
         B, device = lq.size(0), lq.device
-        z = torch.randn_like(lq)
+        z = torch.randn_like(lq) if noise is None else noise.to(device=lq.device, dtype=lq.dtype)
 
         if schedule == "linear":
             t_seq = torch.linspace(1., 0., n_steps + 1, device=device)
         elif schedule == "cosine":
             t_seq = torch.cos(torch.linspace(0, np.pi / 2, n_steps + 1, device=device))
         else:
             raise ValueError("schedule must be 'linear' or 'cosine'")
 
         for i in range(n_steps):
             t_cur, t_next = t_seq[i], t_seq[i + 1]
             inp = torch.cat([lq, z], dim=1)
-            u = model(inp, t_cur.repeat(B), t_next.repeat(B), venc_fea)
+            u = model(inp, t_cur.repeat(B), t_next.repeat(B), venc_fea, n_loops=n_loops)
             z = z - (t_cur - t_next) * u
 
         return z
 
     
 
     @torch.no_grad()
-    def sample_multistep_fm(self, model, lq, venc_fea=None, n_steps: int = 25, schedule: str = "linear"):
+    def sample_multistep_fm(self, model, lq, venc_fea=None, n_steps: int = 25, schedule: str = "linear", noise=None):
         B, device = lq.size(0), lq.device
 
-        eps = torch.randn_like(lq)
+        eps = torch.randn_like(lq) if noise is None else noise.to(device=lq.device, dtype=lq.dtype)
 
         # CFG condition preparation (cfg_ratio > 0 always)
         weak_cond_strength_aelq = (self.args.weak_cond_strength_aelq_list[0] + self.args.weak_cond_strength_aelq_list[1]) / 2.
         lq_weak = self.interpolate(lq, torch.zeros_like(lq), weak_cond_strength_aelq, self.interp_type)
 
         # weak_cond_strength_venc=0 => venc_fea_weak is zeros; cond_strength_venc=1 => venc_fea unchanged
         if isinstance(venc_fea, (list, tuple)):
             venc_fea_weak = [torch.zeros_like(fea) for fea in venc_fea]
         else:
             venc_fea_weak = torch.zeros_like(venc_fea) if venc_fea is not None else None
 
         z = eps
 
         if schedule == "linear":
             t_seq = torch.linspace(1., 0., n_steps + 1, device=device)
         elif schedule == "cosine":
             t_seq = torch.cos(torch.linspace(0, np.pi / 2, n_steps + 1, device=device))
         else:
             raise ValueError("schedule must be 'linear' or 'cosine'")
 
         for i in range(n_steps):
             t_cur, t_next = t_seq[i], t_seq[i + 1]
             dt = t_cur - t_next
 
             model_inp = torch.cat([lq, z], dim=1)
             model_t = t_cur.repeat(B)
             model_venc_fea = venc_fea
 
             if t_cur <= self.t_end and t_cur >= self.t_start:
                 inp_weak = torch.cat([lq_weak, z], dim=1)
                 model_inp = torch.cat([model_inp, inp_weak], dim=0)
                 model_t = model_t.repeat(2)
 
                 if venc_fea is not None:
                     if isinstance(venc_fea, (list, tuple)):
                         model_venc_fea = [torch.cat([v, w], dim=0) for v, w in zip(venc_fea, venc_fea_weak)]
                     else:
                         model_venc_fea = torch.cat([venc_fea, venc_fea_weak], dim=0)
 
             d_cur = model(model_inp, model_t, z=model_venc_fea)
 
             if t_cur <= self.t_end and t_cur >= self.t_start:
                 d_cur_cond, d_cur_weak = d_cur.chunk(2)
                 d_cur = d_cur_weak + self.cfg_scale * (d_cur_cond - d_cur_weak)
 

codex
The entry clear is present at the required point in both entry paths, and the pre-final clear remains. I’m now tracing every real training call around those two boundaries—especially set C’s v/u/A terms and the tensors computed before the second clear—then I’ll challenge the claimed controls with independent probes.
exec
/bin/bash -lc "nl -ba tests/test_looped.py | sed -n '760,1110p'; nl -ba tests/gpu_feedback_grad_check.py | sed -n '1,260p'; nl -ba train_vosr_distill.py | sed -n '880,955p'; git show HEAD:models/lightningdit.py | nl -ba | sed -n '500,675p'; rg -n \"autocast|loss_recon_onestep|loss_fm_distill_rcgm_improved|loss_set_c|loss_set|no_sync|accumulat|model\\(\" train_vosr_distill.py vosr.py -g '*.py'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
   760	        for k, v in T.LOOPED_DEFAULTS.items():
   761	            cfg.setdefault(k, v)
   762	        assert cfg["loop_feedback"] in ("hidden", "hq", "both"), f
   763	        assert cfg["loop"] or cfg["loop_feedback"] == "hidden", f
   764	        assert cfg["strict_init"] is True, f
   765	        assert cfg["output_dir"].startswith("/mnt/sdf/hyunbin/LoopedVOSR/runs/"), f
   766	        if cfg["loop_fuse_lr_mult"] != 1.0:
   767	            assert cfg["loop"], f
   768	    outs = [yaml.safe_load(open(f))["output_dir"] for f in glob.glob("configs/looped/*.yml")]
   769	    assert len(outs) == len(set(outs))
   770	
   771	
   772	# ---------------- FB-01: bf16 autocast weight-cast cache vs. no-grad earlier passes ----------------
   773	
   774	def _bf16():
   775	    return torch.autocast("cpu", dtype=torch.bfloat16)
   776	
   777	
   778	_GRAD_CHECK = ["blocks.0.attn.qkv.weight", "blocks.1.mlp.w12.weight", "x_embedder.proj.weight",
   779	               "t_embedder.mlp.0.weight", "r_embedder.mlp.0.weight", "t_block.1.weight", "final_layer.linear.weight"]
   780	
   781	
   782	def _feedback_names(m):
   783	    return [n for n, _ in m.named_parameters() if n.startswith(("loop_fuse.", "loop_embed."))]
   784	
   785	
   786	def _looped(mode, norm="none"):
   787	    m0, _ = _models()
   788	    m = LightningDiT(**KW, loop_fuse=True, loop_feedback=mode, loop_state_norm=norm)
   789	    m.load_state_dict(m0.state_dict(), strict=False)
   790	    return m
   791	
   792	
   793	@pytest.mark.parametrize("mode,norm", [("hidden", "none"), ("hidden", "rms"), ("hq", "none"), ("both", "none")])
   794	@pytest.mark.parametrize("n_loops", [2, 3, 4])
   795	def test_autocast_bf16_all_gradients_present(mode, norm, n_loops):
   796	    m = _looped(mode, norm)
   797	    x, t, r, z = _inputs_t()
   798	    with _bf16():
   799	        out = m(x, t, r, z, n_loops=n_loops)
   800	    out.float().square().mean().backward()
   801	    for n in _feedback_names(m) + _GRAD_CHECK:
   802	        if n.endswith("bias") and n.startswith("loop_fuse"):
   803	            continue  # bias grad is a plain sum; checked through the weight
   804	        g = m.get_parameter(n).grad
   805	        assert g is not None and g.abs().sum() > 0, (mode, norm, n_loops, n)
   806	
   807	
   808	def _cos(a, b):
   809	    a, b = a.flatten().double(), b.flatten().double()
   810	    return float(a @ b / (a.norm() * b.norm()))
   811	
   812	
   813	@pytest.mark.parametrize("n_loops", [3, 4])
   814	def test_autocast_gradients_match_fp32_direction(n_loops):
   815	    grads = {}
   816	    for amp in (False, True):
   817	        m = _looped("both")
   818	        torch.manual_seed(7)
   819	        for p in (m.loop_fuse.weight, m.loop_embed.proj.weight):
   820	            nn.init.normal_(p, std=0.02)
   821	        x, t, r, z = _inputs_t()
   822	        if amp:
   823	            with _bf16():
   824	                out = m(x, t, r, z, n_loops=n_loops)
   825	        else:
   826	            out = m(x, t, r, z, n_loops=n_loops)
   827	        out.float().square().mean().backward()
   828	        grads[amp] = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
   829	    assert set(grads[True]) == set(grads[False])
   830	    for n in ["loop_fuse.weight", "loop_embed.proj.weight", "blocks.1.mlp.w12.weight", "final_layer.linear.weight"]:
   831	        assert _cos(grads[True][n], grads[False][n]) > 0.98, (n, _cos(grads[True][n], grads[False][n]))
   832	
   833	
   834	@pytest.mark.parametrize("loss_set", ["A", "B", "C"])
   835	@pytest.mark.parametrize("n_loops", [3, 4])
   836	def test_loss_sets_under_autocast_train_feedback(loss_set, n_loops):
   837	    torch.manual_seed(0)
   838	    m = _looped("both")
   839	    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
   840	    vosr = _vosr()
   841	    dec, lpips_fn = _decoder_and_lpips()
   842	    lq, hq, z = torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8), [torch.randn(2, 16, 32)]
   843	    gt = torch.rand(2, 3, 16, 16) * 2 - 1
   844	    decode_fn = lambda zl: dec(zl / 0.18215)
   845	    with _bf16():  # one autocast context per micro-batch, as accelerator.autocast() in the training loop
   846	        if loss_set == "A":
   847	            loss, _ = vosr.loss_recon_onestep(m, lq, z, gt, decode_fn, lpips_fn, n_loops=n_loops)
   848	        elif loss_set == "B":
   849	            loss, _ = vosr.loss_fm_distill_rcgm_improved(m, lq, hq, z, model_tea=tea, n_loops=n_loops)
   850	        else:
   851	            loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, decode_fn, lpips_fn, n_loops=n_loops)
   852	    loss.float().backward()
   853	    for n in ["loop_fuse.weight", "loop_embed.proj.weight", "blocks.1.mlp.w12.weight", "final_layer.linear.weight"]:
   854	        g = m.get_parameter(n).grad
   855	        assert g is not None and g.abs().sum() > 0, (loss_set, n_loops, n)
   856	
   857	
   858	_COMPILED_PROBE = r'''
   859	import sys, torch
   860	sys.path[:0] = ["tests", "."]
   861	import test_looped as T
   862	bad = []
   863	for mode, norm in [("hidden", "none"), ("hidden", "rms"), ("hq", "none"), ("both", "none")]:
   864	    for n_loops in (2, 3, 4):
   865	        m = T._looped(mode, norm)
   866	        x, t, r, z = T._inputs_t()
   867	        with T._bf16():
   868	            out = m(x, t, r, z, n_loops=n_loops)
   869	        out.float().square().mean().backward()
   870	        for n in [k for k in T._feedback_names(m) if k.endswith("weight")] + T._GRAD_CHECK:
   871	            g = m.get_parameter(n).grad
   872	            if g is None or g.abs().sum() == 0:
   873	                bad.append((mode, norm, n_loops, n))
   874	print("BAD", bad)
   875	sys.exit(1 if bad else 0)
   876	'''
   877	
   878	
   879	def test_autocast_gradients_with_torch_compile_cpu(tmp_path):
   880	    """Same as test_autocast_bf16_all_gradients_present, with the model's @torch.compile active
   881	    (inductor CPU backend; needs a C++ compiler). Runs in a subprocess without TORCHDYNAMO_DISABLE."""
   882	    import os
   883	    import shutil
   884	    import subprocess
   885	    import sys
   886	    if shutil.which("g++") is None:
   887	        pytest.skip("no C++ compiler for the inductor CPU backend")
   888	    env = {k: v for k, v in os.environ.items() if k != "TORCHDYNAMO_DISABLE"}
   889	    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
   890	    p = subprocess.run([sys.executable, "-c", _COMPILED_PROBE], env=env, capture_output=True, text=True, timeout=1500)
   891	    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-3000:]
   892	
   893	
   894	# ---------------- FB-01 round 2: every gradient call self-contained (entry clear) ----------------
   895	
   896	PREFIX = ["x_embedder.proj.weight", "x_embedder.proj.bias", "t_embedder.mlp.0.weight", "t_embedder.mlp.2.weight",
   897	          "r_embedder.mlp.0.weight", "r_embedder.mlp.2.weight", "t_block.1.weight", "mlp_ca.fc1.weight", "mlp_ca.fc2.weight"]
   898	CORE = ["blocks.1.mlp.w12.weight", "blocks.0.attn.qkv.weight", "final_layer.linear.weight"]
   899	MODES = [("hidden", "none"), ("hidden", "rms"), ("hq", "none"), ("both", "none")]
   900	
   901	
   902	def _set_c_terms(m, n_loops, seed=0, tea_seed=1):
   903	    """Run set C through the real vosr.loss_set_c inside one bf16 autocast context; return the graph-
   904	    bearing terms: A (reconstruction), u (RCGM consistency), v (velocity) and the total."""
   905	    torch.manual_seed(tea_seed)
   906	    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
   907	    vosr = _vosr()
   908	    dec, lpips_fn = _decoder_and_lpips()
   909	    g = torch.Generator().manual_seed(seed)
   910	    lq, hq = torch.randn(2, 4, 8, 8, generator=g), torch.randn(2, 4, 8, 8, generator=g)
   911	    z, gt = [torch.randn(2, 16, 32, generator=g)], torch.rand(2, 3, 16, 16, generator=g) * 2 - 1
   912	    cap = {}
   913	    orig_a, orig_u = vosr.loss_recon_onestep, vosr._rcgm_consistency
   914	
   915	    def cap_a(*a, **k):
   916	        out = orig_a(*a, **k)
   917	        cap["A"] = out[0]
   918	        return out
   919	
   920	    def cap_u(*a, **k):
   921	        cap["u"] = orig_u(*a, **k)
   922	        return cap["u"]
   923	    vosr.loss_recon_onestep, vosr._rcgm_consistency = cap_a, cap_u
   924	    torch.manual_seed(seed)
   925	    with _bf16():
   926	        loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, lambda zl: dec(zl / 0.18215), lpips_fn, n_loops=n_loops,
   927	                                     lambda_recon=0.5)
   928	    loss_b = loss - 0.5 * cap["A"]
   929	    return {"A": cap["A"], "u": cap["u"], "v": loss_b - cap["u"], "total": loss}  # u_weight = 1
   930	
   931	
   932	def _grads(term, m, names):
   933	    params = [m.get_parameter(n) for n in names]
   934	    gs = torch.autograd.grad(term.float(), params, retain_graph=True, allow_unused=True)
   935	    return dict(zip(names, gs))
   936	
   937	
   938	def _missing(gd):
   939	    return sorted(n for n, g in gd.items() if g is None or g.abs().sum() == 0)
   940	
   941	
   942	def _set_c_isolated_missing(mode, norm, n_loops):
   943	    m = _looped(mode, norm)
   944	    names = PREFIX + CORE + [n for n, _ in m.named_parameters() if n.startswith(("loop_fuse.", "loop_embed."))]
   945	    terms = _set_c_terms(m, n_loops)
   946	    bad = {}
   947	    for term in ("A", "u", "v"):
   948	        # velocity call has r = t, so r_embedder(r) * (t - r) contributes exactly zero there
   949	        nm = [n for n in names if not (term == "v" and n.startswith("r_embedder"))]
   950	        miss = _missing(_grads(terms[term], m, nm))
   951	        if miss:
   952	            bad[term] = miss
   953	    return bad
   954	
   955	
   956	@pytest.mark.parametrize("mode,norm", MODES)
   957	@pytest.mark.parametrize("n_loops", [2, 3, 4])
   958	def test_set_c_each_term_trains_every_module(mode, norm, n_loops):
   959	    bad = _set_c_isolated_missing(mode, norm, n_loops)
   960	    assert not bad, bad
   961	
   962	
   963	@pytest.mark.parametrize("mode,norm", MODES)
   964	@pytest.mark.parametrize("n_loops", [1, 2, 3, 4])
   965	@pytest.mark.parametrize("pre", [None, 1, 3])
   966	def test_gradient_call_is_self_contained(mode, norm, n_loops, pre):
   967	    """A gradient call after arbitrary no-grad use of the model in the same autocast context gives the
   968	    same gradients as that call alone in a fresh context."""
   969	    m = _looped(mode, norm)
   970	    torch.manual_seed(3)
   971	    for n, p in m.named_parameters():
   972	        if n.startswith(("loop_fuse.", "loop_embed.")):
   973	            nn.init.normal_(p, std=0.02)
   974	    x, t, r, z = _inputs_t()
   975	    x2, t2, r2, z2 = _inputs_t(seed=9)
   976	    names = [n for n, _ in m.named_parameters()]
   977	
   978	    def run(pre_n):
   979	        with _bf16():
   980	            if pre_n is not None:
   981	                with torch.no_grad():
   982	                    m(x2, t2, r2, z2, n_loops=pre_n)
   983	                    m.forward_flexible(x2, t2, r2, z2, n_loops=1)
   984	            out = m(x, t, r, z, n_loops=n_loops)
   985	        return _grads(out.float().square().mean(), m, names)
   986	    alone, after = run(None), run(pre)
   987	    for n in names:
   988	        a, b = alone[n], after[n]
   989	        assert (a is None) == (b is None), n
   990	        if a is not None:
   991	            assert torch.equal(a, b), n
   992	    assert not _missing({n: alone[n] for n in PREFIX + CORE})
   993	
   994	
   995	def test_unlooped_control_set_c_matches_upstream_head(tmp_path):
   996	    """The un-looped control (no feedback module, so no cache clearing) gives the same set-C gradients as
   997	    the unmodified upstream LightningDiT, and its reconstruction term reaches every prefix module."""
   998	    import importlib
   999	    import shutil
  1000	    import subprocess
  1001	    import sys
  1002	    try:
  1003	        src = subprocess.run(["git", "show", "HEAD:models/lightningdit.py"], capture_output=True, text=True,
  1004	                             check=True).stdout
  1005	    except Exception:
  1006	        pytest.skip("git HEAD not available")
  1007	    pkg = tmp_path / "upstream_models_c"
  1008	    shutil.copytree("models", pkg)
  1009	    (pkg / "lightningdit.py").write_text(src)
  1010	    sys.path.insert(0, str(tmp_path))
  1011	    try:
  1012	        up = importlib.import_module("upstream_models_c.lightningdit")
  1013	    finally:
  1014	        sys.path.pop(0)
  1015	
  1016	    class NoLoops(nn.Module):  # upstream forward has no n_loops argument
  1017	        def __init__(self, m):
  1018	            super().__init__()
  1019	            self.m = m
  1020	
  1021	        def forward(self, *a, n_loops=1, **k):
  1022	            assert n_loops == 1
  1023	            return self.m(*a, **k)
  1024	
  1025	    m0, _ = _models()
  1026	    mu = up.LightningDiT(**KW)
  1027	    mu.load_state_dict(m0.state_dict(), strict=True)
  1028	    names = [n for n, _ in m0.named_parameters()]
  1029	    ours = _set_c_terms(m0, 1)
  1030	    theirs = _set_c_terms(NoLoops(mu), 1)
  1031	    for term in ("A", "u", "v", "total"):
  1032	        torch.testing.assert_close(ours[term].detach(), theirs[term].detach(), rtol=0, atol=0)
  1033	        go = _grads(ours[term], m0, names)
  1034	        gu = dict(zip(names, torch.autograd.grad(theirs[term].float(), [mu.get_parameter(n) for n in names],
  1035	                                                 retain_graph=True, allow_unused=True)))
  1036	        for n in names:
  1037	            assert (go[n] is None) == (gu[n] is None), (term, n)
  1038	            if go[n] is not None:
  1039	                assert torch.equal(go[n], gu[n]), (term, n)
  1040	    assert not _missing(_grads(ours["A"], m0, PREFIX + CORE))
  1041	
  1042	
  1043	_COMPILED_SET_C_PROBE = r'''
  1044	import sys, torch
  1045	sys.path[:0] = ["tests", "."]
  1046	import test_looped as T
  1047	torch.cuda.get_rng_state = lambda *a, **k: None   # as the _no_cuda_rng fixture (CPU only)
  1048	torch.cuda.set_rng_state = lambda *a, **k: None
  1049	bad = {}
  1050	for mode, norm in T.MODES:
  1051	    for n_loops in (2, 3, 4):
  1052	        b = T._set_c_isolated_missing(mode, norm, n_loops)
  1053	        if b:
  1054	            bad[(mode, norm, n_loops)] = b
  1055	print("BAD", bad)
  1056	sys.exit(1 if bad else 0)
  1057	'''
  1058	
  1059	
  1060	def test_set_c_isolated_terms_with_torch_compile_cpu(tmp_path):
  1061	    import os
  1062	    import shutil
  1063	    import subprocess
  1064	    import sys
  1065	    if shutil.which("g++") is None:
  1066	        pytest.skip("no C++ compiler for the inductor CPU backend")
  1067	    env = {k: v for k, v in os.environ.items() if k != "TORCHDYNAMO_DISABLE"}
  1068	    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
  1069	    p = subprocess.run([sys.executable, "-c", _COMPILED_SET_C_PROBE], env=env, capture_output=True, text=True,
  1070	                       timeout=2400)
  1071	    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
     1	"""GPU check for FB-01 (not collected by pytest; run first when GPUs return).
     2	
     3	The released VOSR_0.5B_os student, looped in each feedback mode, trained through the REAL loss functions
     4	of sets A, B and C (vosr.py, the same call order as train_vosr_distill.py) inside one bf16 autocast context
     5	per loss call, with the model's torch.compile ON (do not set TORCHDYNAMO_DISABLE), at n_loops 2, 3, 4.
     6	Each loss term is isolated (A: reconstruction; B/C: velocity v and RCGM consistency u) with
     7	torch.autograd.grad, and must give a non-zero gradient to every prefix module (x_embedder, t_embedder,
     8	r_embedder, t_block, mlp_ca), a mid-stack block, the head and every feedback parameter (weights and
     9	biases). r_embedder is exempt for the velocity term (r = t there, so r_embedder(r) * (t - r) == 0).
    10	Exits non-zero on any missing gradient. Inputs are random (latents, DINO features, ground-truth pixels).
    11	
    12	Run from the VOSR dir:
    13	  PYTHONPATH=. TORCH_HOME=$PWD/preset/ckpts/torch_cache CUDA_VISIBLE_DEVICES=<one free GPU> \
    14	      python tests/gpu_feedback_grad_check.py
    15	"""
    16	import os
    17	import sys
    18	from types import SimpleNamespace
    19	
    20	import torch
    21	import yaml
    22	from argparse import Namespace
    23	from safetensors.torch import load_file
    24	
    25	torch.hub.set_dir('preset/ckpts/torch_cache')
    26	import pyiqa  # noqa: E402
    27	from models.lightningdit import LightningDiT  # noqa: E402
    28	from models.light_decoder import LightDecoder  # noqa: E402
    29	from vosr import VOSR  # noqa: E402
    30	
    31	assert os.environ.get('TORCHDYNAMO_DISABLE', '0') in ('', '0'), 'run with torch.compile enabled'
    32	dev = torch.device('cuda')
    33	args = Namespace(**yaml.safe_load(open('configs/looped/C_loop.yml')))
    34	
    35	PREFIX = ['x_embedder.proj.weight', 'x_embedder.proj.bias', 't_embedder.mlp.0.weight', 't_embedder.mlp.2.weight',
    36	          'r_embedder.mlp.0.weight', 'r_embedder.mlp.2.weight', 't_block.1.weight', 'mlp_ca.fc1.weight',
    37	          'mlp_ca.fc2.weight']
    38	CORE = ['blocks.14.attn.qkv.weight', 'blocks.14.mlp.w12.weight', 'final_layer.linear.weight']
    39	
    40	
    41	def build(aux, ckpt, **loop_kw):
    42	    m = LightningDiT(input_size=args.resolution // 8, patch_size=args.patch_size, in_channels=8, out_channels=4,
    43	                     hidden_size=args.dim, depth=args.depth, num_heads=args.num_heads, mlp_ratio=args.mlp_ratio,
    44	                     z_dims=args.enc_dim, encdim_ratio=args.encdim_ratio, auxiliary_time_cond=aux,
    45	                     use_qknorm=args.use_qknorm, use_swiglu=args.use_swiglu, use_rope=args.use_rope,
    46	                     use_rmsnorm=args.use_rmsnorm, wo_shift=args.wo_shift,
    47	                     num_fused_layers=len(args.layer_dinov2b_list), **loop_kw)
    48	    m.load_state_dict(load_file(ckpt), strict=False)
    49	    return m.to(dev)
    50	
    51	
    52	tea = build(False, args.teacher_ckpt).eval().requires_grad_(False)
    53	lw = torch.load(args.lwdecoder_path, map_location='cpu')
    54	dec = LightDecoder(in_channels=lw['config']['in_channels'], out_channels=lw['config']['out_channels'],
    55	                   block_out_channels=tuple(lw['config']['block_out_channels']),
    56	                   layers_per_block=lw['config']['layers_per_block'])
    57	dec.load_state_dict(lw['model_state_dict'])
    58	dec = dec.to(dev).eval().requires_grad_(False)
    59	decode_fn = lambda zl: dec(zl / 0.18215)  # SD2 VAE scaling factor
    60	lpips_fn = pyiqa.create_metric('lpips-vgg', device=dev, as_loss=True).eval().requires_grad_(False)
    61	vosr = VOSR(u_weight=args.u_weight, time_dist=args.time_dist, cfg_ratio=args.cfg_ratio, cfg_scale=args.cfg_scale,
    62	            interp_type=args.interp_type, a=args.a, b=args.b, accelerator=SimpleNamespace(device=dev),
    63	            t_start=args.t_start, t_end=args.t_end, args=args)
    64	
    65	g = torch.Generator(device=dev).manual_seed(0)
    66	B = 2
    67	lq = torch.randn(B, 4, 64, 64, device=dev, generator=g)
    68	hq = torch.randn(B, 4, 64, 64, device=dev, generator=g)
    69	z = [torch.randn(B, 1024, 768, device=dev, generator=g)]
    70	gt = torch.rand(B, 3, 512, 512, device=dev, generator=g) * 2 - 1
    71	
    72	cap = {}
    73	orig_a, orig_u = vosr.loss_recon_onestep, vosr._rcgm_consistency
    74	
    75	
    76	def cap_a(*a, **k):
    77	    out = orig_a(*a, **k)
    78	    cap['A'] = out[0]
    79	    return out
    80	
    81	
    82	def cap_u(*a, **k):
    83	    cap['u'] = orig_u(*a, **k)
    84	    return cap['u']
    85	
    86	
    87	vosr.loss_recon_onestep, vosr._rcgm_consistency = cap_a, cap_u
    88	
    89	
    90	def terms_for(loss_set, m, n_loops):
    91	    cap.clear()
    92	    with torch.autocast('cuda', dtype=torch.bfloat16):  # one context per micro-batch, as accelerator.autocast()
    93	        if loss_set == 'A':
    94	            vosr.loss_recon_onestep(m, lq, z, gt, decode_fn, lpips_fn, n_loops=n_loops)
    95	            return {'A': cap['A']}
    96	        if loss_set == 'B':
    97	            loss, _ = vosr.loss_fm_distill_rcgm_improved(m, lq, hq, z, model_tea=tea, n_loops=n_loops)
    98	            return {'u': cap['u'], 'v': loss - args.u_weight * cap['u']}
    99	        loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, decode_fn, lpips_fn, n_loops=n_loops,
   100	                                     lambda_recon=args.lambda_recon)
   101	        loss_b = loss - args.lambda_recon * cap['A']
   102	        return {'A': cap['A'], 'u': cap['u'], 'v': loss_b - args.u_weight * cap['u']}
   103	
   104	
   105	bad = []
   106	for mode, norm in [('hidden', 'none'), ('hidden', 'rms'), ('hq', 'none'), ('both', 'none')]:
   107	    m = build(True, args.pretrained_ckpt, loop_fuse=True, loop_feedback=mode, loop_state_norm=norm).train()
   108	    fb = [n for n, _ in m.named_parameters() if n.startswith(('loop_fuse.', 'loop_embed.'))]
   109	    for loss_set in ('A', 'B', 'C'):
   110	        for n_loops in (2, 3, 4):
   111	            terms = terms_for(loss_set, m, n_loops)
   112	            for term, val in terms.items():
   113	                names = [n for n in PREFIX + CORE + fb if not (term == 'v' and n.startswith('r_embedder'))]
   114	                gs = torch.autograd.grad(val.float(), [m.get_parameter(n) for n in names], retain_graph=True,
   115	                                         allow_unused=True)
   116	                miss = [n for n, gr in zip(names, gs) if gr is None or gr.abs().sum().item() == 0]
   117	                print(f'{mode}/{norm} set {loss_set} n_loops={n_loops} term {term}: '
   118	                      f'{"OK" if not miss else "MISSING " + str(miss)}', flush=True)
   119	                bad += [(mode, norm, loss_set, n_loops, term, n) for n in miss]
   120	            del terms
   121	    del m
   122	    torch.cuda.empty_cache()
   123	if bad:
   124	    sys.exit(f'FAIL: {len(bad)} missing/zero gradients, e.g. {bad[:10]}')
   125	print('PASS: every term of sets A/B/C trains every prefix module, the mid block, the head and all feedback '
   126	      'parameters under bf16 autocast + torch.compile, n_loops 2-4, all feedback modes')
   880	    gc.disable()
   881	    step_terms, step_t0 = [], time.time()
   882	    
   883	    while global_step < args.max_train_steps:
   884	        epoch += 1
   885	        
   886	        if epoch > 1:
   887	            gc.collect()
   888	            torch.cuda.empty_cache()
   889	            
   890	        for batch in train_dataloader:
   891	
   892	            hq = batch["hq"].to(accelerator.device, non_blocking=True)
   893	            with torch.no_grad():
   894	                _, lq = degradation.degrade_process(hq, resize_bak=True)
   895	                hq, lq = hq*2-1, lq*2-1
   896	
   897	            with torch.no_grad():
   898	                with accelerator.autocast():
   899	                    raw_image = (0.5*lq + 0.5)*255 
   900	                    raw_image_ = preprocess_raw_image(raw_image, args)
   901	                    features, x_norm = unwrapped_venc.forward_with_features(raw_image_)
   902	                    z = [v for k, v in features.items() if k.startswith('layer_')]
   903	                    z[-1] = x_norm
   904	                    z = [z[i] for i in args.layer_dinov2b_list]
   905	                    
   906	            with accelerator.accumulate(model):
   907	                if global_step >= args.max_train_steps:
   908	                    break
   909	                    
   910	                hq_pix = hq  # ground-truth pixels in [-1, 1] (loss sets A/C)
   911	                n_loops = sample_n_loops(args.seed or 0, global_step, args.loop_max_depth) if args.loop else 1
   912	                with torch.no_grad():
   913	                    combined = torch.cat([lq, hq], dim=0)
   914	                    if args.ae_type == 'qwen':
   915	                        combined_latent = (unwrapped_model_ae.encode(combined).latent_dist.sample() - latents_mean) * latents_std
   916	                    elif args.ae_type == 'sd2':
   917	                        combined_latent = unwrapped_model_ae.encode(combined.to(unwrapped_model_ae.dtype)).latent_dist.sample() * unwrapped_model_ae.config.scaling_factor
   918	                    lq, hq = combined_latent.chunk(2, dim=0)
   919	                
   920	                terms = {}
   921	                with accelerator.autocast():
   922	                    if args.loss_set == 'A':
   923	                        loss, terms = vosr.loss_recon_onestep(model, lq, z, hq_pix, decode_fn, lpips_loss_fn, n_loops=n_loops)
   924	                        loss_backward = loss
   925	                    elif args.loss_set == 'C':
   926	                        assert args.distill_type == 'rcgm'
   927	                        loss, loss_backward, terms = vosr.loss_set_c(model, lq, hq, z, model_tea, hq_pix, decode_fn, lpips_loss_fn,
   928	                                                                     n_loops=n_loops, lambda_recon=args.lambda_recon)
   929	                    elif args.distill_type == 'shortcut':
   930	                        assert not args.loop, "looping is implemented for the rcgm loss only"
   931	                        loss, loss_backward = vosr.loss_fm_distill_shortcut_improved(model, lq, hq, z, model_tea=model_tea)
   932	                    elif args.distill_type == 'rcgm':
   933	                        loss, loss_backward, terms = vosr.loss_fm_distill_rcgm_improved(model, lq, hq, z, model_tea=model_tea,
   934	                                                                                         n_loops=n_loops, return_terms=True)
   935	                    else:
   936	                        raise ValueError(f"Invalid distill type: {args.distill_type}")
   937	                if args.step_log:
   938	                    step_terms.append({"loss": loss.detach(), **terms})
   939	
   940	                # Backward and optimize
   941	                accelerator.backward(loss_backward)
   942	                
   943	                if accelerator.sync_gradients and args.max_grad_norm > 0:
   944	                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
   945	                
   946	                optimizer.step()
   947	                optimizer.zero_grad(set_to_none=True)
   948	
   949	                if accelerator.sync_gradients:
   950	                    update_ema(ema, accelerator.unwrap_model(model), args.ema_decay)
   951	                    # update_ema(ema, model)
   952	                
   953	            # Checks if the accelerator has performed an optimization step behind the scenes
   954	            if accelerator.sync_gradients:
   955	                lr_scheduler.step()              
   500	        t_raw = t                                                        # (N,) save raw timestep
   501	        t = self.t_embedder(t)                                          # (N, D)
   502	        r = self.r_embedder(r)*(t_raw-r).unsqueeze(-1) if self.r_embedder is not None else 0    # (N, D)
   503	        c = t + r                                                        # (N, D)
   504	
   505	        c0 = self.t_block(c)
   506	
   507	        if self.z_dims is not None:
   508	            z = z[0]
   509	            z = self.layer_norm(z)  
   510	            z = self.mlp_ca(z)  
   511	
   512	        for block in self.blocks:
   513	            if use_checkpoint:
   514	                x = checkpoint(block, x, c0, z, self.feat_rope, use_reentrant=True)
   515	            else:
   516	                x = block(x, c0, z, self.feat_rope)
   517	
   518	        x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
   519	        x = self.unpatchify(x)                   # (N, out_channels, H, W)
   520	
   521	        return x
   522	    
   523	    def _get_dynamic_rope(self, hw_seq_len, device, dtype):
   524	        """
   525	        Dynamically generate RoPE for variable-size inputs.
   526	
   527	        Args:
   528	            hw_seq_len: patch grid side length (H // patch_size)
   529	            device: target device
   530	            dtype: target dtype
   531	        Returns:
   532	            A temporary RoPE forward callable.
   533	        """
   534	        if not self.use_rope:
   535	            return None
   536	
   537	        half_head_dim = self.hidden_size // self.num_heads // 2
   538	        pt_seq_len = self.x_embedder.img_size[0] // self.patch_size
   539	
   540	        from einops import repeat
   541	        theta = 10000
   542	        freqs = 1. / (theta ** (torch.arange(0, half_head_dim, 2, device=device)[:(half_head_dim // 2)].float() / half_head_dim))
   543	
   544	        t = torch.arange(hw_seq_len, device=device).float() / hw_seq_len * pt_seq_len
   545	
   546	        freqs = torch.einsum('..., f -> ... f', t, freqs)
   547	        freqs = repeat(freqs, '... n -> ... (n r)', r=2)
   548	
   549	        from .pos_embed import broadcat
   550	        freqs = broadcat((freqs[:, None, :], freqs[None, :, :]), dim=-1)
   551	
   552	        freqs_cos = freqs.cos().view(-1, freqs.shape[-1]).to(dtype)
   553	        freqs_sin = freqs.sin().view(-1, freqs.shape[-1]).to(dtype)
   554	
   555	        def dynamic_rope_fn(t_input):
   556	            from .pos_embed import rotate_half
   557	            return t_input * freqs_cos + rotate_half(t_input) * freqs_sin
   558	
   559	        return dynamic_rope_fn
   560	
   561	    def forward_flexible(self, x, t, r=None, z=None):
   562	        """
   563	        Forward pass that supports variable input sizes.
   564	        Unlike the standard forward, this dynamically generates RoPE
   565	        to accommodate the current input resolution.
   566	        """
   567	        use_checkpoint = self.use_checkpoint
   568	
   569	        N, C, H, W = x.shape
   570	        assert H == W, "forward_flexible currently only supports square inputs"
   571	
   572	        current_hw_seq_len = H // self.patch_size
   573	
   574	        x = self.x_embedder(x)   # (N, T, D)
   575	        t_raw = t   
   576	        t = self.t_embedder(t)                                          # (N, D)
   577	        r = self.r_embedder(r)*(t_raw-r).unsqueeze(-1) if self.r_embedder is not None else 0    # (N, D)
   578	        c = t + r                                                        # (N, D)
   579	
   580	        c0 = self.t_block(c)
   581	
   582	        if self.z_dims is not None and z is not None:
   583	            z = z[0]
   584	            z = self.layer_norm(z)  
   585	            z = self.mlp_ca(z)
   586	
   587	        if self.use_rope:
   588	            train_hw_seq_len = self.x_embedder.img_size[0] // self.patch_size
   589	            if current_hw_seq_len != train_hw_seq_len:
   590	                feat_rope = self._get_dynamic_rope(current_hw_seq_len, x.device, x.dtype)
   591	            else:
   592	                feat_rope = self.feat_rope
   593	        else:
   594	            feat_rope = None
   595	
   596	        for block in self.blocks:
   597	            if use_checkpoint:
   598	                x = checkpoint(block, x, c0, z, feat_rope, use_reentrant=True)
   599	            else:
   600	                x = block(x, c0, z, feat_rope)
   601	
   602	        x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
   603	        x = self.unpatchify(x)                    # (N, out_channels, H, W)
   604	
   605	        return x
   606	
   607	  
   608	
   609	def interpolate_pos_embed_2d(pos_embed, new_size, old_size):
   610	    """
   611	    Interpolate 2D positional embeddings via bicubic resize.
   612	    pos_embed: [1, old_H*old_W, D]
   613	    new_size: (new_H, new_W)
   614	    old_size: (old_H, old_W)
   615	    """
   616	    if new_size == old_size:
   617	        return pos_embed
   618	
   619	    old_H, old_W = old_size
   620	    new_H, new_W = new_size
   621	    D = pos_embed.shape[-1]
   622	
   623	    pos_embed_2d = pos_embed.reshape(1, old_H, old_W, D).permute(0, 3, 1, 2)
   624	
   625	    pos_embed_new = F.interpolate(
   626	        pos_embed_2d,
   627	        size=(new_H, new_W),
   628	        mode='bicubic',
   629	        align_corners=False
   630	    )
   631	
   632	    pos_embed_new = pos_embed_new.permute(0, 2, 3, 1).reshape(1, new_H * new_W, D)
   633	
   634	    return pos_embed_new
   635	
   636	def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
   637	    """
   638	    grid_size: int of the grid height and width
   639	    return:
   640	    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
   641	    """
   642	    grid_h = np.arange(grid_size, dtype=np.float32)
   643	    grid_w = np.arange(grid_size, dtype=np.float32)
   644	    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
   645	    grid = np.stack(grid, axis=0)
   646	
   647	    grid = grid.reshape([2, 1, grid_size, grid_size])
   648	    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
   649	    if cls_token and extra_tokens > 0:
   650	        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
   651	    return pos_embed
   652	
   653	
   654	def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
   655	    assert embed_dim % 2 == 0
   656	
   657	    # use half of dimensions to encode grid_h
   658	    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
   659	    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)
   660	
   661	    emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
   662	    return emb
   663	
   664	
   665	def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
   666	    """
   667	    embed_dim: output dimension for each position
   668	    pos: a list of positions to be encoded: size (M,)
   669	    out: (M, D)
   670	    """
   671	    assert embed_dim % 2 == 0
   672	    omega = np.arange(embed_dim // 2, dtype=np.float64)
   673	    omega /= embed_dim / 2.
   674	    omega = 1. / 10000**omega  # (D/2,)
   675	
vosr.py:141:                v_weak_pred = model(inp_weak, t=t, r=t, z=z_weak)
vosr.py:169:        v_current = model(inp, t, z=z_mixed)
vosr.py:192:        v_current = model(inp_mixed, t=t, r=t, z=z_mixed)
vosr.py:198:            v1 = model(inp_i, t=t, r=s, z=z_mixed)
vosr.py:202:            v2 = model(inp_i, t=s, r=r, z=z_mixed)
vosr.py:206:        u_current = model(inp_mixed, t, r, z_mixed)
vosr.py:215:        u_current = model(inp_mixed, t=t, r=r, z=z_mixed, n_loops=n_loops)
vosr.py:234:                v_step = model(inp_step, t=t_step_.reshape(-1), r=t_next_.reshape(-1), z=z_mixed, n_loops=n_loops)
vosr.py:251:    def loss_fm_distill_rcgm_improved(self, model, lq, hq, z=None, model_tea=None, n_loops=1, return_terms=False):
vosr.py:272:        v_current = model(inp_mixed, t=t, r=t, z=z_mixed, n_loops=n_loops)
vosr.py:282:    def loss_recon_onestep(self, model, lq, z, gt_pix, decode_fn, lpips_fn, n_loops=1, lpips_weight=2.0):
vosr.py:291:        u = model(torch.cat([lq, eps], dim=1), t=t, r=r, z=z, n_loops=n_loops)
vosr.py:293:        with torch.autocast(device_type=device.type, enabled=False):
vosr.py:301:    def loss_set_c(self, model, lq, hq, z, model_tea, gt_pix, decode_fn, lpips_fn, n_loops=1, lambda_recon=0.5):
vosr.py:304:        loss_b, _, terms = self.loss_fm_distill_rcgm_improved(model, lq, hq, z, model_tea=model_tea, n_loops=n_loops, return_terms=True)
vosr.py:305:        loss_a, terms_a = self.loss_recon_onestep(model, lq, z, gt_pix, decode_fn, lpips_fn, n_loops=n_loops)
vosr.py:330:            u = model(inp, t_cur.repeat(B), t_next.repeat(B), venc_fea, n_loops=n_loops)
vosr.py:381:            d_cur = model(model_inp, model_t, z=model_venc_fea)
train_vosr_distill.py:343:LOOPED_DEFAULTS = dict(loss_set='B', loop=False, loop_max_depth=4, lambda_recon=0.5,
train_vosr_distill.py:387:            "gradient_accumulation_steps": args.gradient_accumulation_steps,
train_vosr_distill.py:388:            "global_batch_per_optimizer_step": int(local_batch_size) * int(num_processes) * args.gradient_accumulation_steps}
train_vosr_distill.py:392:    """Mean of each logged term over this process's accumulation micro-batches, then over processes
train_vosr_distill.py:422:    assert config['loss_set'] in ('A', 'B', 'C'), config['loss_set']
train_vosr_distill.py:447:        f'ldit_distill_bs{args.train_batch_size*args.gradient_accumulation_steps:03d}'
train_vosr_distill.py:476:            gradient_accumulation_steps=args.gradient_accumulation_steps,
train_vosr_distill.py:525:    model_tea = None if args.loss_set == 'A' else LightningDiT(
train_vosr_distill.py:592:    if args.loss_set in ('A', 'C'):
train_vosr_distill.py:619:    def unwrap_model(model):
train_vosr_distill.py:620:        model = accelerator.unwrap_model(model)
train_vosr_distill.py:681:        logger.info(f"  gradient_accumulation_steps = {args.gradient_accumulation_steps}")
train_vosr_distill.py:682:        logger.info(f"  Effective batch size per GPU = {local_batch_size * args.gradient_accumulation_steps}")
train_vosr_distill.py:683:        logger.info(f"  Total effective batch size = {local_batch_size * accelerator.num_processes * args.gradient_accumulation_steps}")
train_vosr_distill.py:684:        logger.info(f"  Expected total batch size = {args.train_batch_size * args.gradient_accumulation_steps}")
train_vosr_distill.py:685:        if local_batch_size * accelerator.num_processes * args.gradient_accumulation_steps != args.train_batch_size * args.gradient_accumulation_steps:
train_vosr_distill.py:780:        unwrapped_model = accelerator.unwrap_model(model)
train_vosr_distill.py:839:        logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
train_vosr_distill.py:840:        logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
train_vosr_distill.py:866:    unwrapped_model_ae = accelerator.unwrap_model(model_ae)
train_vosr_distill.py:869:    unwrapped_venc = accelerator.unwrap_model(venc)
train_vosr_distill.py:898:                with accelerator.autocast():
train_vosr_distill.py:906:            with accelerator.accumulate(model):
train_vosr_distill.py:921:                with accelerator.autocast():
train_vosr_distill.py:922:                    if args.loss_set == 'A':
train_vosr_distill.py:923:                        loss, terms = vosr.loss_recon_onestep(model, lq, z, hq_pix, decode_fn, lpips_loss_fn, n_loops=n_loops)
train_vosr_distill.py:925:                    elif args.loss_set == 'C':
train_vosr_distill.py:927:                        loss, loss_backward, terms = vosr.loss_set_c(model, lq, hq, z, model_tea, hq_pix, decode_fn, lpips_loss_fn,
train_vosr_distill.py:933:                        loss, loss_backward, terms = vosr.loss_fm_distill_rcgm_improved(model, lq, hq, z, model_tea=model_tea,
train_vosr_distill.py:950:                    update_ema(ema, accelerator.unwrap_model(model), args.ema_decay)
train_vosr_distill.py:981:                        unwrapped_model = accelerator.unwrap_model(model)
train_vosr_distill.py:1038:                                with accelerator.autocast():

exec
/bin/bash -lc "rg -n \"@torch.compile|def forward|class LightningDiT|_autocast_active|loop_fuse|loop_embed|use_checkpoint\" models/lightningdit.py | head -100; nl -ba models/lightningdit.py | sed -n '1,180p'; nl -ba models/lightningdit.py | sed -n '300,470p'; git diff --unified=12 HEAD -- models/lightningdit.py | sed -n '1,420p'; tail -n 75 /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r2_out.md" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
54:    def forward(self, x, cond, mask=None):
97:@torch.compile
102:@torch.compile
142:    def forward(self, x: torch.Tensor, rope=None) -> torch.Tensor:
209:    # @torch.compile
210:    def forward(self, t: torch.Tensor) -> torch.Tensor:
216:class LightningDiTBlock(nn.Module):
293:    @torch.compile
294:    def forward(self, x, c, z=None, feat_rope=None):
323:    @torch.compile
324:    def forward(self, x, c):
335:def _autocast_active():
339:class LightningDiT(nn.Module):
359:        use_checkpoint=False,
364:        loop_fuse=False,
378:        self.use_checkpoint = use_checkpoint
438:        # loop_feedback (only with loop_fuse=True, which enables looping): 'hidden' feeds the last hidden
439:        # state through loop_fuse; 'hq' feeds the previous pass's clean-latent estimate through loop_embed
442:        assert loop_fuse or loop_feedback == 'hidden', "loop_feedback other than 'hidden' requires loop_fuse=True"
444:        self.loop_fuse = nn.Linear(hidden_size, hidden_size) if loop_fuse and loop_feedback != 'hq' else None
445:        self.loop_embed = (PatchEmbed(input_size, patch_size, out_channels, hidden_size, bias=True, strict_img_size=False)
446:                           if loop_fuse and loop_feedback != 'hidden' else None)
447:        # 'rms': fed-back state is RMS-normalised per token (no parameters) before loop_fuse.
452:        if self.loop_fuse is not None:
453:            nn.init.zeros_(self.loop_fuse.weight)
454:            nn.init.zeros_(self.loop_fuse.bias)
455:        if self.loop_embed is not None:
456:            nn.init.zeros_(self.loop_embed.proj.weight)
457:            nn.init.zeros_(self.loop_embed.proj.bias)
522:    def forward(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
552:        if ((self.loop_fuse is not None or self.loop_embed is not None)
553:                and torch.is_grad_enabled() and _autocast_active()):
565:        if self.loop_fuse is not None:
566:            f = self.loop_fuse(self._loop_state(h))
567:        if self.loop_embed is not None:
573:            e = self.loop_embed(z_hat)
585:        if n_loops > 1 and self.loop_fuse is None and self.loop_embed is None:
586:            raise ValueError("n_loops > 1 requires a model built with loop_fuse=True")
587:        use_checkpoint = self.use_checkpoint
596:            if last and k > 0 and grad_enabled and _autocast_active():
604:                    if use_checkpoint:
612:                elif self.loop_embed is not None or return_passes:
660:    def forward_flexible(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
     1	"""
     2	Lightning DiT's codes are built from original DiT & SiT.
     3	(https://github.com/facebookresearch/DiT; https://github.com/willisma/SiT)
     4	It demonstrates that a advanced DiT together with advanced diffusion skills
     5	could also achieve a very promising result with 1.35 FID on ImageNet 256 generation.
     6	
     7	Enjoy everyone, DiT strikes back!
     8	
     9	by Maple (Jingfeng Yao) from HUST-VL
    10	"""
    11	
    12	import os
    13	import math
    14	import numpy as np
    15	
    16	import torch
    17	import torch.nn as nn
    18	import torch.nn.functional as F
    19	from torch.utils.checkpoint import checkpoint
    20	
    21	from timm.models.vision_transformer import PatchEmbed, Mlp
    22	from .swiglu_ffn import SwiGLUFFN 
    23	from .pos_embed import VisionRotaryEmbeddingFast
    24	from .rmsnorm import RMSNorm
    25	
    26	
    27	
    28	class MultiHeadCrossAttention(nn.Module):
    29	    def __init__(self, d_model, num_heads, attn_drop=0.0, proj_drop=0.0, qk_norm=False, fused_attn: bool = True, **block_kwargs):
    30	        super().__init__()
    31	        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
    32	
    33	        self.d_model = d_model
    34	        self.num_heads = num_heads
    35	        self.head_dim = d_model // num_heads
    36	        self.scale = self.head_dim ** -0.5  
    37	        self.fused_attn = fused_attn
    38	
    39	        self.q_linear = nn.Linear(d_model, d_model)
    40	        self.k_linear = nn.Linear(d_model, d_model)
    41	        self.v_linear = nn.Linear(d_model, d_model)
    42	        
    43	        self.attn_drop = nn.Dropout(attn_drop)
    44	        self.proj = nn.Linear(d_model, d_model)
    45	        self.proj_drop = nn.Dropout(proj_drop)
    46	
    47	        if qk_norm:
    48	            self.q_norm = RMSNorm(self.head_dim)
    49	            self.k_norm = RMSNorm(self.head_dim)
    50	        else:
    51	            self.q_norm = nn.Identity()
    52	            self.k_norm = nn.Identity()
    53	
    54	    def forward(self, x, cond, mask=None):
    55	        B, N, C = x.shape
    56	        B_cond, N_cond, _ = cond.shape
    57	
    58	        q = self.q_linear(x)
    59	        k = self.k_linear(cond)
    60	        v = self.v_linear(cond)
    61	
    62	
    63	        q = q.view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
    64	        k = k.view(B_cond, N_cond, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
    65	        v = v.view(B_cond, N_cond, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
    66	        
    67	    
    68	        q = self.q_norm(q)
    69	        k = self.k_norm(k)
    70	
    71	
    72	        if self.fused_attn:
    73	            x = F.scaled_dot_product_attention(
    74	                q, k, v, 
    75	                attn_mask=None, 
    76	                dropout_p=self.attn_drop.p if self.training else 0.0
    77	            )
    78	        else:
    79	            q = q * self.scale
    80	            attn = q @ k.transpose(-2, -1)
    81	            attn = attn.softmax(dim=-1)
    82	            attn = self.attn_drop(attn)
    83	            x = attn @ v
    84	
    85	
    86	        x = x.permute(0, 2, 1, 3).contiguous().view(B, N, C)
    87	
    88	        x = self.proj(x)
    89	        x = self.proj_drop(x)
    90	
    91	        return x
    92	
    93	
    94	
    95	
    96	
    97	@torch.compile
    98	def modulate_adasin(x, shift, scale):
    99	    if shift is None:
   100	        return x * (1 + scale.unsqueeze(1))
   101	    return x * (1 + scale) + shift
   102	@torch.compile
   103	def modulate(x, shift, scale):
   104	    if shift is None:
   105	        return x * (1 + scale.unsqueeze(1))
   106	    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
   107	
   108	class Attention(nn.Module):
   109	    """
   110	    Attention module of LightningDiT.
   111	    """
   112	    def __init__(
   113	        self,
   114	        dim: int,
   115	        num_heads: int = 8,
   116	        qkv_bias: bool = False,
   117	        qk_norm: bool = False,
   118	        attn_drop: float = 0.,
   119	        proj_drop: float = 0.,
   120	        norm_layer: nn.Module = nn.LayerNorm,
   121	        fused_attn: bool = True,
   122	        use_rmsnorm: bool = False,
   123	    ) -> None:
   124	        super().__init__()
   125	        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
   126	        
   127	        self.num_heads = num_heads
   128	        self.head_dim = dim // num_heads
   129	        self.scale = self.head_dim ** -0.5
   130	        self.fused_attn = fused_attn
   131	        
   132	        if use_rmsnorm:
   133	            norm_layer = RMSNorm
   134	            
   135	        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
   136	        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
   137	        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
   138	        self.attn_drop = nn.Dropout(attn_drop)
   139	        self.proj = nn.Linear(dim, dim)
   140	        self.proj_drop = nn.Dropout(proj_drop)
   141	        
   142	    def forward(self, x: torch.Tensor, rope=None) -> torch.Tensor:
   143	        B, N, C = x.shape
   144	        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
   145	        q, k, v = qkv.unbind(0)
   146	        q, k = self.q_norm(q), self.k_norm(k)
   147	        
   148	        if rope is not None:
   149	            q = rope(q)
   150	            k = rope(k)
   151	
   152	        if self.fused_attn:
   153	            x = F.scaled_dot_product_attention(
   154	                q, k, v,
   155	                dropout_p=self.attn_drop.p if self.training else 0.,
   156	            )
   157	        else:
   158	            q = q * self.scale
   159	            attn = q @ k.transpose(-2, -1)
   160	            attn = attn.softmax(dim=-1)
   161	            attn = self.attn_drop(attn)
   162	            x = attn @ v
   163	
   164	        x = x.transpose(1, 2).reshape(B, N, C)
   165	        x = self.proj(x)
   166	        x = self.proj_drop(x)
   167	        return x
   168	
   169	
   170	class TimestepEmbedder(nn.Module):
   171	    """
   172	    Embeds scalar timesteps into vector representations.
   173	    Same as DiT.
   174	    """
   175	    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256) -> None:
   176	        super().__init__()
   177	        self.frequency_embedding_size = frequency_embedding_size
   178	        self.mlp = nn.Sequential(
   179	            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
   180	            nn.SiLU(),
   300	
   301	        x = x + gate_msa * self.attn(modulate_adasin(self.norm1(x), shift_msa, scale_msa), rope=feat_rope)
   302	        if self.z_dims is not None:
   303	            x = x + self.cross_attn(x, z)
   304	        x = x + gate_mlp * self.mlp(modulate_adasin(self.norm2(x), shift_mlp, scale_mlp))
   305	
   306	        return x
   307	
   308	class FinalLayer(nn.Module):
   309	    """
   310	    The final layer of LightningDiT.
   311	    """
   312	    def __init__(self, hidden_size, patch_size, out_channels, use_rmsnorm=False):
   313	        super().__init__()
   314	        if not use_rmsnorm:
   315	            self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
   316	        else:
   317	            self.norm_final = RMSNorm(hidden_size)
   318	        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
   319	        self.adaLN_modulation = nn.Sequential(
   320	            nn.SiLU(),
   321	            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
   322	        )
   323	    @torch.compile
   324	    def forward(self, x, c):
   325	        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
   326	        x = modulate(self.norm_final(x), shift, scale)
   327	        x = self.linear(x)
   328	        return x
   329	
   330	
   331	def _detach(z):
   332	    return z.detach() if torch.is_tensor(z) else z
   333	
   334	
   335	def _autocast_active():
   336	    return torch.is_autocast_enabled('cuda') or torch.is_autocast_enabled('cpu')
   337	
   338	
   339	class LightningDiT(nn.Module):
   340	    """
   341	    Diffusion model with a Transformer backbone.
   342	    """
   343	    def __init__(
   344	        self,
   345	        input_size=32,
   346	        patch_size=2,
   347	        in_channels=32,
   348	        out_channels=32,
   349	        hidden_size=1152,
   350	        depth=28,
   351	        num_heads=16,
   352	        mlp_ratio=4.0,
   353	        learn_sigma=False,
   354	        use_qknorm=False,
   355	        use_swiglu=False,
   356	        use_rope=False,
   357	        use_rmsnorm=False,
   358	        wo_shift=False,
   359	        use_checkpoint=False,
   360	        z_dims=None,
   361	        encdim_ratio=2, 
   362	        num_fused_layers=1,
   363	        auxiliary_time_cond=False,
   364	        loop_fuse=False,
   365	        loop_state_norm='none',
   366	        loop_feedback='hidden',
   367	    ):
   368	        super().__init__()
   369	        self.learn_sigma = learn_sigma
   370	        self.in_channels = in_channels  # lq + zt
   371	        self.out_channels = out_channels
   372	        self.patch_size = patch_size
   373	        self.num_heads = num_heads
   374	        self.use_rope = use_rope
   375	        self.use_rmsnorm = use_rmsnorm
   376	        self.depth = depth
   377	        self.hidden_size = hidden_size
   378	        self.use_checkpoint = use_checkpoint
   379	        self.x_embedder = PatchEmbed(input_size, patch_size, self.in_channels, hidden_size, bias=True, strict_img_size=False)
   380	        self.t_embedder = TimestepEmbedder(hidden_size)
   381	        num_patches = self.x_embedder.num_patches
   382	        # Will use fixed sin-cos embedding:
   383	        # self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)
   384	
   385	        # use rotary position encoding, borrow from EVA
   386	        if self.use_rope:
   387	            half_head_dim = hidden_size // num_heads // 2
   388	            hw_seq_len = input_size // patch_size
   389	            self.feat_rope = VisionRotaryEmbeddingFast(
   390	                dim=half_head_dim,
   391	                pt_seq_len=hw_seq_len,
   392	            )
   393	        else:
   394	            self.feat_rope = None
   395	
   396	        self.t_block = nn.Sequential(
   397	            nn.SiLU(),
   398	            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
   399	        )
   400	
   401	        self.blocks = nn.ModuleList([
   402	            LightningDiTBlock(hidden_size, 
   403	                     num_heads, 
   404	                     mlp_ratio=mlp_ratio, 
   405	                     use_qknorm=use_qknorm, 
   406	                     use_swiglu=use_swiglu, 
   407	                     use_rmsnorm=use_rmsnorm,
   408	                     wo_shift=wo_shift,
   409	                     z_dims=z_dims,
   410	                     num_fused_layers=num_fused_layers,
   411	                     encdim_ratio=encdim_ratio,
   412	                     ) for _ in range(depth)
   413	        ])
   414	        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels, use_rmsnorm=use_rmsnorm)
   415	
   416	        self.z_dims = z_dims
   417	        if self.z_dims is not None:
   418	            self.num_fused_layers = num_fused_layers
   419	            # self.layer_weights = nn.Parameter(torch.zeros(num_fused_layers))
   420	            approx_gelu = lambda: nn.GELU(approximate="tanh")
   421	            self.layer_norm = nn.LayerNorm(self.z_dims)
   422	            self.mlp_ca = Mlp(
   423	                in_features=self.z_dims,
   424	                hidden_features=hidden_size * encdim_ratio,
   425	                out_features=hidden_size,
   426	                act_layer=approx_gelu,
   427	                drop=0
   428	            )
   429	            
   430	        self.auxiliary_time_cond = auxiliary_time_cond
   431	        if auxiliary_time_cond:
   432	            self.r_embedder = TimestepEmbedder(hidden_size)
   433	        else:
   434	            self.r_embedder = None
   435	
   436	        # Looping: zero-initialised Linear(D, D) that feeds the previous pass's final hidden
   437	        # state back into the anchor tokens. Absent by default (exactly upstream).
   438	        # loop_feedback (only with loop_fuse=True, which enables looping): 'hidden' feeds the last hidden
   439	        # state through loop_fuse; 'hq' feeds the previous pass's clean-latent estimate through loop_embed
   440	        # (a patch embedding of the latent); 'both' adds the two. All feedback modules are zero-initialised.
   441	        assert loop_feedback in ('hidden', 'hq', 'both'), loop_feedback
   442	        assert loop_fuse or loop_feedback == 'hidden', "loop_feedback other than 'hidden' requires loop_fuse=True"
   443	        self.loop_feedback = loop_feedback
   444	        self.loop_fuse = nn.Linear(hidden_size, hidden_size) if loop_fuse and loop_feedback != 'hq' else None
   445	        self.loop_embed = (PatchEmbed(input_size, patch_size, out_channels, hidden_size, bias=True, strict_img_size=False)
   446	                           if loop_fuse and loop_feedback != 'hidden' else None)
   447	        # 'rms': fed-back state is RMS-normalised per token (no parameters) before loop_fuse.
   448	        assert loop_state_norm in ('none', 'rms'), loop_state_norm
   449	        self.loop_state_norm = loop_state_norm
   450	
   451	        self.initialize_weights()
   452	        if self.loop_fuse is not None:
   453	            nn.init.zeros_(self.loop_fuse.weight)
   454	            nn.init.zeros_(self.loop_fuse.bias)
   455	        if self.loop_embed is not None:
   456	            nn.init.zeros_(self.loop_embed.proj.weight)
   457	            nn.init.zeros_(self.loop_embed.proj.bias)
   458	
   459	    def initialize_weights(self):
   460	        # Initialize transformer layers:
   461	        def _basic_init(module):
   462	            if isinstance(module, nn.Linear):
   463	                torch.nn.init.xavier_uniform_(module.weight)
   464	                if module.bias is not None:
   465	                    nn.init.constant_(module.bias, 0)
   466	        self.apply(_basic_init)
   467	
   468	        # Initialize (and freeze) pos_embed by sin-cos embedding:
   469	        # pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
   470	        # self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
diff --git a/models/lightningdit.py b/models/lightningdit.py
index 9fc2020..606528e 100644
--- a/models/lightningdit.py
+++ b/models/lightningdit.py
@@ -319,24 +319,32 @@ class FinalLayer(nn.Module):
         self.adaLN_modulation = nn.Sequential(
             nn.SiLU(),
             nn.Linear(hidden_size, 2 * hidden_size, bias=True)
         )
     @torch.compile
     def forward(self, x, c):
         shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
         x = modulate(self.norm_final(x), shift, scale)
         x = self.linear(x)
         return x
 
 
+def _detach(z):
+    return z.detach() if torch.is_tensor(z) else z
+
+
+def _autocast_active():
+    return torch.is_autocast_enabled('cuda') or torch.is_autocast_enabled('cpu')
+
+
 class LightningDiT(nn.Module):
     """
     Diffusion model with a Transformer backbone.
     """
     def __init__(
         self,
         input_size=32,
         patch_size=2,
         in_channels=32,
         out_channels=32,
         hidden_size=1152,
         depth=28,
@@ -344,24 +352,27 @@ class LightningDiT(nn.Module):
         mlp_ratio=4.0,
         learn_sigma=False,
         use_qknorm=False,
         use_swiglu=False,
         use_rope=False,
         use_rmsnorm=False,
         wo_shift=False,
         use_checkpoint=False,
         z_dims=None,
         encdim_ratio=2, 
         num_fused_layers=1,
         auxiliary_time_cond=False,
+        loop_fuse=False,
+        loop_state_norm='none',
+        loop_feedback='hidden',
     ):
         super().__init__()
         self.learn_sigma = learn_sigma
         self.in_channels = in_channels  # lq + zt
         self.out_channels = out_channels
         self.patch_size = patch_size
         self.num_heads = num_heads
         self.use_rope = use_rope
         self.use_rmsnorm = use_rmsnorm
         self.depth = depth
         self.hidden_size = hidden_size
         self.use_checkpoint = use_checkpoint
@@ -413,25 +424,46 @@ class LightningDiT(nn.Module):
                 hidden_features=hidden_size * encdim_ratio,
                 out_features=hidden_size,
                 act_layer=approx_gelu,
                 drop=0
             )
             
         self.auxiliary_time_cond = auxiliary_time_cond
         if auxiliary_time_cond:
             self.r_embedder = TimestepEmbedder(hidden_size)
         else:
             self.r_embedder = None
 
+        # Looping: zero-initialised Linear(D, D) that feeds the previous pass's final hidden
+        # state back into the anchor tokens. Absent by default (exactly upstream).
+        # loop_feedback (only with loop_fuse=True, which enables looping): 'hidden' feeds the last hidden
+        # state through loop_fuse; 'hq' feeds the previous pass's clean-latent estimate through loop_embed
+        # (a patch embedding of the latent); 'both' adds the two. All feedback modules are zero-initialised.
+        assert loop_feedback in ('hidden', 'hq', 'both'), loop_feedback
+        assert loop_fuse or loop_feedback == 'hidden', "loop_feedback other than 'hidden' requires loop_fuse=True"
+        self.loop_feedback = loop_feedback
+        self.loop_fuse = nn.Linear(hidden_size, hidden_size) if loop_fuse and loop_feedback != 'hq' else None
+        self.loop_embed = (PatchEmbed(input_size, patch_size, out_channels, hidden_size, bias=True, strict_img_size=False)
+                           if loop_fuse and loop_feedback != 'hidden' else None)
+        # 'rms': fed-back state is RMS-normalised per token (no parameters) before loop_fuse.
+        assert loop_state_norm in ('none', 'rms'), loop_state_norm
+        self.loop_state_norm = loop_state_norm
+
         self.initialize_weights()
+        if self.loop_fuse is not None:
+            nn.init.zeros_(self.loop_fuse.weight)
+            nn.init.zeros_(self.loop_fuse.bias)
+        if self.loop_embed is not None:
+            nn.init.zeros_(self.loop_embed.proj.weight)
+            nn.init.zeros_(self.loop_embed.proj.bias)
 
     def initialize_weights(self):
         # Initialize transformer layers:
         def _basic_init(module):
             if isinstance(module, nn.Linear):
                 torch.nn.init.xavier_uniform_(module.weight)
                 if module.bias is not None:
                     nn.init.constant_(module.bias, 0)
         self.apply(_basic_init)
 
         # Initialize (and freeze) pos_embed by sin-cos embedding:
         # pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
@@ -478,56 +510,123 @@ class LightningDiT(nn.Module):
 
     def enable_fused_attn(self):
         for block in self.blocks:
             block.attn.fused_attn = True
             block.cross_attn.fused_attn = True
             
     
     def disable_fused_attn(self):
         for block in self.blocks:
             block.attn.fused_attn = False
             block.cross_attn.fused_attn = False
 
-    def forward(self, x, t, r=None, z=None):
+    def forward(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
         """
         Forward pass of LightningDiT.
         x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
         t: (N,) tensor of diffusion timesteps
         r: (N,) tensor of auxiliary timesteps (shortcut endpoint)
         """
 
-        use_checkpoint = self.use_checkpoint
+        self._fresh_autocast_casts()
+        x_in = x
         x = self.x_embedder(x)
         t_raw = t                                                        # (N,) save raw timestep
         t = self.t_embedder(t)                                          # (N, D)
         r = self.r_embedder(r)*(t_raw-r).unsqueeze(-1) if self.r_embedder is not None else 0    # (N, D)
         c = t + r                                                        # (N, D)
 
         c0 = self.t_block(c)
 
         if self.z_dims is not None:
             z = z[0]
             z = self.layer_norm(z)  
             z = self.mlp_ca(z)  
 
-        for block in self.blocks:
-            if use_checkpoint:
-                x = checkpoint(block, x, c0, z, self.feat_rope, use_reentrant=True)
-            else:
-                x = block(x, c0, z, self.feat_rope)
-
-        x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
-        x = self.unpatchify(x)                   # (N, out_channels, H, W)
-
-        return x
+        return self._loop_blocks_and_head(x, c0, c, z, self.feat_rope, n_loops, return_passes, x_in, t_raw)
+
+    def _fresh_autocast_casts(self):
+        """Looped models only: a gradient call under autocast starts from an empty autocast cast cache.
+        Autocast caches the low-precision cast of a weight at its first use in the autocast context, also
+        under no_grad (earlier no-grad calls, e.g. RCGM rollouts, or earlier loop passes); reusing such a
+        graph-less cast in a gradient call would cut that weight out of backward. Values are unchanged."""
+        if ((self.loop_fuse is not None or self.loop_embed is not None)
+                and torch.is_grad_enabled() and _autocast_active()):
+            torch.clear_autocast_cache()
+
+    def _loop_state(self, h, eps=1e-6):
+        if self.loop_state_norm == 'rms':
+            hf = h.float()
+            return (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(h.dtype)
+        return h
+
+    def _feedback(self, h, u_prev, x_in, t_raw):
+        """Added to the anchor on pass k > 1, from pass k-1's hidden state h and head output u_prev."""
+        f = None
+        if self.loop_fuse is not None:
+            f = self.loop_fuse(self._loop_state(h))
+        if self.loop_embed is not None:
+            # Clean-latent estimate z_t - t * u_prev, z_t = noisy-latent half of the input cat([lq, z_t]).
+            # Deliberately t, not (t - r): it is always an estimate of the clean latent, also for calls with
+            # r > 0 or r = t; at the one-step point (t=1, r=0) it equals z_t - (t - r) * u.
+            z_t = x_in[:, -self.out_channels:]
+            z_hat = z_t - t_raw.reshape(-1, 1, 1, 1).to(z_t.dtype) * u_prev
+            e = self.loop_embed(z_hat)
+            f = e if f is None else f + e
+        return f
+
+    def _loop_blocks_and_head(self, x0, c0, c, z, feat_rope, n_loops=1, return_passes=False, x_in=None, t_raw=None):
+        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
+        anchor tokens x0 (pass k>1 input: x0 + feedback from pass k-1, see _feedback); head on the
+        last pass (and, without gradient, on earlier passes when the feedback or return_passes needs it).
+        Only the last pass carries gradient; an enclosing no_grad is respected."""
+        n_loops = int(n_loops)
+        if n_loops < 1:
+            raise ValueError(f"n_loops must be >= 1, got {n_loops}")
+        if n_loops > 1 and self.loop_fuse is None and self.loop_embed is None:
+            raise ValueError("n_loops > 1 requires a model built with loop_fuse=True")
+        use_checkpoint = self.use_checkpoint
+        grad_enabled = torch.is_grad_enabled()
+        hidden, outputs = [], []
+        h = u_prev = None
+        for k in range(n_loops):
+            last = (k == n_loops - 1)
+            # Non-last passes see detached inputs: numerically identical, and they then hit the same
+            # torch.compile graphs as other no-grad calls (requires_grad is part of the guards).
+            xa, ca, za = (x0, c0, z) if last else (x0.detach(), c0.detach(), _detach(z))
+            if last and k > 0 and grad_enabled and _autocast_active():
+                # Autocast caches the low-precision cast of a weight at its first use inside the autocast
+                # context, also under no_grad. Casts made in the earlier (no-grad) passes carry no graph;
+                # reusing them here would cut those weights out of backward. Re-cast for the last pass.
+                torch.clear_autocast_cache()
+            with torch.set_grad_enabled(grad_enabled and last):
+                x = xa if h is None else xa + self._feedback(h, u_prev, x_in, t_raw)
+                for block in self.blocks:
+                    if use_checkpoint:
+                        x = checkpoint(block, x, ca, za, feat_rope, use_reentrant=True)
+                    else:
+                        x = block(x, ca, za, feat_rope)
+                h = x
+                if last:
+                    x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
+                    out = self.unpatchify(x)                  # (N, out_channels, H, W)
+                elif self.loop_embed is not None or return_passes:
+                    with torch.no_grad():
+                        u_prev = self.unpatchify(self.final_layer(h, c.detach())).detach()
+                if return_passes:
+                    hidden.append(h.detach())
+                    outputs.append(out.detach() if last else u_prev)
+        if return_passes:
+            return out, {"hidden": hidden, "outputs": outputs}
+        return out
     
     def _get_dynamic_rope(self, hw_seq_len, device, dtype):
         """
         Dynamically generate RoPE for variable-size inputs.
 
         Args:
             hw_seq_len: patch grid side length (H // patch_size)
             device: target device
             dtype: target dtype
         Returns:
             A temporary RoPE forward callable.
         """
@@ -549,69 +648,60 @@ class LightningDiT(nn.Module):
         from .pos_embed import broadcat
         freqs = broadcat((freqs[:, None, :], freqs[None, :, :]), dim=-1)
 
         freqs_cos = freqs.cos().view(-1, freqs.shape[-1]).to(dtype)
         freqs_sin = freqs.sin().view(-1, freqs.shape[-1]).to(dtype)
 
         def dynamic_rope_fn(t_input):
             from .pos_embed import rotate_half
             return t_input * freqs_cos + rotate_half(t_input) * freqs_sin
 
         return dynamic_rope_fn
 
-    def forward_flexible(self, x, t, r=None, z=None):
+    def forward_flexible(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
         """
         Forward pass that supports variable input sizes.
         Unlike the standard forward, this dynamically generates RoPE
         to accommodate the current input resolution.
         """
-        use_checkpoint = self.use_checkpoint
-
         N, C, H, W = x.shape
         assert H == W, "forward_flexible currently only supports square inputs"
 
         current_hw_seq_len = H // self.patch_size
 
+        self._fresh_autocast_casts()
+        x_in = x
         x = self.x_embedder(x)   # (N, T, D)
         t_raw = t   
         t = self.t_embedder(t)                                          # (N, D)
         r = self.r_embedder(r)*(t_raw-r).unsqueeze(-1) if self.r_embedder is not None else 0    # (N, D)
         c = t + r                                                        # (N, D)
 
         c0 = self.t_block(c)
 
         if self.z_dims is not None and z is not None:
             z = z[0]
             z = self.layer_norm(z)  
             z = self.mlp_ca(z)
 
         if self.use_rope:
             train_hw_seq_len = self.x_embedder.img_size[0] // self.patch_size
             if current_hw_seq_len != train_hw_seq_len:
                 feat_rope = self._get_dynamic_rope(current_hw_seq_len, x.device, x.dtype)
             else:
                 feat_rope = self.feat_rope
         else:
             feat_rope = None
 
-        for block in self.blocks:
-            if use_checkpoint:
-                x = checkpoint(block, x, c0, z, feat_rope, use_reentrant=True)
-            else:
-                x = block(x, c0, z, feat_rope)
-
-        x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
-        x = self.unpatchify(x)                    # (N, out_channels, H, W)
-
-        return x
+        return self._loop_blocks_and_head(x, c0, c, z, feat_rope, n_loops, return_passes, x_in, t_raw)
 
   
 
 def interpolate_pos_embed_2d(pos_embed, new_size, old_size):
     """
     Interpolate 2D positional embeddings via bicubic resize.
     pos_embed: [1, old_H*old_W, D]
     new_size: (new_H, new_W)
     old_size: (old_H, old_W)
     """
     if new_size == old_size:
         return pos_embed

- [gpu_feedback_grad_check.py:35](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/gpu_feedback_grad_check.py:35)-[43](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/gpu_feedback_grad_check.py:43) tests single calls only, checks feedback weights but not biases, and omits the real A/B/C call ordering and most prefix modules. It would miss this defect.
- [gpu_zero_fuse_equiv.py:47](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/gpu_zero_fuse_equiv.py:47) runs wholly under `no_grad`, so it validly checks inference/zero-init equivalence but never exercises the new clear condition.

## New issues

None separate from the incomplete FB-01 fix.

G2F-R2-VERDICT-W7J4: FINDINGS
tokens used
108,201
## FB-01 — PARTIAL

The fix is present at [models/lightningdit.py:586](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:586)-[590](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:590). It correctly clears graph-less casts before the final pass.

Direct validation succeeded:

- CPU bf16 eager: all feedback modes and `n_loops=2/3/4` received feedback, block, embedder and head gradients.
- CPU bf16 compiled test passed.
- CUDA bf16 eager tiny-model probe passed for all modes and depths.
- Stubbing out `clear_autocast_cache()` made both feedback gradients disappear.
- Clearing the cache did not invalidate an earlier call’s graph: after a later call cleared the cache, backward through only the earlier output still produced every expected gradient.

However, the fix is incomplete for the real set-C call sequence. Student prefix modules execute before the clear at [models/lightningdit.py:530](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:530)-[542](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:542). Set C executes all of set B and its no-grad rollouts before set A at [vosr.py:304](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:304)-[305](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:305); those rollouts are at [vosr.py:217](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:217)-[237](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:237).

For `n_loops=2/3/4`, the rollouts leave graph-less cached casts for the next set-A call’s prefix. The later clear is too late. Backpropagating only the set-A term after the exact set-B sequence produced:

```text
x_embedder.proj.weight      False
t_embedder.mlp.0.weight     False
r_embedder.mlp.0.weight     False
t_block.1.weight            False
mlp_ca.fc1.weight           False
blocks.0.attn.qkv.weight    True
final_layer.linear.weight   True
loop_fuse.weight            True
loop_embed.proj.weight      True
```

This reproduced under CPU bf16 eager, CPU compiled, and CUDA bf16 eager. The affine `layer_norm` parameter survives because LayerNorm is not autocast-cast, but the DINO MLP projection does not.

Thus set C silently omits the reconstruction-loss gradient for the input, time, auxiliary-time, conditioning-block and DINO projection weights. Aggregate gradients still exist from set B, masking the defect. This leaves the original BLOCKER only partially resolved.

The smallest robust model-level correction is an additional cache clear at the beginning of every grad-enabled autocast `forward`/`forward_flexible`, before any prefix module, while retaining the pre-final clear for multi-pass calls.

The existing condition is true for every production multi-pass gradient call: training enters autocast at [train_vosr_distill.py:921](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:921), accumulation does not disable gradients, and `k > 0` holds for depths 2–4. Its problem is placement, not a false condition. Depth 1 is safe in the current teacher-backed A/B/C ordering.

## Regressions

No numerical, RNG, or graph-lifetime regression was found:

- The `n_loops=1`, no-grad and non-autocast paths do not execute the clear.
- The upstream bit-identity test passed.
- With nonzero feedback, bf16 output was bit-identical with and without the clear, and RNG state was unchanged.
- HQ’s non-final head runs before the clear at [models/lightningdit.py:602](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:602)-[604](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:604), so its graph-less casts are removed before the final head.
- No Dynamo/Inductor recompilation concern was found; clearing the autocast cache does not clear compiled graphs.

Multiple live gradient calls can retain separate bf16 cast copies after each eviction—potentially roughly 1 GB per additional full 0.5B-model copy. Set C has three gradient calls, but its recorded 34.9 GB peak on 48 GB cards leaves substantial headroom. This should still be remeasured on the full GPU run, but it is not presently a separate major issue.

## Tests

The added tests are meaningful: the full eager suite passed `72/72`, the CPU inductor subprocess passed, and the negative control independently failed as expected.

The gap is [tests/test_looped.py:834](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:834)-[855](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:855): the set-C assertion checks aggregate gradients only for feedback, block and head weights. Set B supplies those gradients even when set A loses its prefix contribution. It neither isolates `loss_a` nor checks the prefix parameters.

The GPU scripts have no fatal reading error, but:

- [gpu_feedback_grad_check.py:35](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/gpu_feedback_grad_check.py:35)-[43](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/gpu_feedback_grad_check.py:43) tests single calls only, checks feedback weights but not biases, and omits the real A/B/C call ordering and most prefix modules. It would miss this defect.
- [gpu_zero_fuse_equiv.py:47](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/gpu_zero_fuse_equiv.py:47) runs wholly under `no_grad`, so it validly checks inference/zero-init equivalence but never exercises the new clear condition.

## New issues

None separate from the incomplete FB-01 fix.

G2F-R2-VERDICT-W7J4: FINDINGS

exec
/bin/bash -lc "rg -n \"use_checkpoint|gradient_checkpoint|checkpoint\" configs train_vosr_distill.py models -g '*.yml' -g '*.py'; sed -n '1,220p' configs/looped/C_loop.yml; sed -n '1,220p' configs/looped/A_loop.yml; sed -n '1,220p' configs/looped/B_loop.yml; rg -n \"DistributedDataParallel|find_unused|static_graph|prepare\\(\" train_vosr_distill.py" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
train_vosr_distill.py:91:    Given a weight file like .../checkpoint-00010000/clean_weights/ema_model.safetensors,
train_vosr_distill.py:92:    walk up to find the checkpoint-XXXXXXXX directory and parse global_step.
train_vosr_distill.py:99:        if basename.startswith("checkpoint-"):
train_vosr_distill.py:108:def find_latest_checkpoint(args):
train_vosr_distill.py:110:    Resolve checkpoint path and parse global step.
train_vosr_distill.py:112:      the checkpoint-XXXXXXXX directory for accelerator.load_state().
train_vosr_distill.py:113:    - Otherwise auto-discover the latest checkpoint directory.
train_vosr_distill.py:116:    checkpoint_dir = f"{args.output_dir}/checkpoints"
train_vosr_distill.py:123:                print(f"resume_ckpt file: {resume_ckpt} -> checkpoint dir: {ckpt_dir} (Step {step})")
train_vosr_distill.py:127:                    f"Cannot locate checkpoint-XXXXXXXX directory from: {resume_ckpt}"
train_vosr_distill.py:138:    elif os.path.exists(checkpoint_dir):
train_vosr_distill.py:139:        subdirs = [d for d in os.listdir(checkpoint_dir) if d.startswith("checkpoint-")]
train_vosr_distill.py:143:            resume_path = os.path.join(checkpoint_dir, latest_ckpt_name)
train_vosr_distill.py:152:                print(f"Found latest checkpoint: {resume_path} (Step {global_step})")
train_vosr_distill.py:157:                    resume_path = os.path.join(checkpoint_dir, second_latest_ckpt_name)
train_vosr_distill.py:160:                        print(f"Latest checkpoint failed ({str(e)}). Using second-latest: {resume_path} (Step {global_step})")
train_vosr_distill.py:164:                        print(f"Using second-latest checkpoint: {resume_path} (Step {global_step})")
train_vosr_distill.py:171:                    print(f"Warning: latest checkpoint validation failed ({str(e)}), still using: {resume_path} (Step {global_step})")
train_vosr_distill.py:275:        # encoder.load_state_dict(checkpoint, strict=False)
train_vosr_distill.py:380:                         "unset and rerun the identical command: the latest checkpoint is found automatically.")
train_vosr_distill.py:487:    checkpoint_dir = f"{args.output_dir}/checkpoints"  # Stores saved model checkpoints
train_vosr_distill.py:497:        # checkpoint_dir = f"{args.output_dir}/checkpoints"  # Stores saved model checkpoints
train_vosr_distill.py:498:        os.makedirs(checkpoint_dir, exist_ok=True)
train_vosr_distill.py:666:    resume_path, current_step = find_latest_checkpoint(args)
train_vosr_distill.py:748:        accelerator.register_for_checkpointing(ema)
train_vosr_distill.py:969:                if global_step % args.checkpointing_steps == 0 and global_step > 0:
train_vosr_distill.py:973:                    ckpt_dir = f"{checkpoint_dir}/checkpoint-{global_step:08d}"
configs/train_yml/one_step/VOSR_0.5B.yml:39:checkpointing_steps: 5000
configs/train_yml/one_step/VOSR_0.5B.yml:63:teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
configs/train_yml/one_step/VOSR_0.5B.yml:92:pretrained_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
configs/train_yml/one_step/VOSR_1.4B.yml:37:checkpointing_steps: 5000
configs/train_yml/one_step/VOSR_1.4B.yml:60:teacher_ckpt: preset/ckpts/VOSR_1.4B_ms/checkpoints/ema_model.safetensors
configs/train_yml/one_step/VOSR_1.4B.yml:89:pretrained_ckpt: preset/ckpts/VOSR_1.4B_ms/checkpoints/ema_model.safetensors
configs/train_yml/multi_step/VOSR_0.5B.yml:43:checkpointing_steps: 10000
configs/train_yml/multi_step/VOSR_0.5B.yml:89:pretrained_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
models/qwenimage_vae2d.py:261:    _supports_gradient_checkpointing = False
configs/train_yml/multi_step/VOSR_1.4B.yml:40:checkpointing_steps: 10000
configs/looped/C_loop.yml:42:checkpointing_steps: 2500
configs/looped/C_loop.yml:66:teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
configs/looped/C_loop.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
configs/looped/C_c1.yml:42:checkpointing_steps: 2500
configs/looped/C_c1.yml:66:teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
configs/looped/C_c1.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
configs/looped/A_c1.yml:42:checkpointing_steps: 2500
configs/looped/A_c1.yml:66:teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
configs/looped/A_c1.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
configs/looped/A_loop_hq.yml:42:checkpointing_steps: 2500
configs/looped/A_loop_hq.yml:66:teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
configs/looped/A_loop_hq.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
configs/looped/A_loop.yml:42:checkpointing_steps: 2500
configs/looped/A_loop.yml:66:teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
configs/looped/A_loop.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
configs/looped/A_loop_rms_lr3.yml:42:checkpointing_steps: 2500
configs/looped/A_loop_rms_lr3.yml:66:teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
configs/looped/A_loop_rms_lr3.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
configs/looped/A_loop_rms.yml:42:checkpointing_steps: 2500
configs/looped/A_loop_rms.yml:66:teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
configs/looped/A_loop_rms.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
configs/looped/B_loop.yml:42:checkpointing_steps: 2500
configs/looped/B_loop.yml:66:teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
configs/looped/B_loop.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
models/lightningdit.py:19:from torch.utils.checkpoint import checkpoint
models/lightningdit.py:359:        use_checkpoint=False,
models/lightningdit.py:378:        self.use_checkpoint = use_checkpoint
models/lightningdit.py:587:        use_checkpoint = self.use_checkpoint
models/lightningdit.py:604:                    if use_checkpoint:
models/lightningdit.py:605:                        x = checkpoint(block, x, ca, za, feat_rope, use_reentrant=True)
configs/looped/B_c1.yml:42:checkpointing_steps: 2500
configs/looped/B_c1.yml:66:teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
configs/looped/B_c1.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
# Looped VOSR pilot, run C_loop: fine-tune VOSR_0.5B_os, loss set C, looped (n_loops ~ U{1..4} per step).
# Generated from configs/train_yml/one_step/VOSR_0.5B.yml; only the keys below the marker and the
# dataset/steps/ckpt/ema/output keys differ.
train_dataset_config: configs/looped/satext_train_dataset.txt
suffix: ''

test_lq_dir: preset/datasets/RealSR/test_LR
test_gt_dir: preset/datasets/RealSR/test_HR
test_upscale: 4

infer_steps: 1
resolution: 512
train_batch_size: 8   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 2/card x accumulation 4 = 32. One card: --set train_batch_size=2 gradient_accumulation_steps=16 (micro-batch 2 peaks at 34.9 GB; 4 does not fit)
gradient_accumulation_steps: 4
dataloader_num_workers: 8

# Model configuration

patch_size: 2
mlp_ratio: 4
use_qknorm: True
use_swiglu: True
use_rope: True
use_rmsnorm: True
wo_shift: False

dim: 1024
depth: 28
num_heads: 16

use_8bit_adam: False


ae_type: sd2
ae_path: preset/ckpts/stable-diffusion-2-1-base
lwdecoder_path: preset/ckpts/sd21_lwdecoder.pth


# Training configuration
learning_rate: 2.0e-5
max_train_steps: 5000
checkpointing_steps: 2500
inference_steps: 5000
adam_beta1: 0.9
adam_beta2: 0.95
adam_weight_decay: 1.0e-2
adam_epsilon: 1.0e-08
max_grad_norm: 1.0
lr_scheduler: constant_with_warmup 
lr_warmup_steps: 0
lr_num_cycles: 1

use_ema: True
mixed_precision: bf16
tracker_project_name: vosr
seed: 42
ema_decay: 0.999

time_dist: ['uniform', 0, 1.0]



cfg_ratio: 0.1
cfg_scale: 0.5

teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors



weak_cond_strength_aelq: 0.1
weak_cond_strength_aelq_list: [0.05, 0.25]



cond_strength_aelq_list: [5, 1]


dinov2_size: 448
enc_type: dinov2b
enc_dim: 768
layer_dinov2b_list: [8] # [2,5,8,11]

interp_type: lin

u_weight: 1.0
a: 1.0
b: 1.0

use_pos: False
train_steps: 2
encdim_ratio: 3
t_start: 0
t_end: 1
resume_ckpt: ~
pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
distill_type: rcgm # shortcut, rcgm

# logging
logging_dir: logs
output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/C_loop
report_to: none




dataset_type: txt
shuffle_buffer: 2000

# ---- Looped VOSR keys ----
loss_set: C
loop: true
loop_max_depth: 4
lambda_recon: 0.5
inloop_eval: false
step_log: step_log.jsonl
save_full_state: true
strict_init: true
# Looped VOSR pilot, run A_loop: fine-tune VOSR_0.5B_os, loss set A, looped (n_loops ~ U{1..4} per step).
# Generated from configs/train_yml/one_step/VOSR_0.5B.yml; only the keys below the marker and the
# dataset/steps/ckpt/ema/output keys differ.
train_dataset_config: configs/looped/satext_train_dataset.txt
suffix: ''

test_lq_dir: preset/datasets/RealSR/test_LR
test_gt_dir: preset/datasets/RealSR/test_HR
test_upscale: 4

infer_steps: 1
resolution: 512
train_batch_size: 16   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 4/card x accumulation 2 = 32. One card: --set train_batch_size=4 gradient_accumulation_steps=8 (micro-batch 8 OOMs in the decoder+LPIPS backward)
gradient_accumulation_steps: 2
dataloader_num_workers: 8

# Model configuration

patch_size: 2
mlp_ratio: 4
use_qknorm: True
use_swiglu: True
use_rope: True
use_rmsnorm: True
wo_shift: False

dim: 1024
depth: 28
num_heads: 16

use_8bit_adam: False


ae_type: sd2
ae_path: preset/ckpts/stable-diffusion-2-1-base
lwdecoder_path: preset/ckpts/sd21_lwdecoder.pth


# Training configuration
learning_rate: 2.0e-5
max_train_steps: 5000
checkpointing_steps: 2500
inference_steps: 5000
adam_beta1: 0.9
adam_beta2: 0.95
adam_weight_decay: 1.0e-2
adam_epsilon: 1.0e-08
max_grad_norm: 1.0
lr_scheduler: constant_with_warmup 
lr_warmup_steps: 0
lr_num_cycles: 1

use_ema: True
mixed_precision: bf16
tracker_project_name: vosr
seed: 42
ema_decay: 0.999

time_dist: ['uniform', 0, 1.0]



cfg_ratio: 0.1
cfg_scale: 0.5

teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors



weak_cond_strength_aelq: 0.1
weak_cond_strength_aelq_list: [0.05, 0.25]



cond_strength_aelq_list: [5, 1]


dinov2_size: 448
enc_type: dinov2b
enc_dim: 768
layer_dinov2b_list: [8] # [2,5,8,11]

interp_type: lin

u_weight: 1.0
a: 1.0
b: 1.0

use_pos: False
train_steps: 2
encdim_ratio: 3
t_start: 0
t_end: 1
resume_ckpt: ~
pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
distill_type: rcgm # shortcut, rcgm

# logging
logging_dir: logs
output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop
report_to: none




dataset_type: txt
shuffle_buffer: 2000

# ---- Looped VOSR keys ----
loss_set: A
loop: true
loop_max_depth: 4
lambda_recon: 0.5
inloop_eval: false
step_log: step_log.jsonl
save_full_state: true
strict_init: true
# Looped VOSR pilot, run B_loop: fine-tune VOSR_0.5B_os, loss set B, looped (n_loops ~ U{1..4} per step).
# Generated from configs/train_yml/one_step/VOSR_0.5B.yml; only the keys below the marker and the
# dataset/steps/ckpt/ema/output keys differ.
train_dataset_config: configs/looped/satext_train_dataset.txt
suffix: ''

test_lq_dir: preset/datasets/RealSR/test_LR
test_gt_dir: preset/datasets/RealSR/test_HR
test_upscale: 4

infer_steps: 1
resolution: 512
train_batch_size: 32   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 8/card, accumulation 1. One card: --set train_batch_size=8 gradient_accumulation_steps=4
gradient_accumulation_steps: 1
dataloader_num_workers: 8

# Model configuration

patch_size: 2
mlp_ratio: 4
use_qknorm: True
use_swiglu: True
use_rope: True
use_rmsnorm: True
wo_shift: False

dim: 1024
depth: 28
num_heads: 16

use_8bit_adam: False


ae_type: sd2
ae_path: preset/ckpts/stable-diffusion-2-1-base
lwdecoder_path: preset/ckpts/sd21_lwdecoder.pth


# Training configuration
learning_rate: 2.0e-5
max_train_steps: 5000
checkpointing_steps: 2500
inference_steps: 5000
adam_beta1: 0.9
adam_beta2: 0.95
adam_weight_decay: 1.0e-2
adam_epsilon: 1.0e-08
max_grad_norm: 1.0
lr_scheduler: constant_with_warmup 
lr_warmup_steps: 0
lr_num_cycles: 1

use_ema: True
mixed_precision: bf16
tracker_project_name: vosr
seed: 42
ema_decay: 0.999

time_dist: ['uniform', 0, 1.0]



cfg_ratio: 0.1
cfg_scale: 0.5

teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors



weak_cond_strength_aelq: 0.1
weak_cond_strength_aelq_list: [0.05, 0.25]



cond_strength_aelq_list: [5, 1]


dinov2_size: 448
enc_type: dinov2b
enc_dim: 768
layer_dinov2b_list: [8] # [2,5,8,11]

interp_type: lin

u_weight: 1.0
a: 1.0
b: 1.0

use_pos: False
train_steps: 2
encdim_ratio: 3
t_start: 0
t_end: 1
resume_ckpt: ~
pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
distill_type: rcgm # shortcut, rcgm

# logging
logging_dir: logs
output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/B_loop
report_to: none




dataset_type: txt
shuffle_buffer: 2000

# ---- Looped VOSR keys ----
loss_set: B
loop: true
loop_max_depth: 4
lambda_recon: 0.5
inloop_eval: false
step_log: step_log.jsonl
save_full_state: true
strict_init: true
20:from accelerate.utils import DistributedType, ProjectConfiguration, set_seed, DistributedDataParallelKwargs
481:            kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)] if args.loop else None,
750:    model, model_ae, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(

exec
/bin/bash -lc "nl -ba train_vosr_distill.py | sed -n '460,625p'; nl -ba train_vosr_distill.py | sed -n '735,765p'; rg -n \"def _models|KW =|def _inputs_t|def _decoder_and_lpips|def _vosr|fixture.*cuda|TORCHDYNAMO\" tests/test_looped.py | head -80; nl -ba tests/test_looped.py | sed -n '1,80p'; python - <<'PY'
import torch
print(torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count())
PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 527ms:
   460	        f'_dist{args.distill_type}'
   461	        f"{resume}"
   462	        f"{args.suffix}"
   463	    )
   464	
   465	                    
   466	    print(f'===> expname is {args.exp_name}')
   467	
   468	    args.output_dir = os.path.join(args.output_dir, args.exp_name)
   469	    if args.step_log and not os.path.isabs(args.step_log):
   470	        args.step_log = os.path.join(args.output_dir, args.step_log)
   471	    
   472	    logging_out_dir = Path(args.output_dir, args.logging_dir)
   473	    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=str(args.logging_dir))
   474	
   475	    accelerator = Accelerator(
   476	            gradient_accumulation_steps=args.gradient_accumulation_steps,
   477	            mixed_precision=args.mixed_precision,
   478	            log_with=args.report_to,
   479	            project_config=accelerator_project_config,
   480	            # feedback modules are unused on n_loops == 1 steps: let DDP tolerate it (same n_loops on every rank).
   481	            kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)] if args.loop else None,
   482	        )
   483	
   484	    print(f'===> choose {len(args.layer_dinov2b_list)} layer fea for CA.')
   485	    venc = load_dinov2(args, device=accelerator.device)
   486	    print('===> loading vision encoder')
   487	    checkpoint_dir = f"{args.output_dir}/checkpoints"  # Stores saved model checkpoints
   488	    if accelerator.is_main_process:
   489	        if args.output_dir is not None:
   490	            os.makedirs(args.output_dir, exist_ok=True)
   491	        
   492	        args_dict = vars(args)
   493	        # Save to a JSON file
   494	        json_dir = os.path.join(args.output_dir, "args.json")
   495	        with open(json_dir, 'w') as f:
   496	            json.dump(args_dict, f, indent=4)
   497	        # checkpoint_dir = f"{args.output_dir}/checkpoints"  # Stores saved model checkpoints
   498	        os.makedirs(checkpoint_dir, exist_ok=True)
   499	        logger = create_logger(args.output_dir)
   500	        logger.info(f"Experiment directory created at {args.output_dir}")
   501	
   502	        iqa_lpips = pyiqa.create_metric('lpips', device='cuda')
   503	        iqa_musiq = pyiqa.create_metric('musiq', device='cuda')
   504	            
   505	    if args.ae_type == "qwen":
   506	        from models.qwenimage_vae2d import AutoencoderKLQwenImage2D
   507	        model_ae = AutoencoderKLQwenImage2D.from_pretrained(args.ae_path)
   508	    elif args.ae_type == "sd2":
   509	        from diffusers import AutoencoderKL
   510	        model_ae = AutoencoderKL.from_pretrained(args.ae_path, subfolder="vae")
   511	
   512	    model_ae = model_ae.to(accelerator.device)
   513	    model_ae.eval()
   514	    
   515	    # If passed along, set the training seed now.
   516	    
   517	    
   518	    if accelerator.is_main_process:
   519	        if args.output_dir is not None:
   520	            os.makedirs(args.output_dir, exist_ok=True)
   521	    
   522	    base_channel = 4 if args.ae_type == 'sd2' else 16
   523	
   524	    # Teacher: multi-step flow matching, same architecture as student, no auxiliary_time_cond
   525	    model_tea = None if args.loss_set == 'A' else LightningDiT(
   526	        input_size=args.resolution // 8,
   527	        patch_size=args.patch_size,
   528	        in_channels=2*base_channel,
   529	        out_channels=base_channel,
   530	        hidden_size=args.dim,
   531	        depth=args.depth,
   532	        num_heads=args.num_heads,
   533	        mlp_ratio=args.mlp_ratio,
   534	        z_dims=args.enc_dim,
   535	        encdim_ratio=args.encdim_ratio,
   536	        auxiliary_time_cond=False,
   537	        use_qknorm=args.use_qknorm,
   538	        use_swiglu=args.use_swiglu,
   539	        use_rope=args.use_rope,
   540	        use_rmsnorm=args.use_rmsnorm,
   541	        wo_shift=args.wo_shift,
   542	        num_fused_layers=len(args.layer_dinov2b_list), 
   543	    )
   544	
   545	    tea_ckpt_path = getattr(args, 'teacher_ckpt', None)
   546	    if tea_ckpt_path is not None and model_tea is not None:
   547	        from safetensors.torch import load_file as _load_file
   548	        if tea_ckpt_path.endswith(".safetensors"):
   549	            tea_state_dict = _load_file(tea_ckpt_path)
   550	        else:
   551	            tea_state_dict = torch.load(tea_ckpt_path, map_location="cpu")
   552	        load_model_weights_with_interpolation(accelerator, model_tea, tea_state_dict, model_name="Teacher Model")
   553	        if accelerator.is_main_process:
   554	            print(f'=======> Loaded teacher weights from {tea_ckpt_path}')
   555	    
   556	    if model_tea is not None:
   557	        model_tea = model_tea.to(accelerator.device)
   558	        model_tea.eval()
   559	        requires_grad(model_tea, False)
   560	
   561	    if accelerator.is_main_process and model_tea is not None:
   562	        tea_total_params = sum(p.numel() for p in model_tea.parameters())
   563	        logger.info(f"===========> Teacher parameters: {tea_total_params} ({tea_total_params / 1e9:.3f} B)")
   564	
   565	    # Student: with auxiliary_time_cond
   566	    model = LightningDiT(
   567	        input_size=args.resolution // 8,
   568	        patch_size=args.patch_size,
   569	        in_channels=2*base_channel,
   570	        out_channels=base_channel,
   571	        hidden_size=args.dim,
   572	        depth=args.depth,
   573	        num_heads=args.num_heads,
   574	        mlp_ratio=args.mlp_ratio,
   575	        z_dims=args.enc_dim,
   576	        encdim_ratio=args.encdim_ratio,
   577	        auxiliary_time_cond=True,
   578	        use_qknorm=args.use_qknorm,
   579	        use_swiglu=args.use_swiglu,
   580	        use_rope=args.use_rope,
   581	        use_rmsnorm=args.use_rmsnorm,
   582	        wo_shift=args.wo_shift,
   583	        num_fused_layers=len(args.layer_dinov2b_list), 
   584	        loop_fuse=args.loop,
   585	        loop_state_norm=args.loop_state_norm,
   586	        loop_feedback=args.loop_feedback,
   587	    )
   588	
   589	    # Sets A/C: frozen light decoder (as in inference_vosr_onestep.py) and LPIPS-VGG loss.
   590	    # Built before set_seed, so their init-time RNG draws do not affect data/noise pairing.
   591	    decode_fn = lpips_loss_fn = None
   592	    if args.loss_set in ('A', 'C'):
   593	        assert args.ae_type == 'sd2', "loss sets A/C use the SD2 light decoder"
   594	        from models.light_decoder import LightDecoder
   595	        lw_ckpt = torch.load(getattr(args, 'lwdecoder_path', 'preset/ckpts/sd21_lwdecoder.pth'), map_location="cpu")
   596	        dec_config = lw_ckpt["config"]
   597	        light_decoder = LightDecoder(
   598	            in_channels=dec_config["in_channels"],
   599	            out_channels=dec_config["out_channels"],
   600	            block_out_channels=tuple(dec_config["block_out_channels"]),
   601	            layers_per_block=dec_config["layers_per_block"],
   602	        )
   603	        light_decoder.load_state_dict(lw_ckpt["model_state_dict"])
   604	        light_decoder = light_decoder.to(accelerator.device).eval()
   605	        requires_grad(light_decoder, False)
   606	        ae_scaling_factor = model_ae.config.scaling_factor
   607	        decode_fn = lambda zl: light_decoder(zl / ae_scaling_factor)  # same as tiled_vae.decode_latent, without clamp
   608	        lpips_loss_fn = pyiqa.create_metric('lpips-vgg', device=accelerator.device, as_loss=True)
   609	        lpips_loss_fn.eval()
   610	        requires_grad(lpips_loss_fn, False)
   611	
   612	    total_params = sum(p.numel() for p in model.parameters())
   613	    total_params_in_billion = total_params / 1e9
   614	    if accelerator.is_main_process:
   615	        logger.info(f"===========> Student parameters: {total_params} ({total_params_in_billion:.3f} B)")
   616	
   617	    model.train()
   618	
   619	    def unwrap_model(model):
   620	        model = accelerator.unwrap_model(model)
   621	        return model
   622	
   623	    # Optimizer creation
   624	    params_to_optimize = optimizer_params(model, args.learning_rate, args.loop_fuse_lr_mult)
   625	
   735	        b=args.b,
   736	        accelerator=accelerator,
   737	        t_start=args.t_start,
   738	        t_end=args.t_end,
   739	        args=args
   740	    )
   741	    
   742	
   743	    if args.use_ema:
   744	        ema = copy.deepcopy(model)
   745	        ema = ema.to(accelerator.device)
   746	        requires_grad(ema, False)
   747	        ema.eval()
   748	        accelerator.register_for_checkpointing(ema)
   749	
   750	    model, model_ae, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
   751	        model, model_ae, optimizer, train_dataloader, lr_scheduler
   752	    )
   753	
   754	    
   755	    
   756	    if resume_path:
   757	        global_step = current_step
   758	        if accelerator.is_main_process:
   759	            logger.info(f"Loading state from {resume_path}")
   760	        accelerator.load_state(resume_path)
   761	        if accelerator.is_main_process:
   762	            # Resume restarts the shuffled DataLoader / worker crop streams: the run is no longer
   763	            # sample-paired with its partner from this step on. Record it for the analysis.
   764	            with open(os.path.join(args.output_dir, "resume_events.jsonl"), "a") as f:
   765	                f.write(json.dumps(resume_event(current_step, resume_path, accelerator.num_processes, local_batch_size, args)) + "\n")
3:  CUDA_VISIBLE_DEVICES="" TORCHDYNAMO_DISABLE=1 PYTHONPATH=. python -m pytest -q tests/test_looped.py
17:KW = dict(input_size=8, patch_size=2, in_channels=8, out_channels=4, hidden_size=64, depth=2, num_heads=4,
29:def _models(seed=0):
207:def _vosr():
224:def _decoder_and_lpips():
361:def _models_rms(seed=0):
535:def _models_fb(mode, seed=0):
542:def _inputs_t(B=3, seed=2):
881:    (inductor CPU backend; needs a C++ compiler). Runs in a subprocess without TORCHDYNAMO_DISABLE."""
888:    env = {k: v for k, v in os.environ.items() if k != "TORCHDYNAMO_DISABLE"}
1067:    env = {k: v for k, v in os.environ.items() if k != "TORCHDYNAMO_DISABLE"}
     1	"""CPU unit tests for the looped LightningDiT, the loop-aware losses and the loop-count sampler.
     2	Run from the VOSR dir:
     3	  CUDA_VISIBLE_DEVICES="" TORCHDYNAMO_DISABLE=1 PYTHONPATH=. python -m pytest -q tests/test_looped.py
     4	"""
     5	import random
     6	from types import SimpleNamespace
     7	
     8	import numpy as np
     9	import pytest
    10	import torch
    11	import torch.nn as nn
    12	
    13	from models.lightningdit import LightningDiT
    14	from models.light_decoder import LightDecoder
    15	from vosr import VOSR, sample_n_loops
    16	
    17	KW = dict(input_size=8, patch_size=2, in_channels=8, out_channels=4, hidden_size=64, depth=2, num_heads=4,
    18	          z_dims=32, encdim_ratio=1, auxiliary_time_cond=True, use_qknorm=True, use_swiglu=True,
    19	          use_rope=True, use_rmsnorm=True)
    20	
    21	
    22	@pytest.fixture(autouse=True)
    23	def _no_cuda_rng(monkeypatch):
    24	    # the RCGM loss saves/restores the CUDA RNG state; make that a no-op on CPU
    25	    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda *a, **k: None)
    26	    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda *a, **k: None)
    27	
    28	
    29	def _models(seed=0):
    30	    torch.manual_seed(seed)
    31	    m0 = LightningDiT(**KW)
    32	    # give the zero-initialised head non-zero weights so outputs depend on the blocks
    33	    for p in m0.final_layer.parameters():
    34	        nn.init.normal_(p, std=0.1)
    35	    m1 = LightningDiT(**KW, loop_fuse=True)
    36	    m1.load_state_dict(m0.state_dict(), strict=False)
    37	    return m0, m1
    38	
    39	
    40	def _inputs(B=2, seed=1):
    41	    g = torch.Generator().manual_seed(seed)
    42	    x = torch.randn(B, 8, 8, 8, generator=g)
    43	    t = torch.rand(B, generator=g)
    44	    r = torch.rand(B, generator=g) * t
    45	    z = [torch.randn(B, 16, 32, generator=g)]
    46	    return x, t, r, z
    47	
    48	
    49	def test_default_model_has_no_loop_fuse_and_upstream_keys():
    50	    m0, m1 = _models()
    51	    assert m0.loop_fuse is None
    52	    assert not any(k.startswith("loop_fuse") for k in m0.state_dict())
    53	    assert set(m1.state_dict()) - set(m0.state_dict()) == {"loop_fuse.weight", "loop_fuse.bias"}
    54	    assert torch.count_nonzero(m1.loop_fuse.weight) == 0 and torch.count_nonzero(m1.loop_fuse.bias) == 0
    55	
    56	
    57	def test_upstream_state_dict_load_missing_keys():
    58	    m0, _ = _models()
    59	    looped = LightningDiT(**KW, loop_fuse=True)
    60	    msg = looped.load_state_dict(m0.state_dict(), strict=False)
    61	    assert sorted(msg.missing_keys) == ["loop_fuse.bias", "loop_fuse.weight"] and not msg.unexpected_keys
    62	    plain = LightningDiT(**KW)
    63	    msg = plain.load_state_dict(m0.state_dict(), strict=False)
    64	    assert not msg.missing_keys and not msg.unexpected_keys
    65	
    66	
    67	@pytest.mark.parametrize("flexible", [False, True])
    68	def test_zero_fuse_equivalence(flexible):
    69	    m0, m1 = _models()
    70	    m0.eval(), m1.eval()
    71	    x, t, r, z = _inputs()
    72	    with torch.no_grad():
    73	        f0 = m0.forward_flexible if flexible else m0.forward
    74	        f1 = m1.forward_flexible if flexible else m1.forward
    75	        ref = f0(x, t, r, z)
    76	        for n in (1, 2, 3, 4, 8):
    77	            assert torch.equal(f1(x, t, r, z, n_loops=n), ref)
    78	
    79	
    80	@pytest.mark.parametrize("flexible", [False, True])
/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63: FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead. If you did not install pynvml directly, please report this to the maintainers of the package that installed pynvml for you.
  import pynvml  # type: ignore[import]
Traceback (most recent call last):
  File "<stdin>", line 1, in <module>
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/__init__.py", line 2161, in <module>
    from torch import _VF as _VF, functional as functional  # usort: skip
    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/functional.py", line 8, in <module>
    import torch.nn.functional as F
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/nn/__init__.py", line 8, in <module>
    from torch.nn.modules import *  # usort: skip # noqa: F403
    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/nn/modules/__init__.py", line 1, in <module>
    from .module import Module  # usort: skip
    ^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/nn/modules/module.py", line 17, in <module>
    from torch.utils._python_dispatch import is_traceable_wrapper_subclass
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/__init__.py", line 8, in <module>
    from torch.utils import (
    ...<5 lines>...
    )
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/__init__.py", line 1, in <module>
    from torch.utils.data.dataloader import (
    ...<5 lines>...
    )
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/dataloader.py", line 24, in <module>
    import torch.utils.data.graph_settings
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/graph_settings.py", line 8, in <module>
    from torch.utils.data.datapipes.iter.sharding import (
    ...<2 lines>...
    )
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/__init__.py", line 1, in <module>
    from torch.utils.data.datapipes import dataframe as dataframe, iter as iter, map as map
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/dataframe/__init__.py", line 1, in <module>
    from torch.utils.data.datapipes.dataframe.dataframes import (
    ...<2 lines>...
    )
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/dataframe/dataframes.py", line 4, in <module>
    from torch.utils.data.datapipes._decorator import functional_datapipe
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/_decorator.py", line 7, in <module>
    from torch.utils.data.datapipes.datapipe import IterDataPipe, MapDataPipe
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/datapipe.py", line 17, in <module>
    dill = import_dill()
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/_import_utils.py", line 31, in import_dill
    import dill
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/dill/__init__.py", line 33, in <module>
    from .session import (
    ...<2 lines>...
    )
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/dill/session.py", line 25, in <module>
    TEMPDIR = pathlib.PurePath(tempfile.gettempdir())
                               ~~~~~~~~~~~~~~~~~~~^^
  File "/home/cvlab20/anaconda3/lib/python3.13/tempfile.py", line 315, in gettempdir
    return _os.fsdecode(_gettempdir())
                        ~~~~~~~~~~~^^
  File "/home/cvlab20/anaconda3/lib/python3.13/tempfile.py", line 308, in _gettempdir
    tempdir = _get_default_tempdir()
  File "/home/cvlab20/anaconda3/lib/python3.13/tempfile.py", line 223, in _get_default_tempdir
    raise FileNotFoundError(_errno.ENOENT,
                            "No usable temporary directory found in %s" %
                            dirlist)
FileNotFoundError: [Errno 2] No usable temporary directory found in ['/tmp', '/var/tmp', '/usr/tmp', '/mnt/sde/hyunbin/LoopedVOSR/VOSR']

exec
/bin/bash -lc 'ls -ld /tmp /var/tmp /mnt/sde/hyunbin/LoopedVOSR/env/bin/python 2>&1; df -h /tmp /mnt/sde 2>&1; /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 662ms:
lrwxrwxrwx    1 cvlab20 cvlab20     19 Dec 11 18:21 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -> /usr/bin/python3.10
drwxrwxrwt 1861 nobody  nogroup 610304 Dec 11 23:10 /tmp
drwxrwxrwt    9 nobody  nogroup   4096 Dec 11 15:53 /var/tmp
Filesystem      Size  Used Avail Use% Mounted on
/dev/nvme0n1p2  879G  830G  4.8G 100% /
/dev/sdd        7.3T  7.0T  257G  97% /mnt/sde
Traceback (most recent call last):
  File "<string>", line 1, in <module>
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
FileNotFoundError: [Errno 2] No usable temporary directory found in ['/tmp', '/var/tmp', '/usr/tmp', '/mnt/sde/hyunbin/LoopedVOSR/VOSR']

exec
/bin/bash -lc "CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q tests/test_looped.py -k 'set_c_each_term_trains_every_module or gradient_call_is_self_contained or unlooped_control_set_c_matches_upstream_head' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc "nl -ba vosr.py | sed -n '90,285p'; nl -ba configs/looped/C_c1.yml | tail -n 30; nl -ba configs/looped/A_c1.yml | tail -n 30; nl -ba configs/looped/B_c1.yml | tail -n 30; rg -n \"loss_fm_distill_shortcut_improved|loss_fm_distill_rcgm_improved|loss_recon_onestep|loss_set_c\" -g '*.py' . --glob '"'!tests/*'"'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 6ms:
    90	        weak_cond_strength_aelq = random.uniform(self.args.weak_cond_strength_aelq_list[0], self.args.weak_cond_strength_aelq_list[1])
    91	        lq_weak = self.interpolate(lq, torch.zeros_like(lq), weak_cond_strength_aelq, self.interp_type)
    92	        lq_noised = self.interpolate(lq, torch.randn_like(lq), cond_strength_aelq, interp_type='sph')
    93	        lq_mixed = lq_noised.clone()
    94	        lq_mixed[cfg_indices] = lq_weak[cfg_indices]
    95	
    96	        # weak_cond_strength_venc=0 => z_weak is zeros
    97	        z_weak = _zero_like(z)
    98	        # cond_strength_venc=1, sph interp with alpha=1 => z_noised = z
    99	        z_noised = z
   100	        z_mixed = _zero_like(z)  # will be overwritten below
   101	        if isinstance(z, (list, tuple)):
   102	            z_mixed = [zi.clone() for zi in z]
   103	        else:
   104	            z_mixed = z.clone()
   105	        _set_indices(z_mixed, cfg_indices, z_weak)
   106	
   107	        return cfg_indices, lq_weak, lq_noised, lq_mixed, z_weak, z_noised, z_mixed
   108	
   109	    def _prepare_cfg_conditions_distill(self, B, device, lq, z, cond_strength_aelq):
   110	        """Same as _prepare_cfg_conditions but uses args.weak_cond_strength_aelq (scalar) for distill losses."""
   111	        cfg_mask = torch.rand(B, device=device) < self.cfg_ratio
   112	        cfg_indices = (cfg_mask > 0).nonzero(as_tuple=True)[0]
   113	
   114	        lq_weak = self.interpolate(lq, torch.zeros_like(lq), self.args.weak_cond_strength_aelq, self.interp_type)
   115	        lq_noised = self.interpolate(lq, torch.randn_like(lq), cond_strength_aelq, interp_type='sph')
   116	        lq_mixed = lq_noised.clone()
   117	        lq_mixed[cfg_indices] = lq_weak[cfg_indices]
   118	
   119	        z_weak = _zero_like(z)
   120	        z_noised = z
   121	        if isinstance(z, (list, tuple)):
   122	            z_mixed = [zi.clone() for zi in z]
   123	        else:
   124	            z_mixed = z.clone()
   125	        _set_indices(z_mixed, cfg_indices, z_weak)
   126	
   127	        return cfg_indices, lq_weak, lq_noised, lq_mixed, z_weak, z_noised, z_mixed
   128	
   129	    def _teacher_target(self, model, model_tea, t, t_, lq_noised, lq_weak, z_t, z_noised, z_weak, z_mixed, v_target):
   130	        """Compute teacher/self-distill target v with CFG."""
   131	        with torch.no_grad():
   132	            inp_cond = torch.cat([lq_noised, z_t], dim=1)
   133	            inp_weak = torch.cat([lq_weak, z_t], dim=1)
   134	            omega = torch.where((t_ >= self.t_start) & (t_ <= self.t_end), self.cfg_scale, 1.0)
   135	            if model_tea is not None:
   136	                v_cond = model_tea(inp_cond, t=t, z=z_noised)
   137	                v_weak_pred = model_tea(inp_weak, t=t, z=z_weak)
   138	                v = v_weak_pred + omega * (v_cond - v_weak_pred)
   139	            else:
   140	                v_cond = v_target
   141	                v_weak_pred = model(inp_weak, t=t, r=t, z=z_weak)
   142	                v = v_weak_pred + omega * (v_cond - v_weak_pred)
   143	        return v
   144	
   145	    # ──────────────────── Training losses ──────────────────── #
   146	
   147	    def loss_fm(self, model, lq, hq, z=None, weight_dtype=None):
   148	        B, device = hq.size(0), hq.device
   149	        if self.time_dist[0] == 'uniform':
   150	            t = torch.rand(B, device=device)
   151	        elif self.time_dist[0] == 'lognorm':
   152	            mu, sigma = self.time_dist[-2], self.time_dist[-1]
   153	            rnd_normal = torch.randn(B, device=device)
   154	            t = torch.sigmoid(rnd_normal * sigma + mu)
   155	
   156	        t_ = rearrange(t, "b -> b 1 1 1")
   157	
   158	        cond_strength_aelq = torch.sigmoid(torch.randn(B, device=device) * self.args.cond_strength_aelq_list[1] + self.args.cond_strength_aelq_list[0])
   159	        cond_strength_aelq = rearrange(cond_strength_aelq, "b -> b 1 1 1")
   160	
   161	        eps = torch.randn_like(lq)
   162	
   163	        _, _, _, lq_mixed, _, _, z_mixed = self._prepare_cfg_conditions(B, device, lq, z, cond_strength_aelq)
   164	
   165	        z_t = (1 - t_) * hq + t_ * eps
   166	        inp = torch.cat([lq_mixed, z_t], dim=1)
   167	
   168	        v = eps - hq
   169	        v_current = model(inp, t, z=z_mixed)
   170	        v_error = v_current - v
   171	        loss = (v_error ** 2).mean()
   172	        return loss, loss
   173	
   174	    def loss_fm_distill_shortcut_improved(self, model, lq, hq, z=None, model_tea=None):
   175	        B, device = hq.size(0), hq.device
   176	        t, r = self.sample_t_r_v1(B, device)
   177	        t_ = rearrange(t, "b -> b 1 1 1")
   178	        r_ = rearrange(r, "b -> b 1 1 1")
   179	
   180	        cond_strength_aelq = torch.sigmoid(torch.randn(B, device=device) * self.args.cond_strength_aelq_list[1] + self.args.cond_strength_aelq_list[0])
   181	        cond_strength_aelq = rearrange(cond_strength_aelq, "b -> b 1 1 1")
   182	
   183	        eps = torch.randn_like(lq)
   184	        _, lq_weak, lq_noised, lq_mixed, z_weak, z_noised, z_mixed = self._prepare_cfg_conditions_distill(B, device, lq, z, cond_strength_aelq)
   185	
   186	        z_t = (1 - t_) * hq + t_ * eps
   187	        v_target = eps - hq
   188	        inp_mixed = torch.cat([lq_mixed, z_t], dim=1)
   189	
   190	        v = self._teacher_target(model, model_tea, t, t_, lq_noised, lq_weak, z_t, z_noised, z_weak, z_mixed, v_target)
   191	
   192	        v_current = model(inp_mixed, t=t, r=t, z=z_mixed)
   193	        v_loss = ((v_current - v) ** 2).mean()
   194	
   195	        with torch.no_grad():
   196	            s = (t + r) / 2
   197	            inp_i = torch.cat([lq_mixed, z_t], dim=1)
   198	            v1 = model(inp_i, t=t, r=s, z=z_mixed)
   199	
   200	            z_s = z_t - (t_-r_)/2*v1
   201	            inp_i = torch.cat([lq_mixed, z_s], dim=1)
   202	            v2 = model(inp_i, t=s, r=r, z=z_mixed)
   203	
   204	            integral_approx = (v1 + v2) / 2
   205	
   206	        u_current = model(inp_mixed, t, r, z_mixed)
   207	        u_loss = ((u_current - stopgrad(integral_approx)) ** 2).mean()
   208	
   209	        loss = v_loss + self.u_weight * u_loss
   210	        return loss, loss
   211	
   212	    def _rcgm_consistency(self, model, rng_state, inp_mixed, lq_mixed, z_t, z_mixed, t, r, t_, r_, v, DELTA_T, RCGM_N, n_loops=1):
   213	        """Compute RCGM consistency loss."""
   214	        torch.cuda.set_rng_state(rng_state)
   215	        u_current = model(inp_mixed, t=t, r=r, z=z_mixed, n_loops=n_loops)
   216	
   217	        with torch.no_grad():
   218	            delta = DELTA_T
   219	            t_m_ = (t_ - delta).clamp(min=r_)
   220	            actual_delta = t_ - t_m_
   221	            z_t_m = z_t - v * actual_delta
   222	
   223	            z_cur = z_t_m
   224	            Ft_tar = torch.zeros_like(z_t)
   225	            for step_i in range(RCGM_N):
   226	                frac_start = step_i / RCGM_N
   227	                frac_end = (step_i + 1) / RCGM_N
   228	                t_step_ = t_m_ * (1 - frac_start) + r_ * frac_start
   229	                t_next_ = t_m_ * (1 - frac_end) + r_ * frac_end
   230	                dt = t_step_ - t_next_
   231	
   232	                torch.cuda.set_rng_state(rng_state)
   233	                inp_step = torch.cat([lq_mixed, z_cur], dim=1)
   234	                v_step = model(inp_step, t=t_step_.reshape(-1), r=t_next_.reshape(-1), z=z_mixed, n_loops=n_loops)
   235	
   236	                z_cur = z_cur - dt * v_step
   237	                Ft_tar = Ft_tar + v_step * dt
   238	
   239	            d = (t_ - r_).clamp(min=1e-6)
   240	            near_mask = (t_ < (r_ + delta + 1e-6))
   241	            cof_l = torch.where(near_mask, torch.ones_like(t_), d / delta)
   242	            cof_r = torch.where(near_mask, 1.0 / d, torch.ones_like(t_) / delta)
   243	
   244	            correction = (u_current.detach() * cof_l - Ft_tar * cof_r) - v
   245	            correction = correction.clamp(min=-1.0, max=1.0)
   246	            rcgm_target = u_current.detach() - correction
   247	
   248	        u_loss = ((u_current - stopgrad(rcgm_target)) ** 2).mean()
   249	        return u_loss
   250	
   251	    def loss_fm_distill_rcgm_improved(self, model, lq, hq, z=None, model_tea=None, n_loops=1, return_terms=False):
   252	        B, device = hq.size(0), hq.device
   253	        DELTA_T = getattr(self.args, 'rcgm_delta_t', 0.01)
   254	        RCGM_N = getattr(self.args, 'rcgm_n_steps', 2)
   255	        t, r = self.sample_t_r_v1(B, device)
   256	        t_ = rearrange(t, "b -> b 1 1 1")
   257	        r_ = rearrange(r, "b -> b 1 1 1")
   258	
   259	        cond_strength_aelq = torch.sigmoid(torch.randn(B, device=device) * self.args.cond_strength_aelq_list[1] + self.args.cond_strength_aelq_list[0])
   260	        cond_strength_aelq = rearrange(cond_strength_aelq, "b -> b 1 1 1")
   261	
   262	        eps = torch.randn_like(lq)
   263	        _, lq_weak, lq_noised, lq_mixed, z_weak, z_noised, z_mixed = self._prepare_cfg_conditions_distill(B, device, lq, z, cond_strength_aelq)
   264	
   265	        z_t = (1 - t_) * hq + t_ * eps
   266	        v_target = eps - hq
   267	        inp_mixed = torch.cat([lq_mixed, z_t], dim=1)
   268	
   269	        v = self._teacher_target(model, model_tea, t, t_, lq_noised, lq_weak, z_t, z_noised, z_weak, z_mixed, v_target)
   270	
   271	        rng_state = torch.cuda.get_rng_state()
   272	        v_current = model(inp_mixed, t=t, r=t, z=z_mixed, n_loops=n_loops)
   273	        v_loss = ((v_current - v) ** 2).mean()
   274	
   275	        u_loss = self._rcgm_consistency(model, rng_state, inp_mixed, lq_mixed, z_t, z_mixed, t, r, t_, r_, v, DELTA_T, RCGM_N, n_loops=n_loops)
   276	
   277	        loss = v_loss + self.u_weight * u_loss
   278	        if return_terms:
   279	            return loss, loss, {"v_loss": v_loss.detach(), "u_loss": u_loss.detach()}
   280	        return loss, loss
   281	
   282	    def loss_recon_onestep(self, model, lq, z, gt_pix, decode_fn, lpips_fn, n_loops=1, lpips_weight=2.0):
   283	        """Loss set A: one-step sample at (t=1, r=0) from the clean LQ latent and full DINOv2
   284	        features (as at inference), decoded by the frozen decoder; pixel MSE + lpips_weight * LPIPS.
   285	        decode_fn: latent (model scale) -> pixels in [-1, 1]; gt_pix in [-1, 1];
    88	
    89	use_pos: False
    90	train_steps: 2
    91	encdim_ratio: 3
    92	t_start: 0
    93	t_end: 1
    94	resume_ckpt: ~
    95	pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
    96	distill_type: rcgm # shortcut, rcgm
    97	
    98	# logging
    99	logging_dir: logs
   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/C_c1
   101	report_to: none
   102	
   103	
   104	
   105	
   106	dataset_type: txt
   107	shuffle_buffer: 2000
   108	
   109	# ---- Looped VOSR keys ----
   110	loss_set: C
   111	loop: false
   112	loop_max_depth: 4
   113	lambda_recon: 0.5
   114	inloop_eval: false
   115	step_log: step_log.jsonl
   116	save_full_state: true
   117	strict_init: true
    88	
    89	use_pos: False
    90	train_steps: 2
    91	encdim_ratio: 3
    92	t_start: 0
    93	t_end: 1
    94	resume_ckpt: ~
    95	pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
    96	distill_type: rcgm # shortcut, rcgm
    97	
    98	# logging
    99	logging_dir: logs
   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1
   101	report_to: none
   102	
   103	
   104	
   105	
   106	dataset_type: txt
   107	shuffle_buffer: 2000
   108	
   109	# ---- Looped VOSR keys ----
   110	loss_set: A
   111	loop: false
   112	loop_max_depth: 4
   113	lambda_recon: 0.5
   114	inloop_eval: false
   115	step_log: step_log.jsonl
   116	save_full_state: true
   117	strict_init: true
    88	
    89	use_pos: False
    90	train_steps: 2
    91	encdim_ratio: 3
    92	t_start: 0
    93	t_end: 1
    94	resume_ckpt: ~
    95	pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
    96	distill_type: rcgm # shortcut, rcgm
    97	
    98	# logging
    99	logging_dir: logs
   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/B_c1
   101	report_to: none
   102	
   103	
   104	
   105	
   106	dataset_type: txt
   107	shuffle_buffer: 2000
   108	
   109	# ---- Looped VOSR keys ----
   110	loss_set: B
   111	loop: false
   112	loop_max_depth: 4
   113	lambda_recon: 0.5
   114	inloop_eval: false
   115	step_log: step_log.jsonl
   116	save_full_state: true
   117	strict_init: true
./vosr.py:174:    def loss_fm_distill_shortcut_improved(self, model, lq, hq, z=None, model_tea=None):
./vosr.py:251:    def loss_fm_distill_rcgm_improved(self, model, lq, hq, z=None, model_tea=None, n_loops=1, return_terms=False):
./vosr.py:282:    def loss_recon_onestep(self, model, lq, z, gt_pix, decode_fn, lpips_fn, n_loops=1, lpips_weight=2.0):
./vosr.py:301:    def loss_set_c(self, model, lq, hq, z, model_tea, gt_pix, decode_fn, lpips_fn, n_loops=1, lambda_recon=0.5):
./vosr.py:304:        loss_b, _, terms = self.loss_fm_distill_rcgm_improved(model, lq, hq, z, model_tea=model_tea, n_loops=n_loops, return_terms=True)
./vosr.py:305:        loss_a, terms_a = self.loss_recon_onestep(model, lq, z, gt_pix, decode_fn, lpips_fn, n_loops=n_loops)
./train_vosr_distill.py:923:                        loss, terms = vosr.loss_recon_onestep(model, lq, z, hq_pix, decode_fn, lpips_loss_fn, n_loops=n_loops)
./train_vosr_distill.py:927:                        loss, loss_backward, terms = vosr.loss_set_c(model, lq, hq, z, model_tea, hq_pix, decode_fn, lpips_loss_fn,
./train_vosr_distill.py:931:                        loss, loss_backward = vosr.loss_fm_distill_shortcut_improved(model, lq, hq, z, model_tea=model_tea)
./train_vosr_distill.py:933:                        loss, loss_backward, terms = vosr.loss_fm_distill_rcgm_improved(model, lq, hq, z, model_tea=model_tea,

 succeeded in 88811ms:
.............................................................            [100%]
61 passed, 73 deselected in 87.89s (0:01:27)

codex
The focused eager suite passed all 61 relevant cases, including isolated set-C terms, prior no-grad use, depths 1–4, all feedback modes, and the upstream control. I’m adding an independent call-order probe and the actual CPU-Inductor checks; I’m also checking whether repeated cache eviction changes live-graph memory or compilation behavior enough to threaten the configured runs.
exec
/bin/bash -lc "ls -ld /mnt/sde/hyunbin/LoopedVOSR/.tmp /mnt/sde/hyunbin/LoopedVOSR/tmp /tmp/pytest-of-cvlab20 2>&1; find /tmp/pytest-of-cvlab20 -maxdepth 2 -type d -name 'inductor' -print 2>/dev/null | tail -10; du -sh /tmp/pytest-of-cvlab20 2>/dev/null" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
ls: cannot access '/mnt/sde/hyunbin/LoopedVOSR/tmp': No such file or directory
drwxrwxr-x 335 cvlab20 cvlab20 20480 Dec 11 23:10 /mnt/sde/hyunbin/LoopedVOSR/.tmp
drwx------   5 cvlab20 cvlab20  4096 Dec 11 23:14 /tmp/pytest-of-cvlab20
9.3M	/tmp/pytest-of-cvlab20

exec
/bin/bash -lc "TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q tests/test_looped.py -k 'autocast_gradients_with_torch_compile_cpu or set_c_isolated_terms_with_torch_compile_cpu' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc "rg -n \"upstream|bit|identity|zero_fuse|RNG|rng|default|equal\\(\" tests/test_looped.py | sed -n '1,220p'; nl -ba tests/test_looped.py | sed -n '60,125p'; nl -ba tests/test_looped.py | sed -n '540,735p'; nl -ba tests/gpu_zero_fuse_equiv.py | sed -n '1,150p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
23:def _no_cuda_rng(monkeypatch):
24:    # the RCGM loss saves/restores the CUDA RNG state; make that a no-op on CPU
25:    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda *a, **k: None)
26:    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda *a, **k: None)
49:def test_default_model_has_no_loop_fuse_and_upstream_keys():
57:def test_upstream_state_dict_load_missing_keys():
68:def test_zero_fuse_equivalence(flexible):
77:            assert torch.equal(f1(x, t, r, z, n_loops=n), ref)
81:def test_nonzero_fuse_changes_output_only_for_two_or_more_loops(flexible):
89:        assert torch.equal(f1(x, t, r, z, n_loops=1), ref)
197:    assert torch.equal(a, b) and calls == [3, 3, 3, 3]
202:    assert torch.equal(c, d)
275:def test_rcgm_default_call_unchanged_signature():
276:    # upstream call shape still works and returns (loss, loss)
303:    st = (random.getstate(), np.random.get_state(), torch.get_rng_state())
308:    assert all(np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y
310:    assert torch.equal(torch.get_rng_state(), st[2])
369:def test_rms_zero_fuse_equivalence(flexible):
376:            assert torch.equal(f(x, t, r, z, n_loops=n), ref)
379:def test_rms_changes_output_only_with_nonzero_fuse_and_two_or_more_loops():
388:        assert torch.equal(m_rms(x, t, r, z, n_loops=1), m_none(x, t, r, z, n_loops=1))
396:        assert torch.equal(m_none._loop_state(h), h)
414:    # default: exactly model.parameters() -> one group, as upstream
450:            (rope + rembed, [], [], False),          # upstream config: ms weights into the student
455:    # default (strict_init false) is upstream's permissive load: the check is not called at all
473:    T.check_resume_ckpt(ns(strict_init=False, resume_ckpt="x/ckpt"))      # upstream behaviour untouched
495:    st = (torch.get_rng_state(), random.getstate())
498:    assert torch.equal(torch.get_rng_state(), st[0]) and random.getstate() == st[1]
533:# ---------------- loop_feedback: 'hidden' (default) / 'hq' / 'both' ----------------
559:    # default ctor == 'hidden'; non-looped model has no feedback modules
578:            assert torch.equal(f(x, t, r, z, n_loops=n), ref)
590:        assert torch.equal(f(x, t, r, z, n_loops=1), ref)
670:def test_default_hidden_mode_matches_previous_algorithm(norm):
672:    m = LightningDiT(**KW, loop_fuse=True, loop_state_norm=norm)   # loop_feedback defaults to 'hidden'
678:            assert torch.equal(m(x, t, r, z, n_loops=n), _reference_hidden_loop(m, x, t, r, z, n))
681:def test_default_model_bit_identical_to_upstream_head(tmp_path):
691:    pkg = tmp_path / "upstream_models"
696:        up = importlib.import_module("upstream_models.lightningdit")
708:        assert torch.equal(m(x, t, r, z), mu(x, t, r, z))
709:        assert torch.equal(m.forward_flexible(x, t, r, z), mu.forward_flexible(x, t, r, z))
754:def test_all_configs_parse_with_new_default():
761:            cfg.setdefault(k, v)
889:    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
967:    """A gradient call after arbitrary no-grad use of the model in the same autocast context gives the
991:            assert torch.equal(a, b), n
995:def test_unlooped_control_set_c_matches_upstream_head(tmp_path):
997:    the unmodified upstream LightningDiT, and its reconstruction term reaches every prefix module."""
1007:    pkg = tmp_path / "upstream_models_c"
1012:        up = importlib.import_module("upstream_models_c.lightningdit")
1016:    class NoLoops(nn.Module):  # upstream forward has no n_loops argument
1039:                assert torch.equal(go[n], gu[n]), (term, n)
1047:torch.cuda.get_rng_state = lambda *a, **k: None   # as the _no_cuda_rng fixture (CPU only)
1048:torch.cuda.set_rng_state = lambda *a, **k: None
1068:    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    60	    msg = looped.load_state_dict(m0.state_dict(), strict=False)
    61	    assert sorted(msg.missing_keys) == ["loop_fuse.bias", "loop_fuse.weight"] and not msg.unexpected_keys
    62	    plain = LightningDiT(**KW)
    63	    msg = plain.load_state_dict(m0.state_dict(), strict=False)
    64	    assert not msg.missing_keys and not msg.unexpected_keys
    65	
    66	
    67	@pytest.mark.parametrize("flexible", [False, True])
    68	def test_zero_fuse_equivalence(flexible):
    69	    m0, m1 = _models()
    70	    m0.eval(), m1.eval()
    71	    x, t, r, z = _inputs()
    72	    with torch.no_grad():
    73	        f0 = m0.forward_flexible if flexible else m0.forward
    74	        f1 = m1.forward_flexible if flexible else m1.forward
    75	        ref = f0(x, t, r, z)
    76	        for n in (1, 2, 3, 4, 8):
    77	            assert torch.equal(f1(x, t, r, z, n_loops=n), ref)
    78	
    79	
    80	@pytest.mark.parametrize("flexible", [False, True])
    81	def test_nonzero_fuse_changes_output_only_for_two_or_more_loops(flexible):
    82	    m0, m1 = _models()
    83	    nn.init.normal_(m1.loop_fuse.weight, std=0.1)
    84	    nn.init.normal_(m1.loop_fuse.bias, std=0.1)
    85	    x, t, r, z = _inputs()
    86	    with torch.no_grad():
    87	        f1 = m1.forward_flexible if flexible else m1.forward
    88	        ref = m0(x, t, r, z)
    89	        assert torch.equal(f1(x, t, r, z, n_loops=1), ref)
    90	        for n in (2, 3):
    91	            assert (f1(x, t, r, z, n_loops=n) - ref).abs().max() > 1e-4
    92	
    93	
    94	def test_n_loops_without_loop_fuse_raises():
    95	    m0, _ = _models()
    96	    x, t, r, z = _inputs()
    97	    with pytest.raises(ValueError):
    98	        m0(x, t, r, z, n_loops=2)
    99	    with pytest.raises(ValueError):
   100	        m0.forward_flexible(x, t, r, z, n_loops=2)
   101	
   102	
   103	def _record_block_grad_mode(model):
   104	    seen = []
   105	    blk = model.blocks[0]
   106	    orig = blk.forward
   107	
   108	    def wrapped(*a, **k):
   109	        seen.append(torch.is_grad_enabled())
   110	        return orig(*a, **k)
   111	    blk.forward = wrapped
   112	    return seen
   113	
   114	
   115	@pytest.mark.parametrize("use_checkpoint", [False, True])
   116	def test_gradient_only_through_last_pass(use_checkpoint):
   117	    _, m1 = _models()
   118	    m1.use_checkpoint = use_checkpoint
   119	    nn.init.normal_(m1.loop_fuse.weight, std=0.1)
   120	    seen = _record_block_grad_mode(m1)
   121	    x, t, r, z = _inputs()
   122	    out = m1(x, t, r, z, n_loops=3)
   123	    # checkpoint(use_reentrant=True) runs the block forward under no_grad, then re-runs it in backward
   124	    if not use_checkpoint:
   125	        assert seen == [False, False, True]
   540	
   541	
   542	def _inputs_t(B=3, seed=2):
   543	    x, _, _, z = _inputs(B=B, seed=seed)
   544	    t = torch.tensor([1.0, 0.6, 0.25])[:B]          # different t per sample
   545	    r = torch.tensor([0.0, 0.3, 0.25])[:B]          # incl. r > 0 and r == t
   546	    return x, t, r, z
   547	
   548	
   549	def test_feedback_modules_and_keys_per_mode():
   550	    expect = {"hidden": {"loop_fuse.weight", "loop_fuse.bias"},
   551	              "hq": {"loop_embed.proj.weight", "loop_embed.proj.bias"},
   552	              "both": {"loop_fuse.weight", "loop_fuse.bias", "loop_embed.proj.weight", "loop_embed.proj.bias"}}
   553	    for mode, keys in expect.items():
   554	        m0, m, msg = _models_fb(mode)
   555	        assert set(m.state_dict()) - set(m0.state_dict()) == keys
   556	        assert set(msg.missing_keys) == keys and not msg.unexpected_keys
   557	        assert all(torch.count_nonzero(m.get_parameter(k)) == 0 for k in keys)
   558	        assert (m.loop_fuse is None) == (mode == "hq") and (m.loop_embed is None) == (mode == "hidden")
   559	    # default ctor == 'hidden'; non-looped model has no feedback modules
   560	    assert set(LightningDiT(**KW, loop_fuse=True).state_dict()) == set(_models_fb("hidden")[1].state_dict())
   561	    plain = LightningDiT(**KW)
   562	    assert plain.loop_fuse is None and plain.loop_embed is None
   563	    with pytest.raises(AssertionError):
   564	        LightningDiT(**KW, loop_feedback="hq")       # feedback mode without looping
   565	    with pytest.raises(AssertionError):
   566	        LightningDiT(**KW, loop_fuse=True, loop_feedback="pixels")
   567	
   568	
   569	@pytest.mark.parametrize("mode", ["hq", "both"])
   570	@pytest.mark.parametrize("flexible", [False, True])
   571	def test_feedback_zero_init_equivalence(mode, flexible):
   572	    m0, m, _ = _models_fb(mode)
   573	    x, t, r, z = _inputs_t()
   574	    with torch.no_grad():
   575	        ref = (m0.forward_flexible if flexible else m0)(x, t, r, z)
   576	        f = m.forward_flexible if flexible else m
   577	        for n in (1, 2, 3, 4):
   578	            assert torch.equal(f(x, t, r, z, n_loops=n), ref)
   579	
   580	
   581	@pytest.mark.parametrize("flexible", [False, True])
   582	def test_hq_nonzero_embed_changes_output_only_for_two_or_more_loops(flexible):
   583	    m0, m, _ = _models_fb("hq")
   584	    nn.init.normal_(m.loop_embed.proj.weight, std=0.1)
   585	    nn.init.normal_(m.loop_embed.proj.bias, std=0.1)
   586	    x, t, r, z = _inputs_t()
   587	    with torch.no_grad():
   588	        f = m.forward_flexible if flexible else m
   589	        ref = m0(x, t, r, z)
   590	        assert torch.equal(f(x, t, r, z, n_loops=1), ref)
   591	        for n in (2, 3):
   592	            assert (f(x, t, r, z, n_loops=n) - ref).abs().max() > 1e-4
   593	
   594	
   595	def test_hq_fed_back_tensor_is_clean_latent_estimate():
   596	    _, m, _ = _models_fb("both")
   597	    for p in (m.loop_embed.proj.weight, m.loop_fuse.weight):
   598	        nn.init.normal_(p, std=0.05)
   599	    seen = []
   600	    m.loop_embed.register_forward_pre_hook(lambda mod, inp: seen.append(inp[0].detach().clone()))
   601	    x, t, r, z = _inputs_t()
   602	    with torch.no_grad():
   603	        _, passes = m(x, t, r, z, n_loops=3, return_passes=True)
   604	    assert len(seen) == 2                                # passes 2 and 3
   605	    z_t = x[:, -4:]
   606	    for k in (0, 1):
   607	        expected = z_t - t.view(-1, 1, 1, 1) * passes["outputs"][k]
   608	        torch.testing.assert_close(seen[k], expected, rtol=0, atol=1e-6)
   609	
   610	
   611	def test_feedback_gradient_only_through_last_pass():
   612	    _, m, _ = _models_fb("both")
   613	    for p in (m.loop_embed.proj.weight, m.loop_embed.proj.bias, m.loop_fuse.weight):
   614	        nn.init.normal_(p, std=0.05)
   615	    seen = _record_block_grad_mode(m)
   616	    x, t, r, z = _inputs_t()
   617	    out = m(x, t, r, z, n_loops=3)
   618	    assert seen == [False, False, True]
   619	    out.square().mean().backward()
   620	    assert m.loop_embed.proj.weight.grad.abs().sum() > 0 and m.loop_fuse.weight.grad.abs().sum() > 0
   621	    g_loop = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
   622	    # same as feeding pass 3 a fixed (detached) pass-2 state: nothing flows into earlier passes
   623	    m.zero_grad(set_to_none=True)
   624	    with torch.no_grad():
   625	        _, passes = m(x, t, r, z, n_loops=2, return_passes=True)
   626	    h2, u2 = passes["hidden"][-1], passes["outputs"][-1]
   627	    orig = m._feedback
   628	    m._feedback = lambda h, u, x_in, t_raw: orig(h2, u2, x_in, t_raw)
   629	    out2 = m(x, t, r, z, n_loops=2)
   630	    del m._feedback
   631	    torch.testing.assert_close(out2, out.detach(), rtol=0, atol=1e-6)
   632	    out2.square().mean().backward()
   633	    for n, g in g_loop.items():
   634	        torch.testing.assert_close(m.get_parameter(n).grad, g, rtol=1e-5, atol=1e-7)
   635	
   636	
   637	def test_feedback_no_grad_respected_and_return_passes():
   638	    _, m, _ = _models_fb("hq")
   639	    nn.init.normal_(m.loop_embed.proj.weight, std=0.05)
   640	    seen = _record_block_grad_mode(m)
   641	    x, t, r, z = _inputs_t()
   642	    with torch.no_grad():
   643	        out = m(x, t, r, z, n_loops=3)
   644	    assert seen == [False, False, False] and not out.requires_grad
   645	    out, passes = m(x, t, r, z, n_loops=3, return_passes=True)
   646	    assert len(passes["hidden"]) == 3 and len(passes["outputs"]) == 3
   647	    assert all(not v.requires_grad for v in passes["hidden"] + passes["outputs"])
   648	    torch.testing.assert_close(passes["outputs"][-1], out.detach())
   649	    with torch.no_grad():
   650	        for k in (1, 2):
   651	            torch.testing.assert_close(passes["outputs"][k - 1], m(x, t, r, z, n_loops=k))
   652	
   653	
   654	def _reference_hidden_loop(m, x, t, r, z, n_loops):
   655	    """The pre-loop_feedback algorithm, written out: x0 + loop_fuse(state(h)) on every later pass."""
   656	    x0 = m.x_embedder(x)
   657	    c = m.t_embedder(t) + m.r_embedder(r) * (t - r).unsqueeze(-1)
   658	    c0 = m.t_block(c)
   659	    zz = m.mlp_ca(m.layer_norm(z[0]))
   660	    h = None
   661	    for _ in range(n_loops):
   662	        a = x0 if h is None else x0 + m.loop_fuse(m._loop_state(h))
   663	        for blk in m.blocks:
   664	            a = blk(a, c0, zz, m.feat_rope)
   665	        h = a
   666	    return m.unpatchify(m.final_layer(h, c))
   667	
   668	
   669	@pytest.mark.parametrize("norm", ["none", "rms"])
   670	def test_default_hidden_mode_matches_previous_algorithm(norm):
   671	    m0, _ = _models()
   672	    m = LightningDiT(**KW, loop_fuse=True, loop_state_norm=norm)   # loop_feedback defaults to 'hidden'
   673	    m.load_state_dict(m0.state_dict(), strict=False)
   674	    nn.init.normal_(m.loop_fuse.weight, std=0.05)
   675	    x, t, r, z = _inputs_t()
   676	    with torch.no_grad():
   677	        for n in (1, 2, 3):
   678	            assert torch.equal(m(x, t, r, z, n_loops=n), _reference_hidden_loop(m, x, t, r, z, n))
   679	
   680	
   681	def test_default_model_bit_identical_to_upstream_head(tmp_path):
   682	    import importlib
   683	    import shutil
   684	    import subprocess
   685	    import sys
   686	    try:
   687	        src = subprocess.run(["git", "show", "HEAD:models/lightningdit.py"], capture_output=True, text=True,
   688	                             check=True).stdout
   689	    except Exception:
   690	        pytest.skip("git HEAD not available")
   691	    pkg = tmp_path / "upstream_models"
   692	    shutil.copytree("models", pkg)
   693	    (pkg / "lightningdit.py").write_text(src)
   694	    sys.path.insert(0, str(tmp_path))
   695	    try:
   696	        up = importlib.import_module("upstream_models.lightningdit")
   697	    finally:
   698	        sys.path.pop(0)
   699	    torch.manual_seed(0)
   700	    mu = up.LightningDiT(**KW)
   701	    for p in mu.final_layer.parameters():
   702	        nn.init.normal_(p, std=0.1)
   703	    m = LightningDiT(**KW)
   704	    m.load_state_dict(mu.state_dict(), strict=True)
   705	    assert list(m.state_dict()) == list(mu.state_dict())
   706	    x, t, r, z = _inputs_t()
   707	    with torch.no_grad():
   708	        assert torch.equal(m(x, t, r, z), mu(x, t, r, z))
   709	        assert torch.equal(m.forward_flexible(x, t, r, z), mu.forward_flexible(x, t, r, z))
   710	
   711	
   712	def test_strict_init_per_feedback_mode():
   713	    T = _train_mod()
   714	    m0, _ = _models()
   715	    sd = {k: v for k, v in m0.state_dict().items() if "rope" not in k}
   716	    for mode in ("hidden", "hq", "both"):
   717	        m = LightningDiT(**KW, loop_fuse=True, loop_feedback=mode)
   718	        msg = m.load_state_dict(sd, strict=False)
   719	        T.check_strict_init(msg.missing_keys, msg.unexpected_keys, [], True, mode)
   720	        assert T.feedback_keys(True, mode) == {k for k in m.state_dict() if k.startswith(T.FEEDBACK_PREFIXES)}
   721	        for other in {"hidden", "hq", "both"} - {mode}:
   722	            with pytest.raises(ValueError):
   723	                T.check_strict_init(msg.missing_keys, msg.unexpected_keys, [], True, other)
   724	        with pytest.raises(ValueError):
   725	            T.check_strict_init(msg.missing_keys, msg.unexpected_keys, [], False, mode)
   726	    assert T.feedback_keys(False, "hq") == set()
   727	
   728	
   729	@pytest.mark.parametrize("mode", ["hq", "both"])
   730	def test_lr_mult_group_contains_loop_embed(mode):
   731	    T = _train_mod()
   732	    _, m, _ = _models_fb(mode)
   733	    opt = torch.optim.AdamW(T.optimizer_params(m, 2e-5, 3.0), lr=2e-5)
   734	    assert len(opt.param_groups) == 2 and opt.param_groups[1]["lr"] == pytest.approx(6e-5)
   735	    fb = {id(p) for n, p in m.named_parameters() if n.startswith(("loop_fuse.", "loop_embed."))}
     1	"""GPU check (not collected by pytest): a looped student (loop_feedback hidden / hq / both) loaded from the
     2	released VOSR_0.5B_os checkpoint (feedback modules stay zero) reproduces the un-looped model exactly for
     3	n_loops in {1,2,4,8}, through forward and forward_flexible, fp32 and bf16 autocast. Exits non-zero on failure.
     4	Run from the VOSR dir: PYTHONPATH=. python tests/gpu_zero_fuse_equiv.py"""
     5	import sys
     6	
     7	import torch
     8	import yaml
     9	from argparse import Namespace
    10	from safetensors.torch import load_file
    11	from models.lightningdit import LightningDiT
    12	
    13	args = Namespace(**yaml.safe_load(open('configs/looped/B_loop.yml')))
    14	sd = load_file(args.pretrained_ckpt)
    15	
    16	
    17	FEEDBACK_KEYS = {'hidden': ['loop_fuse.bias', 'loop_fuse.weight'],
    18	                 'hq': ['loop_embed.proj.bias', 'loop_embed.proj.weight'],
    19	                 'both': ['loop_embed.proj.bias', 'loop_embed.proj.weight', 'loop_fuse.bias', 'loop_fuse.weight']}
    20	
    21	
    22	def build(loop_fuse, loop_feedback='hidden'):
    23	    m = LightningDiT(input_size=args.resolution // 8, patch_size=args.patch_size, in_channels=8, out_channels=4,
    24	                     hidden_size=args.dim, depth=args.depth, num_heads=args.num_heads, mlp_ratio=args.mlp_ratio,
    25	                     z_dims=args.enc_dim, encdim_ratio=args.encdim_ratio, auxiliary_time_cond=True,
    26	                     use_qknorm=args.use_qknorm, use_swiglu=args.use_swiglu, use_rope=args.use_rope,
    27	                     use_rmsnorm=args.use_rmsnorm, wo_shift=args.wo_shift,
    28	                     num_fused_layers=len(args.layer_dinov2b_list), loop_fuse=loop_fuse, loop_feedback=loop_feedback)
    29	    msg = m.load_state_dict(sd, strict=False)
    30	    print(f'loop_fuse={loop_fuse} loop_feedback={loop_feedback}: missing={msg.missing_keys} unexpected={msg.unexpected_keys}')
    31	    expected = FEEDBACK_KEYS[loop_feedback] if loop_fuse else []
    32	    if sorted(msg.missing_keys) != expected or msg.unexpected_keys:
    33	        sys.exit(f'FAIL load keys: missing={msg.missing_keys} unexpected={msg.unexpected_keys}')
    34	    return m.cuda().eval()
    35	
    36	
    37	m0 = build(False)
    38	g = torch.Generator(device='cuda').manual_seed(0)
    39	B = 2
    40	x = torch.randn(B, 8, 64, 64, device='cuda', generator=g)
    41	z = [torch.randn(B, 1024, 768, device='cuda', generator=g)]
    42	t = torch.tensor([1.0, 0.5], device='cuda')   # per-sample t (exercises the hq feedback's z_t - t*u)
    43	r = torch.tensor([0.0, 0.25], device='cuda')
    44	failures = []
    45	for mode in ('hidden', 'hq', 'both'):
    46	    m1 = build(True, mode)
    47	    with torch.no_grad():
    48	        for dtype_name, ctx in [('fp32', torch.autocast('cuda', enabled=False)),
    49	                                ('bf16-autocast', torch.autocast('cuda', dtype=torch.bfloat16))]:
    50	            with ctx:
    51	                ref = m0(x, t, r, z).float()
    52	                ref_flex = m0.forward_flexible(x, t, r, z).float()
    53	                for n in (1, 2, 4, 8):
    54	                    d = (m1(x, t, r, z, n_loops=n).float() - ref).abs().max().item()
    55	                    df = (m1.forward_flexible(x, t, r, z, n_loops=n).float() - ref_flex).abs().max().item()
    56	                    print(f'{mode} {dtype_name} n_loops={n}: max|diff| forward={d:.3e} forward_flexible={df:.3e} (|ref| max {ref.abs().max().item():.3f})')
    57	                    failures += [f'{mode} {dtype_name} n_loops={n} {name} max|diff|={v:.3e}'
    58	                                 for name, v in (('forward', d), ('forward_flexible', df)) if v != 0]
    59	    del m1
    60	    torch.cuda.empty_cache()
    61	if failures:
    62	    sys.exit('FAIL zero-fuse equivalence (exact equality expected):\n' + '\n'.join(failures))
    63	print('PASS: zero-fuse equivalence exact for every mode, n_loops, both forward paths, fp32 and bf16')

exec
/bin/bash -lc 'nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader 2>&1 | head -20' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver. Make sure that the latest NVIDIA driver is installed and running.


exec
/bin/bash -lc "CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:tests /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c \"import torch, test_looped as T; torch.cuda.get_rng_state=lambda *a,**k:None; torch.cuda.set_rng_state=lambda *a,**k:None; [(lambda m,terms: print(mode, {term:[n for n,g in zip([x for x,_ in m.named_parameters() if not(term=='v' and x.startswith('r_embedder'))], torch.autograd.grad(terms[term].float(),[p for n,p in m.named_parameters() if not(term=='v' and n.startswith('r_embedder'))],retain_graph=True,allow_unused=True)) if g is None or g.abs().sum()==0] for term in ('A','u','v')}))(T._looped(mode,norm), None) for mode,norm in []]\"" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 5333ms:
The installed version of bitsandbytes was compiled without GPU support. 8-bit optimizers, 8-bit multiplication, and GPU quantization are unavailable.

exec
/bin/bash -lc "CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:tests /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c '
import torch
import test_looped as T
torch.cuda.get_rng_state=lambda *a,**k:None
torch.cuda.set_rng_state=lambda *a,**k:None
for mode,norm in T.MODES:
    m=T._looped(mode,norm)
    terms=T._set_c_terms(m,3)
    bad={}
    for term in (\"A\",\"u\",\"v\"):
        pairs=[(n,p) for n,p in m.named_parameters() if not(term==\"v\" and n.startswith(\"r_embedder\"))]
        gs=torch.autograd.grad(terms[term].float(),[p for n,p in pairs],retain_graph=True,allow_unused=True)
        miss=[n for (n,p),g in zip(pairs,gs) if g is None or g.abs().sum()==0]
        if miss: bad[term]=miss
    print(mode,norm,bad)
'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 33295ms:
The installed version of bitsandbytes was compiled without GPU support. 8-bit optimizers, 8-bit multiplication, and GPU quantization are unavailable.
hidden none {}
hidden rms {}
hq none {}
both none {}

 succeeded in 182282ms:
..                                                                       [100%]
2 passed, 132 deselected in 181.16s (0:03:01)

exec
/bin/bash -lc "CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:tests /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c '
import torch
import test_looped as T
torch.cuda.get_rng_state=lambda *a,**k:None
torch.cuda.set_rng_state=lambda *a,**k:None
T.LightningDiT._fresh_autocast_casts=lambda self:None
m=T._looped(\"both\",\"none\")
terms=T._set_c_terms(m,3)
for term in (\"A\",\"u\",\"v\"):
    names=T.PREFIX+T.CORE+[n for n,_ in m.named_parameters() if n.startswith((\"loop_fuse.\",\"loop_embed.\"))]
    if term==\"v\": names=[n for n in names if not n.startswith(\"r_embedder\")]
    print(term,T._missing(T._grads(terms[term],m,names)))
'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 8712ms:
The installed version of bitsandbytes was compiled without GPU support. 8-bit optimizers, 8-bit multiplication, and GPU quantization are unavailable.
A ['mlp_ca.fc1.weight', 'mlp_ca.fc2.weight', 'r_embedder.mlp.0.weight', 'r_embedder.mlp.2.weight', 't_block.1.weight', 't_embedder.mlp.0.weight', 't_embedder.mlp.2.weight', 'x_embedder.proj.bias', 'x_embedder.proj.weight']
u []
v []

codex
Both CPU-Inductor probes passed. My broader eager probe also found nonzero gradients for every parametrized student tensor in each isolated A/u/v term (with only the mathematically zero `r_embedder` path exempted for v); disabling only the new entry clear reproduced the exact set-C A-term prefix failure. I’m doing one final single-rank DDP/accumulation exercise because that wrapper and call lifecycle are not covered by the added tests.
exec
/bin/bash -lc "CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:tests /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c '
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import test_looped as T
torch.cuda.get_rng_state=lambda *a,**k:None
torch.cuda.set_rng_state=lambda *a,**k:None
dist.init_process_group(\"gloo\",init_method=\"tcp://127.0.0.1:29873\",rank=0,world_size=1)
base=T._looped(\"both\",\"none\")
m=DDP(base,find_unused_parameters=True)
torch.manual_seed(1)
tea=T.LightningDiT(**{**T.KW,\"auxiliary_time_cond\":False}).requires_grad_(False)
v=T._vosr(); dec,lp=T._decoder_and_lpips()
for seed in (31,32):
    g=torch.Generator().manual_seed(seed)
    lq=torch.randn(2,4,8,8,generator=g); hq=torch.randn(2,4,8,8,generator=g)
    z=[torch.randn(2,16,32,generator=g)]; gt=torch.rand(2,3,16,16,generator=g)*2-1
    torch.manual_seed(seed)
    with T._bf16(): loss,_,_=v.loss_set_c(m,lq,hq,z,tea,gt,lambda q:dec(q/0.18215),lp,n_loops=3)
    loss.float().backward()
missing=[n for n,p in base.named_parameters() if p.grad is None or p.grad.abs().sum()==0]
print(\"DDP_ACCUM_MISSING\",missing)
dist.destroy_process_group()
'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 10485ms:
The installed version of bitsandbytes was compiled without GPU support. 8-bit optimizers, 8-bit multiplication, and GPU quantization are unavailable.
[rank0]:[W1211 23:18:24.307256867 reducer.cpp:1400] Warning: find_unused_parameters=True was specified in DDP constructor, but did not find any unused parameters in the forward pass. This flag results in an extra traversal of the autograd graph every iteration,  which can adversely affect performance. If your model indeed never has any unused parameters in the forward pass, consider turning this flag off. Note that this warning may be a false positive if your model has flow control causing later iterations to have unused parameters. (function operator())
DDP_ACCUM_MISSING []

exec
/bin/bash -lc "nl -ba tests/test_looped.py | sed -n '285,320p'; nl -ba tests/test_looped.py | sed -n '480,510p'; rg -n '"'^def test_'"' tests/test_looped.py | wc -l; rg -n '"'^def test_'"' tests/test_looped.py | tail -30" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
   285	def test_set_a_gradient_reaches_student_not_decoder():
   286	    torch.manual_seed(0)
   287	    _, student = _models()
   288	    dec, lpips_fn = _decoder_and_lpips()
   289	    vosr = _vosr()
   290	    lq = torch.randn(2, 4, 8, 8)
   291	    loss, _ = vosr.loss_recon_onestep(student, lq, [torch.randn(2, 16, 32)], torch.rand(2, 3, 16, 16) * 2 - 1,
   292	                                      lambda zl: dec(zl / 0.18215), lpips_fn, n_loops=1)
   293	    loss.backward()
   294	    assert student.final_layer.linear.weight.grad.abs().sum() > 0
   295	    assert student.blocks[0].attn.qkv.weight.grad.abs().sum() > 0
   296	    assert all(p.grad is None for p in dec.parameters())
   297	    assert student.loop_fuse.weight.grad is None   # unused at n_loops == 1
   298	
   299	
   300	# ---------------- loop-count sampler ----------------
   301	
   302	def test_sampler_deterministic_uniform_and_isolated():
   303	    st = (random.getstate(), np.random.get_state(), torch.get_rng_state())
   304	    a = [sample_n_loops(42, s, 4) for s in range(4000)]
   305	    b = [sample_n_loops(42, s, 4) for s in range(4000)]
   306	    assert a == b
   307	    assert random.getstate() == st[0]
   308	    assert all(np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y
   309	               for x, y in zip(np.random.get_state(), st[1]))
   310	    assert torch.equal(torch.get_rng_state(), st[2])
   311	    assert set(a) == {1, 2, 3, 4}
   312	    counts = np.bincount(a, minlength=5)[1:]
   313	    assert np.all(np.abs(counts / len(a) - 0.25) < 0.03), counts
   314	    assert [sample_n_loops(43, s, 4) for s in range(200)] != a[:200]
   315	    assert all(sample_n_loops(42, s, 1) == 1 for s in range(50))
   316	
   317	
   318	
   319	# ---------------- DDP: loop_fuse unused on n_loops == 1 steps ----------------
   320	
   480	def test_resume_event_record():
   481	    import json
   482	    T = _train_mod()
   483	    args = SimpleNamespace(train_batch_size=32, gradient_accumulation_steps=1)
   484	    rec = T.resume_event(2500, "/r/checkpoints/checkpoint-00002500", 4, 8, args)
   485	    json.dumps(rec)
   486	    assert rec["resumed_from_step"] == 2500 and rec["num_processes"] == 4 and rec["local_batch_size"] == 8
   487	    assert rec["global_batch_per_optimizer_step"] == 32 and rec["train_batch_size"] == 32
   488	    assert "unix_time" in rec and rec["resume_path"].endswith("checkpoint-00002500")
   489	
   490	
   491	def test_step_log_terms_single_process():
   492	    T = _train_mod()
   493	    terms = [{"loss": torch.tensor(1.0, requires_grad=True) * 1, "v_loss": torch.tensor(0.5)},
   494	             {"loss": torch.tensor(3.0), "v_loss": torch.tensor(1.5)}]
   495	    st = (torch.get_rng_state(), random.getstate())
   496	    out = T.step_log_terms(terms, lambda t: t.clone())
   497	    assert out == {"loss": 2.0, "v_loss": 1.0}
   498	    assert torch.equal(torch.get_rng_state(), st[0]) and random.getstate() == st[1]
   499	
   500	
   501	def _reduce_worker(rank, world, port, q):
   502	    import os
   503	    import torch.distributed as dist
   504	    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
   505	    dist.init_process_group("gloo", rank=rank, world_size=world)
   506	    try:
   507	        T = _train_mod()
   508	        # rank r, two accumulation micro-batches: loss = r + {0, 2} -> local mean r + 1
   509	        terms = [{"loss": torch.tensor(float(rank)), "u": torch.tensor(10.0 * rank)},
   510	                 {"loss": torch.tensor(float(rank) + 2), "u": torch.tensor(10.0 * rank)}]
44
369:def test_rms_zero_fuse_equivalence(flexible):
379:def test_rms_changes_output_only_with_nonzero_fuse_and_two_or_more_loops():
401:def test_rms_gradient_only_last_pass():
411:def test_optimizer_param_groups():
440:def test_strict_init_both_ways():
459:def test_strict_init_against_real_state_dicts():
469:def test_resume_guard():
480:def test_resume_event_record():
491:def test_step_log_terms_single_process():
521:def test_step_log_terms_reduced_across_ranks():
549:def test_feedback_modules_and_keys_per_mode():
571:def test_feedback_zero_init_equivalence(mode, flexible):
582:def test_hq_nonzero_embed_changes_output_only_for_two_or_more_loops(flexible):
595:def test_hq_fed_back_tensor_is_clean_latent_estimate():
611:def test_feedback_gradient_only_through_last_pass():
637:def test_feedback_no_grad_respected_and_return_passes():
670:def test_default_hidden_mode_matches_previous_algorithm(norm):
681:def test_default_model_bit_identical_to_upstream_head(tmp_path):
712:def test_strict_init_per_feedback_mode():
730:def test_lr_mult_group_contains_loop_embed(mode):
741:def test_loss_set_b_with_hq_feedback_runs():
754:def test_all_configs_parse_with_new_default():
795:def test_autocast_bf16_all_gradients_present(mode, norm, n_loops):
814:def test_autocast_gradients_match_fp32_direction(n_loops):
836:def test_loss_sets_under_autocast_train_feedback(loss_set, n_loops):
879:def test_autocast_gradients_with_torch_compile_cpu(tmp_path):
958:def test_set_c_each_term_trains_every_module(mode, norm, n_loops):
966:def test_gradient_call_is_self_contained(mode, norm, n_loops, pre):
995:def test_unlooped_control_set_c_matches_upstream_head(tmp_path):
1060:def test_set_c_isolated_terms_with_torch_compile_cpu(tmp_path):

exec
/bin/bash -lc "CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q tests/test_looped.py -k 'zero_fuse_equivalence or feedback_zero_init_equivalence or default_hidden_mode_matches_previous_algorithm or default_model_bit_identical_to_upstream_head or sampler_deterministic_uniform_and_isolated' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 52215ms:
............                                                             [100%]
12 passed, 122 deselected in 50.85s

exec
/bin/bash -lc "nl -ba tests/test_looped.py | sed -n '195,235p'; nl -ba tests/test_looped.py | sed -n '894,1075p'; nl -ba models/lightningdit.py | sed -n '522,616p'; nl -ba train_vosr_distill.py | sed -n '520,562p'; nl -ba train_vosr_distill.py | sed -n '906,942p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
   195	    a = vosr.sample_onestep(Rec(m1), lq, venc_fea=z, n_steps=2, n_loops=3, noise=noise)
   196	    b = vosr.sample_onestep(Rec(m1), lq, venc_fea=z, n_steps=2, n_loops=3, noise=noise.clone())
   197	    assert torch.equal(a, b) and calls == [3, 3, 3, 3]
   198	    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False})
   199	    vosr.args.weak_cond_strength_aelq_list = [0.05, 0.25]
   200	    c = vosr.sample_multistep_fm(tea, lq, venc_fea=z, n_steps=2, noise=noise)
   201	    d = vosr.sample_multistep_fm(tea, lq, venc_fea=z, n_steps=2, noise=noise)
   202	    assert torch.equal(c, d)
   203	
   204	
   205	# ---------------- losses ----------------
   206	
   207	def _vosr():
   208	    args = SimpleNamespace(cond_strength_aelq_list=[5, 1], weak_cond_strength_aelq=0.1,
   209	                           weak_cond_strength_aelq_list=[0.05, 0.25])
   210	    return VOSR(u_weight=1.0, time_dist=["uniform", 0, 1.0], cfg_ratio=0.1, cfg_scale=0.5, interp_type="lin",
   211	                accelerator=SimpleNamespace(device=torch.device("cpu")), args=args)
   212	
   213	
   214	class Recorder(nn.Module):
   215	    def __init__(self, m, log):
   216	        super().__init__()
   217	        self.m, self.log = m, log
   218	
   219	    def forward(self, *a, **k):
   220	        self.log.append(k.get("n_loops", "absent"))
   221	        return self.m(*a, **k)
   222	
   223	
   224	def _decoder_and_lpips():
   225	    dec = LightDecoder(block_out_channels=(32, 32), layers_per_block=1)
   226	    dec.eval().requires_grad_(False)
   227	    feat = nn.Conv2d(3, 8, 3, padding=1).requires_grad_(False)
   228	
   229	    def lpips_fn(a, b):  # differentiable stand-in for pyiqa lpips-vgg (inputs in [0, 1])
   230	        assert a.dtype == torch.float32 and b.dtype == torch.float32
   231	        return (feat(a) - feat(b)).abs().mean(dim=(1, 2, 3))
   232	    return dec, lpips_fn
   233	
   234	
   235	@pytest.mark.parametrize("loss_set", ["A", "B", "C"])
   894	# ---------------- FB-01 round 2: every gradient call self-contained (entry clear) ----------------
   895	
   896	PREFIX = ["x_embedder.proj.weight", "x_embedder.proj.bias", "t_embedder.mlp.0.weight", "t_embedder.mlp.2.weight",
   897	          "r_embedder.mlp.0.weight", "r_embedder.mlp.2.weight", "t_block.1.weight", "mlp_ca.fc1.weight", "mlp_ca.fc2.weight"]
   898	CORE = ["blocks.1.mlp.w12.weight", "blocks.0.attn.qkv.weight", "final_layer.linear.weight"]
   899	MODES = [("hidden", "none"), ("hidden", "rms"), ("hq", "none"), ("both", "none")]
   900	
   901	
   902	def _set_c_terms(m, n_loops, seed=0, tea_seed=1):
   903	    """Run set C through the real vosr.loss_set_c inside one bf16 autocast context; return the graph-
   904	    bearing terms: A (reconstruction), u (RCGM consistency), v (velocity) and the total."""
   905	    torch.manual_seed(tea_seed)
   906	    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
   907	    vosr = _vosr()
   908	    dec, lpips_fn = _decoder_and_lpips()
   909	    g = torch.Generator().manual_seed(seed)
   910	    lq, hq = torch.randn(2, 4, 8, 8, generator=g), torch.randn(2, 4, 8, 8, generator=g)
   911	    z, gt = [torch.randn(2, 16, 32, generator=g)], torch.rand(2, 3, 16, 16, generator=g) * 2 - 1
   912	    cap = {}
   913	    orig_a, orig_u = vosr.loss_recon_onestep, vosr._rcgm_consistency
   914	
   915	    def cap_a(*a, **k):
   916	        out = orig_a(*a, **k)
   917	        cap["A"] = out[0]
   918	        return out
   919	
   920	    def cap_u(*a, **k):
   921	        cap["u"] = orig_u(*a, **k)
   922	        return cap["u"]
   923	    vosr.loss_recon_onestep, vosr._rcgm_consistency = cap_a, cap_u
   924	    torch.manual_seed(seed)
   925	    with _bf16():
   926	        loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, lambda zl: dec(zl / 0.18215), lpips_fn, n_loops=n_loops,
   927	                                     lambda_recon=0.5)
   928	    loss_b = loss - 0.5 * cap["A"]
   929	    return {"A": cap["A"], "u": cap["u"], "v": loss_b - cap["u"], "total": loss}  # u_weight = 1
   930	
   931	
   932	def _grads(term, m, names):
   933	    params = [m.get_parameter(n) for n in names]
   934	    gs = torch.autograd.grad(term.float(), params, retain_graph=True, allow_unused=True)
   935	    return dict(zip(names, gs))
   936	
   937	
   938	def _missing(gd):
   939	    return sorted(n for n, g in gd.items() if g is None or g.abs().sum() == 0)
   940	
   941	
   942	def _set_c_isolated_missing(mode, norm, n_loops):
   943	    m = _looped(mode, norm)
   944	    names = PREFIX + CORE + [n for n, _ in m.named_parameters() if n.startswith(("loop_fuse.", "loop_embed."))]
   945	    terms = _set_c_terms(m, n_loops)
   946	    bad = {}
   947	    for term in ("A", "u", "v"):
   948	        # velocity call has r = t, so r_embedder(r) * (t - r) contributes exactly zero there
   949	        nm = [n for n in names if not (term == "v" and n.startswith("r_embedder"))]
   950	        miss = _missing(_grads(terms[term], m, nm))
   951	        if miss:
   952	            bad[term] = miss
   953	    return bad
   954	
   955	
   956	@pytest.mark.parametrize("mode,norm", MODES)
   957	@pytest.mark.parametrize("n_loops", [2, 3, 4])
   958	def test_set_c_each_term_trains_every_module(mode, norm, n_loops):
   959	    bad = _set_c_isolated_missing(mode, norm, n_loops)
   960	    assert not bad, bad
   961	
   962	
   963	@pytest.mark.parametrize("mode,norm", MODES)
   964	@pytest.mark.parametrize("n_loops", [1, 2, 3, 4])
   965	@pytest.mark.parametrize("pre", [None, 1, 3])
   966	def test_gradient_call_is_self_contained(mode, norm, n_loops, pre):
   967	    """A gradient call after arbitrary no-grad use of the model in the same autocast context gives the
   968	    same gradients as that call alone in a fresh context."""
   969	    m = _looped(mode, norm)
   970	    torch.manual_seed(3)
   971	    for n, p in m.named_parameters():
   972	        if n.startswith(("loop_fuse.", "loop_embed.")):
   973	            nn.init.normal_(p, std=0.02)
   974	    x, t, r, z = _inputs_t()
   975	    x2, t2, r2, z2 = _inputs_t(seed=9)
   976	    names = [n for n, _ in m.named_parameters()]
   977	
   978	    def run(pre_n):
   979	        with _bf16():
   980	            if pre_n is not None:
   981	                with torch.no_grad():
   982	                    m(x2, t2, r2, z2, n_loops=pre_n)
   983	                    m.forward_flexible(x2, t2, r2, z2, n_loops=1)
   984	            out = m(x, t, r, z, n_loops=n_loops)
   985	        return _grads(out.float().square().mean(), m, names)
   986	    alone, after = run(None), run(pre)
   987	    for n in names:
   988	        a, b = alone[n], after[n]
   989	        assert (a is None) == (b is None), n
   990	        if a is not None:
   991	            assert torch.equal(a, b), n
   992	    assert not _missing({n: alone[n] for n in PREFIX + CORE})
   993	
   994	
   995	def test_unlooped_control_set_c_matches_upstream_head(tmp_path):
   996	    """The un-looped control (no feedback module, so no cache clearing) gives the same set-C gradients as
   997	    the unmodified upstream LightningDiT, and its reconstruction term reaches every prefix module."""
   998	    import importlib
   999	    import shutil
  1000	    import subprocess
  1001	    import sys
  1002	    try:
  1003	        src = subprocess.run(["git", "show", "HEAD:models/lightningdit.py"], capture_output=True, text=True,
  1004	                             check=True).stdout
  1005	    except Exception:
  1006	        pytest.skip("git HEAD not available")
  1007	    pkg = tmp_path / "upstream_models_c"
  1008	    shutil.copytree("models", pkg)
  1009	    (pkg / "lightningdit.py").write_text(src)
  1010	    sys.path.insert(0, str(tmp_path))
  1011	    try:
  1012	        up = importlib.import_module("upstream_models_c.lightningdit")
  1013	    finally:
  1014	        sys.path.pop(0)
  1015	
  1016	    class NoLoops(nn.Module):  # upstream forward has no n_loops argument
  1017	        def __init__(self, m):
  1018	            super().__init__()
  1019	            self.m = m
  1020	
  1021	        def forward(self, *a, n_loops=1, **k):
  1022	            assert n_loops == 1
  1023	            return self.m(*a, **k)
  1024	
  1025	    m0, _ = _models()
  1026	    mu = up.LightningDiT(**KW)
  1027	    mu.load_state_dict(m0.state_dict(), strict=True)
  1028	    names = [n for n, _ in m0.named_parameters()]
  1029	    ours = _set_c_terms(m0, 1)
  1030	    theirs = _set_c_terms(NoLoops(mu), 1)
  1031	    for term in ("A", "u", "v", "total"):
  1032	        torch.testing.assert_close(ours[term].detach(), theirs[term].detach(), rtol=0, atol=0)
  1033	        go = _grads(ours[term], m0, names)
  1034	        gu = dict(zip(names, torch.autograd.grad(theirs[term].float(), [mu.get_parameter(n) for n in names],
  1035	                                                 retain_graph=True, allow_unused=True)))
  1036	        for n in names:
  1037	            assert (go[n] is None) == (gu[n] is None), (term, n)
  1038	            if go[n] is not None:
  1039	                assert torch.equal(go[n], gu[n]), (term, n)
  1040	    assert not _missing(_grads(ours["A"], m0, PREFIX + CORE))
  1041	
  1042	
  1043	_COMPILED_SET_C_PROBE = r'''
  1044	import sys, torch
  1045	sys.path[:0] = ["tests", "."]
  1046	import test_looped as T
  1047	torch.cuda.get_rng_state = lambda *a, **k: None   # as the _no_cuda_rng fixture (CPU only)
  1048	torch.cuda.set_rng_state = lambda *a, **k: None
  1049	bad = {}
  1050	for mode, norm in T.MODES:
  1051	    for n_loops in (2, 3, 4):
  1052	        b = T._set_c_isolated_missing(mode, norm, n_loops)
  1053	        if b:
  1054	            bad[(mode, norm, n_loops)] = b
  1055	print("BAD", bad)
  1056	sys.exit(1 if bad else 0)
  1057	'''
  1058	
  1059	
  1060	def test_set_c_isolated_terms_with_torch_compile_cpu(tmp_path):
  1061	    import os
  1062	    import shutil
  1063	    import subprocess
  1064	    import sys
  1065	    if shutil.which("g++") is None:
  1066	        pytest.skip("no C++ compiler for the inductor CPU backend")
  1067	    env = {k: v for k, v in os.environ.items() if k != "TORCHDYNAMO_DISABLE"}
  1068	    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
  1069	    p = subprocess.run([sys.executable, "-c", _COMPILED_SET_C_PROBE], env=env, capture_output=True, text=True,
  1070	                       timeout=2400)
  1071	    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
   522	    def forward(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
   523	        """
   524	        Forward pass of LightningDiT.
   525	        x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
   526	        t: (N,) tensor of diffusion timesteps
   527	        r: (N,) tensor of auxiliary timesteps (shortcut endpoint)
   528	        """
   529	
   530	        self._fresh_autocast_casts()
   531	        x_in = x
   532	        x = self.x_embedder(x)
   533	        t_raw = t                                                        # (N,) save raw timestep
   534	        t = self.t_embedder(t)                                          # (N, D)
   535	        r = self.r_embedder(r)*(t_raw-r).unsqueeze(-1) if self.r_embedder is not None else 0    # (N, D)
   536	        c = t + r                                                        # (N, D)
   537	
   538	        c0 = self.t_block(c)
   539	
   540	        if self.z_dims is not None:
   541	            z = z[0]
   542	            z = self.layer_norm(z)  
   543	            z = self.mlp_ca(z)  
   544	
   545	        return self._loop_blocks_and_head(x, c0, c, z, self.feat_rope, n_loops, return_passes, x_in, t_raw)
   546	
   547	    def _fresh_autocast_casts(self):
   548	        """Looped models only: a gradient call under autocast starts from an empty autocast cast cache.
   549	        Autocast caches the low-precision cast of a weight at its first use in the autocast context, also
   550	        under no_grad (earlier no-grad calls, e.g. RCGM rollouts, or earlier loop passes); reusing such a
   551	        graph-less cast in a gradient call would cut that weight out of backward. Values are unchanged."""
   552	        if ((self.loop_fuse is not None or self.loop_embed is not None)
   553	                and torch.is_grad_enabled() and _autocast_active()):
   554	            torch.clear_autocast_cache()
   555	
   556	    def _loop_state(self, h, eps=1e-6):
   557	        if self.loop_state_norm == 'rms':
   558	            hf = h.float()
   559	            return (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(h.dtype)
   560	        return h
   561	
   562	    def _feedback(self, h, u_prev, x_in, t_raw):
   563	        """Added to the anchor on pass k > 1, from pass k-1's hidden state h and head output u_prev."""
   564	        f = None
   565	        if self.loop_fuse is not None:
   566	            f = self.loop_fuse(self._loop_state(h))
   567	        if self.loop_embed is not None:
   568	            # Clean-latent estimate z_t - t * u_prev, z_t = noisy-latent half of the input cat([lq, z_t]).
   569	            # Deliberately t, not (t - r): it is always an estimate of the clean latent, also for calls with
   570	            # r > 0 or r = t; at the one-step point (t=1, r=0) it equals z_t - (t - r) * u.
   571	            z_t = x_in[:, -self.out_channels:]
   572	            z_hat = z_t - t_raw.reshape(-1, 1, 1, 1).to(z_t.dtype) * u_prev
   573	            e = self.loop_embed(z_hat)
   574	            f = e if f is None else f + e
   575	        return f
   576	
   577	    def _loop_blocks_and_head(self, x0, c0, c, z, feat_rope, n_loops=1, return_passes=False, x_in=None, t_raw=None):
   578	        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
   579	        anchor tokens x0 (pass k>1 input: x0 + feedback from pass k-1, see _feedback); head on the
   580	        last pass (and, without gradient, on earlier passes when the feedback or return_passes needs it).
   581	        Only the last pass carries gradient; an enclosing no_grad is respected."""
   582	        n_loops = int(n_loops)
   583	        if n_loops < 1:
   584	            raise ValueError(f"n_loops must be >= 1, got {n_loops}")
   585	        if n_loops > 1 and self.loop_fuse is None and self.loop_embed is None:
   586	            raise ValueError("n_loops > 1 requires a model built with loop_fuse=True")
   587	        use_checkpoint = self.use_checkpoint
   588	        grad_enabled = torch.is_grad_enabled()
   589	        hidden, outputs = [], []
   590	        h = u_prev = None
   591	        for k in range(n_loops):
   592	            last = (k == n_loops - 1)
   593	            # Non-last passes see detached inputs: numerically identical, and they then hit the same
   594	            # torch.compile graphs as other no-grad calls (requires_grad is part of the guards).
   595	            xa, ca, za = (x0, c0, z) if last else (x0.detach(), c0.detach(), _detach(z))
   596	            if last and k > 0 and grad_enabled and _autocast_active():
   597	                # Autocast caches the low-precision cast of a weight at its first use inside the autocast
   598	                # context, also under no_grad. Casts made in the earlier (no-grad) passes carry no graph;
   599	                # reusing them here would cut those weights out of backward. Re-cast for the last pass.
   600	                torch.clear_autocast_cache()
   601	            with torch.set_grad_enabled(grad_enabled and last):
   602	                x = xa if h is None else xa + self._feedback(h, u_prev, x_in, t_raw)
   603	                for block in self.blocks:
   604	                    if use_checkpoint:
   605	                        x = checkpoint(block, x, ca, za, feat_rope, use_reentrant=True)
   606	                    else:
   607	                        x = block(x, ca, za, feat_rope)
   608	                h = x
   609	                if last:
   610	                    x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
   611	                    out = self.unpatchify(x)                  # (N, out_channels, H, W)
   612	                elif self.loop_embed is not None or return_passes:
   613	                    with torch.no_grad():
   614	                        u_prev = self.unpatchify(self.final_layer(h, c.detach())).detach()
   615	                if return_passes:
   616	                    hidden.append(h.detach())
   520	            os.makedirs(args.output_dir, exist_ok=True)
   521	    
   522	    base_channel = 4 if args.ae_type == 'sd2' else 16
   523	
   524	    # Teacher: multi-step flow matching, same architecture as student, no auxiliary_time_cond
   525	    model_tea = None if args.loss_set == 'A' else LightningDiT(
   526	        input_size=args.resolution // 8,
   527	        patch_size=args.patch_size,
   528	        in_channels=2*base_channel,
   529	        out_channels=base_channel,
   530	        hidden_size=args.dim,
   531	        depth=args.depth,
   532	        num_heads=args.num_heads,
   533	        mlp_ratio=args.mlp_ratio,
   534	        z_dims=args.enc_dim,
   535	        encdim_ratio=args.encdim_ratio,
   536	        auxiliary_time_cond=False,
   537	        use_qknorm=args.use_qknorm,
   538	        use_swiglu=args.use_swiglu,
   539	        use_rope=args.use_rope,
   540	        use_rmsnorm=args.use_rmsnorm,
   541	        wo_shift=args.wo_shift,
   542	        num_fused_layers=len(args.layer_dinov2b_list), 
   543	    )
   544	
   545	    tea_ckpt_path = getattr(args, 'teacher_ckpt', None)
   546	    if tea_ckpt_path is not None and model_tea is not None:
   547	        from safetensors.torch import load_file as _load_file
   548	        if tea_ckpt_path.endswith(".safetensors"):
   549	            tea_state_dict = _load_file(tea_ckpt_path)
   550	        else:
   551	            tea_state_dict = torch.load(tea_ckpt_path, map_location="cpu")
   552	        load_model_weights_with_interpolation(accelerator, model_tea, tea_state_dict, model_name="Teacher Model")
   553	        if accelerator.is_main_process:
   554	            print(f'=======> Loaded teacher weights from {tea_ckpt_path}')
   555	    
   556	    if model_tea is not None:
   557	        model_tea = model_tea.to(accelerator.device)
   558	        model_tea.eval()
   559	        requires_grad(model_tea, False)
   560	
   561	    if accelerator.is_main_process and model_tea is not None:
   562	        tea_total_params = sum(p.numel() for p in model_tea.parameters())
   906	            with accelerator.accumulate(model):
   907	                if global_step >= args.max_train_steps:
   908	                    break
   909	                    
   910	                hq_pix = hq  # ground-truth pixels in [-1, 1] (loss sets A/C)
   911	                n_loops = sample_n_loops(args.seed or 0, global_step, args.loop_max_depth) if args.loop else 1
   912	                with torch.no_grad():
   913	                    combined = torch.cat([lq, hq], dim=0)
   914	                    if args.ae_type == 'qwen':
   915	                        combined_latent = (unwrapped_model_ae.encode(combined).latent_dist.sample() - latents_mean) * latents_std
   916	                    elif args.ae_type == 'sd2':
   917	                        combined_latent = unwrapped_model_ae.encode(combined.to(unwrapped_model_ae.dtype)).latent_dist.sample() * unwrapped_model_ae.config.scaling_factor
   918	                    lq, hq = combined_latent.chunk(2, dim=0)
   919	                
   920	                terms = {}
   921	                with accelerator.autocast():
   922	                    if args.loss_set == 'A':
   923	                        loss, terms = vosr.loss_recon_onestep(model, lq, z, hq_pix, decode_fn, lpips_loss_fn, n_loops=n_loops)
   924	                        loss_backward = loss
   925	                    elif args.loss_set == 'C':
   926	                        assert args.distill_type == 'rcgm'
   927	                        loss, loss_backward, terms = vosr.loss_set_c(model, lq, hq, z, model_tea, hq_pix, decode_fn, lpips_loss_fn,
   928	                                                                     n_loops=n_loops, lambda_recon=args.lambda_recon)
   929	                    elif args.distill_type == 'shortcut':
   930	                        assert not args.loop, "looping is implemented for the rcgm loss only"
   931	                        loss, loss_backward = vosr.loss_fm_distill_shortcut_improved(model, lq, hq, z, model_tea=model_tea)
   932	                    elif args.distill_type == 'rcgm':
   933	                        loss, loss_backward, terms = vosr.loss_fm_distill_rcgm_improved(model, lq, hq, z, model_tea=model_tea,
   934	                                                                                         n_loops=n_loops, return_terms=True)
   935	                    else:
   936	                        raise ValueError(f"Invalid distill type: {args.distill_type}")
   937	                if args.step_log:
   938	                    step_terms.append({"loss": loss.detach(), **terms})
   939	
   940	                # Backward and optimize
   941	                accelerator.backward(loss_backward)
   942	                

codex
## FB-01 — RESOLVED

The required entry clear is correctly placed before every parametrized prefix operation in `forward`: [models/lightningdit.py:530](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:530), and before the prefix in `forward_flexible`: [models/lightningdit.py:671](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:671).

The helper restricts clearing to looped, grad-enabled autocast calls at [models/lightningdit.py:552](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:552), with the actual `torch.clear_autocast_cache()` at [models/lightningdit.py:554](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:554). The pre-final clear remains at [models/lightningdit.py:596](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:596).

This closes both exposure windows:

- Prefix modules run after the entry clear at [models/lightningdit.py:532](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:532)–543, so their casts are graph-bearing.
- Non-final block, feedback, and head casts are removed before the final pass.
- Clearing does not invalidate the graphs for `x0`, `c0`, `c`, or DINO tokens. The final pass explicitly consumes the original undetached tensors at [models/lightningdit.py:595](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:595), and the head consumes the original `c` at [models/lightningdit.py:610](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:610).

Validation performed:

- Focused CPU bf16 eager suite: `61 passed`.
- CPU-Inductor probes: `2 passed`.
- Independent all-parameter probe: every parametrized student tensor received a nonzero isolated A/u/v gradient in all four mode/norm combinations; only `r_embedder` was exempted for v.
- Negative control disabling only `_fresh_autocast_casts`: the isolated A term again lost every cached prefix cast, including `x_embedder`, both time embedders, `t_block`, and `mlp_ca`.
- Single-rank DDP, real set-C order, two accumulated microbatches: `DDP_ACCUM_MISSING []`.

CUDA was unavailable on this host.

## Control

The un-looped argument is correct for the configured project call orders.

Without feedback modules, the entry condition is false, while `n_loops > 1` is rejected at [models/lightningdit.py:585](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:585). Training therefore uses depth 1 for controls at [train_vosr_distill.py:911](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:911).

For sets B/C, the teacher is separately constructed and frozen at [train_vosr_distill.py:525](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:525) and [train_vosr_distill.py:556](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:556). Consequently, the first un-looped student use is gradient-bearing; the no-grad RCGM rollouts occur only after v and u. Set A likewise starts with its gradient-bearing reconstruction call. Gradient accumulation enters a new autocast context per microbatch at [train_vosr_distill.py:921](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:921) and exits before backward.

The upstream-control test compares every isolated set-C term and per-parameter gradient bit-for-bit at [tests/test_looped.py:995](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:995); it passed. The separate default-forward upstream identity checks also passed.

## Regressions

None found.

- Value/default-path, zero-initialization, upstream identity, and RNG-focused checks: `12 passed`.
- No-grad inference never executes the new clear.
- Clearing changes cast ownership, not numeric values or RNG state.
- It does not clear Dynamo/Inductor caches; the compiled probes completed without failure.
- At depth 1, set C can retain up to two additional bf16 model-cast copies because v/u/A no longer share one cache—roughly 2 GB for a 0.5B-parameter model. At depths 2–4, the retained full-stack casts already existed because of the pre-final clears; the new persistent increment is mainly prefix casts. This is not a credible failure risk against the previously measured 48 GB run headroom, though it remains worth observing in the first full GPU run.

## Tests

The added tests are meaningful and correctly constructed.

- Real set-C A/u/v terms are captured and isolated at [tests/test_looped.py:915](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:915) and [tests/test_looped.py:928](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:928).
- The isolation matrix covers depths 2–4 and all feedback modes at [tests/test_looped.py:956](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:956).
- The self-contained-call test compares every named parameter bit-for-bit after prior standard and flexible no-grad calls, across depths 1–4, at [tests/test_looped.py:963](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:963).
- The CPU-Inductor set-C subprocess genuinely enables compilation at [tests/test_looped.py:1067](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:1067).

The rewritten GPU script is correct on reading: it uses the released-size student, real frozen teacher, light decoder and LPIPS-VGG; isolates the real A/B/C terms; covers all modes and depths 2–4; and includes every feedback weight and bias. It could not be executed here because CUDA was unavailable.

## New issues

None.

G2F-R3-VERDICT-D4M6: PASS
tokens used
109,073
## FB-01 — RESOLVED

The required entry clear is correctly placed before every parametrized prefix operation in `forward`: [models/lightningdit.py:530](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:530), and before the prefix in `forward_flexible`: [models/lightningdit.py:671](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:671).

The helper restricts clearing to looped, grad-enabled autocast calls at [models/lightningdit.py:552](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:552), with the actual `torch.clear_autocast_cache()` at [models/lightningdit.py:554](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:554). The pre-final clear remains at [models/lightningdit.py:596](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:596).

This closes both exposure windows:

- Prefix modules run after the entry clear at [models/lightningdit.py:532](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:532)–543, so their casts are graph-bearing.
- Non-final block, feedback, and head casts are removed before the final pass.
- Clearing does not invalidate the graphs for `x0`, `c0`, `c`, or DINO tokens. The final pass explicitly consumes the original undetached tensors at [models/lightningdit.py:595](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:595), and the head consumes the original `c` at [models/lightningdit.py:610](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:610).

Validation performed:

- Focused CPU bf16 eager suite: `61 passed`.
- CPU-Inductor probes: `2 passed`.
- Independent all-parameter probe: every parametrized student tensor received a nonzero isolated A/u/v gradient in all four mode/norm combinations; only `r_embedder` was exempted for v.
- Negative control disabling only `_fresh_autocast_casts`: the isolated A term again lost every cached prefix cast, including `x_embedder`, both time embedders, `t_block`, and `mlp_ca`.
- Single-rank DDP, real set-C order, two accumulated microbatches: `DDP_ACCUM_MISSING []`.

CUDA was unavailable on this host.

## Control

The un-looped argument is correct for the configured project call orders.

Without feedback modules, the entry condition is false, while `n_loops > 1` is rejected at [models/lightningdit.py:585](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:585). Training therefore uses depth 1 for controls at [train_vosr_distill.py:911](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:911).

For sets B/C, the teacher is separately constructed and frozen at [train_vosr_distill.py:525](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:525) and [train_vosr_distill.py:556](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:556). Consequently, the first un-looped student use is gradient-bearing; the no-grad RCGM rollouts occur only after v and u. Set A likewise starts with its gradient-bearing reconstruction call. Gradient accumulation enters a new autocast context per microbatch at [train_vosr_distill.py:921](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:921) and exits before backward.

The upstream-control test compares every isolated set-C term and per-parameter gradient bit-for-bit at [tests/test_looped.py:995](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:995); it passed. The separate default-forward upstream identity checks also passed.

## Regressions

None found.

- Value/default-path, zero-initialization, upstream identity, and RNG-focused checks: `12 passed`.
- No-grad inference never executes the new clear.
- Clearing changes cast ownership, not numeric values or RNG state.
- It does not clear Dynamo/Inductor caches; the compiled probes completed without failure.
- At depth 1, set C can retain up to two additional bf16 model-cast copies because v/u/A no longer share one cache—roughly 2 GB for a 0.5B-parameter model. At depths 2–4, the retained full-stack casts already existed because of the pre-final clears; the new persistent increment is mainly prefix casts. This is not a credible failure risk against the previously measured 48 GB run headroom, though it remains worth observing in the first full GPU run.

## Tests

The added tests are meaningful and correctly constructed.

- Real set-C A/u/v terms are captured and isolated at [tests/test_looped.py:915](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:915) and [tests/test_looped.py:928](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:928).
- The isolation matrix covers depths 2–4 and all feedback modes at [tests/test_looped.py:956](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:956).
- The self-contained-call test compares every named parameter bit-for-bit after prior standard and flexible no-grad calls, across depths 1–4, at [tests/test_looped.py:963](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:963).
- The CPU-Inductor set-C subprocess genuinely enables compilation at [tests/test_looped.py:1067](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:1067).

The rewritten GPU script is correct on reading: it uses the released-size student, real frozen teacher, light decoder and LPIPS-VGG; isolates the real A/B/C terms; covers all modes and depths 2–4; and includes every feedback weight and bias. It could not be executed here because CUDA was unavailable.

## New issues

None.

G2F-R3-VERDICT-D4M6: PASS
