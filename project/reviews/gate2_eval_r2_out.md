OpenAI Codex v0.175.0
--------
workdir: /mnt/sde/hyunbin/LoopedVOSR
model: gpt-5.6-sol
provider: openai
approval: on-request
sandbox: read-only
reasoning effort: xhigh
reasoning summaries: none
session id: 01a264dc-ebb9-7080-b1fe-6ddca28ac892
--------
user
You are the independent, adversarial code reviewer for the EVALUATION side of the "Looped VOSR" experiment, round 2 (confirmation of fixes). You reviewed this code in round 1; the author (a different model family) has responded to your six findings. Verify the fixes against the code on disk. Do not take the author's word for anything.

Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (upstream = HEAD 516f292, nothing committed on top). Scope (new files): `eval_looped.py`, `looped_eval/*.py`, `stage0/*.py`, `tests/test_eval_core.py`. Specification: /mnt/sde/hyunbin/LoopedVOSR/plan.md sections 5.3, 6, 7, 11 (11.4 evaluation rules, 11.7 locked settings). Your round-1 report: /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md (final answer near the end of the file).

Author's response to round 1:
- EV-01 (unit aliasing across checkpoints): (a) default tag for run directories is now `<run name>_step<N>_<weights>`, the run name being the parent of the directory that holds args.json; (b) every summary carries a manifest (weights path and SHA-256, args.json path and SHA-256, dataset name and a hash of scale plus the [stem, lq, hq] pair list, n_images, scale, limit, seed, n_steps, n_loops, colour fix, metric list, effective diagnostics, the noise formula; batch size recorded but not compared); before skipping a finished unit the manifests are compared and any mismatch exits naming the differing keys, with nothing skipped or overwritten; (c) a finished unit without a manifest exits as "legacy (no manifest)" unless `--accept_legacy` is passed; `--diagnostics` requested on a finished unit that has none is a manifest mismatch.
- EV-02 (defaults contradicted the locked protocol): `eval_looped.py` defaults are now `--color_fix adain` and `--seeds 0 1 2`; `stage0/common.py` defaults to adain; `crosscheck_upstream.py` requires `--color_fix` explicitly.
- EV-03 (teacher-gap guidance): PARTLY REBUTTED by the project lead. The student was distilled toward the teacher target at omega = 0.5 (the student config's `cfg_scale`, used by `_teacher_target` in vosr.py) with weak-condition strength 0.1 (`_prepare_cfg_conditions_distill` uses `args.weak_cond_strength_aelq`), so that is the teacher whose gap measures the distillation loss's headroom; the released teacher's own default of 2.0 is not what the student was trained to match. Therefore `--cfg_scale` keeps the default 0.5; `--weak_strength` now defaults to the student's 0.1 (implemented by setting the teacher's `weak_cond_strength_aelq_list` to [w, w] because the sampler uses the list mean); the docstring states the reasoning and the remaining difference (the distillation target's conditional branch sees a lightly noised LQ latent, the sampler's sees the clean one); the output JSON records the guidance scale and effective weak strength; the output file name includes both so sensitivity runs at 2.0 or -0.5 do not overwrite each other. Judge whether this reasoning is consistent with vosr.py and whether the implementation does what it says; if you still think 2.0 must be the default, say exactly why with code evidence.
- EV-04 (NIQE/MANIQA seed): `--nr_extra_seed` defaults to the first of `--seeds`; an explicit value not in `--seeds` is a parser error; -1 disables.
- EV-05 (cross-check could not fail): `crosscheck_upstream.py` errors on an empty folder and exits non-zero unless every image has max|diff| == 0.
- EV-06 (non-finite values): every metric and diagnostic value is checked finite before a row is recorded (a non-finite value raises and writes neither rows nor summary); all JSON is written with `allow_nan=False`; `assert_equivalence.py` uses a max-abs-diff helper that returns inf for non-finite tensors and requires n > 0.

Your tasks:
1. For each of EV-01..EV-06: is the fix present, correct and complete? Quote file:line. Mark each RESOLVED, PARTIAL (say what remains) or NOT RESOLVED. For EV-03, judge the rebuttal on its merits.
2. Regressions: did any fix change the pixels or metric values the evaluator produces for the same inputs, break resume for legitimately finished units, or make the manifest comparison fail spuriously (e.g. on absolute-vs-relative paths, symlinked checkpoint paths, mtime changes, key ordering, float formatting)? Can the manifest check be bypassed silently?
3. Anything NEW and material (BLOCKER/MAJOR only; no new minors, no style).

Format: one block per finding id with status and evidence; then "Regressions" and "New issues" (say "none" if none). Finish with a final line that begins with the token `G2E-R2-VERDICT-H3N7:` followed by a space and exactly one word, PASS or FINDINGS. PASS means every round-1 item is RESOLVED (EV-03 either resolved or the rebuttal accepted) and there are no new BLOCKER/MAJOR issues.

warning: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.
codex
I’ll verify each claim directly against the scoped files and the specified plan sections, then run focused, non-mutating checks where feasible. I’ll also trace the EV-03 teacher/student guidance paths in `vosr.py` rather than relying on the response summary.
exec
/bin/bash -lc 'pwd && git status --short && git rev-parse HEAD && rg --files eval_looped.py looped_eval stage0 tests | sort' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
/mnt/sde/hyunbin/LoopedVOSR/VOSR
 A configs/looped/A_c1.yml
 A configs/looped/A_loop.yml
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
 A tests/gpu_zero_fuse_equiv.py
 A tests/test_eval_core.py
 A tests/test_looped.py
 A tools/make_satext_list.py
 M train_vosr_distill.py
 M vosr.py
?? configs/looped/A_loop_rms.yml
516f292b99cf23c76fdc33351e86dc4f97711fe8
eval_looped.py
looped_eval/__init__.py
looped_eval/data.py
looped_eval/metrics.py
looped_eval/noise.py
looped_eval/pipeline.py
looped_eval/summarize.py
stage0/assert_equivalence.py
stage0/block_probe.py
stage0/common.py
stage0/crosscheck_upstream.py
stage0/repeat_skip.py
stage0/repro_variants.py
stage0/teacher_gap.py
tests/gpu_zero_fuse_equiv.py
tests/test_eval_core.py
tests/test_looped.py

exec
/bin/bash -lc "rg -n '"'^#{1,4} (5'"\\.3|6\\b|7\\b|11\\b|11\\.4|11\\.7)|"'^##? 5'"\\.3|"'^##? 6 |''^##? 7 |''^##? 11'"' plan.md && nl -ba reviews/gate2_eval_r1_out.md | tail -n 240" in /mnt/sde/hyunbin/LoopedVOSR
 succeeded in 0ms:
113:### 5.3 Noise and determinism
145:## 6. Stages
166:## 7. Evaluation
203:## 11. Decisions and verification, 2026-12-11
207:### 11.1 User decisions
215:### 11.2 Section 9, checked against VOSR commit `516f292` (2026-09-08)
227:### 11.3 Corrections to section 5
235:### 11.4 Evaluation rules fixed before any run [mine]
245:### 11.5 Coordination with the lipforcing session (agreed 2026-12-11 18:30 KST)
255:### 11.6 Plan sanity review (Codex, round 1 of at most 2, 2026-12-11)
262:### 11.7 Stage 0 item 1: reproduction and locked evaluation settings (2026-12-11)
280:### 11.8 Memory and speed on 48 GB cards (measured 2026-12-11)
286:### 11.9 Code review log (Codex `gpt-5.6-sol`, xhigh)
  7691	         RCGM_N = getattr(self.args, 'rcgm_n_steps', 2)
  7692	@@ -263,22 +269,53 @@ class VOSR(nn.Module):
  7693	         v = self._teacher_target(model, model_tea, t, t_, lq_noised, lq_weak, z_t, z_noised, z_weak, z_mixed, v_target)
  7694	 
  7695	         rng_state = torch.cuda.get_rng_state()
  7696	-        v_current = model(inp_mixed, t=t, r=t, z=z_mixed)
  7697	+        v_current = model(inp_mixed, t=t, r=t, z=z_mixed, n_loops=n_loops)
  7698	         v_loss = ((v_current - v) ** 2).mean()
  7699	 
  7700	-        u_loss = self._rcgm_consistency(model, rng_state, inp_mixed, lq_mixed, z_t, z_mixed, t, r, t_, r_, v, DELTA_T, RCGM_N)
  7701	+        u_loss = self._rcgm_consistency(model, rng_state, inp_mixed, lq_mixed, z_t, z_mixed, t, r, t_, r_, v, DELTA_T, RCGM_N, n_loops=n_loops)
  7702	 
  7703	         loss = v_loss + self.u_weight * u_loss
  7704	+        if return_terms:
  7705	+            return loss, loss, {"v_loss": v_loss.detach(), "u_loss": u_loss.detach()}
  7706	         return loss, loss
  7707	 
  7708	+    def loss_recon_onestep(self, model, lq, z, gt_pix, decode_fn, lpips_fn, n_loops=1, lpips_weight=2.0):
  7709	+        """Loss set A: one-step sample at (t=1, r=0) from the clean LQ latent and full DINOv2
  7710	+        features (as at inference), decoded by the frozen decoder; pixel MSE + lpips_weight * LPIPS.
  7711	+        decode_fn: latent (model scale) -> pixels in [-1, 1]; gt_pix in [-1, 1];
  7712	+        lpips_fn takes two images in [0, 1]."""
  7713	+        B, device = lq.size(0), lq.device
  7714	+        eps = torch.randn_like(lq)
  7715	+        t = torch.ones(B, device=device)
  7716	+        r = torch.zeros(B, device=device)
  7717	+        u = model(torch.cat([lq, eps], dim=1), t=t, r=r, z=z, n_loops=n_loops)
  7718	+        z_hat = eps - u                                   # = sample_onestep with n_steps=1
  7719	+        with torch.autocast(device_type=device.type, enabled=False):
  7720	+            pred = decode_fn(z_hat.float())               # [-1, 1], not clamped (keeps gradient)
  7721	+            gt = gt_pix.float()
  7722	+            mse = ((pred - gt) ** 2).mean()
  7723	+            lp = lpips_fn(((pred + 1) / 2).clamp(0, 1), ((gt + 1) / 2).clamp(0, 1)).mean()
  7724	+        loss = mse + lpips_weight * lp
  7725	+        return loss, {"recon_mse": mse.detach(), "recon_lpips": lp.detach()}
  7726	+
  7727	+    def loss_set_c(self, model, lq, hq, z, model_tea, gt_pix, decode_fn, lpips_fn, n_loops=1, lambda_recon=0.5):
  7728	+        """Loss set C: released RCGM distillation loss (set B) + lambda_recon * set A, the A term
  7729	+        from one extra student call at (1, 0) with the same n_loops."""
  7730	+        loss_b, _, terms = self.loss_fm_distill_rcgm_improved(model, lq, hq, z, model_tea=model_tea, n_loops=n_loops, return_terms=True)
  7731	+        loss_a, terms_a = self.loss_recon_onestep(model, lq, z, gt_pix, decode_fn, lpips_fn, n_loops=n_loops)
  7732	+        loss = loss_b + lambda_recon * loss_a
  7733	+        terms.update(terms_a)
  7734	+        terms.update({"loss_b": loss_b.detach(), "loss_a": loss_a.detach()})
  7735	+        return loss, loss, terms
  7736	+
  7737	     
  7738	 
  7739	     # ──────────────────── Sampling ──────────────────── #
  7740	 
  7741	     @torch.no_grad()
  7742	-    def sample_onestep(self, model, lq, venc_fea=None, n_steps: int = 8, schedule: str = "linear"):
  7743	+    def sample_onestep(self, model, lq, venc_fea=None, n_steps: int = 8, schedule: str = "linear", n_loops: int = 1, noise=None):
  7744	         B, device = lq.size(0), lq.device
  7745	-        z = torch.randn_like(lq)
  7746	+        z = torch.randn_like(lq) if noise is None else noise.to(device=lq.device, dtype=lq.dtype)
  7747	 
  7748	         if schedule == "linear":
  7749	             t_seq = torch.linspace(1., 0., n_steps + 1, device=device)
  7750	@@ -290,7 +327,7 @@ class VOSR(nn.Module):
  7751	         for i in range(n_steps):
  7752	             t_cur, t_next = t_seq[i], t_seq[i + 1]
  7753	             inp = torch.cat([lq, z], dim=1)
  7754	-            u = model(inp, t_cur.repeat(B), t_next.repeat(B), venc_fea)
  7755	+            u = model(inp, t_cur.repeat(B), t_next.repeat(B), venc_fea, n_loops=n_loops)
  7756	             z = z - (t_cur - t_next) * u
  7757	 
  7758	         return z
  7759	@@ -298,10 +335,10 @@ class VOSR(nn.Module):
  7760	     
  7761	 
  7762	     @torch.no_grad()
  7763	-    def sample_multistep_fm(self, model, lq, venc_fea=None, n_steps: int = 25, schedule: str = "linear"):
  7764	+    def sample_multistep_fm(self, model, lq, venc_fea=None, n_steps: int = 25, schedule: str = "linear", noise=None):
  7765	         B, device = lq.size(0), lq.device
  7766	 
  7767	-        eps = torch.randn_like(lq)
  7768	+        eps = torch.randn_like(lq) if noise is None else noise.to(device=lq.device, dtype=lq.dtype)
  7769	 
  7770	         # CFG condition preparation (cfg_ratio > 0 always)
  7771	         weak_cond_strength_aelq = (self.args.weak_cond_strength_aelq_list[0] + self.args.weak_cond_strength_aelq_list[1]) / 2.
  7772	
  7773	exec
  7774	/bin/bash -lc "TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python - <<'PY'
  7775	import numpy as np
  7776	from looped_eval.pipeline import TORCH_CACHE
  7777	from looped_eval.metrics import Metrics
  7778	for name in ['niqe']:
  7779	 m=Metrics([name], 'cpu')
  7780	 for v in [0, 128, 255]:
  7781	  a=np.full((512,512,3),v,np.uint8)
  7782	  try: print(name,v,m([a],[a],[name]))
  7783	  except Exception as e: print(name,v,type(e).__name__,e)
  7784	PY" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
  7785	 succeeded in 24277ms:
  7786	/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/pyiqa/matlab_utils/functions.py:173: UserWarning: cov(): degrees of freedom is <= 0. Correction should be strictly less than the number of observations. (Triggered internally at ../aten/src/ATen/native/Correlation.cpp:116.)
  7787	  return torch.cov(tensor, correction=correction)
  7788	niqe 0 _LinAlgError linalg.svd: (Batch element 0): The algorithm failed to converge because the input matrix contained non-finite values.
  7789	niqe 128 _LinAlgError linalg.svd: (Batch element 0): The algorithm failed to converge because the input matrix contained non-finite values.
  7790	niqe 255 _LinAlgError linalg.svd: (Batch element 0): The algorithm failed to converge because the input matrix contained non-finite values.
  7791	
  7792	codex
  7793	## Findings
  7794	
  7795	### EV-01 — BLOCKER: completed units can alias a different checkpoint
  7796	
  7797	**Evidence:** [`eval_looped.py:27`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:27) identifies a unit only by seed, steps, loops, colour fix and limit. [`eval_looped.py:38`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:38) considers any existing summary finished, and [`eval_looped.py:160`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:160) skips it before loading the checkpoint or validating its metadata. Checkpoint tags come only from the directory basename or unrestricted `--tag` override at [`looped_eval/pipeline.py:60`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/pipeline.py:60) and [`eval_looped.py:149`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:149).
  7798	
  7799	**Failure scenario:** evaluate `/runs/a/experiment` step 500, then `/runs/b/experiment` step 500 into the same output directory. Both default to `experiment_step500_ema`; the second model is silently skipped and the first model’s metrics are attributed to it. Reusing a manual tag has the same effect. Likewise, rerunning an existing unit with `--diagnostics` skips it and produces no diagnostics because that flag is absent from the identity.
  7800	
  7801	**Smallest fix:** store a unit manifest containing at least the checkpoint SHA-256, `args.json` hash, canonical pair-list fingerprint and all output-affecting options. Before skipping, compare the manifest and refuse or rerun on any mismatch. Include diagnostics, batch size and save-image requirements where they alter requested output or cost reporting.
  7802	
  7803	### EV-02 — BLOCKER: CLI defaults violate the locked evaluation protocol
  7804	
  7805	**Evidence:** [`eval_looped.py:53`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:53) defaults to only seed 0, despite the required three-seed evaluation. [`eval_looped.py:56`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:56) defaults to wavelet, although section 11.7 locks AdaIN. Stage-0 diagnostics inherit the same stale wavelet default from [`stage0/common.py:29`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/common.py:29).
  7806	
  7807	**Failure scenario:** a normal invocation that relies on defaults produces wavelet-based numbers and only one seed. Its metrics are incompatible with the locked table, and the seed standard deviation required by the decision rule cannot be computed. The existing block-probe result was in fact produced with wavelet.
  7808	
  7809	**Smallest fix:** default to AdaIN and three seeds such as `0 1 2`. Alternatively, require these arguments explicitly and reject fewer than three distinct seeds outside a clearly designated stage-0 reproduction mode. Change the stage-0 diagnostic default to AdaIN while leaving the dedicated upstream cross-check explicitly wavelet-capable.
  7810	
  7811	### EV-03 — BLOCKER: teacher-gap evaluation uses the wrong guidance by default
  7812	
  7813	**Evidence:** the script explicitly acknowledges that released inference and the checkpoint use `cfg_scale=2.0` at [`stage0/teacher_gap.py:6`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:6), but hard-codes `default=0.5` at [`stage0/teacher_gap.py:33`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:33) and passes it into the sampler at [`stage0/teacher_gap.py:44`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:44). It also applies that single value to RealSR, whose published benchmark preset is `-0.5`, not `0.5`.
  7814	
  7815	**Failure scenario:** running the documented command compares the student against a different teacher sampling configuration from both the released default and the RealSR benchmark preset. The resulting “teacher headroom” can therefore support the wrong stage-0 conclusion.
  7816	
  7817	**Smallest fix:** make the CLI default `None` and use `targs.cfg_scale`—2.0 for the released teacher—unless explicitly overridden. If benchmark presets are desired instead, select them per dataset and record that protocol clearly.
  7818	
  7819	### EV-04 — MAJOR: NIQE and MANIQA are tied to seed value 0, not the first requested seed
  7820	
  7821	**Evidence:** [`eval_looped.py:61`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:61) defaults `nr_extra_seed` to numeric seed 0, while [`eval_looped.py:71`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:71) includes NIQE/MANIQA only when the current seed equals it.
  7822	
  7823	**Failure scenario:** `--seeds 17 18 19` silently computes neither NIQE nor MANIQA, although the protocol requires them on one seed. All three summaries simply omit the metrics.
  7824	
  7825	**Smallest fix:** have the default select `a.seeds[0]`; validate that any explicit nonnegative selection is present in `--seeds`. Retain `-1` only as an explicit disable option.
  7826	
  7827	### EV-05 — MAJOR: the upstream pixel cross-check never fails
  7828	
  7829	**Evidence:** [`stage0/crosscheck_upstream.py:36`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/crosscheck_upstream.py:36) permits an empty input list, and [`stage0/crosscheck_upstream.py:51`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/crosscheck_upstream.py:51) merely prints differences. The script reaches the end at [`stage0/crosscheck_upstream.py:57`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/crosscheck_upstream.py:57) with exit status zero regardless of the differences.
  7830	
  7831	**Failure scenario:** every compared output can differ by 255, or the LQ directory can be empty, and automation still records a successful command. This makes the claimed pixel-equivalence gate dependent on manually noticing stdout.
  7832	
  7833	**Smallest fix:** require at least one input, aggregate maximum/mean differences, write a result artifact and exit nonzero unless the required tolerance—zero for the claimed pixel-identical check—is met.
  7834	
  7835	### EV-06 — MAJOR: non-finite results can become successful done markers or equivalence passes
  7836	
  7837	**Evidence:** [`looped_eval/metrics.py:67`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/metrics.py:67) checks only the number of metric outputs, then converts them to floats without a finiteness check. [`eval_looped.py:42`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:42) averages them unconditionally, and [`eval_looped.py:141`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:141) writes that summary as the done marker. Python’s JSON encoder permits `NaN` by default. Separately, [`stage0/assert_equivalence.py:51`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:51) updates errors with `max(old, float(diff))`; if `diff` is NaN, Python retains `old`, potentially zero, and [`stage0/assert_equivalence.py:56`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:56) reports PASS.
  7838	
  7839	**Failure scenario:** a metric emits NaN after numerical instability; the unit receives a summary containing NaN and is skipped forever on rerun. A loop-path regression producing NaNs can similarly be reported as zero error by the equivalence script.
  7840	
  7841	**Smallest fix:** reject non-finite metric and diagnostic values before recording rows, use `json.dumps(..., allow_nan=False)`, and explicitly require finite tensors in equivalence checks before computing maximum errors.
  7842	
  7843	## Verified correct
  7844	
  7845	- LQ/HQ pairing is by exact stem, rejects missing or duplicate pairs, sorts deterministically, and the six configured datasets have the expected counts and dimensions.
  7846	- Per-image CPU noise is independent of batch grouping and processing order for the intended dataset sizes; `--limit` preserves the full-list indices.
  7847	- Preprocessing, posterior-mode VAE scaling, DINOv2 features, light-decoder decoding, uint8 truncation and post-quantization colour fixing match the released non-tiled path.
  7848	- AdaIN uses the bicubic-upscaled LQ image as its source, and metrics consume the final colour-fixed uint8 image.
  7849	- The evaluator uses strict model loading, infers `loop_fuse` from weight keys, propagates `loop_state_norm`, and refuses multiple loops for plain weights.
  7850	- `n_steps` and `n_loops` reach every sampling step; the diagnostics mirror applies loops at every step and retains the same final output computation.
  7851	- PSNR/SSIM Y use pyiqa’s BT.601 YCbCr setting; RGB and YIQ variants are also recorded. LPIPS is the AlexNet default.
  7852	- Metric networks themselves are placed in evaluation mode. Per-image rows make the final partial batch correctly weighted.
  7853	- JSONL is written before the summary, so a crash before the summary does not masquerade as completion.
  7854	- Block-probe latent formula is `noise - u`; its block indexing and final-head comparison are correct.
  7855	- Repeat/skip orders correctly implement the inclusive 8–19 span.
  7856	- Teacher and student receive the same LQ latent, DINO features and explicit noise; teacher construction correctly disables auxiliary time conditioning and uses the shared 25-step sampler.
  7857	- The finite-value equivalence path genuinely compares outputs and every pass’s hidden state.
  7858	- The scoped CPU suite passes in the project environment: 11 tests passed.
  7859	
  7860	G2E-R1-VERDICT-T6W1: FINDINGS
  7861	tokens used
  7862	156,297
  7863	## Findings
  7864	
  7865	### EV-01 — BLOCKER: completed units can alias a different checkpoint
  7866	
  7867	**Evidence:** [`eval_looped.py:27`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:27) identifies a unit only by seed, steps, loops, colour fix and limit. [`eval_looped.py:38`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:38) considers any existing summary finished, and [`eval_looped.py:160`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:160) skips it before loading the checkpoint or validating its metadata. Checkpoint tags come only from the directory basename or unrestricted `--tag` override at [`looped_eval/pipeline.py:60`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/pipeline.py:60) and [`eval_looped.py:149`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:149).
  7868	
  7869	**Failure scenario:** evaluate `/runs/a/experiment` step 500, then `/runs/b/experiment` step 500 into the same output directory. Both default to `experiment_step500_ema`; the second model is silently skipped and the first model’s metrics are attributed to it. Reusing a manual tag has the same effect. Likewise, rerunning an existing unit with `--diagnostics` skips it and produces no diagnostics because that flag is absent from the identity.
  7870	
  7871	**Smallest fix:** store a unit manifest containing at least the checkpoint SHA-256, `args.json` hash, canonical pair-list fingerprint and all output-affecting options. Before skipping, compare the manifest and refuse or rerun on any mismatch. Include diagnostics, batch size and save-image requirements where they alter requested output or cost reporting.
  7872	
  7873	### EV-02 — BLOCKER: CLI defaults violate the locked evaluation protocol
  7874	
  7875	**Evidence:** [`eval_looped.py:53`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:53) defaults to only seed 0, despite the required three-seed evaluation. [`eval_looped.py:56`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:56) defaults to wavelet, although section 11.7 locks AdaIN. Stage-0 diagnostics inherit the same stale wavelet default from [`stage0/common.py:29`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/common.py:29).
  7876	
  7877	**Failure scenario:** a normal invocation that relies on defaults produces wavelet-based numbers and only one seed. Its metrics are incompatible with the locked table, and the seed standard deviation required by the decision rule cannot be computed. The existing block-probe result was in fact produced with wavelet.
  7878	
  7879	**Smallest fix:** default to AdaIN and three seeds such as `0 1 2`. Alternatively, require these arguments explicitly and reject fewer than three distinct seeds outside a clearly designated stage-0 reproduction mode. Change the stage-0 diagnostic default to AdaIN while leaving the dedicated upstream cross-check explicitly wavelet-capable.
  7880	
  7881	### EV-03 — BLOCKER: teacher-gap evaluation uses the wrong guidance by default
  7882	
  7883	**Evidence:** the script explicitly acknowledges that released inference and the checkpoint use `cfg_scale=2.0` at [`stage0/teacher_gap.py:6`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:6), but hard-codes `default=0.5` at [`stage0/teacher_gap.py:33`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:33) and passes it into the sampler at [`stage0/teacher_gap.py:44`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:44). It also applies that single value to RealSR, whose published benchmark preset is `-0.5`, not `0.5`.
  7884	
  7885	**Failure scenario:** running the documented command compares the student against a different teacher sampling configuration from both the released default and the RealSR benchmark preset. The resulting “teacher headroom” can therefore support the wrong stage-0 conclusion.
  7886	
  7887	**Smallest fix:** make the CLI default `None` and use `targs.cfg_scale`—2.0 for the released teacher—unless explicitly overridden. If benchmark presets are desired instead, select them per dataset and record that protocol clearly.
  7888	
  7889	### EV-04 — MAJOR: NIQE and MANIQA are tied to seed value 0, not the first requested seed
  7890	
  7891	**Evidence:** [`eval_looped.py:61`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:61) defaults `nr_extra_seed` to numeric seed 0, while [`eval_looped.py:71`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:71) includes NIQE/MANIQA only when the current seed equals it.
  7892	
  7893	**Failure scenario:** `--seeds 17 18 19` silently computes neither NIQE nor MANIQA, although the protocol requires them on one seed. All three summaries simply omit the metrics.
  7894	
  7895	**Smallest fix:** have the default select `a.seeds[0]`; validate that any explicit nonnegative selection is present in `--seeds`. Retain `-1` only as an explicit disable option.
  7896	
  7897	### EV-05 — MAJOR: the upstream pixel cross-check never fails
  7898	
  7899	**Evidence:** [`stage0/crosscheck_upstream.py:36`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/crosscheck_upstream.py:36) permits an empty input list, and [`stage0/crosscheck_upstream.py:51`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/crosscheck_upstream.py:51) merely prints differences. The script reaches the end at [`stage0/crosscheck_upstream.py:57`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/crosscheck_upstream.py:57) with exit status zero regardless of the differences.
  7900	
  7901	**Failure scenario:** every compared output can differ by 255, or the LQ directory can be empty, and automation still records a successful command. This makes the claimed pixel-equivalence gate dependent on manually noticing stdout.
  7902	
  7903	**Smallest fix:** require at least one input, aggregate maximum/mean differences, write a result artifact and exit nonzero unless the required tolerance—zero for the claimed pixel-identical check—is met.
  7904	
  7905	### EV-06 — MAJOR: non-finite results can become successful done markers or equivalence passes
  7906	
  7907	**Evidence:** [`looped_eval/metrics.py:67`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/metrics.py:67) checks only the number of metric outputs, then converts them to floats without a finiteness check. [`eval_looped.py:42`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:42) averages them unconditionally, and [`eval_looped.py:141`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:141) writes that summary as the done marker. Python’s JSON encoder permits `NaN` by default. Separately, [`stage0/assert_equivalence.py:51`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:51) updates errors with `max(old, float(diff))`; if `diff` is NaN, Python retains `old`, potentially zero, and [`stage0/assert_equivalence.py:56`](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:56) reports PASS.
  7908	
  7909	**Failure scenario:** a metric emits NaN after numerical instability; the unit receives a summary containing NaN and is skipped forever on rerun. A loop-path regression producing NaNs can similarly be reported as zero error by the equivalence script.
  7910	
  7911	**Smallest fix:** reject non-finite metric and diagnostic values before recording rows, use `json.dumps(..., allow_nan=False)`, and explicitly require finite tensors in equivalence checks before computing maximum errors.
  7912	
  7913	## Verified correct
  7914	
  7915	- LQ/HQ pairing is by exact stem, rejects missing or duplicate pairs, sorts deterministically, and the six configured datasets have the expected counts and dimensions.
  7916	- Per-image CPU noise is independent of batch grouping and processing order for the intended dataset sizes; `--limit` preserves the full-list indices.
  7917	- Preprocessing, posterior-mode VAE scaling, DINOv2 features, light-decoder decoding, uint8 truncation and post-quantization colour fixing match the released non-tiled path.
  7918	- AdaIN uses the bicubic-upscaled LQ image as its source, and metrics consume the final colour-fixed uint8 image.
  7919	- The evaluator uses strict model loading, infers `loop_fuse` from weight keys, propagates `loop_state_norm`, and refuses multiple loops for plain weights.
  7920	- `n_steps` and `n_loops` reach every sampling step; the diagnostics mirror applies loops at every step and retains the same final output computation.
  7921	- PSNR/SSIM Y use pyiqa’s BT.601 YCbCr setting; RGB and YIQ variants are also recorded. LPIPS is the AlexNet default.
  7922	- Metric networks themselves are placed in evaluation mode. Per-image rows make the final partial batch correctly weighted.
  7923	- JSONL is written before the summary, so a crash before the summary does not masquerade as completion.
  7924	- Block-probe latent formula is `noise - u`; its block indexing and final-head comparison are correct.
  7925	- Repeat/skip orders correctly implement the inclusive 8–19 span.
  7926	- Teacher and student receive the same LQ latent, DINO features and explicit noise; teacher construction correctly disables auxiliary time conditioning and uses the shared 25-step sampler.
  7927	- The finite-value equivalence path genuinely compares outputs and every pass’s hidden state.
  7928	- The scoped CPU suite passes in the project environment: 11 tests passed.
  7929	
  7930	G2E-R1-VERDICT-T6W1: FINDINGS

exec
/bin/bash -lc "nl -ba plan.md | sed -n '100,310p'" in /mnt/sde/hyunbin/LoopedVOSR
 succeeded in 0ms:
   100	
   101	### 5.2 Variations
   102	
   103	| Axis | Default | Variations |
   104	|---|---|---|
   105	| What is fed back | Hidden state after the last looped block | (a) HQ estimate only; (b) hidden state and HQ estimate |
   106	| Loop span | All 28 blocks | Blocks 14–27, with 0–13 run once; blocks 8–19, with prefix and suffix run once |
   107	| State normalisation | None | RMS-normalise the fed-back state before `loop_fuse` |
   108	| Maximum training depth | 4 | 2 |
   109	| Negative control | n/a | No anchor: later passes receive only the fed-back state |
   110	
   111	HQ-estimate feedback: decode the previous pass with the head, form `z_hat = z_t − (t − r)·u_prev` (the HQ latent estimate when t=1, r=0), and add it through a new zero-initialised patch embedding. It stays in latent space, so no VAE pass is needed.
   112	
   113	### 5.3 Noise and determinism
   114	
   115	- **Within a forward pass:** the noise is part of the anchor and is identical on every pass. Never resample between passes.
   116	- **Training:** fresh noise per sample, as in VOSR. Do not switch to zero or constant noise by default; the pretrained student expects Gaussian noise.
   117	- **Evaluation:** fixed seeds, with per-image noise derived from seed and image index. Use the same noise for every model and every loop count. Run 3 seeds and report mean and standard deviation.
   118	- **Loss set A:** the noise carries no information about the target at t=1, so the model will learn to ignore it. Report output variance across seeds as a diagnostic. Zero-noise input is an optional variation.
   119	- **Random-number state:** `_rcgm_consistency` resets the CUDA generator state before student calls. Find out why before inserting extra passes, and keep that behaviour intact.
   120	
   121	### 5.4 Loss sets
   122	
   123	All runs start from `VOSR_0.5B_os`. Each loss set is run twice: looped, and single-pass control.
   124	
   125	| Set | Loss | Sampled times | Teacher |
   126	|---|---|---|---|
   127	| A | MSE + 2·LPIPS against ground truth, on the decoded one-step output | t=1, r=0 only | None |
   128	| B | VOSR's distillation loss, unchanged | As released | `VOSR_0.5B_ms` |
   129	| C | B plus λ·A, with A computed on one extra student call at t=1, r=0 | As released, plus (1, 0) | `VOSR_0.5B_ms` |
   130	
   131	- **Set A:** weights follow OSEDiff (LPIPS weight 2). Disable the weak-condition mixing. If backpropagating through the VAE decoder is too costly, use latent MSE plus pixel LPIPS on a smaller batch.
   132	- **Set B:** every student call in a training step (the two gradient calls and the two rollout calls) uses the same sampled loop count. The teacher is never looped.
   133	- **Set C:** start with λ = 0.5. This value is untuned [mine].
   134	- **Not included:** regression on precomputed teacher outputs. It is a possible fourth set.
   135	
   136	### 5.5 Controls
   137	
   138	| Control | What it is | What it rules out |
   139	|---|---|---|
   140	| C0 | Released `VOSR_0.5B_os`, untouched | Evaluation mismatch |
   141	| C1 | Single pass, same loss, steps and data | Gains from fine-tuning itself |
   142	| C2 | C0 and C1 sampled with 2 and 4 steps (`sample_onestep`, `n_steps`) | Gains available from extra compute without a loop. Not meaningful for set A |
   143	| C3 | Two copies of the block stack with separate weights, joined by the same fusion layer | Gains from capacity, not iteration |
   144	
   145	## 6. Stages
   146	
   147	**Stage 0: no training.**
   148	
   149	1. Reproduce the table in section 4 with C0. Stop if it does not reproduce.
   150	2. Run C2 on C0: 1, 2 and 4 sampling steps.
   151	3. Block probe: apply `final_layer` and `unpatchify` to the hidden state after each of the 28 blocks, form the HQ estimate, and plot distance to the final output and to ground truth per block.
   152	4. Repeat-and-skip test: repeat blocks 8–19 once with no training, and skip them, and measure the change.
   153	5. Teacher–student gap: from the same noise and LQ input, compare the teacher's 25-step output with the student's one-step output.
   154	6. Time 100 steps of `train_vosr_distill.py` and record step time and peak memory.
   155	
   156	How to read it [mine]: if the output is finished well before the last block, expect little from set B. If the student already matches the teacher closely, set B has no headroom, and sets A and C become the real experiment.
   157	
   158	**Stage 1: pilot.** Default loop. Sets A, B and C, each looped and C1: six runs of 5K steps at batch 32. Evaluate at 1, 2, 4 and 8 passes. With EMA 0.9999 the average barely moves in 5K steps, so evaluate raw weights or use EMA 0.999.
   159	
   160	**Stage 2: ablations.** On the best loss set from stage 1, run the variations in 5.2 at 5K steps each.
   161	
   162	**Stage 3: full run.** Best configuration, C1 and C3 at 50K steps. Evaluate with C2.
   163	
   164	**Budget [mine]:** about 3–6 hours per 5K-step pilot run on one H100-class GPU for sets B and C, within a factor of two. Stage 0 item 6 replaces this estimate with a measurement.
   165	
   166	## 7. Evaluation
   167	
   168	- **Benchmarks:** RealSR, LSDIR-val (250 images) and ScreenSR (130 pairs), ×4, 512² crops, no tiling, following VOSR's protocol.
   169	- **Metrics:** PSNR, SSIM, LPIPS, DISTS, NIQE, MUSIQ, MANIQA, with VOSR's settings.
   170	- **Loop diagnostics:** per-pass change in hidden state and in output, at 1–8 passes.
   171	- **Cost:** transformer passes, latency and peak memory per configuration.
   172	
   173	## 8. Decision rules
   174	
   175	These thresholds are proposals [mine].
   176	
   177	- **The loop works** if, at 4 passes against C1: LPIPS and DISTS improve by more than twice the seed standard deviation on at least two of three benchmarks, PSNR does not fall, and MUSIQ falls by no more than 1 point.
   178	- **It is iteration, not compute,** if it also beats C2 at equal passes and C3.
   179	- **Stop** if, after stage 1, more passes are within noise of one pass on the same weights for all three loss sets. Report the stage 0 diagnostics with the null result.
   180	
   181	## 9. Verify before building
   182	
   183	- [ ] Repository paths, function names and the forward pass in section 4 against the current repo.
   184	- [ ] Which checkpoint and config flags (`auxiliary_time_cond`, `distill_type`, guidance scale and time window, weak-condition strength) the released student and teacher use.
   185	- [ ] Whether RealSR, LSDIR-val and ScreenSR test sets and VOSR's metric code are available.
   186	- [ ] A training set: VOSR's is unreleased. Candidate: LSDIR plus FFHQ with Real-ESRGAN degradation, as OSEDiff uses.
   187	- [ ] Which VAE decoder inference uses for the 0.5B model (`sd21_lwdecoder.pth` or the stock decoder), for set A.
   188	- [ ] Effect of the `@torch.compile` decorators on block and head when passes alternate between gradient and no-gradient mode. Disable them if they cause recompilation.
   189	- [ ] That `forward_flexible` and the gradient-checkpointing path get the same loop change as `forward`.
   190	- [ ] LoopMap's ablation numbers in section 3 against its PDF (arXiv 2612.10865).
   191	- [ ] The [second-hand] rows in section 3: LoopMR, DOVE, SANA-SR, TinySR, and the OSEDiff ablation.
   192	
   193	## 10. Sources
   194	
   195	- LoopMap, "Structure-from-Motion by Looping a Feedforward Transformer": arxiv.org/abs/2612.10865
   196	- Solv3R: arxiv.org/abs/2611.02857
   197	- Déjà View: arxiv.org/abs/2605.30215
   198	- Depth as Time in One-Step Generative Models: arxiv.org/abs/2610.03626
   199	- VOSR: arxiv.org/abs/2604.03225, github.com/cswry/VOSR
   200	- OSEDiff: arxiv.org/abs/2406.08177
   201	- LoopMR: arxiv.org/abs/2611.14947 (ID inferred from a link, not confirmed)
   202	
   203	## 11. Decisions and verification, 2026-12-11
   204	
   205	This section overrides earlier sections where they conflict.
   206	
   207	### 11.1 User decisions
   208	
   209	- **Training data:** SA-Text train, 105,328 clean 512² crops at `/mnt/nvme1n1/unit_dataset/satext/train`. No stored low-quality inputs exist for this split. Low-quality inputs are synthesized on the fly with VOSR's own `RealESRGAN_degradation` and `params_realsr.yml`, unchanged.
   210	- **Deciding benchmarks:** SA-Text test lv1, lv2, lv3 (1,000 pairs each: `satext_test_level_deg/lv{1,2,3}` 128² against `satext/test` 512²) and Real-Text (847 pairs, `real_text/{LQ,HQ}`), all under `/mnt/nvme1n1/unit_dataset`. Seven image metrics, no OCR metric.
   211	- **Secondary benchmarks:** RealSR (`/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128`) and ScreenSR (`data/ScreenSR`). LSDIR-val is dropped: it is not on this machine.
   212	- **GPUs:** at most 4 of the 8 RTX 5880 Ada (48 GB). Yield any card another user starts using.
   213	- **Check-in:** report after the stage 1 pilot. Stop earlier only if a stop rule fires.
   214	
   215	### 11.2 Section 9, checked against VOSR commit `516f292` (2026-09-08)
   216	
   217	- [x] **Forward pass and function names:** as section 4 describes. `inference_vosr_onestep.py` replaces `model.forward` with `forward_flexible`, so the loop must live in one routine that both call.
   218	- [x] **Flags:** the released `args.json` files carry no `auxiliary_time_cond`. The inference script defaults it to true for the student; the training script builds the teacher with false. Student: `distill_type: rcgm`, `cfg_scale: 0.5`, window 0–1, `weak_cond_strength_aelq: 0.1`. Teacher `cfg_scale: 2.0`.
   219	- [x] **Metric code:** none in the repo beyond LPIPS and MUSIQ through `pyiqa` in the training loop. Use `pyiqa` for all seven.
   220	- [x] **Decoder:** inference loads `sd21_lwdecoder.pth` for the 0.5B model. The training-loop evaluation uses the stock decoder. Set A and all evaluation use the lightweight decoder, frozen.
   221	- [x] **Batch size:** `train_batch_size` is the global batch (`local = train_batch_size // num_processes`), so 32 matches the paper.
   222	- [x] **Data loader:** `dataset_type: txt` reads a text file of image paths, not a folder as the README says.
   223	- [x] **Random-number state:** the model has no dropout, so its forward pass draws no random numbers and the `set_rng_state` calls do nothing as released. The loop count must be drawn outside the forward pass and passed in.
   224	- [ ] **`torch.compile`:** test by running. Open.
   225	- [ ] **Literature rows:** not rechecked. They motivate the design and do not change what is built.
   226	
   227	### 11.3 Corrections to section 5
   228	
   229	- **Gradient switch:** `torch.set_grad_enabled(last and self.training)` would turn gradients back on inside the loss's `no_grad` blocks. Use `torch.is_grad_enabled() and last`.
   230	- **Loop count:** one draw per optimizer step from a generator seeded by (seed, global step). Same value on every GPU and for every student call in that step.
   231	- **Pairing:** a looped run and its control share the seed, so they see the same images, degradations and noise.
   232	- **Single-pass control:** built without `loop_fuse`.
   233	- **Set A inputs:** clean low-quality latent and full DINOv2 features, as at inference. Loss is pixel MSE plus 2 × LPIPS-VGG. Evaluation LPIPS is the `pyiqa` default (AlexNet), a different network.
   234	
   235	### 11.4 Evaluation rules fixed before any run [mine]
   236	
   237	- **Noise:** per-image noise from (seed, image index), identical across models, loop counts and step counts. Three seeds.
   238	- **Weights:** EMA with decay 0.999 is primary for the pilot. Raw weights are reported beside it.
   239	- **Metrics per seed:** PSNR, SSIM, LPIPS, DISTS and MUSIQ on all three seeds. NIQE and MANIQA on the first seed only, to bound cost.
   240	- **Post-processing:** stage 0 runs the released student on RealSR with and without the wavelet colour fix, and with PSNR/SSIM on the Y channel and on RGB. The combination closest to section 4's RealSR row is locked for every later evaluation.
   241	- **Reproduction tolerance:** RealSR PSNR within 0.3 dB, LPIPS within 0.01, MUSIQ within 1.0 of section 4. ScreenSR the same. Outside that, stop.
   242	- **The loop works** if, at 4 passes against the single-pass control: LPIPS and DISTS both improve by more than twice the seed standard deviation on at least three of the four deciding benchmarks; PSNR averaged over the four does not fall; MUSIQ averaged over the four falls by no more than 1 point.
   243	- **Known limit:** the seed standard deviation covers evaluation noise only. Each pilot arm is trained once, so run-to-run training variance is not measured.
   244	
   245	### 11.5 Coordination with the lipforcing session (agreed 2026-12-11 18:30 KST)
   246	
   247	The lipforcing project has full priority on GPUs and storage, always (user ruling). Message that session before every GPU launch.
   248	
   249	- **GPUs tonight:** indices 4–7 only, short interruptible work only, until lipforcing's release message (expected about 20:30 KST, possibly 20:00–21:30). Never 0–3.
   250	- **Blackout:** from that release message until lipforcing's all-clear (expected Sun Dec 13, 10:00–12:00 KST) nothing of ours runs on any GPU. Its 8-GPU run peaks within a few GB of the 48 GB limit per card.
   251	- **Disk:** LoopedVOSR stays under 35 GB total on `/mnt/sde` until the all-clear. No optimizer state saved there. Keep sustained writes modest. The disk will still be tight afterwards; settle the pilot's checkpoint policy before launch.
   252	- **Host RAM:** stay under 100 GB.
   253	- **Consequence:** the stage 1 pilot cannot start before the all-clear. Section 6's checkpoint settings must change: final clean weights only.
   254	
   255	### 11.6 Plan sanity review (Codex, round 1 of at most 2, 2026-12-11)
   256	
   257	Verdict: two findings, both confirmed and fixed in place. Output in `reviews/gate1_r1_out.md`.
   258	
   259	- **F1:** section 4 called the teacher's first branch "full condition" without saying its LQ latent is lightly noised. Wording fixed. Set B uses the released loss unchanged, so nothing built changes.
   260	- **F2:** Real-Text has 847 pairs, not 849. My count had included the two directory entries. Fixed in 11.1.
   261	
   262	### 11.7 Stage 0 item 1: reproduction and locked evaluation settings (2026-12-11)
   263	
   264	Released `VOSR_0.5B_os`, seed 0, one step, through `eval_looped.py`. The pipeline is pixel-identical to the unmodified released script on 8 RealSR images (max difference 0).
   265	
   266	| Benchmark | Setting | PSNR-Y | SSIM-Y | LPIPS | DISTS | MUSIQ |
   267	|---|---|---|---|---|---|---|
   268	| RealSR | Paper | 25.42 | 0.7220 | 0.2856 | 0.2110 | 69.78 |
   269	| RealSR | light decoder, adain | 25.23 | 0.7196 | 0.2845 | 0.2088 | 69.78 |
   270	| RealSR | light decoder, wavelet | 24.84 | 0.7117 | 0.2878 | 0.2106 | 69.91 |
   271	| RealSR | light decoder, no fix | 24.44 | 0.7112 | 0.2862 | 0.2087 | 69.95 |
   272	| ScreenSR | Paper | 21.94 | 0.6142 | 0.2198 | 0.1405 | 71.93 |
   273	| ScreenSR | light decoder, adain | 21.89 | 0.6127 | 0.2216 | 0.1421 | 72.04 |
   274	| ScreenSR | light decoder, wavelet | 21.88 | 0.6129 | 0.2155 | 0.1373 | 72.07 |
   275	
   276	- **Locked for every later evaluation:** adain colour fix, light decoder, PSNR and SSIM on the Y channel of BT.601 YCbCr (`pyiqa` `color_space='ycbcr'`; its default Y is YIQ and reads about 1.3 dB lower).
   277	- **Stop-gate:** passed. Both benchmarks are inside the 11.4 tolerances with the locked settings.
   278	- **Notes:** the released script's default is wavelet, which leaves RealSR PSNR 0.58 dB low. ScreenSR is evaluated at scale 1 (its LR images are already 512²). VAE posterior sample versus mode makes no difference to 4 decimals.
   279	
   280	### 11.8 Memory and speed on 48 GB cards (measured 2026-12-11)
   281	
   282	- The released training script runs out of memory at 32 and at 16 images per card. 8 per card fits for set B; set A needs 4 per card because the pixel loss backpropagates through the decoder.
   283	- Released set B without the loop: about 8 GPU-seconds per optimizer step at global batch 32. Looped set B on one card: 7.5 s (1 pass) to 14.1 s (4 passes), about 10.9 s on average.
   284	- Set A on four cards: about 2.7 s per step looped. On two cards: about 4.2 s per step for the control.
   285	
   286	### 11.9 Code review log (Codex `gpt-5.6-sol`, xhigh)
   287	
   288	**Training side** (`models/lightningdit.py`, `vosr.py`, `train_vosr_distill.py`, `configs/looped/`, `tools/`, `tests/test_looped.py`, `tests/gpu_zero_fuse_equiv.py`): **PASS at round 2**, 2026-12-11 19:53 KST. Outputs in `reviews/gate2_train_r{1,2}_out.md`.
   289	
   290	- Round 1: no blockers. Verified correct: loop semantics and gradient paths, default path bit-identical to upstream, loop-count plumbing, set A/B/C conventions, sampler isolation, EMA, all seven configs.
   291	- Round 1 findings and outcome:
   292	  - TR-01 (major): strict weight-loading check aborted the unchanged upstream config. Fixed with opt-in `strict_init`, set in our configs.
   293	  - TR-02 (major): a resume restarts data order and crops, so a resumed run loses pairing with its partner. Accepted as a limit; every resume is recorded in `<run>/resume_events.jsonl`. **Run each pilot pair without interruption, or treat a resumed pair as unpaired.**
   294	  - TR-03 (major): upstream's `_resume` suffix moves the output folder when `resume_ckpt` is set. Guarded: our configs refuse it. Resume by rerunning the identical command.
   295	  - TR-04 (minor): step log held one rank's loss. Now reduced across ranks.
   296	  - TR-05 (minor): GPU equivalence script could not fail. Now asserts.
   297	- Runs started before this review (try-runs, 2026-12-11 evening): `A_loop`, `A_c1`, `A_loop_rms` under `/mnt/sdf/hyunbin/LoopedVOSR/runs/`. None of the five findings changes what those runs compute, but `A_c1` was resumed once and the arms used different GPU layouts, so they are unpaired.
   298	
   299	**Evaluation side** (`eval_looped.py`, `looped_eval/`, `stage0/`, `tests/test_eval_core.py`): not yet reviewed.

codex
The governing protocol is clear: three seeds, first-seed-only NIQE/MANIQA, and locked AdaIN/Y-channel evaluation. I’m now checking the actual manifest identity and completion logic first, because that fix has the largest regression surface.
exec
/bin/bash -lc 'nl -ba eval_looped.py && nl -ba looped_eval/pipeline.py && nl -ba looped_eval/data.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	"""Looped VOSR evaluation: fixed-noise inference + in-memory metrics, resumable per unit.
     2	
     3	A unit is (checkpoint tag, dataset, seed, n_steps, n_loops, colour fix). Each finished unit has
     4	  <out_dir>/<tag>/<dataset>/<unit>.jsonl         one row per image
     5	  <out_dir>/<tag>/<dataset>/<unit>.summary.json  means + cost + manifest (written last = done marker)
     6	Both are written atomically. A unit whose summary exists is skipped only if its manifest (weights
     7	SHA-256, args.json SHA-256, dataset pair-list fingerprint, every output-affecting option) equals the
     8	current one; any mismatch is an error. Summaries without a manifest (written before manifests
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
    26	from looped_eval.pipeline import Pipeline, resolve_checkpoint, to_uint8, color_fix, COLOR_FIXES
    27	from looped_eval.data import DATASETS, dataset_pairs
    28	from looped_eval.noise import batch_noise, __doc__ as NOISE_DOC
    29	from looped_eval.metrics import Metrics, EVERY_SEED, FIRST_SEED_ONLY
    30	
    31	
    32	def unit_name(seed, n_steps, n_loops, cf, limit=None):
    33	    return f'seed{seed}_steps{n_steps}_loops{n_loops}_{cf}' + (f'_first{limit}' if limit else '')
    34	
    35	
    36	def atomic_write(path, text):
    37	    tmp = f'{path}.tmp{os.getpid()}'
    38	    with open(tmp, 'w') as f:
    39	        f.write(text)
    40	    os.replace(tmp, path)
    41	
    42	
    43	def file_sha256(path, _cache={}):
    44	    st = os.stat(path)
    45	    key = (os.path.abspath(path), st.st_size, st.st_mtime_ns)  # hash each file version once
    46	    if key not in _cache:
    47	        h = hashlib.sha256()
    48	        with open(path, 'rb') as f:
    49	            for chunk in iter(lambda: f.read(1 << 24), b''):
    50	                h.update(chunk)
    51	        _cache[key] = h.hexdigest()
    52	    return _cache[key]
    53	
    54	
    55	def pairs_fingerprint(pairs, scale):
    56	    return hashlib.sha256(json.dumps([scale, pairs]).encode()).hexdigest()
    57	
    58	
    59	def unit_manifest(a, weight_path, args_json, dataset, pairs, scale, seed, n_steps, n_loops, cf):
    60	    """Everything that determines a unit's numbers (batch size only changes float rounding)."""
    61	    return {
    62	        'weights': os.path.abspath(weight_path), 'weights_sha256': file_sha256(weight_path),
    63	        'args_json': os.path.abspath(args_json), 'args_json_sha256': file_sha256(args_json),
    64	        'dataset': dataset, 'pairs_sha256': pairs_fingerprint(pairs, scale), 'n_images': len(pairs),
    65	        'scale': scale, 'limit': a.limit, 'seed': seed, 'n_steps': n_steps, 'n_loops': n_loops,
    66	        'color_fix': cf, 'metrics': EVERY_SEED + (FIRST_SEED_ONLY if seed == a.nr_extra_seed else []),
    67	        'diagnostics': bool(a.diagnostics and n_loops > 1), 'noise': NOISE_DOC.strip(),
    68	    }
    69	
    70	
    71	def unit_done(out_base, name, manifest, accept_legacy=False):
    72	    """False if not finished; True if finished with this manifest; raises on any mismatch."""
    73	    path = os.path.join(out_base, name + '.summary.json')
    74	    if not os.path.isfile(path):
    75	        return False
    76	    with open(path) as f:
    77	        old = json.load(f).get('manifest')
    78	    if old is None:
    79	        if not accept_legacy:
    80	            raise SystemExit(f'{path}: finished unit is legacy (no manifest); pass --accept_legacy '
    81	                             f'to skip it, or use another --tag/--out_dir')
    82	        print(f'skip legacy unit (no manifest): {path}')
    83	        return True
    84	    diff = sorted(k for k in set(old) | set(manifest) if old.get(k) != manifest.get(k))
    85	    if diff:
    86	        raise SystemExit(f'{path}: finished unit has a different manifest for {diff}; '
    87	                         f'use another --tag/--out_dir (nothing was skipped or overwritten)')
    88	    return True
    89	
    90	
    91	def check_finite(name, values):
    92	    bad = [v for v in values if not math.isfinite(v)]
    93	    if bad:
    94	        raise ValueError(f'non-finite {name} values {bad[:5]}: unit not recorded')
    95	
    96	
    97	def mean(xs):
    98	    return float(np.mean(xs)) if len(xs) else None
    99	
   100	
   101	def parse():
   102	    p = argparse.ArgumentParser()
   103	    p.add_argument('--ckpt', required=True, help='released ckpt dir or a training run dir')
   104	    p.add_argument('--step', type=int, default=None, help='checkpoint step (run dirs only)')
   105	    p.add_argument('--weights', choices=['ema', 'raw'], default='ema')
   106	    p.add_argument('--tag', default=None, help='override the checkpoint tag used in output paths')
   107	    p.add_argument('--datasets', nargs='+', default=['realsr', 'screensr'], choices=sorted(DATASETS))
   108	    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
   109	    p.add_argument('--n_steps', nargs='+', type=int, default=[1])
   110	    p.add_argument('--n_loops', nargs='+', type=int, default=[1])
   111	    p.add_argument('--color_fix', nargs='+', default=['adain'], choices=COLOR_FIXES,
   112	                   help='adain is the locked protocol (plan 11.4, stage 0 item 1)')
   113	    p.add_argument('--out_dir', default='/mnt/sdf/hyunbin/LoopedVOSR/eval')
   114	    p.add_argument('--batch_size', type=int, default=8)
   115	    p.add_argument('--device', default='cuda')
   116	    p.add_argument('--save_images', type=int, default=16, help='save first N outputs per unit (seed 0 only)')
   117	    p.add_argument('--nr_extra_seed', type=int, default=None,
   118	                   help='NIQE and MANIQA are computed only for this seed; default: first of --seeds; '
   119	                        '-1: never; any other value must be in --seeds')
   120	    p.add_argument('--diagnostics', action='store_true', help='per-pass relative change (looped ckpts)')
   121	    p.add_argument('--limit', type=int, default=None, help='first N images only (debug/cross-check)')
   122	    p.add_argument('--accept_legacy', action='store_true',
   123	                   help='skip finished units that have no manifest instead of failing')
   124	    a = p.parse_args()
   125	    if a.nr_extra_seed is None:
   126	        a.nr_extra_seed = a.seeds[0]
   127	    elif a.nr_extra_seed != -1 and a.nr_extra_seed not in a.seeds:
   128	        p.error(f'--nr_extra_seed {a.nr_extra_seed} is not in --seeds {a.seeds}')
   129	    return a
   130	
   131	
   132	def run_config(pipe, metrics, a, tag, dataset, pairs, scale, seed, n_steps, n_loops, cfs, manifests):
   133	    out_base = os.path.join(a.out_dir, tag, dataset)
   134	    names = {cf: unit_name(seed, n_steps, n_loops, cf, a.limit) for cf in cfs}
   135	    metric_names = EVERY_SEED + (FIRST_SEED_ONLY if seed == a.nr_extra_seed else [])
   136	    rows = {cf: [] for cf in cfs}
   137	    diag_dh, diag_du = [], []
   138	    t_model, t_model_warm, peak = 0.0, 0.0, 0
   139	    resident = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
   140	    for b0 in range(0, len(pairs), a.batch_size):
   141	        batch = pairs[b0:b0 + a.batch_size]
   142	        idx = list(range(b0, b0 + len(batch)))
   143	        if torch.cuda.is_available():
   144	            torch.cuda.synchronize()
   145	            torch.cuda.reset_peak_memory_stats()
   146	        t0 = time.perf_counter()
   147	        inputs = pipe.load_inputs([p[1] for p in batch], scale)
   148	        lq_latent, z_fea = pipe.encode(inputs)
   149	        noise = batch_noise(seed, idx, lq_latent.shape[1:])
   150	        latent, diag = pipe.sample(lq_latent, z_fea, noise, n_steps, n_loops, a.diagnostics)
   151	        sr_u8 = to_uint8(pipe.decode(latent))
   152	        if torch.cuda.is_available():
   153	            torch.cuda.synchronize()
   154	            peak = max(peak, torch.cuda.max_memory_allocated())
   155	        dt = time.perf_counter() - t0
   156	        t_model += dt
   157	        if b0 > 0:
   158	            t_model_warm += dt
   159	        if diag:
   160	            check_finite('diagnostic', [v for d in (diag['rel_dh'], diag['rel_du']) for s in d for r in s for v in r])
   161	            for k in range(len(batch)):
   162	                diag_dh.append([s[k] for s in diag['rel_dh']])  # [n_steps][K-1]
   163	                diag_du.append([s[k] for s in diag['rel_du']])
   164	        hq_u8 = [np.asarray(Image.open(p[2]).convert('RGB')) for p in batch]
   165	        for cf in cfs:
   166	            fixed = [color_fix(sr, inp, cf) for sr, inp in zip(sr_u8, inputs)]
   167	            assert all(f.shape == h.shape for f, h in zip(fixed, hq_u8)), 'SR/HQ size mismatch'
   168	            sc = metrics(fixed, hq_u8, metric_names)
   169	            for m in metric_names:
   170	                check_finite(f'{cf}/{m}', sc[m])
   171	            for k, (stem, _, _) in enumerate(batch):
   172	                rows[cf].append({'index': idx[k], 'stem': stem, **{m: sc[m][k] for m in metric_names}})
   173	                if seed == 0 and idx[k] < a.save_images:
   174	                    d = os.path.join(out_base, names[cf] + '_images')
   175	                    os.makedirs(d, exist_ok=True)
   176	                    Image.fromarray(fixed[k]).save(os.path.join(d, stem + '.png'))
   177	        print(f'[{tag}/{dataset}/seed{seed}/steps{n_steps}/loops{n_loops}] '
   178	              f'{b0 + len(batch)}/{len(pairs)}', flush=True)
   179	
   180	    n = len(pairs)
   181	    n_warm = n - min(a.batch_size, n)
   182	    for cf in cfs:
   183	        summary = {
   184	            'tag': tag, 'dataset': dataset, 'seed': seed, 'n_steps': n_steps, 'n_loops': n_loops,
   185	            'color_fix': cf, 'n_images': n, 'limit': a.limit,
   186	            'weights': pipe.weight_path, 'model_loop_kwargs': pipe.model.loop_kwargs,
   187	            'shared_sampler': pipe.shared_sampler and not (a.diagnostics and n_loops > 1),
   188	            'metrics': {m: mean([r[m] for r in rows[cf]]) for m in metric_names},
   189	            'sec_per_image': t_model / n,
   190	            'sec_per_image_excl_first_batch': (t_model_warm / n_warm) if n_warm else None,
   191	            'peak_gpu_mem_gb': peak / 2**30, 'resident_gpu_mem_gb_before_unit': resident / 2**30,
   192	            'timing_scope': 'LQ load + resize + VAE encode + DINOv2 + sampling + decode + quantise; '
   193	                            'excludes colour fix and metrics; peak memory includes resident metric nets',
   194	            'batch_size': a.batch_size, 'noise': NOISE_DOC.strip(),
   195	            'torch': torch.__version__, 'manifest': manifests[cf],
   196	        }
   197	        if diag_dh:
   198	            dh, du = np.array(diag_dh), np.array(diag_du)  # (N, n_steps, K-1)
   199	            summary['diagnostics'] = {
   200	                'rel_dh_mean_per_step_pass': dh.mean(0).tolist(),
   201	                'rel_du_mean_per_step_pass': du.mean(0).tolist(),
   202	            }
   203	            for r, h, u in zip(rows[cf], diag_dh, diag_du):
   204	                r['rel_dh'], r['rel_du'] = h, u
   205	        os.makedirs(out_base, exist_ok=True)
   206	        atomic_write(os.path.join(out_base, names[cf] + '.jsonl'),
   207	                     ''.join(json.dumps(r, allow_nan=False) + '\n' for r in rows[cf]))
   208	        atomic_write(os.path.join(out_base, names[cf] + '.summary.json'),
   209	                     json.dumps(summary, indent=1, allow_nan=False))
   210	        print(f'DONE {tag}/{dataset}/{names[cf]}: ' +
   211	              ' '.join(f'{m}={v:.4f}' for m, v in summary['metrics'].items()), flush=True)
   212	
   213	
   214	def main():
   215	    a = parse()
   216	    weight_path, args_json, tag = resolve_checkpoint(a.ckpt, a.step, a.weights)
   217	    tag = a.tag or tag
   218	    pipe = None
   219	    metrics = None
   220	    for dataset in a.datasets:
   221	        pairs, scale = dataset_pairs(dataset)
   222	        if a.limit:
   223	            pairs = pairs[:a.limit]
   224	        out_base = os.path.join(a.out_dir, tag, dataset)
   225	        for seed in a.seeds:
   226	            for n_steps in a.n_steps:
   227	                for n_loops in a.n_loops:
   228	                    manifests = {cf: unit_manifest(a, weight_path, args_json, dataset, pairs, scale,
   229	                                                   seed, n_steps, n_loops, cf) for cf in a.color_fix}
   230	                    cfs = [cf for cf in a.color_fix
   231	                           if not unit_done(out_base, unit_name(seed, n_steps, n_loops, cf, a.limit),
   232	                                            manifests[cf], a.accept_legacy)]
   233	                    if not cfs:
   234	                        print(f'skip (done): {tag}/{dataset} seed{seed} steps{n_steps} loops{n_loops}')
   235	                        continue
   236	                    if pipe is None:
   237	                        pipe = Pipeline(weight_path, args_json, a.device)
   238	                        pipe.weight_path = weight_path
   239	                        if any(L > 1 for L in a.n_loops) and not pipe.model.has_loop_fuse:
   240	                            raise SystemExit(f'n_loops > 1 requested but {weight_path} has no loop_fuse')
   241	                        metrics = Metrics(EVERY_SEED + FIRST_SEED_ONLY, a.device)
   242	                    run_config(pipe, metrics, a, tag, dataset, pairs, scale, seed, n_steps, n_loops, cfs,
   243	                               manifests)
   244	
   245	
   246	if __name__ == '__main__':
   247	    main()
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
    13	import inspect
    14	import json
    15	import os
    16	import sys
    17	
    18	import numpy as np
    19	import torch
    20	from PIL import Image
    21	from safetensors.torch import load_file
    22	from torchvision import transforms
    23	
    24	VOSR_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    25	CKPT_ROOT = os.path.join(VOSR_ROOT, 'preset', 'ckpts')
    26	TORCH_CACHE = os.path.join(CKPT_ROOT, 'torch_cache')
    27	if VOSR_ROOT not in sys.path:
    28	    sys.path.insert(0, VOSR_ROOT)
    29	
    30	import inference_vosr_onestep as ref  # noqa: E402  (released helpers; sets a cwd-relative hub dir)
    31	from models.lightningdit import LightningDiT  # noqa: E402
    32	from models.light_decoder import LightDecoder  # noqa: E402
    33	from tiled_vae import encode_dispatch, decode_dispatch  # noqa: E402
    34	from vosr import VOSR  # noqa: E402
    35	
    36	# The released script calls torch.hub.set_dir('preset/ckpts/torch_cache') relative to its cwd
    37	# (VOSR/). Point it at the same directory absolutely so DINOv2 and pyiqa weights resolve there
    38	# from any cwd. pyiqa reads torch.hub.get_dir() at import, so import pyiqa after this module.
    39	torch.hub.set_dir(TORCH_CACHE)
    40	
    41	COLOR_FIXES = ('wavelet', 'adain', 'nofix')
    42	
    43	
    44	# ----------------------------------------------------------------------------- checkpoints
    45	
    46	def resolve_checkpoint(ckpt, step=None, weights='ema'):
    47	    """Return (weight_path, args_json_path, tag).
    48	
    49	    Released dir: <ckpt>/checkpoints/ema_model.safetensors (+ <ckpt>/args.json); `step` must be None.
    50	    Run dir: <ckpt>/checkpoints/checkpoint-<step>/clean_weights/{ema_model|model}.safetensors, as
    51	    train_vosr_distill.py saves it (the older <ckpt>/checkpoint-<step>/ is also accepted), with
    52	    <ckpt>/args.json. <step> is matched numerically (any zero padding).
    53	    Default tag: released '<dir>_<weights>'; run '<parent of ckpt>_step<step>_<weights>'. Two config
    54	    dirs under one run name would share a tag; eval_looped's unit manifest then fails loudly.
    55	    """
    56	    ckpt = os.path.abspath(ckpt)
    57	    fname = {'ema': 'ema_model.safetensors', 'raw': 'model.safetensors'}[weights]
    58	    args_json = os.path.join(ckpt, 'args.json')
    59	    assert os.path.isfile(args_json), f'missing {args_json}'
    60	    if step is None:
    61	        path = os.path.join(ckpt, 'checkpoints', fname)
    62	        tag = f'{os.path.basename(ckpt)}_{weights}'
    63	    else:
    64	        # the training script saves under <run>/checkpoints/checkpoint-XXXXXXXX/
    65	        cands = glob.glob(os.path.join(ckpt, 'checkpoints', 'checkpoint-*')) + glob.glob(os.path.join(ckpt, 'checkpoint-*'))
    66	        hits = [d for d in cands
    67	                if d.rsplit('-', 1)[-1].isdigit() and int(d.rsplit('-', 1)[-1]) == step]
    68	        assert len(hits) == 1, f'expected one checkpoint-* dir for step {step} in {ckpt}, got {hits}'
    69	        path = os.path.join(hits[0], 'clean_weights', fname)
    70	        # <ckpt> is the training script's auto-named config dir (ldit_distill_...), identical across
    71	        # runs; the run name is its parent (e.g. runs/A_loop_rms/ldit_.../ -> A_loop_rms).
    72	        tag = f'{os.path.basename(os.path.dirname(ckpt))}_step{step}_{weights}'
    73	    assert os.path.isfile(path), f'missing weights {path}'
    74	    return path, args_json, tag
    75	
    76	
    77	def load_run_args(args_json):
    78	    """args.json as a Namespace, with the released script's inference defaults filled in."""
    79	    with open(args_json) as f:
    80	        a = argparse.Namespace(**json.load(f))
    81	    if getattr(a, 'auxiliary_time_cond', None) is None:  # released onestep script default
    82	        a.auxiliary_time_cond = True
    83	    a.auxiliary_time_cond = bool(a.auxiliary_time_cond)
    84	    a.posterior_mode = True  # released CLI default (--posterior_mode, BooleanOptionalAction, True)
    85	    a.vae_tile_size = 0      # released default: full-image VAE
    86	    a.ae_path = os.path.join(VOSR_ROOT, getattr(a, 'ae_path', 'preset/ckpts/stable-diffusion-2-1-base'))
    87	    return a
    88	
    89	
    90	def model_kwargs(args, auxiliary_time_cond=None, **extra):
    91	    """LightningDiT constructor arguments exactly as the released scripts pass them."""
    92	    base = 4 if args.ae_type == 'sd2' else 16
    93	    return dict(
    94	        input_size=args.resolution // 8, patch_size=args.patch_size,
    95	        in_channels=2 * base, out_channels=base, hidden_size=args.dim, depth=args.depth,
    96	        num_heads=args.num_heads, mlp_ratio=args.mlp_ratio, z_dims=args.enc_dim,
    97	        encdim_ratio=args.encdim_ratio,
    98	        auxiliary_time_cond=args.auxiliary_time_cond if auxiliary_time_cond is None else auxiliary_time_cond,
    99	        use_qknorm=args.use_qknorm, use_swiglu=args.use_swiglu, use_rope=args.use_rope,
   100	        use_rmsnorm=args.use_rmsnorm, wo_shift=args.wo_shift,
   101	        num_fused_layers=len(args.layer_dinov2b_list), **extra)
   102	
   103	
   104	# args.json keys containing 'loop': those that change the model -> LightningDiT ctor argument,
   105	# and those that only affect training. Any other 'loop' key is an error (it may change the model).
   106	LOOP_CTOR_KEYS = {'loop': 'loop_fuse', 'loop_state_norm': 'loop_state_norm'}
   107	LOOP_TRAIN_ONLY_KEYS = {'loop_max_depth', 'loop_fuse_lr_mult', 'inloop_eval'}
   108	
   109	
   110	def loop_kwargs(args, has_loop_weights):
   111	    """Loop-related LightningDiT kwargs from args.json, checked against the weights.
   112	
   113	    loop_fuse: args.json `loop` if recorded (must agree with loop_fuse.* in the weights), else
   114	    whether the weights contain loop_fuse.* (released checkpoints). Other ctor keys are passed
   115	    through only when recorded. Unknown 'loop' keys raise."""
   116	    rec = vars(args)
   117	    unknown = sorted(k for k in rec if 'loop' in k and k not in LOOP_CTOR_KEYS and k not in LOOP_TRAIN_ONLY_KEYS)
   118	    if unknown:
   119	        raise ValueError(f'unrecognised loop-related args.json keys {unknown}: '
   120	                         f'add them to LOOP_CTOR_KEYS or LOOP_TRAIN_ONLY_KEYS in looped_eval/pipeline.py')
   121	    if 'loop' in rec and bool(rec['loop']) != has_loop_weights:
   122	        raise ValueError(f'args.json loop={rec["loop"]} but weights '
   123	                         f'{"contain" if has_loop_weights else "lack"} loop_fuse.*')
   124	    kw = {'loop_fuse': True} if has_loop_weights else {}
   125	    kw.update({LOOP_CTOR_KEYS[k]: rec[k] for k in LOOP_CTOR_KEYS if k in rec and k != 'loop'})
   126	    params = inspect.signature(LightningDiT.__init__).parameters
   127	    missing = [k for k in kw if k not in params]
   128	    if missing:
   129	        raise ValueError(f'checkpoint needs LightningDiT arguments {missing} that this code lacks')
   130	    return kw
   131	
   132	
   133	def build_model(args, state_dict, auxiliary_time_cond=None):
   134	    """LightningDiT as the released script builds it, plus the loop options (loop_kwargs).
   135	    Loads strictly: any missing or unexpected key is an error."""
   136	    has_loop = any(k.startswith('loop_fuse.') for k in state_dict)
   137	    kw = loop_kwargs(args, has_loop)
   138	    model = LightningDiT(**model_kwargs(args, auxiliary_time_cond, **kw))
   139	    model.load_state_dict(state_dict, strict=True)
   140	    model.has_loop_fuse = has_loop
   141	    model.loop_kwargs = kw
   142	    return model
   143	
   144	
   145	# ----------------------------------------------------------------------------- pipeline
   146	
   147	class Pipeline:
   148	    def __init__(self, weight_path, args_json, device='cuda', auxiliary_time_cond=None):
   149	        self.device = device
   150	        self.args = args = load_run_args(args_json)
   151	        assert args.ae_type == 'sd2', 'only the sd2 / light-decoder models are supported'
   152	        from diffusers import AutoencoderKL
   153	        self.vae = AutoencoderKL.from_pretrained(args.ae_path, subfolder='vae').to(device).eval()
   154	        ck = torch.load(os.path.join(CKPT_ROOT, 'sd21_lwdecoder.pth'), map_location='cpu')
   155	        cfg = ck['config']
   156	        self.light_decoder = LightDecoder(
   157	            in_channels=cfg['in_channels'], out_channels=cfg['out_channels'],
   158	            block_out_channels=tuple(cfg['block_out_channels']),
   159	            layers_per_block=cfg['layers_per_block'])
   160	        self.light_decoder.load_state_dict(ck['model_state_dict'])
   161	        self.light_decoder.to(device).eval()
   162	        self.venc = ref.load_dinov2(args, device)
   163	        self.model = build_model(args, load_file(weight_path), auxiliary_time_cond).to(device).eval()
   164	        self.model.forward = self.model.forward_flexible  # as the released script
   165	        stub = argparse.Namespace(device=torch.device(device))
   166	        self.vosr = VOSR(time_dist=args.time_dist, cfg_ratio=args.cfg_ratio,
   167	                         cfg_scale=getattr(args, 'cfg_scale', 0.0), interp_type=args.interp_type,
   168	                         accelerator=stub, t_start=getattr(args, 't_start', 0.0),
   169	                         t_end=getattr(args, 't_end', 1.0), args=args)
   170	        params = inspect.signature(self.vosr.sample_onestep).parameters
   171	        self.shared_sampler = 'noise' in params and 'n_loops' in params
   172	
   173	    # --- input side
   174	    @staticmethod
   175	    def load_inputs(lq_paths, scale):
   176	        """Released preprocessing: PIL RGB, bicubic resize by `scale`. Returns PIL images."""
   177	        out = []
   178	        for p in lq_paths:
   179	            raw = Image.open(p).convert('RGB')
   180	            w, h = raw.size
   181	            out.append(raw.resize((w * scale, h * scale), Image.BICUBIC))
   182	        return out
   183	
   184	    @torch.no_grad()
   185	    def encode(self, input_imgs):
   186	        lq = torch.stack([transforms.ToTensor()(im) for im in input_imgs]).to(self.device) * 2.0 - 1.0
   187	        lq_latent, _, _ = encode_dispatch(self.vae, lq, self.args, self.device)
   188	        z_fea = ref.get_venc_features(self.venc, lq, self.args)
   189	        return lq_latent, z_fea
   190	
   191	    # --- sampling
   192	    @torch.no_grad()
   193	    def sample(self, lq_latent, z_fea, noise, n_steps=1, n_loops=1, diagnostics=False):
   194	        """One-step-model flow sampling from the given noise. Returns (latent, diag or None).
   195	
   196	        diag (n_loops > 1 only): {'rel_dh': [n_steps][B][K-1], 'rel_du': ...}, the relative change
   197	        ||x_k - x_{k-1}|| / ||x_{k-1}|| of the hidden state / output between consecutive passes."""
   198	        assert n_loops == 1 or self.model.has_loop_fuse, \
   199	            f'n_loops={n_loops} needs a checkpoint with loop_fuse weights'
   200	        noise = noise.to(lq_latent.device, lq_latent.dtype)
   201	        assert noise.shape == lq_latent.shape
   202	        diagnostics = diagnostics and n_loops > 1
   203	        if self.shared_sampler and not diagnostics:
   204	            return self.vosr.sample_onestep(self.model, lq_latent, venc_fea=z_fea, n_steps=n_steps,
   205	                                            n_loops=n_loops, noise=noise), None
   206	        # Local mirror of VOSR.sample_onestep (linear schedule) with supplied noise.
   207	        B = lq_latent.size(0)
   208	        t_seq = torch.linspace(1., 0., n_steps + 1, device=lq_latent.device)
   209	        z = noise
   210	        diag = {'rel_dh': [], 'rel_du': []} if diagnostics else None
   211	        for i in range(n_steps):
   212	            t_cur, t_next = t_seq[i], t_seq[i + 1]
   213	            inp = torch.cat([lq_latent, z], dim=1)
   214	            if n_loops == 1:
   215	                u = self.model(inp, t_cur.repeat(B), t_next.repeat(B), z_fea)
   216	            elif not diagnostics:
   217	                u = self.model(inp, t_cur.repeat(B), t_next.repeat(B), z_fea, n_loops=n_loops)
   218	            else:
   219	                u, passes = self.model(inp, t_cur.repeat(B), t_next.repeat(B), z_fea,
   220	                                       n_loops=n_loops, return_passes=True)
   221	                diag['rel_dh'].append(rel_changes(passes['hidden']))
   222	                diag['rel_du'].append(rel_changes(passes['outputs']))
   223	            z = z - (t_cur - t_next) * u
   224	        return z, diag
   225	
   226	    @torch.no_grad()
   227	    def decode(self, latent):
   228	        return decode_dispatch(self.vae, latent, self.args, None, None, self.light_decoder)
   229	
   230	
   231	def rel_changes(xs):
   232	    """[B][K-1] list: ||x_k - x_{k-1}|| / ||x_{k-1}|| per sample, per consecutive pass pair."""
   233	    out = []
   234	    for a, b in zip(xs[:-1], xs[1:]):
   235	        a, b = a.float().flatten(1), b.float().flatten(1)
   236	        out.append(((b - a).norm(dim=1) / a.norm(dim=1).clamp_min(1e-12)).cpu())
   237	    return torch.stack(out, 1).tolist() if out else []
   238	
   239	
   240	def to_uint8(sr_tensor):
   241	    """Released quantisation: ToPILImage()(x[0].cpu()*0.5+0.5), i.e. mul(255).byte() (truncation).
   242	    sr_tensor is already clamped to [-1, 1] by decode_latent. Returns list of HxWx3 uint8 arrays."""
   243	    x = sr_tensor.cpu() * 0.5 + 0.5
   244	    return [np.asarray(transforms.ToPILImage()(x[i])) for i in range(x.shape[0])]
   245	
   246	
   247	def color_fix(sr_u8, input_img, mode):
   248	    """Released colour fix applied to the quantised output; returns HxWx3 uint8."""
   249	    if mode == 'nofix':
   250	        return sr_u8
   251	    sr = Image.fromarray(sr_u8)
   252	    fn = {'wavelet': ref.wavelet_color_fix, 'adain': ref.adain_color_fix}[mode]
   253	    return np.asarray(fn(sr, input_img))
     1	"""Benchmark definitions and LQ/HQ pairing.
     2	
     3	Each dataset is (LQ dir, HQ dir, upscale factor applied to the LQ image, expected pair count).
     4	Pairs are matched by filename stem; the pair list is sorted by stem, and the position in that
     5	sorted list is the image index used for noise (looped_eval.noise).
     6	"""
     7	import os
     8	
     9	IMG_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}
    10	
    11	_NV = '/mnt/nvme1n1/unit_dataset'
    12	DATASETS = {
    13	    'satext_lv1': (f'{_NV}/satext_test_level_deg/lv1', f'{_NV}/satext/test', 4, 1000),
    14	    'satext_lv2': (f'{_NV}/satext_test_level_deg/lv2', f'{_NV}/satext/test', 4, 1000),
    15	    'satext_lv3': (f'{_NV}/satext_test_level_deg/lv3', f'{_NV}/satext/test', 4, 1000),
    16	    'realtext': (f'{_NV}/real_text/LQ', f'{_NV}/real_text/HQ', 4, 847),
    17	    'realsr': ('/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_LR',
    18	               '/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128/test_HR', 4, 100),
    19	    # ScreenSR ships LR already at 512x512 (same size as HR), so the upscale factor is 1.
    20	    'screensr': ('/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/LR_512',
    21	                 '/mnt/sde/hyunbin/LoopedVOSR/data/ScreenSR/HR_512', 1, 130),
    22	}
    23	
    24	
    25	def _stem_map(folder):
    26	    out = {}
    27	    for f in os.listdir(folder):
    28	        stem, ext = os.path.splitext(f)
    29	        if ext.lower() in IMG_EXTENSIONS:
    30	            assert stem not in out, f'duplicate stem {stem!r} in {folder}'
    31	            out[stem] = os.path.join(folder, f)
    32	    return out
    33	
    34	
    35	def list_pairs(lq_dir, hq_dir, expected=None):
    36	    """Return [(stem, lq_path, hq_path)] sorted by stem. Asserts a full 1:1 pairing."""
    37	    lq, hq = _stem_map(lq_dir), _stem_map(hq_dir)
    38	    only_lq, only_hq = sorted(set(lq) - set(hq)), sorted(set(hq) - set(lq))
    39	    assert not only_lq and not only_hq, (
    40	        f'unpaired files: {len(only_lq)} LQ-only (e.g. {only_lq[:3]}), '
    41	        f'{len(only_hq)} HQ-only (e.g. {only_hq[:3]}) in {lq_dir} vs {hq_dir}')
    42	    if expected is not None:
    43	        assert len(lq) == expected, f'{lq_dir}: expected {expected} pairs, found {len(lq)}'
    44	    return [(s, lq[s], hq[s]) for s in sorted(lq)]
    45	
    46	
    47	def dataset_pairs(name):
    48	    lq_dir, hq_dir, scale, n = DATASETS[name]
    49	    return list_pairs(lq_dir, hq_dir, n), scale

exec
/bin/bash -lc 'nl -ba looped_eval/metrics.py && nl -ba looped_eval/noise.py && nl -ba looped_eval/summarize.py && nl -ba tests/test_eval_core.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	"""Image metrics through pyiqa, computed on 8-bit images (what a saved PNG holds).
     2	
     3	Import looped_eval.pipeline first so torch.hub points at preset/ckpts/torch_cache; pyiqa then
     4	caches its weights under preset/ckpts/torch_cache/pyiqa.
     5	
     6	Names -> pyiqa constructor (pyiqa 0.1.15):
     7	  psnr_rgb   create_metric('psnr', test_y_channel=False)                      RGB, data range 1
     8	  psnr_y     create_metric('psnr', test_y_channel=True, color_space='ycbcr')   BT.601 Y (BasicSR/Matlab)
     9	  psnr_yiq   create_metric('psnry')            pyiqa default Y: YIQ luma, the package default
    10	  ssim_rgb   create_metric('ssimc')
    11	  ssim_y     create_metric('ssim', test_y_channel=True, color_space='ycbcr')
    12	  ssim_yiq   create_metric('ssim')             pyiqa default Y (YIQ)
    13	  lpips      create_metric('lpips')            AlexNet, v0.1
    14	  dists, musiq (koniq10k), niqe, maniqa (koniq): pyiqa defaults.
    15	MANIQA takes fixed uniform crops in eval mode; it is still called one image at a time so that
    16	its score cannot depend on batch composition.
    17	"""
    18	import numpy as np
    19	import torch
    20	
    21	import pyiqa
    22	
    23	SPECS = {
    24	    'psnr_rgb': ('psnr', dict(test_y_channel=False)),
    25	    'psnr_y': ('psnr', dict(test_y_channel=True, color_space='ycbcr')),
    26	    'psnr_yiq': ('psnry', {}),
    27	    'ssim_rgb': ('ssimc', {}),
    28	    'ssim_y': ('ssim', dict(test_y_channel=True, color_space='ycbcr')),
    29	    'ssim_yiq': ('ssim', {}),
    30	    'lpips': ('lpips', {}),
    31	    'dists': ('dists', {}),
    32	    'musiq': ('musiq', {}),
    33	    'niqe': ('niqe', {}),
    34	    'maniqa': ('maniqa', {}),
    35	}
    36	EVERY_SEED = ['psnr_rgb', 'psnr_y', 'psnr_yiq', 'ssim_rgb', 'ssim_y', 'ssim_yiq',
    37	              'lpips', 'dists', 'musiq']
    38	FIRST_SEED_ONLY = ['niqe', 'maniqa']
    39	PER_IMAGE = {'maniqa'}
    40	
    41	
    42	def u8_to_tensor(imgs, device):
    43	    """list of HxWx3 uint8 -> float (N,3,H,W) in [0,1]."""
    44	    a = np.stack(imgs).astype(np.float32) / 255.0
    45	    return torch.from_numpy(a).permute(0, 3, 1, 2).contiguous().to(device)
    46	
    47	
    48	class Metrics:
    49	    def __init__(self, names, device):
    50	        self.device = device
    51	        self.m = {n: pyiqa.create_metric(SPECS[n][0], device=device, **SPECS[n][1]) for n in names}
    52	
    53	    @torch.no_grad()
    54	    def __call__(self, sr_u8, hq_u8, names=None):
    55	        """Per-image scores {name: [float]*N} for the requested names."""
    56	        sr = u8_to_tensor(sr_u8, self.device)
    57	        hq = u8_to_tensor(hq_u8, self.device)
    58	        out = {}
    59	        for n in (names or self.m):
    60	            m = self.m[n]
    61	            if n in PER_IMAGE:
    62	                s = torch.cat([m(sr[i:i + 1]).flatten() for i in range(sr.shape[0])])
    63	            elif m.metric_mode == 'FR':
    64	                s = m(sr, hq).flatten()
    65	            else:
    66	                s = m(sr).flatten()
    67	            assert s.numel() == sr.shape[0], (n, s.shape)
    68	            out[n] = [float(v) for v in s.cpu()]
    69	        return out
     1	"""Per-image sampling noise, independent of model, loop count, step count, batch size and order.
     2	
     3	Formula: noise for image `index` (position in the stem-sorted pair list) under `seed` is
     4	    g = torch.Generator('cpu').manual_seed(seed * 1_000_000 + index)
     5	    torch.randn(shape, generator=g, dtype=torch.float32)
     6	with shape = latent shape of one image, (4, H/8, W/8) = (4, 64, 64) for 512x512 output.
     7	It is drawn on the CPU and moved to the device afterwards.
     8	"""
     9	import torch
    10	
    11	SEED_STRIDE = 1_000_000
    12	
    13	
    14	def image_noise(seed, index, shape):
    15	    assert 0 <= index < SEED_STRIDE
    16	    g = torch.Generator('cpu').manual_seed(seed * SEED_STRIDE + index)
    17	    return torch.randn(tuple(shape), generator=g, dtype=torch.float32)
    18	
    19	
    20	def batch_noise(seed, indices, shape, device='cpu'):
    21	    return torch.stack([image_noise(seed, i, shape) for i in indices]).to(device)
     1	"""Print every finished unit under an eval dir as one table row (mean metrics).
     2	
     3	  python -m looped_eval.summarize /mnt/sdf/hyunbin/LoopedVOSR/eval [--metrics psnr_y ssim_y lpips ...]
     4	"""
     5	import argparse
     6	import glob
     7	import json
     8	import os
     9	
    10	
    11	def main():
    12	    p = argparse.ArgumentParser()
    13	    p.add_argument('root')
    14	    p.add_argument('--metrics', nargs='+',
    15	                   default=['psnr_y', 'psnr_rgb', 'ssim_y', 'ssim_rgb', 'lpips', 'dists', 'musiq', 'niqe', 'maniqa'])
    16	    a = p.parse_args()
    17	    print('tag dataset seed steps loops fix n ' + ' '.join(a.metrics) + ' sec/img')
    18	    for f in sorted(glob.glob(os.path.join(a.root, '*', '*', '*.summary.json'))):
    19	        s = json.load(open(f))
    20	        vals = [s['metrics'].get(m) for m in a.metrics]
    21	        print(s['tag'], s['dataset'], s['seed'], s['n_steps'], s['n_loops'], s['color_fix'], s['n_images'],
    22	              ' '.join('-' if v is None else f'{v:.4f}' for v in vals), f"{s['sec_per_image']:.3f}")
    23	
    24	
    25	if __name__ == '__main__':
    26	    main()
     1	"""CPU unit tests for looped_eval (noise, pairing, resume, metrics, strict loading).
     2	
     3	Run: CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_eval_core.py
     4	"""
     5	import argparse
     6	import inspect
     7	import json
     8	import os
     9	import sys
    10	
    11	import numpy as np
    12	import pytest
    13	import torch
    14	from PIL import Image
    15	
    16	ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    17	sys.path.insert(0, ROOT)
    18	
    19	from looped_eval import noise as N  # noqa: E402
    20	from looped_eval import data as D  # noqa: E402
    21	from looped_eval import pipeline as P  # noqa: E402
    22	
    23	
    24	# --------------------------------------------------------------------------- noise
    25	
    26	def test_noise_independent_of_batch_and_order():
    27	    shape = (4, 8, 8)
    28	    full = N.batch_noise(0, list(range(10)), shape)
    29	    for bs in (1, 3, 7):
    30	        parts = torch.cat([N.batch_noise(0, list(range(i, min(i + bs, 10))), shape)
    31	                           for i in range(0, 10, bs)])
    32	        assert torch.equal(parts, full)
    33	    rev = N.batch_noise(0, list(range(9, -1, -1)), shape)
    34	    assert torch.equal(rev.flip(0), full)
    35	    # global RNG state must not matter
    36	    torch.manual_seed(123)
    37	    assert torch.equal(N.image_noise(0, 4, shape), full[4])
    38	
    39	
    40	def test_noise_differs_across_seeds_and_indices():
    41	    shape = (4, 8, 8)
    42	    a = N.image_noise(0, 0, shape)
    43	    assert not torch.equal(a, N.image_noise(0, 1, shape))
    44	    assert not torch.equal(a, N.image_noise(1, 0, shape))
    45	    assert not torch.equal(N.image_noise(1, 0, shape), N.image_noise(0, N.SEED_STRIDE - 1, shape))
    46	
    47	
    48	# --------------------------------------------------------------------------- pairing
    49	
    50	def _img(path, size=8):
    51	    Image.fromarray(np.zeros((size, size, 3), np.uint8)).save(path)
    52	
    53	
    54	def test_pairing_ok_and_sorted(tmp_path):
    55	    lq, hq = tmp_path / 'lq', tmp_path / 'hq'
    56	    lq.mkdir(), hq.mkdir()
    57	    for s in ('b', 'a', 'c'):
    58	        _img(lq / f'{s}.png')
    59	        _img(hq / f'{s}.jpg')
    60	    pairs = D.list_pairs(str(lq), str(hq), expected=3)
    61	    assert [p[0] for p in pairs] == ['a', 'b', 'c']
    62	
    63	
    64	def test_pairing_asserts_fire(tmp_path):
    65	    lq, hq = tmp_path / 'lq', tmp_path / 'hq'
    66	    lq.mkdir(), hq.mkdir()
    67	    for s in ('a', 'b'):
    68	        _img(lq / f'{s}.png')
    69	    _img(hq / 'a.png')
    70	    _img(hq / 'z.png')
    71	    with pytest.raises(AssertionError, match='unpaired'):
    72	        D.list_pairs(str(lq), str(hq))
    73	    os.remove(hq / 'z.png')
    74	    _img(hq / 'b.png')
    75	    with pytest.raises(AssertionError, match='expected 5'):
    76	        D.list_pairs(str(lq), str(hq), expected=5)
    77	
    78	
    79	# --------------------------------------------------------------------------- metrics
    80	
    81	def test_psnr_matches_hand_computation():
    82	    from looped_eval.metrics import Metrics
    83	    rng = np.random.default_rng(0)
    84	    a = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
    85	    b = np.clip(a.astype(int) + rng.integers(-20, 21, a.shape), 0, 255).astype(np.uint8)
    86	    m = Metrics(['psnr_rgb', 'psnr_y'], 'cpu')
    87	    s = m([a], [b])
    88	    af, bf = a / 255.0, b / 255.0
    89	    rgb = 10 * np.log10(1.0 / np.mean((af - bf) ** 2))
    90	    w = np.array([65.481, 128.553, 24.966]) / 255.0  # BT.601 Y, [0,1] scale (+16/255 cancels)
    91	    y = 10 * np.log10(1.0 / np.mean(((af - bf) @ w) ** 2))
    92	    assert s['psnr_rgb'][0] == pytest.approx(rgb, abs=1e-3)
    93	    assert s['psnr_y'][0] == pytest.approx(y, abs=1e-3)
    94	
    95	
    96	# --------------------------------------------------------------------------- strict loading
    97	
    98	def _tiny_args():
    99	    return argparse.Namespace(
   100	        resolution=32, patch_size=2, dim=64, depth=2, num_heads=4, mlp_ratio=4, enc_dim=16,
   101	        encdim_ratio=3, auxiliary_time_cond=True, use_qknorm=True, use_swiglu=True, use_rope=True,
   102	        use_rmsnorm=True, wo_shift=False, layer_dinov2b_list=[0], ae_type='sd2')
   103	
   104	
   105	def test_strict_loading_rejects_unexpected_and_missing():
   106	    sd = P.LightningDiT(**_tiny_kwargs()).state_dict()
   107	    P.build_model(_tiny_args(), sd)  # exact key set loads
   108	    bad = dict(sd, extra_key=torch.zeros(1))
   109	    with pytest.raises(RuntimeError, match='Unexpected'):
   110	        P.build_model(_tiny_args(), bad)
   111	    missing = dict(sd)
   112	    missing.pop(next(iter(missing)))
   113	    with pytest.raises(RuntimeError, match='Missing'):
   114	        P.build_model(_tiny_args(), missing)
   115	
   116	
   117	def _tiny_kwargs(**extra):
   118	    return P.model_kwargs(_tiny_args(), **extra)
   119	
   120	
   121	def test_loop_fuse_built_only_when_present():
   122	    LightningDiT = P.LightningDiT
   123	    plain = LightningDiT(**_tiny_kwargs()).state_dict()
   124	    m = P.build_model(_tiny_args(), plain)
   125	    assert not m.has_loop_fuse and not any(k.startswith('loop_fuse') for k in m.state_dict())
   126	    if 'loop_fuse' not in inspect.signature(LightningDiT.__init__).parameters:
   127	        sd = dict(plain, **{'loop_fuse.weight': torch.zeros(64, 64), 'loop_fuse.bias': torch.zeros(64)})
   128	        with pytest.raises(AssertionError, match='no loop_fuse argument'):
   129	            P.build_model(_tiny_args(), sd)
   130	        pytest.skip('LightningDiT has no loop_fuse yet; only the refusal path is tested')
   131	    looped = LightningDiT(**_tiny_kwargs(loop_fuse=True)).state_dict()
   132	    m = P.build_model(_tiny_args(), looped)
   133	    assert m.has_loop_fuse and 'loop_fuse.weight' in m.state_dict()
   134	
   135	
   136	def test_loop_args_from_args_json():
   137	    plain = P.LightningDiT(**_tiny_kwargs()).state_dict()
   138	    looped = P.LightningDiT(**_tiny_kwargs(loop_fuse=True)).state_dict()
   139	    # loop_state_norm recorded in args.json reaches the model
   140	    a = _tiny_args()
   141	    a.loop, a.loop_state_norm, a.loop_max_depth, a.loop_fuse_lr_mult = True, 'rms', 4, 1.0
   142	    m = P.build_model(a, looped)
   143	    assert m.loop_state_norm == 'rms' and m.loop_kwargs == {'loop_fuse': True, 'loop_state_norm': 'rms'}
   144	    # absent -> ctor default
   145	    assert P.build_model(_tiny_args(), looped).loop_state_norm == 'none'
   146	    # unknown loop-related key -> loud failure
   147	    b = _tiny_args()
   148	    b.loop_feedback = 'hq'
   149	    with pytest.raises(ValueError, match='unrecognised loop-related'):
   150	        P.build_model(b, plain)
   151	    # args.json loop flag disagreeing with the weights -> failure
   152	    c = _tiny_args()
   153	    c.loop = True
   154	    with pytest.raises(ValueError, match='lack loop_fuse'):
   155	        P.build_model(c, plain)
   156	    c.loop = False
   157	    with pytest.raises(ValueError, match='contain loop_fuse'):
   158	        P.build_model(c, looped)
   159	
   160	
   161	def test_resolve_checkpoint_run_layout(tmp_path):
   162	    run = tmp_path / 'A_loop_rms' / 'ldit_distill_bs032_x'
   163	    w = run / 'checkpoints' / 'checkpoint-00000500' / 'clean_weights'
   164	    w.mkdir(parents=True)
   165	    (run / 'args.json').write_text('{}')
   166	    for f in ('ema_model.safetensors', 'model.safetensors'):
   167	        (w / f).write_bytes(b'')
   168	    path, args_json, tag = P.resolve_checkpoint(str(run), 500, 'raw')
   169	    assert path == str(w / 'model.safetensors')
   170	    assert tag == 'A_loop_rms_step500_raw'  # run name, not the shared ldit_distill_... dir name
   171	    assert P.resolve_checkpoint(str(run), 500, 'ema')[0] == str(w / 'ema_model.safetensors')
   172	    with pytest.raises(AssertionError):
   173	        P.resolve_checkpoint(str(run), 1000)
   174	
   175	
   176	# --------------------------------------------------------------------------- resume
   177	
   178	class _FakePipe:
   179	    shared_sampler = False
   180	
   181	    def __init__(self):
   182	        self.calls = 0
   183	        self.model = argparse.Namespace(has_loop_fuse=False, loop_kwargs={})
   184	
   185	    load_inputs = staticmethod(P.Pipeline.load_inputs)
   186	
   187	    def encode(self, imgs):
   188	        return torch.zeros(len(imgs), 4, 4, 4), None
   189	
   190	    def sample(self, lq_latent, z_fea, noise, n_steps, n_loops, diagnostics):
   191	        self.calls += 1
   192	        return noise, None
   193	
   194	    def decode(self, z):
   195	        return torch.zeros(z.shape[0], 3, 32, 32)
   196	
   197	
   198	class _FakeMetrics:
   199	    value = 1.0
   200	
   201	    def __call__(self, sr, hq, names):
   202	        return {n: [self.value] * len(sr) for n in names}
   203	
   204	
   205	def _fake_setup(tmp_path, monkeypatch):
   206	    import eval_looped as E
   207	    lq, hq = tmp_path / 'lq', tmp_path / 'hq'
   208	    lq.mkdir(), hq.mkdir()
   209	    for s in ('a', 'b', 'c'):
   210	        _img(lq / f'{s}.png', 8)
   211	        _img(hq / f'{s}.png', 32)
   212	    monkeypatch.setitem(D.DATASETS, 'toy', (str(lq), str(hq), 4, 3))
   213	    monkeypatch.setitem(E.DATASETS, 'toy', (str(lq), str(hq), 4, 3))
   214	    ck = tmp_path / 'ck'
   215	    (ck / 'checkpoints').mkdir(parents=True)
   216	    (ck / 'args.json').write_text(json.dumps({}))
   217	    (ck / 'checkpoints' / 'ema_model.safetensors').write_bytes(b'')
   218	    fake = _FakePipe()
   219	    fake.metrics = _FakeMetrics()
   220	    monkeypatch.setattr(E, 'Pipeline', lambda *a, **k: fake)
   221	    monkeypatch.setattr(E, 'Metrics', lambda *a, **k: fake.metrics)
   222	    argv = ['eval_looped.py', '--ckpt', str(ck), '--datasets', 'toy', '--seeds', '0', '1',
   223	            '--color_fix', 'nofix', '--out_dir', str(tmp_path / 'out'), '--batch_size', '2',
   224	            '--save_images', '0', '--device', 'cpu']
   225	    return E, fake, argv
   226	
   227	
   228	def test_resume_skips_finished_units(tmp_path, monkeypatch):
   229	    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
   230	    monkeypatch.setattr(sys, 'argv', argv)
   231	    E.main()
   232	    assert fake.calls == 4  # 2 seeds x 2 batches
   233	    out = tmp_path / 'out' / 'ck_ema' / 'toy'
   234	    assert (out / 'seed0_steps1_loops1_nofix.summary.json').exists()
   235	    assert len((out / 'seed1_steps1_loops1_nofix.jsonl').read_text().splitlines()) == 3
   236	    E.main()
   237	    assert fake.calls == 4  # everything done: no new sampling
   238	    os.remove(out / 'seed1_steps1_loops1_nofix.summary.json')
   239	    E.main()
   240	    assert fake.calls == 6  # only seed 1 rerun
   241	
   242	
   243	def test_refuses_loops_without_loop_fuse(tmp_path, monkeypatch):
   244	    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
   245	    monkeypatch.setattr(sys, 'argv', argv + ['--n_loops', '1', '2'])
   246	    with pytest.raises(SystemExit):
   247	        E.main()
   248	
   249	
   250	def _run(E, monkeypatch, argv):
   251	    monkeypatch.setattr(sys, 'argv', argv)
   252	    E.main()
   253	
   254	
   255	def test_manifest_mismatch_fails_loudly(tmp_path, monkeypatch):
   256	    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
   257	    _run(E, monkeypatch, argv)
   258	    out = tmp_path / 'out' / 'ck_ema' / 'toy'
   259	    assert json.loads((out / 'seed0_steps1_loops1_nofix.summary.json').read_text())['manifest']['seed'] == 0
   260	    # different weights / config under the same tag: must not be skipped silently
   261	    (tmp_path / 'ck' / 'args.json').write_text(json.dumps({'loop': False}))
   262	    with pytest.raises(SystemExit, match='different manifest.*args_json_sha256'):
   263	        _run(E, monkeypatch, argv)
   264	    (tmp_path / 'ck' / 'args.json').write_text(json.dumps({}))
   265	    # different metric set (NIQE/MANIQA off) for an existing unit: also a mismatch
   266	    with pytest.raises(SystemExit, match='different manifest.*metrics'):
   267	        _run(E, monkeypatch, argv + ['--nr_extra_seed', '-1'])
   268	    assert fake.calls == 4
   269	
   270	
   271	def test_legacy_units_need_flag(tmp_path, monkeypatch):
   272	    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
   273	    out = tmp_path / 'out' / 'ck_ema' / 'toy'
   274	    out.mkdir(parents=True)
   275	    for s in (0, 1):
   276	        (out / f'seed{s}_steps1_loops1_nofix.summary.json').write_text(json.dumps({'metrics': {}}))
   277	    with pytest.raises(SystemExit, match='legacy'):
   278	        _run(E, monkeypatch, argv)
   279	    _run(E, monkeypatch, argv + ['--accept_legacy'])
   280	    assert fake.calls == 0
   281	
   282	
   283	def test_nonfinite_metric_rejected(tmp_path, monkeypatch):
   284	    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
   285	    fake.metrics.value = float('nan')
   286	    with pytest.raises(ValueError, match='non-finite'):
   287	        _run(E, monkeypatch, argv)
   288	    assert not list((tmp_path / 'out').rglob('*.summary.json'))
   289	    assert not list((tmp_path / 'out').rglob('*.jsonl'))
   290	
   291	
   292	def test_nr_metric_seed_selection(tmp_path, monkeypatch):
   293	    E, fake, argv = _fake_setup(tmp_path, monkeypatch)
   294	    base = [x for x in argv]
   295	    i = base.index('--seeds')
   296	    base[i + 1:i + 3] = ['1', '2']  # seeds 1 2
   297	    with pytest.raises(SystemExit):  # explicit NR seed not among --seeds
   298	        _run(E, monkeypatch, base + ['--nr_extra_seed', '0'])
   299	    _run(E, monkeypatch, base)  # default: first requested seed
   300	    out = tmp_path / 'out' / 'ck_ema' / 'toy'
   301	    m1 = json.loads((out / 'seed1_steps1_loops1_nofix.summary.json').read_text())['metrics']
   302	    m2 = json.loads((out / 'seed2_steps1_loops1_nofix.summary.json').read_text())['metrics']
   303	    assert 'niqe' in m1 and 'maniqa' in m1 and 'niqe' not in m2 and 'maniqa' not in m2
   304	
   305	
   306	def test_default_protocol(monkeypatch):
   307	    import eval_looped as E
   308	    monkeypatch.setattr(sys, 'argv', ['eval_looped.py', '--ckpt', 'x'])
   309	    a = E.parse()
   310	    assert a.color_fix == ['adain'] and a.seeds == [0, 1, 2] and a.nr_extra_seed == 0
   311	
   312	
   313	def test_crosscheck_verdict():
   314	    sys.path.insert(0, os.path.join(ROOT, 'stage0'))
   315	    import crosscheck_upstream as X
   316	    a = np.zeros((4, 4, 3), np.uint8)
   317	    b = a.copy()
   318	    b[0, 0, 0] = 1
   319	    assert X.image_diff(a, a)[0] == 0 and X.image_diff(a, b)[0] == 1
   320	    assert X.verdict([0, 0]) and not X.verdict([0, 1]) and not X.verdict([])
   321	
   322	
   323	def test_equivalence_diff_rejects_nan():
   324	    sys.path.insert(0, os.path.join(ROOT, 'stage0'))
   325	    import assert_equivalence as AE
   326	    x = torch.zeros(3)
   327	    assert AE.max_abs_diff(x, x) == 0.0
   328	    assert AE.max_abs_diff(torch.tensor([0., float('nan'), 0.]), x) == float('inf')
   329	    assert max(0.0, AE.max_abs_diff(x, torch.tensor([float('inf'), 0., 0.]))) > 0

exec
/bin/bash -lc 'for f in stage0/*.py; do echo "$f"; nl -ba "$f"; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
stage0/assert_equivalence.py
     1	"""A looped model loaded from the released student (only loop_fuse.* missing, zero-initialised)
     2	must give the same output as the un-looped model for every n_loops, on real inputs.
     3	
     4	Loads the student twice: plain (strict), and with loop_fuse=True (strict except exactly the two
     5	loop_fuse keys, which keep their zero init). Compares the one-step latent for n_loops in
     6	{1,2,4,8} with the plain model's, and also each pass's hidden state with the plain pass.
     7	Exits non-zero on any mismatch above --tol (default 0: bit-exact).
     8	
     9	  CUDA_VISIBLE_DEVICES=6 python stage0/assert_equivalence.py --data realsr:16
    10	"""
    11	import sys
    12	
    13	import torch
    14	from safetensors.torch import load_file
    15	
    16	from common import base_parser, iter_data, Pipeline, resolve_checkpoint, onestep_inputs, write_json
    17	from looped_eval.pipeline import LightningDiT, model_kwargs
    18	
    19	
    20	def max_abs_diff(a, b):
    21	    """max |a - b|, or inf if either tensor has a non-finite value (so NaN can never pass)."""
    22	    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
    23	        return float('inf')
    24	    return float((a - b).abs().max())
    25	
    26	
    27	def main():
    28	    p = base_parser('/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/assert_equivalence.json')
    29	    p.add_argument('--loops', type=int, nargs='+', default=[1, 2, 4, 8])
    30	    p.add_argument('--tol', type=float, default=0.0)
    31	    p.set_defaults(data=['realsr:16'])
    32	    a = p.parse_args()
    33	    w, j, tag = resolve_checkpoint(a.ckpt)
    34	    pipe = Pipeline(w, j, a.device)  # plain student (strict load)
    35	    assert not pipe.model.has_loop_fuse
    36	    sd = load_file(w)
    37	    # Looped model from released weights: only loop_fuse.* may be missing (kept at zero init).
    38	    looped = LightningDiT(**model_kwargs(pipe.args, loop_fuse=True))
    39	    res = looped.load_state_dict(sd, strict=False)
    40	    assert sorted(res.missing_keys) == ['loop_fuse.bias', 'loop_fuse.weight'], res.missing_keys
    41	    assert not res.unexpected_keys, res.unexpected_keys
    42	    assert float(looped.loop_fuse.weight.abs().max()) == 0 and float(looped.loop_fuse.bias.abs().max()) == 0
    43	    looped = looped.to(a.device).eval()
    44	    looped.forward = looped.forward_flexible
    45	    worst = {L: 0.0 for L in a.loops}
    46	    worst_hidden = {L: 0.0 for L in a.loops}
    47	    n = 0
    48	    for ds, idx, batch, scale in iter_data(a.data, a.batch_size):
    49	        _, lq_latent, z_fea, noise = onestep_inputs(pipe, batch, idx, scale, a.seed)
    50	        B = lq_latent.shape[0]
    51	        inp = torch.cat([lq_latent, noise], 1)
    52	        t, r = torch.ones(B, device=a.device), torch.zeros(B, device=a.device)
    53	        with torch.no_grad():
    54	            ref = pipe.model(inp, t, r, z_fea)
    55	            ref_h = pipe.model(inp, t, r, z_fea, return_passes=True)[1]['hidden'][0]
    56	            for L in a.loops:
    57	                out, passes = looped(inp, t, r, z_fea, n_loops=L, return_passes=True)
    58	                worst[L] = max(worst[L], max_abs_diff(out, ref))
    59	                worst_hidden[L] = max(worst_hidden[L], max(max_abs_diff(h, ref_h) for h in passes['hidden']))
    60	        n += B
    61	        print(ds, idx[-1] + 1, worst, flush=True)
    62	    ok = n > 0 and all(v <= a.tol for v in list(worst.values()) + list(worst_hidden.values()))
    63	    fin = lambda d: {L: (v if v != float('inf') else 'non-finite') for L, v in d.items()}  # noqa: E731
    64	    write_json(a.out, {'tag': tag, 'n_images': n, 'data': a.data, 'tol': a.tol, 'pass': ok,
    65	                       'max_abs_out_diff': fin(worst), 'max_abs_hidden_diff_any_pass': fin(worst_hidden)})
    66	    print('EQUIVALENCE', 'PASS' if ok else 'FAIL')
    67	    sys.exit(0 if ok else 1)
    68	
    69	
    70	if __name__ == '__main__':
    71	    main()
stage0/block_probe.py
     1	"""Stage 0 item 3: block probe of the released one-step student (no training).
     2	
     3	For each of the `depth` blocks, apply final_layer + unpatchify to the hidden state after that block,
     4	form the HQ latent estimate z_hat_i = noise - u_i (one step, t=1 -> r=0), and report per block:
     5	  rel_to_final_i = ||z_hat_i - z_hat_final|| / ||z_hat_final||
     6	  rel_to_gt_i    = ||z_hat_i - z_gt|| / ||z_gt||     (z_gt = VAE posterior-mode latent of HQ)
     7	and, for the first --decode_n images of each dataset, decoded PSNR(Y, ycbcr)/LPIPS vs HQ after
     8	the colour fix. The last block's estimate is checked against the shared sampler's output.
     9	
    10	  CUDA_VISIBLE_DEVICES=6 python stage0/block_probe.py --out /mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/block_probe.json
    11	"""
    12	import numpy as np
    13	import torch
    14	
    15	from common import (base_parser, iter_data, Pipeline, resolve_checkpoint, onestep_inputs, prelude,
    16	                    head, rel, hq_latent, load_hq_u8, to_uint8, color_fix, write_json)
    17	
    18	
    19	def main():
    20	    p = base_parser('/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/block_probe.json')
    21	    p.add_argument('--decode_n', type=int, default=16)
    22	    a = p.parse_args()
    23	    w, j, tag = resolve_checkpoint(a.ckpt)
    24	    pipe = Pipeline(w, j, a.device)
    25	    from looped_eval.metrics import Metrics
    26	    metrics = Metrics(['psnr_y', 'lpips'], a.device)
    27	    m = pipe.model
    28	    acc = {}
    29	    for ds, idx, batch, scale in iter_data(a.data, a.batch_size):
    30	        r = acc.setdefault(ds, {'to_final': [], 'to_gt': [], 'dec_psnr_y': [], 'dec_lpips': [],
    31	                                'final_vs_sampler_max_abs': 0.0})
    32	        inputs, lq_latent, z_fea, noise = onestep_inputs(pipe, batch, idx, scale, a.seed)
    33	        B = lq_latent.shape[0]
    34	        t, rr = torch.ones(B, device=a.device), torch.zeros(B, device=a.device)
    35	        with torch.no_grad():
    36	            x0, c0, c, z = prelude(m, torch.cat([lq_latent, noise], 1), t, rr, z_fea)
    37	            x, est = x0, []
    38	            for blk in m.blocks:
    39	                x = blk(x, c0, z, m.feat_rope)
    40	                est.append(noise - head(m, x, c))
    41	            ref, _ = pipe.sample(lq_latent, z_fea, noise, 1, 1)
    42	            zgt = hq_latent(pipe, [q[2] for q in batch])
    43	        r['final_vs_sampler_max_abs'] = max(r['final_vs_sampler_max_abs'],
    44	                                            float((est[-1] - ref).abs().max()))
    45	        r['to_final'].append(np.stack([rel(e, est[-1]) for e in est], 1))  # (B, depth)
    46	        r['to_gt'].append(np.stack([rel(e, zgt) for e in est], 1))
    47	        dec = [k for k, i in enumerate(idx) if i < a.decode_n]
    48	        if dec:
    49	            hq = load_hq_u8([batch[k][2] for k in dec])
    50	            ps, lp = [], []
    51	            for e in est:
    52	                outs = to_uint8(pipe.decode(e[dec]))
    53	                fixed = [color_fix(o, inputs[k], a.color_fix) for o, k in zip(outs, dec)]
    54	                s = metrics(fixed, hq)
    55	                ps.append(s['psnr_y'])
    56	                lp.append(s['lpips'])
    57	            r['dec_psnr_y'].append(np.array(ps).T)  # (n_dec, depth)
    58	            r['dec_lpips'].append(np.array(lp).T)
    59	        print(ds, idx[-1] + 1, flush=True)
    60	    out = {'tag': tag, 'seed': a.seed, 'color_fix': a.color_fix, 'data': a.data, 'per_dataset': {}}
    61	    for ds, r in acc.items():
    62	        out['per_dataset'][ds] = {
    63	            'n_images': int(sum(x.shape[0] for x in r['to_final'])),
    64	            'final_vs_sampler_max_abs': r['final_vs_sampler_max_abs'],
    65	            'rel_to_final_per_block': np.concatenate(r['to_final']).mean(0).tolist(),
    66	            'rel_to_gt_per_block': np.concatenate(r['to_gt']).mean(0).tolist(),
    67	            'decoded_n': int(sum(x.shape[0] for x in r['dec_psnr_y'])),
    68	            'decoded_psnr_y_per_block': np.concatenate(r['dec_psnr_y']).mean(0).tolist(),
    69	            'decoded_lpips_per_block': np.concatenate(r['dec_lpips']).mean(0).tolist(),
    70	        }
    71	    write_json(a.out, out)
    72	
    73	
    74	if __name__ == '__main__':
    75	    main()
stage0/common.py
     1	"""Shared helpers for the stage 0 diagnostics (no training).
     2	
     3	Data: by default the first 200 pairs of satext_lv2 plus all of realsr, seed 0, with the same
     4	per-image noise as eval_looped.py. Every script writes one JSON to --out.
     5	"""
     6	import argparse
     7	import json
     8	import os
     9	import sys
    10	
    11	import numpy as np
    12	import torch
    13	from PIL import Image
    14	
    15	sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    16	from looped_eval.pipeline import Pipeline, resolve_checkpoint, to_uint8, color_fix  # noqa: E402,F401
    17	from looped_eval.data import dataset_pairs  # noqa: E402
    18	from looped_eval.noise import batch_noise  # noqa: E402
    19	
    20	DEFAULT_DATA = ['satext_lv2:200', 'realsr']
    21	
    22	
    23	def base_parser(out_default):
    24	    p = argparse.ArgumentParser()
    25	    p.add_argument('--ckpt', default='preset/ckpts/VOSR_0.5B_os')
    26	    p.add_argument('--data', nargs='+', default=DEFAULT_DATA, help='name or name:first_n')
    27	    p.add_argument('--seed', type=int, default=0)
    28	    p.add_argument('--batch_size', type=int, default=8)
    29	    p.add_argument('--color_fix', default='adain')  # locked protocol
    30	    p.add_argument('--device', default='cuda')
    31	    p.add_argument('--out', default=out_default)
    32	    return p
    33	
    34	
    35	def iter_data(specs, batch_size):
    36	    """Yields (dataset, indices, pairs_batch, scale)."""
    37	    for spec in specs:
    38	        name, _, n = spec.partition(':')
    39	        pairs, scale = dataset_pairs(name)
    40	        if n:
    41	            pairs = pairs[:int(n)]
    42	        for b0 in range(0, len(pairs), batch_size):
    43	            batch = pairs[b0:b0 + batch_size]
    44	            yield name, list(range(b0, b0 + len(batch))), batch, scale
    45	
    46	
    47	@torch.no_grad()
    48	def hq_latent(pipe, hq_paths):
    49	    """Ground-truth latent: HQ image through the same VAE encode (posterior mode, scaled)."""
    50	    from looped_eval.pipeline import encode_dispatch
    51	    from torchvision import transforms
    52	    hq = torch.stack([transforms.ToTensor()(Image.open(p).convert('RGB')) for p in hq_paths])
    53	    hq = hq.to(pipe.device) * 2.0 - 1.0
    54	    return encode_dispatch(pipe.vae, hq, pipe.args, pipe.device)[0]
    55	
    56	
    57	def load_hq_u8(paths):
    58	    return [np.asarray(Image.open(p).convert('RGB')) for p in paths]
    59	
    60	
    61	@torch.no_grad()
    62	def prelude(model, x, t, r, z):
    63	    """Everything forward_flexible does before the block stack (512x512 input -> stored RoPE)."""
    64	    assert x.shape[-1] // model.patch_size == model.x_embedder.img_size[0] // model.patch_size
    65	    x0 = model.x_embedder(x)
    66	    te = model.t_embedder(t)
    67	    re = model.r_embedder(r) * (t - r).unsqueeze(-1) if model.r_embedder is not None else 0
    68	    c = te + re
    69	    c0 = model.t_block(c)
    70	    if model.z_dims is not None and z is not None:
    71	        z = model.mlp_ca(model.layer_norm(z[0]))
    72	    return x0, c0, c, z
    73	
    74	
    75	@torch.no_grad()
    76	def head(model, h, c):
    77	    return model.unpatchify(model.final_layer(h, c))
    78	
    79	
    80	def rel(a, b):
    81	    """Per-sample ||a - b|| / ||b||."""
    82	    a, b = a.float().flatten(1), b.float().flatten(1)
    83	    return ((a - b).norm(dim=1) / b.norm(dim=1).clamp_min(1e-12)).cpu().numpy()
    84	
    85	
    86	def onestep_inputs(pipe, batch, idx, scale, seed):
    87	    inputs = pipe.load_inputs([p[1] for p in batch], scale)
    88	    lq_latent, z_fea = pipe.encode(inputs)
    89	    noise = batch_noise(seed, idx, lq_latent.shape[1:], pipe.device)
    90	    return inputs, lq_latent, z_fea, noise
    91	
    92	
    93	def write_json(path, obj):
    94	    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    95	    tmp = path + '.tmp'
    96	    with open(tmp, 'w') as f:
    97	        json.dump(obj, f, indent=1, allow_nan=False)
    98	    os.replace(tmp, path)
    99	    print('wrote', path)
stage0/crosscheck_upstream.py
     1	"""Cross-check looped_eval's pipeline against PNGs written by the unmodified released script.
     2	
     3	The released script seeds torch (manual_seed(seed)) once and draws torch.randn_like(lq_latent)
     4	on CUDA for each image in sorted order; no other CUDA random draw happens in between (VAE uses
     5	posterior mode, the model has no dropout). This script replays those draws, feeds them to
     6	looped_eval as the noise, and compares the resulting uint8 images with the released PNGs.
     7	
     8	  python stage0/crosscheck_upstream.py --lq_dir DIR --upstream_dir DIR --scale 4 --seed 42 \
     9	      --color_fix wavelet
    10	Exits 0 only if at least one image was compared and every image is bit-identical (max|diff| == 0).
    11	"""
    12	import argparse
    13	import os
    14	import sys
    15	
    16	import numpy as np
    17	import torch
    18	from PIL import Image
    19	
    20	sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    21	from looped_eval.pipeline import Pipeline, resolve_checkpoint, to_uint8, color_fix  # noqa: E402
    22	from looped_eval.data import IMG_EXTENSIONS  # noqa: E402
    23	
    24	
    25	def image_diff(mine, up):
    26	    """(max, mean, fraction of differing values) of |mine - up| for two uint8 HxWx3 arrays."""
    27	    assert mine.shape == up.shape, (mine.shape, up.shape)
    28	    d = np.abs(mine.astype(np.int16) - up.astype(np.int16))
    29	    return int(d.max()), float(d.mean()), float((d > 0).mean())
    30	
    31	
    32	def verdict(max_diffs):
    33	    """Pass only if something was compared and every image matched exactly."""
    34	    return len(max_diffs) > 0 and all(m == 0 for m in max_diffs)
    35	
    36	
    37	def main():
    38	    p = argparse.ArgumentParser()
    39	    p.add_argument('--ckpt', default='preset/ckpts/VOSR_0.5B_os')
    40	    p.add_argument('--lq_dir', required=True)
    41	    p.add_argument('--upstream_dir', required=True)
    42	    p.add_argument('--scale', type=int, default=4)
    43	    p.add_argument('--seed', type=int, default=42)
    44	    p.add_argument('--color_fix', required=True, choices=['wavelet', 'adain', 'nofix'],
    45	                   help='must equal the --align_method the upstream PNGs were made with')
    46	    p.add_argument('--batch_size', type=int, default=1)
    47	    a = p.parse_args()
    48	    w, j, _ = resolve_checkpoint(a.ckpt)
    49	    pipe = Pipeline(w, j, 'cuda')
    50	    files = [f for f in sorted(os.listdir(a.lq_dir)) if os.path.splitext(f)[1].lower() in IMG_EXTENSIONS]
    51	    if not files:
    52	        sys.exit(f'no images in {a.lq_dir}')
    53	    inputs = pipe.load_inputs([os.path.join(a.lq_dir, f) for f in files], a.scale)
    54	    lat = [pipe.encode([im])[0] for im in inputs]
    55	    torch.manual_seed(a.seed)
    56	    torch.cuda.manual_seed_all(a.seed)
    57	    noises = [torch.randn_like(x) for x in lat]  # same order and device as the released loop
    58	    max_diffs = []
    59	    for b0 in range(0, len(files), a.batch_size):
    60	        sl = slice(b0, b0 + a.batch_size)
    61	        lq_latent, z_fea = pipe.encode(inputs[sl])
    62	        z, _ = pipe.sample(lq_latent, z_fea, torch.cat(noises[sl]), 1, 1)
    63	        outs = to_uint8(pipe.decode(z))
    64	        for f, inp, o in zip(files[sl], inputs[sl], outs):
    65	            mine = color_fix(o, inp, a.color_fix)
    66	            up = np.asarray(Image.open(os.path.join(a.upstream_dir, os.path.splitext(f)[0] + '.png')).convert('RGB'))
    67	            mx, mn, frac = image_diff(mine, up)
    68	            max_diffs.append(mx)
    69	            print(f'{f}: max|diff|={mx} mean|diff|={mn:.5f} frac_px_diff={frac:.5f}', flush=True)
    70	    ok = verdict(max_diffs)
    71	    print(f'CROSSCHECK {"PASS" if ok else "FAIL"}: {len(max_diffs)} images, worst max|diff|={max(max_diffs)}')
    72	    sys.exit(0 if ok else 1)
    73	
    74	
    75	if __name__ == '__main__':
    76	    main()
stage0/repeat_skip.py
     1	"""Stage 0 item 4: repeat or skip a block span of the released student with no training.
     2	
     3	Variants of the block order (default span 8..19 inclusive):
     4	  normal: 0..27      repeat: 0..19, 8..19, 20..27      skip: 0..7, 20..27
     5	For each variant: latent change vs normal (||z - z_normal|| / ||z_normal||), latent distance to the
     6	ground-truth HQ latent, and decoded metrics vs HQ after the colour fix (PSNR/SSIM Y and RGB,
     7	LPIPS, DISTS, MUSIQ).
     8	
     9	  CUDA_VISIBLE_DEVICES=6 python stage0/repeat_skip.py --out /mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/repeat_skip.json
    10	"""
    11	import numpy as np
    12	import torch
    13	
    14	from common import (base_parser, iter_data, Pipeline, resolve_checkpoint, onestep_inputs, prelude,
    15	                    head, rel, hq_latent, load_hq_u8, to_uint8, color_fix, write_json)
    16	
    17	METRICS = ['psnr_y', 'psnr_rgb', 'ssim_y', 'ssim_rgb', 'lpips', 'dists', 'musiq']
    18	
    19	
    20	def orders(depth, lo, hi):
    21	    span = list(range(lo, hi + 1))
    22	    return {
    23	        'normal': list(range(depth)),
    24	        'repeat': list(range(hi + 1)) + span + list(range(hi + 1, depth)),
    25	        'skip': list(range(lo)) + list(range(hi + 1, depth)),
    26	    }
    27	
    28	
    29	def main():
    30	    p = base_parser('/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/repeat_skip.json')
    31	    p.add_argument('--span', type=int, nargs=2, default=[8, 19])
    32	    a = p.parse_args()
    33	    w, j, tag = resolve_checkpoint(a.ckpt)
    34	    pipe = Pipeline(w, j, a.device)
    35	    from looped_eval.metrics import Metrics
    36	    metrics = Metrics(METRICS, a.device)
    37	    m = pipe.model
    38	    ords = orders(len(m.blocks), *a.span)
    39	    acc = {}
    40	    for ds, idx, batch, scale in iter_data(a.data, a.batch_size):
    41	        inputs, lq_latent, z_fea, noise = onestep_inputs(pipe, batch, idx, scale, a.seed)
    42	        B = lq_latent.shape[0]
    43	        t, rr = torch.ones(B, device=a.device), torch.zeros(B, device=a.device)
    44	        hq = load_hq_u8([q[2] for q in batch])
    45	        with torch.no_grad():
    46	            x0, c0, c, z = prelude(m, torch.cat([lq_latent, noise], 1), t, rr, z_fea)
    47	            zgt = hq_latent(pipe, [q[2] for q in batch])
    48	            est = {}
    49	            for name, order in ords.items():
    50	                x = x0
    51	                for i in order:
    52	                    x = m.blocks[i](x, c0, z, m.feat_rope)
    53	                est[name] = noise - head(m, x, c)
    54	        for name, e in est.items():
    55	            r = acc.setdefault(ds, {}).setdefault(name, {'rel_to_normal': [], 'rel_to_gt': [],
    56	                                                          **{k: [] for k in METRICS}})
    57	            r['rel_to_normal'].append(rel(e, est['normal']))
    58	            r['rel_to_gt'].append(rel(e, zgt))
    59	            outs = to_uint8(pipe.decode(e))
    60	            fixed = [color_fix(o, inp, a.color_fix) for o, inp in zip(outs, inputs)]
    61	            s = metrics(fixed, hq)
    62	            for k in METRICS:
    63	                r[k].extend(s[k])
    64	        print(ds, idx[-1] + 1, flush=True)
    65	    out = {'tag': tag, 'seed': a.seed, 'color_fix': a.color_fix, 'data': a.data, 'span': a.span,
    66	           'orders': ords, 'per_dataset': {
    67	               ds: {name: {k: float(np.mean(np.concatenate(v) if k.startswith('rel') else v))
    68	                           for k, v in r.items()} for name, r in d.items()}
    69	               for ds, d in acc.items()}}
    70	    write_json(a.out, out)
    71	
    72	
    73	if __name__ == '__main__':
    74	    main()
stage0/repro_variants.py
     1	"""Stage 0 item 1 follow-up: which released-pipeline choice could explain a reproduction gap?
     2	
     3	Runs the released student (seed 0, one step) under pipeline variants and reports PSNR/SSIM
     4	(Y ycbcr and RGB), LPIPS, DISTS, MUSIQ per variant and colour fix:
     5	  base          released path (posterior mode, light decoder)
     6	  stock_decoder SD2 VAE decoder instead of the light decoder
     7	  post_sample   VAE posterior .sample() instead of .mode() (CPU generator, seed 0 + image index)
     8	
     9	  CUDA_VISIBLE_DEVICES=6 python stage0/repro_variants.py --data realsr screensr
    10	"""
    11	import numpy as np
    12	import torch
    13	
    14	from common import (base_parser, iter_data, Pipeline, resolve_checkpoint, onestep_inputs,
    15	                    load_hq_u8, to_uint8, color_fix, write_json)
    16	from looped_eval.noise import image_noise
    17	
    18	METRICS = ['psnr_y', 'psnr_rgb', 'ssim_y', 'ssim_rgb', 'lpips', 'dists', 'musiq']
    19	FIXES = ['wavelet', 'adain', 'nofix']
    20	
    21	
    22	@torch.no_grad()
    23	def encode_sample(pipe, inputs, idx):
    24	    from torchvision import transforms
    25	    lq = torch.stack([transforms.ToTensor()(im) for im in inputs]).to(pipe.device) * 2.0 - 1.0
    26	    post = pipe.vae.encode(lq).latent_dist
    27	    eps = torch.stack([image_noise(10_000 + 0, i, post.mean.shape[1:]) for i in idx]).to(pipe.device)
    28	    return (post.mean + post.std * eps) * pipe.vae.config.scaling_factor
    29	
    30	
    31	def main():
    32	    p = base_parser('/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/repro_variants.json')
    33	    p.set_defaults(data=['realsr', 'screensr'])
    34	    a = p.parse_args()
    35	    w, j, tag = resolve_checkpoint(a.ckpt)
    36	    pipe = Pipeline(w, j, a.device)
    37	    from looped_eval.metrics import Metrics
    38	    metrics = Metrics(METRICS, a.device)
    39	    sf = pipe.vae.config.scaling_factor
    40	    acc = {}
    41	    for ds, idx, batch, scale in iter_data(a.data, a.batch_size):
    42	        inputs, lq_latent, z_fea, noise = onestep_inputs(pipe, batch, idx, scale, a.seed)
    43	        hq = load_hq_u8([q[2] for q in batch])
    44	        with torch.no_grad():
    45	            z, _ = pipe.sample(lq_latent, z_fea, noise, 1, 1)
    46	            zs, _ = pipe.sample(encode_sample(pipe, inputs, idx), z_fea, noise, 1, 1)
    47	            px = {'base': pipe.decode(z),
    48	                  'stock_decoder': pipe.vae.decode(z / sf).sample.clamp(-1, 1),
    49	                  'post_sample': pipe.decode(zs)}
    50	        for var, x in px.items():
    51	            outs = to_uint8(x)
    52	            for cf in FIXES:
    53	                fixed = [color_fix(o, inp, cf) for o, inp in zip(outs, inputs)]
    54	                s = metrics(fixed, hq)
    55	                r = acc.setdefault(ds, {}).setdefault(f'{var}/{cf}', {k: [] for k in METRICS})
    56	                for k in METRICS:
    57	                    r[k].extend(s[k])
    58	        print(ds, idx[-1] + 1, flush=True)
    59	    out = {'tag': tag, 'seed': a.seed, 'per_dataset': {
    60	        ds: {v: {k: float(np.mean(x)) for k, x in r.items()} for v, r in d.items()} for ds, d in acc.items()}}
    61	    write_json(a.out, out)
    62	
    63	
    64	if __name__ == '__main__':
    65	    main()
stage0/teacher_gap.py
     1	"""Stage 0 item 5: teacher (VOSR_0.5B_ms, multi-step CFG) vs one-step student from the same noise/LQ.
     2	
     3	Teacher sampling is the shared VOSR.sample_multistep_fm, as inference_vosr.py calls it, with the
     4	teacher built with auxiliary_time_cond=False (as inference_vosr.py does).
     5	
     6	Which teacher: the one the student was distilled toward, because the gap is meant to measure loss
     7	set B's headroom. The released distillation target (vosr.py _teacher_target with
     8	_prepare_cfg_conditions_distill) uses the STUDENT's config: guidance omega = student cfg_scale (0.5)
     9	and weak-condition strength = student weak_cond_strength_aelq (0.1). Defaults here follow that:
    10	--cfg_scale 0.5 and --weak_strength = the student's weak_cond_strength_aelq.
    11	Differences from the released code, for the record:
    12	  * inference_vosr.py's own effective cfg_scale is 2.0 (CLI default; teacher args.json also 2.0);
    13	    the README's benchmark presets are -0.5 (RealSR) and 0.5 (ScreenSR). Sensitivity pass:
    14	    --cfg_scale 2.0 and --cfg_scale -0.5 (output file names carry cfg and weak strength).
    15	  * sample_multistep_fm ignores --weak_cond_strength_aelq and uses the mean of
    16	    weak_cond_strength_aelq_list = 0.15; --weak_strength W sets that list to [W, W], i.e. a fixed W.
    17	  * The distillation target's conditional branch sees a lightly noised LQ latent (lq_noised);
    18	    sample_multistep_fm's sees the clean LQ latent. Not changed here (shared sampler).
    19	The guidance scale and weak strength used are recorded in the output JSON.
    20	Reports, per dataset: metrics vs HQ for teacher and student, and teacher-student distance
    21	(latent relative L2, PSNR-Y and LPIPS between the two decoded+colour-fixed outputs).
    22	
    23	  CUDA_VISIBLE_DEVICES=6 python stage0/teacher_gap.py            # cfg 0.5, weak = student's (0.1)
    24	  CUDA_VISIBLE_DEVICES=6 python stage0/teacher_gap.py --cfg_scale 2.0
    25	"""
    26	import argparse
    27	
    28	import numpy as np
    29	import torch
    30	from safetensors.torch import load_file
    31	
    32	from common import (base_parser, iter_data, Pipeline, resolve_checkpoint, onestep_inputs, rel,
    33	                    load_hq_u8, to_uint8, color_fix, write_json)
    34	from looped_eval.pipeline import build_model, load_run_args, VOSR
    35	
    36	METRICS = ['psnr_y', 'psnr_rgb', 'ssim_y', 'ssim_rgb', 'lpips', 'dists', 'musiq']
    37	
    38	
    39	def main():
    40	    p = base_parser(None)
    41	    p.add_argument('--teacher', default='preset/ckpts/VOSR_0.5B_ms')
    42	    p.add_argument('--teacher_steps', type=int, default=25)
    43	    p.add_argument('--cfg_scale', type=float, default=0.5)
    44	    p.add_argument('--weak_strength', type=float, default=None,
    45	                   help="default: the student's weak_cond_strength_aelq (distillation target)")
    46	    a = p.parse_args()
    47	    w, j, tag = resolve_checkpoint(a.ckpt)
    48	    pipe = Pipeline(w, j, a.device)
    49	    if a.weak_strength is None:
    50	        a.weak_strength = float(pipe.args.weak_cond_strength_aelq)
    51	    if a.out is None:
    52	        a.out = (f'/mnt/sdf/hyunbin/LoopedVOSR/eval/stage0/'
    53	                 f'teacher_gap_cfg{a.cfg_scale:g}_weak{a.weak_strength:g}.json')
    54	    tw, tj, ttag = resolve_checkpoint(a.teacher)
    55	    targs = load_run_args(tj)
    56	    targs.weak_cond_strength_aelq_list = [a.weak_strength, a.weak_strength]  # sampler uses their mean
    57	    teacher = build_model(targs, load_file(tw), auxiliary_time_cond=False).to(a.device).eval()
    58	    teacher.forward = teacher.forward_flexible
    59	    tvosr = VOSR(time_dist=targs.time_dist, cfg_ratio=targs.cfg_ratio, cfg_scale=a.cfg_scale,
    60	                 interp_type=targs.interp_type, accelerator=argparse.Namespace(device=torch.device(a.device)),
    61	                 t_start=getattr(targs, 't_start', 0.0), t_end=getattr(targs, 't_end', 1.0), args=targs)
    62	    from looped_eval.metrics import Metrics
    63	    metrics = Metrics(METRICS, a.device)
    64	    acc = {}
    65	    for ds, idx, batch, scale in iter_data(a.data, a.batch_size):
    66	        inputs, lq_latent, z_fea, noise = onestep_inputs(pipe, batch, idx, scale, a.seed)
    67	        hq = load_hq_u8([q[2] for q in batch])
    68	        with torch.no_grad():
    69	            zs, _ = pipe.sample(lq_latent, z_fea, noise, 1, 1)
    70	            zt = tvosr.sample_multistep_fm(teacher, lq_latent, venc_fea=z_fea,
    71	                                           n_steps=a.teacher_steps, noise=noise)
    72	        imgs = {}
    73	        for name, zz in (('student', zs), ('teacher', zt)):
    74	            outs = to_uint8(pipe.decode(zz))
    75	            imgs[name] = [color_fix(o, inp, a.color_fix) for o, inp in zip(outs, inputs)]
    76	        r = acc.setdefault(ds, {'student': {k: [] for k in METRICS}, 'teacher': {k: [] for k in METRICS},
    77	                                'latent_rel_student_to_teacher': [], 'psnr_y_student_vs_teacher': [],
    78	                                'lpips_student_vs_teacher': []})
    79	        for name in ('student', 'teacher'):
    80	            s = metrics(imgs[name], hq)
    81	            for k in METRICS:
    82	                r[name][k].extend(s[k])
    83	        st = metrics(imgs['student'], imgs['teacher'], ['psnr_y', 'lpips'])
    84	        r['psnr_y_student_vs_teacher'].extend(st['psnr_y'])
    85	        r['lpips_student_vs_teacher'].extend(st['lpips'])
    86	        r['latent_rel_student_to_teacher'].extend(rel(zs, zt).tolist())
    87	        print(ds, idx[-1] + 1, flush=True)
    88	    out = {'student': tag, 'teacher': ttag, 'teacher_steps': a.teacher_steps, 'cfg_scale': a.cfg_scale,
    89	           'weak_cond_strength_effective': float(np.mean(targs.weak_cond_strength_aelq_list)),
    90	           'seed': a.seed, 'color_fix': a.color_fix, 'data': a.data, 'per_dataset': {}}
    91	    for ds, r in acc.items():
    92	        out['per_dataset'][ds] = {
    93	            'n_images': len(r['latent_rel_student_to_teacher']),
    94	            'student': {k: float(np.mean(v)) for k, v in r['student'].items()},
    95	            'teacher': {k: float(np.mean(v)) for k, v in r['teacher'].items()},
    96	            **{k: float(np.mean(r[k])) for k in ('latent_rel_student_to_teacher',
    97	                                                 'psnr_y_student_vs_teacher', 'lpips_student_vs_teacher')},
    98	        }
    99	    write_json(a.out, out)
   100	
   101	
   102	if __name__ == '__main__':
   103	    main()

codex
The default-protocol and non-finite guards are present in the evaluator. Two manifest edge cases need closer scrutiny: artifact requests (`--save_images`) are not represented, and path normalization uses `abspath` rather than canonicalizing symlinks. I’m testing those against the resume behavior while separately tracing the distillation target’s exact guidance algebra.
exec
/bin/bash -lc 'rg -n "def (_teacher_target|_prepare_cfg_conditions_distill|sample_multistep_fm)|cfg_scale|weak_cond_strength_aelq(_list)?" vosr.py inference_vosr.py inference_vosr_onestep.py train_vosr_distill.py preset/ckpts/VOSR_0.5B_os/args.json preset/ckpts/VOSR_0.5B_ms/args.json README.md' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
README.md:197:- `--cfg_scale` - Higher values tend to emphasize fidelity to the condition; lower values give more generative freedom. The sweet spot depends on input degradation strength. In our experiments, roughly `-0.5` to `2` is a usable range; `0.5` is a practical default.
README.md:198:- `--weak_cond_strength_aelq` - During training this is sampled uniformly in `[0.05, 0.25]` so the checkpoint supports a wide range at inference via the same flag (smaller -> more generative, larger -> more faithful). Default `0.1`.
README.md:200:Benchmark presets (multi-step): for apples-to-apples evaluation we use `--cfg_scale -0.5` on RealSR and `--cfg_scale 0.5` on [ScreenSR](https://modelscope.cn/datasets/LULALULALU/ScreenSR).
README.md:203:# Inputs under preset/datasets/inp_data follow RealSR-style evaluation; use --cfg_scale -0.5 (see benchmark presets above).
README.md:244:- Multi-step (`inference_vosr.py`): `--infer_steps` (default `25`), `--cfg_scale`, `--weak_cond_strength_aelq` (see above).
inference_vosr_onestep.py:447:        cfg_scale=args.cfg_scale,
preset/ckpts/VOSR_0.5B_ms/args.json:17:    "cfg_scale": 2.0,
preset/ckpts/VOSR_0.5B_ms/args.json:24:    "weak_cond_strength_aelq_list": [0.05, 0.25],
train_vosr_distill.py:419:    weak_cond_strength_aelq = f'{args.weak_cond_strength_aelq_list[0]}-{args.weak_cond_strength_aelq_list[1]}'
train_vosr_distill.py:420:    cfg_param = f's{args.cfg_scale}-r{args.cfg_ratio}-wc{weak_cond_strength_aelq}'
train_vosr_distill.py:716:        cfg_scale=args.cfg_scale,
preset/ckpts/VOSR_0.5B_os/args.json:17:    "cfg_scale": 0.5,
preset/ckpts/VOSR_0.5B_os/args.json:24:    "weak_cond_strength_aelq_list": [0.05, 0.25],
preset/ckpts/VOSR_0.5B_os/args.json:25:    "weak_cond_strength_aelq": 0.1,
vosr.py:44:        cfg_scale        = 2.0,
vosr.py:58:        self.cfg_scale   = cfg_scale
vosr.py:90:        weak_cond_strength_aelq = random.uniform(self.args.weak_cond_strength_aelq_list[0], self.args.weak_cond_strength_aelq_list[1])
vosr.py:91:        lq_weak = self.interpolate(lq, torch.zeros_like(lq), weak_cond_strength_aelq, self.interp_type)
vosr.py:109:    def _prepare_cfg_conditions_distill(self, B, device, lq, z, cond_strength_aelq):
vosr.py:110:        """Same as _prepare_cfg_conditions but uses args.weak_cond_strength_aelq (scalar) for distill losses."""
vosr.py:114:        lq_weak = self.interpolate(lq, torch.zeros_like(lq), self.args.weak_cond_strength_aelq, self.interp_type)
vosr.py:129:    def _teacher_target(self, model, model_tea, t, t_, lq_noised, lq_weak, z_t, z_noised, z_weak, z_mixed, v_target):
vosr.py:134:            omega = torch.where((t_ >= self.t_start) & (t_ <= self.t_end), self.cfg_scale, 1.0)
vosr.py:338:    def sample_multistep_fm(self, model, lq, venc_fea=None, n_steps: int = 25, schedule: str = "linear", noise=None):
vosr.py:344:        weak_cond_strength_aelq = (self.args.weak_cond_strength_aelq_list[0] + self.args.weak_cond_strength_aelq_list[1]) / 2.
vosr.py:345:        lq_weak = self.interpolate(lq, torch.zeros_like(lq), weak_cond_strength_aelq, self.interp_type)
vosr.py:385:                d_cur = d_cur_weak + self.cfg_scale * (d_cur_cond - d_cur_weak)
inference_vosr.py:242:    weak_str = (args.weak_cond_strength_aelq_list[0] + args.weak_cond_strength_aelq_list[1]) / 2.
inference_vosr.py:253:    cfg_scale = vosr_model.cfg_scale
inference_vosr.py:289:                        u_tile = d_weak + cfg_scale * (d_cond - d_weak)
inference_vosr.py:323:    parser.add_argument('--cfg_scale', type=float, default=2.0)
inference_vosr.py:324:    parser.add_argument('--weak_cond_strength_aelq', type=float, default=0.10)
inference_vosr.py:442:        cfg_scale=args.cfg_scale,

exec
/bin/bash -lc "nl -ba vosr.py | sed -n '1,180p'; nl -ba vosr.py | sed -n '320,405p'; nl -ba train_vosr_distill.py | sed -n '690,730p'; nl -ba inference_vosr.py | sed -n '230,300p'; nl -ba inference_vosr.py | sed -n '310,335p'; nl -ba inference_vosr.py | sed -n '425,450p'; nl -ba preset/ckpts/VOSR_0.5B_os/args.json; nl -ba preset/ckpts/VOSR_0.5B_ms/args.json" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 55ms:
     1	import torch
     2	import torch.nn as nn
     3	from einops import rearrange
     4	import numpy as np
     5	import random
     6	import torch.distributions as D
     7	
     8	
     9	def _beta_ratio(size, alpha: float, beta: float, device="cpu"):
    10	    return D.Beta(alpha, beta).sample(size).to(device)
    11	
    12	
    13	def sample_n_loops(seed, step, max_depth):
    14	    """Loop count for one optimizer step: uniform on 1..max_depth, seeded by (seed, step) only.
    15	    Uses its own generator, so it never touches the global python/numpy/torch RNG."""
    16	    return int(np.random.default_rng([int(seed), int(step)]).integers(1, int(max_depth) + 1))
    17	
    18	
    19	def stopgrad(x):
    20	    return x.detach().clone()
    21	
    22	
    23	def _zero_like(x):
    24	    """Create zero tensor(s) matching x, which can be Tensor or list of Tensors."""
    25	    if isinstance(x, (list, tuple)):
    26	        return [torch.zeros_like(xi) for xi in x]
    27	    return torch.zeros_like(x)
    28	
    29	
    30	def _set_indices(x, indices, src):
    31	    """x[indices] = src[indices] for Tensor or list of Tensors."""
    32	    if isinstance(x, (list, tuple)):
    33	        for i in range(len(x)):
    34	            x[i][indices] = src[i][indices]
    35	    else:
    36	        x[indices] = src[indices]
    37	
    38	
    39	class VOSR(nn.Module):
    40	    def __init__(
    41	        self,
    42	        time_dist        = ['lognorm', -0.4, 1.0],
    43	        cfg_ratio        = 0.10,
    44	        cfg_scale        = 2.0,
    45	        interp_type      = 'lin',
    46	        u_weight         = 1,
    47	        a = 1.0,
    48	        b = 1.0,
    49	        accelerator = None,
    50	        t_start:                float = 0.0,
    51	        t_end:                  float = 1.0,
    52	        args=None,
    53	    ):
    54	        super().__init__()
    55	        self.time_dist   = time_dist
    56	        self.interp_type = interp_type
    57	        self.cfg_ratio   = cfg_ratio
    58	        self.cfg_scale   = cfg_scale
    59	        self.args = args
    60	        self.u_weight = u_weight
    61	        self.device = accelerator.device
    62	        self.a = a
    63	        self.b = b
    64	        self.t_start = t_start
    65	        self.t_end = t_end
    66	
    67	
    68	
    69	    def interpolate(self, cond, uncond, alpha, interp_type='linear'):
    70	        if interp_type == 'sph':
    71	            return alpha * cond + (1 - alpha**2)**0.5 * uncond
    72	        elif interp_type == 'lin':
    73	            return alpha * cond + (1 - alpha) * uncond
    74	
    75	    def sample_t_r_v1(self, B, device):
    76	        samples = torch.rand(B, 2, device=device)
    77	        t_raw, r_raw = samples[:, 0], samples[:, 1]
    78	        t = torch.maximum(t_raw, r_raw)
    79	        g = _beta_ratio((B,), self.a, self.b, device)
    80	        r = t.detach() * (1. - g)
    81	        return t, r
    82	
    83	    def _prepare_cfg_conditions(self, B, device, lq, z, cond_strength_aelq):
    84	        """Prepare lq_weak/lq_noised/lq_mixed and z_weak/z_noised/z_mixed for CFG training.
    85	        Fixed: use_aelq=True, use_venc=True, weak_cond_strength_venc=0, cond_strength_venc=1.
    86	        """
    87	        cfg_mask = torch.rand(B, device=device) < self.cfg_ratio
    88	        cfg_indices = (cfg_mask > 0).nonzero(as_tuple=True)[0]
    89	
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
   351	            venc_fea_weak = torch.zeros_like(venc_fea) if venc_fea is not None else None
   352	
   353	        z = eps
   354	
   355	        if schedule == "linear":
   356	            t_seq = torch.linspace(1., 0., n_steps + 1, device=device)
   357	        elif schedule == "cosine":
   358	            t_seq = torch.cos(torch.linspace(0, np.pi / 2, n_steps + 1, device=device))
   359	        else:
   360	            raise ValueError("schedule must be 'linear' or 'cosine'")
   361	
   362	        for i in range(n_steps):
   363	            t_cur, t_next = t_seq[i], t_seq[i + 1]
   364	            dt = t_cur - t_next
   365	
   366	            model_inp = torch.cat([lq, z], dim=1)
   367	            model_t = t_cur.repeat(B)
   368	            model_venc_fea = venc_fea
   369	
   370	            if t_cur <= self.t_end and t_cur >= self.t_start:
   371	                inp_weak = torch.cat([lq_weak, z], dim=1)
   372	                model_inp = torch.cat([model_inp, inp_weak], dim=0)
   373	                model_t = model_t.repeat(2)
   374	
   375	                if venc_fea is not None:
   376	                    if isinstance(venc_fea, (list, tuple)):
   377	                        model_venc_fea = [torch.cat([v, w], dim=0) for v, w in zip(venc_fea, venc_fea_weak)]
   378	                    else:
   379	                        model_venc_fea = torch.cat([venc_fea, venc_fea_weak], dim=0)
   380	
   381	            d_cur = model(model_inp, model_t, z=model_venc_fea)
   382	
   383	            if t_cur <= self.t_end and t_cur >= self.t_start:
   384	                d_cur_cond, d_cur_weak = d_cur.chunk(2)
   385	                d_cur = d_cur_weak + self.cfg_scale * (d_cur_cond - d_cur_weak)
   386	
   387	            z = z - dt * d_cur
   388	
   389	        return z
   690	        train_dataset = build_webdataset_pipeline(args, split='train')
   691	        
   692	        train_dataloader = DataLoader(
   693	            train_dataset,
   694	            batch_size=local_batch_size,
   695	            shuffle=False,  # IterableDataset
   696	            num_workers=args.dataloader_num_workers,
   697	            pin_memory=True,
   698	            drop_last=True,
   699	            persistent_workers=True if args.dataloader_num_workers > 0 else False,
   700	            prefetch_factor=4,
   701	            collate_fn=filter_collate_fn,
   702	        )
   703	    
   704	    
   705	
   706	    if accelerator.is_main_process:
   707	        # logger.info(f"Dataset contains {len(train_dataset):,} images")
   708	        to_tensor = transforms.ToTensor()             # [0,1]
   709	        to_pil    = transforms.ToPILImage()
   710	
   711	
   712	    vosr = VOSR(
   713	        u_weight=args.u_weight,
   714	        time_dist=args.time_dist,
   715	        cfg_ratio=args.cfg_ratio,
   716	        cfg_scale=args.cfg_scale,
   717	        interp_type=args.interp_type,
   718	        a=args.a,
   719	        b=args.b,
   720	        accelerator=accelerator,
   721	        t_start=args.t_start,
   722	        t_end=args.t_end,
   723	        args=args
   724	    )
   725	    
   726	
   727	    if args.use_ema:
   728	        ema = copy.deepcopy(model)
   729	        ema = ema.to(accelerator.device)
   730	        requires_grad(ema, False)
   230	    tile_venc = {}
   231	    if venc is not None:
   232	        with torch.no_grad():
   233	            for hi in h_pos:
   234	                for wi in w_pos:
   235	                    ph_s, pw_s = hi * AE_FACTOR, wi * AE_FACTOR
   236	                    ph_e = min((hi + lt_size) * AE_FACTOR, lq_tensor.shape[2])
   237	                    pw_e = min((wi + lt_size) * AE_FACTOR, lq_tensor.shape[3])
   238	                    lq_crop = lq_tensor[:, :, ph_s:ph_e, pw_s:pw_e]
   239	                    tile_venc[(hi, wi)] = get_venc_features(venc, lq_crop, args)
   240	
   241	    # --- CFG preparation on the full latent (done once) ---
   242	    weak_str = (args.weak_cond_strength_aelq_list[0] + args.weak_cond_strength_aelq_list[1]) / 2.
   243	    lq_weak_full = vosr_model.interpolate(
   244	        lq_latent, torch.zeros_like(lq_latent), weak_str, vosr_model.interp_type
   245	    )
   246	
   247	    # --- Full-latent noise (shared across tiles for consistency) ---
   248	    z = torch.randn_like(lq_latent)
   249	
   250	    # --- Flow matching loop with tiled DiT + CFG ---
   251	    n_steps = args.infer_steps
   252	    t_seq = torch.linspace(1., 0., n_steps + 1, device=device)
   253	    cfg_scale = vosr_model.cfg_scale
   254	    t_start, t_end = vosr_model.t_start, vosr_model.t_end
   255	
   256	    with torch.no_grad():
   257	        for step_i in range(n_steps):
   258	            t_cur, t_nxt = t_seq[step_i], t_seq[step_i + 1]
   259	            dt = t_cur - t_nxt
   260	            use_cfg = (t_cur >= t_start and t_cur <= t_end)
   261	
   262	            u_acc = torch.zeros_like(lq_latent)
   263	            w_acc = torch.zeros_like(lq_latent)
   264	
   265	            for hi in h_pos:
   266	                for wi in w_pos:
   267	                    he, we = hi + lt_size, wi + lt_size
   268	
   269	                    lq_tile = lq_latent[:, :, hi:he, wi:we]
   270	                    z_tile = z[:, :, hi:he, wi:we]
   271	                    z_fea_tile = tile_venc.get((hi, wi))
   272	
   273	                    inp_cond = torch.cat([lq_tile, z_tile], dim=1)
   274	
   275	                    if use_cfg:
   276	                        lq_weak_tile = lq_weak_full[:, :, hi:he, wi:we]
   277	                        inp_weak = torch.cat([lq_weak_tile, z_tile], dim=1)
   278	                        model_inp = torch.cat([inp_cond, inp_weak], dim=0)
   279	                        model_t = t_cur.expand(b).repeat(2)
   280	
   281	                        if z_fea_tile is not None:
   282	                            model_z = [torch.cat([v, torch.zeros_like(v)], dim=0)
   283	                                       for v in z_fea_tile]
   284	                        else:
   285	                            model_z = None
   286	
   287	                        d_out = model(model_inp, model_t, z=model_z)
   288	                        d_cond, d_weak = d_out.chunk(2)
   289	                        u_tile = d_weak + cfg_scale * (d_cond - d_weak)
   290	                    else:
   291	                        u_tile = model(inp_cond, t_cur.expand(b), z=z_fea_tile)
   292	
   293	                    u_acc[:, :, hi:he, wi:we] += u_tile * g_weight
   294	                    w_acc[:, :, hi:he, wi:we] += g_weight
   295	
   296	            z = z - dt * (u_acc / w_acc)
   297	
   298	    # --- Full-latent decode (done once) ---
   299	    with torch.no_grad():
   300	        return decode_dispatch(vae, z, args, latents_mean, latents_std, light_decoder)
   310	    parser.add_argument("--align_method", type=str, choices=['wavelet', 'adain', 'nofix'], default='wavelet')
   311	    parser.add_argument("--tile_size", type=int, default=0, help='Tile size for diffusion inference (0 to disable)')
   312	    parser.add_argument("--tile_overlap", type=int, default=4)
   313	    parser.add_argument('--vae_tile_size', type=int, default=None,
   314	                        help='VAE tile size in pixels for tiled encode/decode (default 0 = full-image VAE; '
   315	                             'the 4D-attention fix makes full VAE fit up to ~8K, so tiling is only for '
   316	                             'extreme sizes).')
   317	    parser.add_argument('--vae_tile_overlap', type=int, default=None,
   318	                        help='VAE tile overlap in pixels (default: follow --tile_overlap).')
   319	    parser.add_argument('--posterior_mode', action=argparse.BooleanOptionalAction, default=True,
   320	                        help='Deterministic VAE latent (latent_dist.mode()) instead of .sample() '
   321	                             '(needed for seam-free tiled encode).')
   322	    parser.add_argument('--infer_steps', type=int, default=25)
   323	    parser.add_argument('--cfg_scale', type=float, default=2.0)
   324	    parser.add_argument('--weak_cond_strength_aelq', type=float, default=0.10)
   325	    parser.add_argument('--seed', type=int, default=42)
   326	    parser.add_argument('--force_rerun', action='store_true')
   327	    parser.add_argument('--config', type=str, default='')
   328	
   329	    temp_args, _ = parser.parse_known_args()
   330	    args = load_config_with_cli(temp_args.checkpoint, parser)
   331	
   332	    if args.infer_steps is None:
   333	        args.infer_steps = 25
   334	    # vae_tile_size stays None (-> full-image VAE) by default; only explicit
   335	    # --vae_tile_size N enables tiled VAE for extreme (>~8K) inputs.
   425	            break
   426	    if weight_path is None:
   427	        hits = glob.glob(os.path.join(args.checkpoint, "**/*.safetensors"), recursive=True)
   428	        if not hits:
   429	            raise FileNotFoundError(f"No .safetensors found under {args.checkpoint}")
   430	        weight_path = hits[0]
   431	
   432	    print(f"Loading weights from {weight_path}")
   433	    state_dict = load_file(weight_path) if weight_path.endswith(".safetensors") else torch.load(weight_path, map_location="cpu")
   434	    model.load_state_dict(state_dict, strict=False)
   435	    model.to(device).eval()
   436	    model.forward = model.forward_flexible
   437	
   438	    # 5. Initialize VOSR
   439	    vosr_model = VOSR(
   440	        time_dist=args.time_dist,
   441	        cfg_ratio=args.cfg_ratio,
   442	        cfg_scale=args.cfg_scale,
   443	        interp_type=args.interp_type,
   444	        accelerator=accelerator,
   445	        t_start=getattr(args, 't_start', 0.0),
   446	        t_end=getattr(args, 't_end', 1.0),
   447	        args=args,
   448	    )
   449	
   450	    # 6. Inference Loop
     1	{
     2	    "resolution": 512,
     3	    "patch_size": 2,
     4	    "mlp_ratio": 4,
     5	    "use_qknorm": true,
     6	    "use_swiglu": true,
     7	    "use_rope": true,
     8	    "use_rmsnorm": true,
     9	    "wo_shift": false,
    10	    "dim": 1024,
    11	    "depth": 28,
    12	    "num_heads": 16,
    13	    "ae_type": "sd2",
    14	    "ae_path": "preset/ckpts/stable-diffusion-2-1-base",
    15	    "time_dist": ["uniform", 0, 1.0],
    16	    "cfg_ratio": 0.1,
    17	    "cfg_scale": 0.5,
    18	    "dinov2_size": 448,
    19	    "enc_type": "dinov2b",
    20	    "enc_dim": 768,
    21	    "layer_dinov2b_list": [8],
    22	    "interp_type": "lin",
    23	    "encdim_ratio": 3,
    24	    "weak_cond_strength_aelq_list": [0.05, 0.25],
    25	    "weak_cond_strength_aelq": 0.1,
    26	    "cond_strength_aelq_list": [5, 1],
    27	    "t_start": 0,
    28	    "t_end": 1,
    29	    "distill_type": "rcgm"
    30	}
     1	{
     2	    "resolution": 512,
     3	    "patch_size": 2,
     4	    "mlp_ratio": 4,
     5	    "use_qknorm": true,
     6	    "use_swiglu": true,
     7	    "use_rope": true,
     8	    "use_rmsnorm": true,
     9	    "wo_shift": false,
    10	    "dim": 1024,
    11	    "depth": 28,
    12	    "num_heads": 16,
    13	    "ae_type": "sd2",
    14	    "ae_path": "preset/ckpts/stable-diffusion-2-1-base",
    15	    "time_dist": ["uniform", 0, 1.0],
    16	    "cfg_ratio": 0.1,
    17	    "cfg_scale": 2.0,
    18	    "dinov2_size": 448,
    19	    "enc_type": "dinov2b",
    20	    "enc_dim": 768,
    21	    "layer_dinov2b_list": [8],
    22	    "interp_type": "lin",
    23	    "encdim_ratio": 3,
    24	    "weak_cond_strength_aelq_list": [0.05, 0.25],
    25	    "cond_strength_aelq_list": [5, 1]
    26	}

exec
/bin/bash -lc "nl -ba vosr.py | sed -n '174,320p'; rg -n \"loss_fm_distill_rcgm_improved|_prepare_cfg_conditions_distill|model_tea\" train_vosr_distill.py configs preset -g '*.yml' -g '*.py' -g '*.json'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
train_vosr_distill.py:510:    model_tea = None if args.loss_set == 'A' else LightningDiT(
train_vosr_distill.py:531:    if tea_ckpt_path is not None and model_tea is not None:
train_vosr_distill.py:537:        load_model_weights_with_interpolation(accelerator, model_tea, tea_state_dict, model_name="Teacher Model")
train_vosr_distill.py:541:    if model_tea is not None:
train_vosr_distill.py:542:        model_tea = model_tea.to(accelerator.device)
train_vosr_distill.py:543:        model_tea.eval()
train_vosr_distill.py:544:        requires_grad(model_tea, False)
train_vosr_distill.py:546:    if accelerator.is_main_process and model_tea is not None:
train_vosr_distill.py:547:        tea_total_params = sum(p.numel() for p in model_tea.parameters())
train_vosr_distill.py:911:                        loss, loss_backward, terms = vosr.loss_set_c(model, lq, hq, z, model_tea, hq_pix, decode_fn, lpips_loss_fn,
train_vosr_distill.py:915:                        loss, loss_backward = vosr.loss_fm_distill_shortcut_improved(model, lq, hq, z, model_tea=model_tea)
train_vosr_distill.py:917:                        loss, loss_backward, terms = vosr.loss_fm_distill_rcgm_improved(model, lq, hq, z, model_tea=model_tea,

exec
/bin/bash -lc "rg -n \"json\\.(dump|dumps)|write_text\\(|open\\(.*['\\\"]w|atomic_write|np\\.mean|float\\(\" eval_looped.py looped_eval stage0 tests/test_eval_core.py" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 35ms:
tests/test_eval_core.py:89:    rgb = 10 * np.log10(1.0 / np.mean((af - bf) ** 2))
tests/test_eval_core.py:91:    y = 10 * np.log10(1.0 / np.mean(((af - bf) @ w) ** 2))
tests/test_eval_core.py:165:    (run / 'args.json').write_text('{}')
tests/test_eval_core.py:216:    (ck / 'args.json').write_text(json.dumps({}))
tests/test_eval_core.py:261:    (tmp_path / 'ck' / 'args.json').write_text(json.dumps({'loop': False}))
tests/test_eval_core.py:264:    (tmp_path / 'ck' / 'args.json').write_text(json.dumps({}))
tests/test_eval_core.py:276:        (out / f'seed{s}_steps1_loops1_nofix.summary.json').write_text(json.dumps({'metrics': {}}))
tests/test_eval_core.py:285:    fake.metrics.value = float('nan')
tests/test_eval_core.py:328:    assert AE.max_abs_diff(torch.tensor([0., float('nan'), 0.]), x) == float('inf')
tests/test_eval_core.py:329:    assert max(0.0, AE.max_abs_diff(x, torch.tensor([float('inf'), 0., 0.]))) > 0
eval_looped.py:36:def atomic_write(path, text):
eval_looped.py:38:    with open(tmp, 'w') as f:
eval_looped.py:56:    return hashlib.sha256(json.dumps([scale, pairs]).encode()).hexdigest()
eval_looped.py:98:    return float(np.mean(xs)) if len(xs) else None
eval_looped.py:206:        atomic_write(os.path.join(out_base, names[cf] + '.jsonl'),
eval_looped.py:207:                     ''.join(json.dumps(r, allow_nan=False) + '\n' for r in rows[cf]))
eval_looped.py:208:        atomic_write(os.path.join(out_base, names[cf] + '.summary.json'),
eval_looped.py:209:                     json.dumps(summary, indent=1, allow_nan=False))
stage0/repeat_skip.py:67:               ds: {name: {k: float(np.mean(np.concatenate(v) if k.startswith('rel') else v))
stage0/teacher_gap.py:50:        a.weak_strength = float(pipe.args.weak_cond_strength_aelq)
stage0/teacher_gap.py:89:           'weak_cond_strength_effective': float(np.mean(targs.weak_cond_strength_aelq_list)),
stage0/teacher_gap.py:94:            'student': {k: float(np.mean(v)) for k, v in r['student'].items()},
stage0/teacher_gap.py:95:            'teacher': {k: float(np.mean(v)) for k, v in r['teacher'].items()},
stage0/teacher_gap.py:96:            **{k: float(np.mean(r[k])) for k in ('latent_rel_student_to_teacher',
stage0/assert_equivalence.py:23:        return float('inf')
stage0/assert_equivalence.py:24:    return float((a - b).abs().max())
stage0/assert_equivalence.py:42:    assert float(looped.loop_fuse.weight.abs().max()) == 0 and float(looped.loop_fuse.bias.abs().max()) == 0
stage0/assert_equivalence.py:63:    fin = lambda d: {L: (v if v != float('inf') else 'non-finite') for L, v in d.items()}  # noqa: E731
stage0/block_probe.py:44:                                            float((est[-1] - ref).abs().max()))
stage0/common.py:82:    a, b = a.float().flatten(1), b.float().flatten(1)
stage0/common.py:96:    with open(tmp, 'w') as f:
stage0/common.py:97:        json.dump(obj, f, indent=1, allow_nan=False)
stage0/repro_variants.py:60:        ds: {v: {k: float(np.mean(x)) for k, x in r.items()} for v, r in d.items()} for ds, d in acc.items()}}
stage0/crosscheck_upstream.py:29:    return int(d.max()), float(d.mean()), float((d > 0).mean())
looped_eval/metrics.py:68:            out[n] = [float(v) for v in s.cpu()]
looped_eval/pipeline.py:235:        a, b = a.float().flatten(1), b.float().flatten(1)

exec
/bin/bash -lc 'PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider --basetemp /tmp/loopedvosr-g2e-r2 tests/test_eval_core.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 7891ms:
..................                                                       [100%]
18 passed in 6.45s

exec
/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c \"import sys; import eval_looped as e; sys.argv=['eval_looped.py','--ckpt','x','--seeds','-1','0','--nr_extra_seed','-1']; a=e.parse(); print(a.seeds, a.nr_extra_seed, {s: e.EVERY_SEED + (e.FIRST_SEED_ONLY if s == a.nr_extra_seed else []) for s in a.seeds})\"" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 675ms:
Traceback (most recent call last):
  File "<string>", line 1, in <module>
  File "/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py", line 23, in <module>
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
FileNotFoundError: [Errno 2] No usable temporary directory found in ['/tmp', '/var/tmp', '/usr/tmp', '/mnt/sde/hyunbin/LoopedVOSR/VOSR']

codex
The focused suite passes (18 tests), but it does not cover three adversarial boundary cases that remain observable in the code: batch-size/save-image resume identity, `-1` used simultaneously as a real seed and the NR-disable sentinel, and `--tol inf` allowing the equivalence check’s `inf` error marker to pass. I’m doing a final consistency pass over those findings and the resume-regression questions now.
exec
/bin/bash -lc 'git status --short && git diff --check -- eval_looped.py looped_eval stage0 tests/test_eval_core.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
 A configs/looped/A_c1.yml
 A configs/looped/A_loop.yml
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
 A tests/gpu_zero_fuse_equiv.py
 A tests/test_eval_core.py
 A tests/test_looped.py
 A tools/make_satext_list.py
 M train_vosr_distill.py
 M vosr.py
?? configs/looped/A_loop_rms.yml

codex
### EV-01 — PARTIAL

The core checkpoint-aliasing fix is present:

- Run tags now use the parent run name at [pipeline.py:70](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/pipeline.py:70).
- Checkpoint/config hashes and evaluation settings enter the manifest at [eval_looped.py:59](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:59).
- Existing manifests are compared before skipping at [eval_looped.py:71](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:71), including effective diagnostics.
- Legacy summaries fail unless explicitly accepted at [eval_looped.py:78](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:78).

It remains incomplete:

- `batch_size` is absent from the compared manifest, even though the summary reports batch-dependent latency and peak memory at [eval_looped.py:189](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:189). Rerunning with another batch size silently skips and returns stale cost measurements.
- `save_images` is also absent. It controls artifacts at [eval_looped.py:173](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:173), so increasing it on a completed unit silently produces no additional images.
- Paths use `abspath`, not `realpath`, at [eval_looped.py:62](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:62). The same checkpoint reached through a symlink fails comparison despite identical hashes.

### EV-02 — RESOLVED

The locked defaults are correctly implemented:

- Seeds default to `0 1 2` and colour fix to AdaIN at [eval_looped.py:108](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:108).
- Stage-0 defaults to AdaIN at [common.py:29](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/common.py:29).
- The upstream cross-check requires an explicit colour fix at [crosscheck_upstream.py:44](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/crosscheck_upstream.py:44).

### EV-03 — RESOLVED

The rebuttal is accepted.

The student’s distillation `VOSR` is built from the student arguments at [train_vosr_distill.py:712](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:712). The released student records `cfg_scale=0.5` and scalar weak strength `0.1` at [args.json:17](/mnt/sde/hyunbin/LoopedVOSR/VOSR/preset/ckpts/VOSR_0.5B_os/args.json:17) and [args.json:25](/mnt/sde/hyunbin/LoopedVOSR/VOSR/preset/ckpts/VOSR_0.5B_os/args.json:25). The loss actually uses that scalar weak strength at [vosr.py:109](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:109) and `self.cfg_scale` for the teacher target at [vosr.py:129](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:129). Thus the teacher checkpoint’s independent inference default of `2.0` does not define the target used to train the student.

The diagnostic implements the intended proxy:

- Defaults are `0.5` and the student’s scalar weak strength at [teacher_gap.py:43](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:43).
- `[w,w]` is assigned at [teacher_gap.py:56](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:56), matching the sampler’s list-mean calculation at [vosr.py:344](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:344).
- Guidance is passed into the sampler and both values are recorded at [teacher_gap.py:59](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:59) and [teacher_gap.py:88](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:88).
- The clean-versus-lightly-noised conditional-LQ limitation is accurately disclosed at [teacher_gap.py:17](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:17).

There is no code basis for requiring `2.0` as the default for this loss-headroom question.

### EV-04 — PARTIAL

Normal nonnegative seed selection is fixed: `None` becomes the first requested seed and an explicit nonnegative value outside `--seeds` is rejected at [eval_looped.py:125](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:125).

However, `-1` is not unconditionally disabling. Negative evaluation seeds are not rejected, and metric selection tests only equality at [eval_looped.py:135](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:135). Therefore:

```text
--seeds -1 0 --nr_extra_seed -1
```

computes NIQE/MANIQA for seed `-1`, contradicting the “-1: never” contract at [eval_looped.py:117](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:117).

### EV-05 — RESOLVED

The cross-check now:

- Exits nonzero for an empty folder at [crosscheck_upstream.py:50](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/crosscheck_upstream.py:50).
- Requires a nonempty set of exact matches at [crosscheck_upstream.py:32](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/crosscheck_upstream.py:32).
- Exits according to that verdict at [crosscheck_upstream.py:70](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/crosscheck_upstream.py:70).

### EV-06 — PARTIAL

Metric and diagnostic values are checked before rows are appended at [eval_looped.py:91](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:91), [eval_looped.py:159](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:159), and [eval_looped.py:168](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:168). JSONL, summaries, and stage-0 JSON use `allow_nan=False` at [eval_looped.py:206](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:206) and [common.py:93](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/common.py:93).

Equivalence also requires `n > 0`, and its helper returns infinity for non-finite tensors at [assert_equivalence.py:20](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:20).

One bypass remains: `--tol` accepts arbitrary floats at [assert_equivalence.py:30](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:30). With `--tol inf`, a non-finite tensor produces an error of `inf`, but `inf <= inf` passes the condition at [assert_equivalence.py:62](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:62). This contradicts the helper’s claim that non-finite tensors can never pass.

## Regressions

- No unintended pixel or metric computation change was found when all numerical settings are held explicit. Default invocations intentionally change to three seeds/AdaIN, and teacher-gap defaults intentionally change from effective weak strength `0.15` to `0.1`.
- Fresh summaries with identical manifests resume correctly; the scoped suite passes: `18 passed`.
- Legacy summaries now require `--accept_legacy`, as designed. Previous run-checkpoint outputs also are not automatically found under the changed default tag; they require the old `--tag` plus `--accept_legacy`.
- Relative-versus-absolute checkpoint paths normalize correctly. Symlinked or relocated identical checkpoints fail spuriously because paths themselves are compared. Mtime-only changes do not mismatch; key ordering and ordinary JSON float formatting do not affect comparison.
- The manifest can be bypassed silently through omitted `batch_size` and `save_images`. `--accept_legacy` is not silent because it is explicit and prints a warning.

## New issues

None beyond the incomplete round-1 fixes above.

G2E-R2-VERDICT-H3N7: FINDINGS
tokens used
75,656
### EV-01 — PARTIAL

The core checkpoint-aliasing fix is present:

- Run tags now use the parent run name at [pipeline.py:70](/mnt/sde/hyunbin/LoopedVOSR/VOSR/looped_eval/pipeline.py:70).
- Checkpoint/config hashes and evaluation settings enter the manifest at [eval_looped.py:59](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:59).
- Existing manifests are compared before skipping at [eval_looped.py:71](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:71), including effective diagnostics.
- Legacy summaries fail unless explicitly accepted at [eval_looped.py:78](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:78).

It remains incomplete:

- `batch_size` is absent from the compared manifest, even though the summary reports batch-dependent latency and peak memory at [eval_looped.py:189](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:189). Rerunning with another batch size silently skips and returns stale cost measurements.
- `save_images` is also absent. It controls artifacts at [eval_looped.py:173](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:173), so increasing it on a completed unit silently produces no additional images.
- Paths use `abspath`, not `realpath`, at [eval_looped.py:62](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:62). The same checkpoint reached through a symlink fails comparison despite identical hashes.

### EV-02 — RESOLVED

The locked defaults are correctly implemented:

- Seeds default to `0 1 2` and colour fix to AdaIN at [eval_looped.py:108](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:108).
- Stage-0 defaults to AdaIN at [common.py:29](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/common.py:29).
- The upstream cross-check requires an explicit colour fix at [crosscheck_upstream.py:44](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/crosscheck_upstream.py:44).

### EV-03 — RESOLVED

The rebuttal is accepted.

The student’s distillation `VOSR` is built from the student arguments at [train_vosr_distill.py:712](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:712). The released student records `cfg_scale=0.5` and scalar weak strength `0.1` at [args.json:17](/mnt/sde/hyunbin/LoopedVOSR/VOSR/preset/ckpts/VOSR_0.5B_os/args.json:17) and [args.json:25](/mnt/sde/hyunbin/LoopedVOSR/VOSR/preset/ckpts/VOSR_0.5B_os/args.json:25). The loss actually uses that scalar weak strength at [vosr.py:109](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:109) and `self.cfg_scale` for the teacher target at [vosr.py:129](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:129). Thus the teacher checkpoint’s independent inference default of `2.0` does not define the target used to train the student.

The diagnostic implements the intended proxy:

- Defaults are `0.5` and the student’s scalar weak strength at [teacher_gap.py:43](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:43).
- `[w,w]` is assigned at [teacher_gap.py:56](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:56), matching the sampler’s list-mean calculation at [vosr.py:344](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:344).
- Guidance is passed into the sampler and both values are recorded at [teacher_gap.py:59](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:59) and [teacher_gap.py:88](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:88).
- The clean-versus-lightly-noised conditional-LQ limitation is accurately disclosed at [teacher_gap.py:17](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/teacher_gap.py:17).

There is no code basis for requiring `2.0` as the default for this loss-headroom question.

### EV-04 — PARTIAL

Normal nonnegative seed selection is fixed: `None` becomes the first requested seed and an explicit nonnegative value outside `--seeds` is rejected at [eval_looped.py:125](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:125).

However, `-1` is not unconditionally disabling. Negative evaluation seeds are not rejected, and metric selection tests only equality at [eval_looped.py:135](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:135). Therefore:

```text
--seeds -1 0 --nr_extra_seed -1
```

computes NIQE/MANIQA for seed `-1`, contradicting the “-1: never” contract at [eval_looped.py:117](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:117).

### EV-05 — RESOLVED

The cross-check now:

- Exits nonzero for an empty folder at [crosscheck_upstream.py:50](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/crosscheck_upstream.py:50).
- Requires a nonempty set of exact matches at [crosscheck_upstream.py:32](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/crosscheck_upstream.py:32).
- Exits according to that verdict at [crosscheck_upstream.py:70](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/crosscheck_upstream.py:70).

### EV-06 — PARTIAL

Metric and diagnostic values are checked before rows are appended at [eval_looped.py:91](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:91), [eval_looped.py:159](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:159), and [eval_looped.py:168](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:168). JSONL, summaries, and stage-0 JSON use `allow_nan=False` at [eval_looped.py:206](/mnt/sde/hyunbin/LoopedVOSR/VOSR/eval_looped.py:206) and [common.py:93](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/common.py:93).

Equivalence also requires `n > 0`, and its helper returns infinity for non-finite tensors at [assert_equivalence.py:20](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:20).

One bypass remains: `--tol` accepts arbitrary floats at [assert_equivalence.py:30](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:30). With `--tol inf`, a non-finite tensor produces an error of `inf`, but `inf <= inf` passes the condition at [assert_equivalence.py:62](/mnt/sde/hyunbin/LoopedVOSR/VOSR/stage0/assert_equivalence.py:62). This contradicts the helper’s claim that non-finite tensors can never pass.

## Regressions

- No unintended pixel or metric computation change was found when all numerical settings are held explicit. Default invocations intentionally change to three seeds/AdaIN, and teacher-gap defaults intentionally change from effective weak strength `0.15` to `0.1`.
- Fresh summaries with identical manifests resume correctly; the scoped suite passes: `18 passed`.
- Legacy summaries now require `--accept_legacy`, as designed. Previous run-checkpoint outputs also are not automatically found under the changed default tag; they require the old `--tag` plus `--accept_legacy`.
- Relative-versus-absolute checkpoint paths normalize correctly. Symlinked or relocated identical checkpoints fail spuriously because paths themselves are compared. Mtime-only changes do not mismatch; key ordering and ordinary JSON float formatting do not affect comparison.
- The manifest can be bypassed silently through omitted `batch_size` and `save_images`. `--accept_legacy` is not silent because it is explicit and prints a warning.

## New issues

None beyond the incomplete round-1 fixes above.

G2E-R2-VERDICT-H3N7: FINDINGS
