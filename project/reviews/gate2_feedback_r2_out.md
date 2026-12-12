OpenAI Codex v0.175.0
--------
workdir: /mnt/sde/hyunbin/LoopedVOSR
model: gpt-5.6-sol
provider: openai
approval: on-request
sandbox: read-only
reasoning effort: xhigh
reasoning summaries: none
session id: 01a26559-d2f1-7c40-b17f-104312b9d120
--------
user
You are the independent, adversarial code reviewer for the "Looped VOSR" experiment, feedback-feature review, round 2 (confirmation of the fix for your round-1 blocker). Verify against the code on disk; do not take the author's word for anything.

Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (upstream = HEAD 516f292; nothing committed). Your round-1 report: /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md (final answer near the end). It had one finding, FB-01 (BLOCKER): under bf16 autocast the eager feedback modules (`loop_fuse`, `loop_embed`) receive no gradient when n_loops >= 3, because autocast caches the cast of their weights on first use under no_grad in a non-final pass and the final pass reuses the cached, graph-less cast. The project lead reproduced it independently (eager mode: also block weights for n_loops >= 2; with torch.compile on: only the feedback modules).

Author's response:
- Fix at the model level, in `LightningDiT._loop_blocks_and_head` (`models/lightningdit.py`): immediately before the final pass of a multi-pass call, when gradients were enabled at entry and autocast is active (CUDA or CPU), call `torch.clear_autocast_cache()`, so the final pass re-casts every weight it touches with a graph. The default path (n_loops == 1, or no grad, or no autocast) is untouched.
- The author chose this over your suggested trainer-level `AutocastKwargs(cache_enabled=False)` because a caller-level setting leaves other callers exposed and changes the default path, and over a nested cache-disabled autocast around the non-final passes because the final pass could still reuse a graph-less entry left by an earlier no-grad use of the model in the same context.
- Claimed call-sequence analysis inside one autocast context: set A (one call: non-final passes create graph-less entries, cleared, final pass re-casts); set B in vosr.py order (teacher weights do not require grad so are never cached; `v_current` as set A; `u_current` reuses graph-bearing entries harmlessly in its non-final passes, then clears and re-casts; rollouts are no-grad and come after every grad call); set C (B, then the A call, same pattern); hq mode (non-final head calls precede the clear).
- Audit: one upstream instance of the same pattern that this project does not use (the self-distill branch of `_teacher_target` when `model_tea` is None runs the student under no_grad before the grad calls); left as upstream.
- Tests added in `tests/test_looped.py` (72 pass): gradients present under bf16 autocast for hidden (none and rms), hq, both at n_loops 2/3/4 for every feedback parameter, block weights, embedders and head (dynamo disabled); the same with torch.compile on via the CPU inductor backend in a subprocess; bf16-vs-fp32 gradient direction (cosine > 0.98) at n_loops 3 and 4; each loss set (A, B, C) through the real vosr.py functions inside one autocast context at n_loops 3 and 4. A negative control with the cache clear stubbed out makes the eager tests fail.
- New GPU scripts, written but not run (no GPU available): `tests/gpu_feedback_grad_check.py` and an extended `tests/gpu_zero_fuse_equiv.py`.

Your tasks:
1. FB-01: is the fix present, correct and complete? Quote file:line. Mark RESOLVED, PARTIAL or NOT RESOLVED. Probe it yourself if you can (CPU bf16 autocast, eager and compiled). Check specifically:
   - every call sequence the training code can produce inside one autocast context (sets A, B, C; n_loops 1 to 4; all three feedback modes; gradient accumulation; the order of calls in vosr.py), including whether a graph-less cached cast created AFTER the clear but before the final pass's use of a module can exist (e.g. modules used between the clear and the final pass, or the non-final head in hq mode);
   - whether clearing the cache can break the backward of an EARLIER call in the same context whose graph references cached casts, or change any numerical value;
   - whether any parametrised module of the student other than the ones tested can still lose its gradient (walk the forward path: embedders, time blocks, DINOv2 projection, blocks, head, feedback modules), in eager and in compiled mode;
   - whether the condition (grad enabled at entry, autocast active, k > 0) can be false in a real training call that needs the clear.
2. Regressions from this fix: default-path bit-identity, zero-init equivalence, RNG consumption, memory or recompilation concerns that could fail a real run.
3. Are the new tests meaningful (would they fail without the fix; do they run under the production precision), and is anything about the two GPU scripts wrong on reading (they could not be run)?
4. New BLOCKER/MAJOR issues only. No new minors or style points.

Format: FB-01 status with evidence; "Regressions"; "Tests"; "New issues" (say "none" where there are none). Finish with a final line that begins with the token `G2F-R2-VERDICT-W7J4:` followed by a space and exactly one word, PASS or FINDINGS. PASS means FB-01 is RESOLVED and there are no new BLOCKER/MAJOR issues.

warning: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.
codex
I’ll independently inspect the round-1 evidence, the uncommitted diff, training call order, and test scripts, then run focused CPU bf16 probes in eager and compiled modes where the environment permits.
exec
/bin/bash -lc "pwd && git status --short && git rev-parse HEAD && git diff -- models/lightningdit.py tests/test_looped.py tests/gpu_feedback_grad_check.py tests/gpu_zero_fuse_equiv.py && sed -n '1,260p' /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
/mnt/sde/hyunbin/LoopedVOSR/VOSR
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
diff --git a/models/lightningdit.py b/models/lightningdit.py
index 9fc2020..9a01bd2 100644
--- a/models/lightningdit.py
+++ b/models/lightningdit.py
@@ -328,6 +328,14 @@ class FinalLayer(nn.Module):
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
@@ -353,6 +361,9 @@ class LightningDiT(nn.Module):
         encdim_ratio=2, 
         num_fused_layers=1,
         auxiliary_time_cond=False,
+        loop_fuse=False,
+        loop_state_norm='none',
+        loop_feedback='hidden',
     ):
         super().__init__()
         self.learn_sigma = learn_sigma
@@ -422,7 +433,28 @@ class LightningDiT(nn.Module):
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
@@ -487,7 +519,7 @@ class LightningDiT(nn.Module):
             block.attn.fused_attn = False
             block.cross_attn.fused_attn = False
 
-    def forward(self, x, t, r=None, z=None):
+    def forward(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
         """
         Forward pass of LightningDiT.
         x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
@@ -495,7 +527,7 @@ class LightningDiT(nn.Module):
         r: (N,) tensor of auxiliary timesteps (shortcut endpoint)
         """
 
-        use_checkpoint = self.use_checkpoint
+        x_in = x
         x = self.x_embedder(x)
         t_raw = t                                                        # (N,) save raw timestep
         t = self.t_embedder(t)                                          # (N, D)
@@ -509,16 +541,73 @@ class LightningDiT(nn.Module):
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
@@ -558,19 +647,18 @@ class LightningDiT(nn.Module):
 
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
 
+        x_in = x
         x = self.x_embedder(x)   # (N, T, D)
         t_raw = t   
         t = self.t_embedder(t)                                          # (N, D)
@@ -593,16 +681,7 @@ class LightningDiT(nn.Module):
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
 
   
 
diff --git a/tests/gpu_feedback_grad_check.py b/tests/gpu_feedback_grad_check.py
new file mode 100644
index 0000000..31e7ac2
--- /dev/null
+++ b/tests/gpu_feedback_grad_check.py
@@ -0,0 +1,48 @@
+"""GPU check for FB-01 (not collected by pytest; run first when GPUs return): the released VOSR_0.5B_os
+student, looped in each feedback mode, under bf16 autocast with the model's torch.compile ON (do not set
+TORCHDYNAMO_DISABLE), one backward per n_loops in {2,3,4}. Asserts non-zero gradients for every feedback
+weight, a mid-stack block weight, x_embedder and the head; exits non-zero otherwise.
+Run from the VOSR dir: PYTHONPATH=. CUDA_VISIBLE_DEVICES=<one free GPU> python tests/gpu_feedback_grad_check.py"""
+import os
+import sys
+
+import torch
+import yaml
+from argparse import Namespace
+from safetensors.torch import load_file
+from models.lightningdit import LightningDiT
+
+assert os.environ.get('TORCHDYNAMO_DISABLE', '0') in ('', '0'), 'run with torch.compile enabled'
+args = Namespace(**yaml.safe_load(open('configs/looped/A_loop.yml')))
+sd = load_file(args.pretrained_ckpt)
+CHECK = ['blocks.14.mlp.w12.weight', 'blocks.14.attn.qkv.weight', 'x_embedder.proj.weight', 'final_layer.linear.weight']
+g = torch.Generator(device='cuda').manual_seed(0)
+B = 2
+x = torch.randn(B, 8, 64, 64, device='cuda', generator=g)
+z = [torch.randn(B, 1024, 768, device='cuda', generator=g)]
+t = torch.tensor([1.0, 0.5], device='cuda')
+r = torch.tensor([0.0, 0.25], device='cuda')
+bad = []
+for mode, norm in [('hidden', 'none'), ('hidden', 'rms'), ('hq', 'none'), ('both', 'none')]:
+    m = LightningDiT(input_size=args.resolution // 8, patch_size=args.patch_size, in_channels=8, out_channels=4,
+                     hidden_size=args.dim, depth=args.depth, num_heads=args.num_heads, mlp_ratio=args.mlp_ratio,
+                     z_dims=args.enc_dim, encdim_ratio=args.encdim_ratio, auxiliary_time_cond=True,
+                     use_qknorm=args.use_qknorm, use_swiglu=args.use_swiglu, use_rope=args.use_rope,
+                     use_rmsnorm=args.use_rmsnorm, wo_shift=args.wo_shift, num_fused_layers=len(args.layer_dinov2b_list),
+                     loop_fuse=True, loop_feedback=mode, loop_state_norm=norm)
+    m.load_state_dict(sd, strict=False)
+    m = m.cuda().train()
+    fb = [n for n, _ in m.named_parameters() if n.startswith(('loop_fuse.', 'loop_embed.')) and n.endswith('weight')]
+    for n_loops in (2, 3, 4):
+        m.zero_grad(set_to_none=True)
+        with torch.autocast('cuda', dtype=torch.bfloat16):
+            out = m(x, t, r, z, n_loops=n_loops)
+        out.float().square().mean().backward()
+        res = {n: (None if m.get_parameter(n).grad is None else m.get_parameter(n).grad.abs().sum().item()) for n in fb + CHECK}
+        print(mode, norm, n_loops, {k: (None if v is None else f'{v:.3e}') for k, v in res.items()}, flush=True)
+        bad += [(mode, norm, n_loops, k) for k, v in res.items() if not v]
+    del m
+    torch.cuda.empty_cache()
+if bad:
+    sys.exit(f'FAIL: missing/zero gradients: {bad}')
+print('PASS: all feedback, block, embedder and head weights get gradient under bf16 autocast + compile')
diff --git a/tests/gpu_zero_fuse_equiv.py b/tests/gpu_zero_fuse_equiv.py
new file mode 100644
index 0000000..9732ba7
--- /dev/null
+++ b/tests/gpu_zero_fuse_equiv.py
@@ -0,0 +1,63 @@
+"""GPU check (not collected by pytest): a looped student (loop_feedback hidden / hq / both) loaded from the
+released VOSR_0.5B_os checkpoint (feedback modules stay zero) reproduces the un-looped model exactly for
+n_loops in {1,2,4,8}, through forward and forward_flexible, fp32 and bf16 autocast. Exits non-zero on failure.
+Run from the VOSR dir: PYTHONPATH=. python tests/gpu_zero_fuse_equiv.py"""
+import sys
+
+import torch
+import yaml
+from argparse import Namespace
+from safetensors.torch import load_file
+from models.lightningdit import LightningDiT
+
+args = Namespace(**yaml.safe_load(open('configs/looped/B_loop.yml')))
+sd = load_file(args.pretrained_ckpt)
+
+
+FEEDBACK_KEYS = {'hidden': ['loop_fuse.bias', 'loop_fuse.weight'],
+                 'hq': ['loop_embed.proj.bias', 'loop_embed.proj.weight'],
+                 'both': ['loop_embed.proj.bias', 'loop_embed.proj.weight', 'loop_fuse.bias', 'loop_fuse.weight']}
+
+
+def build(loop_fuse, loop_feedback='hidden'):
+    m = LightningDiT(input_size=args.resolution // 8, patch_size=args.patch_size, in_channels=8, out_channels=4,
+                     hidden_size=args.dim, depth=args.depth, num_heads=args.num_heads, mlp_ratio=args.mlp_ratio,
+                     z_dims=args.enc_dim, encdim_ratio=args.encdim_ratio, auxiliary_time_cond=True,
+                     use_qknorm=args.use_qknorm, use_swiglu=args.use_swiglu, use_rope=args.use_rope,
+                     use_rmsnorm=args.use_rmsnorm, wo_shift=args.wo_shift,
+                     num_fused_layers=len(args.layer_dinov2b_list), loop_fuse=loop_fuse, loop_feedback=loop_feedback)
+    msg = m.load_state_dict(sd, strict=False)
+    print(f'loop_fuse={loop_fuse} loop_feedback={loop_feedback}: missing={msg.missing_keys} unexpected={msg.unexpected_keys}')
+    expected = FEEDBACK_KEYS[loop_feedback] if loop_fuse else []
+    if sorted(msg.missing_keys) != expected or msg.unexpected_keys:
+        sys.exit(f'FAIL load keys: missing={msg.missing_keys} unexpected={msg.unexpected_keys}')
+    return m.cuda().eval()
+
+
+m0 = build(False)
+g = torch.Generator(device='cuda').manual_seed(0)
+B = 2
+x = torch.randn(B, 8, 64, 64, device='cuda', generator=g)
+z = [torch.randn(B, 1024, 768, device='cuda', generator=g)]
+t = torch.tensor([1.0, 0.5], device='cuda')   # per-sample t (exercises the hq feedback's z_t - t*u)
+r = torch.tensor([0.0, 0.25], device='cuda')
+failures = []
+for mode in ('hidden', 'hq', 'both'):
+    m1 = build(True, mode)
+    with torch.no_grad():
+        for dtype_name, ctx in [('fp32', torch.autocast('cuda', enabled=False)),
+                                ('bf16-autocast', torch.autocast('cuda', dtype=torch.bfloat16))]:
+            with ctx:
+                ref = m0(x, t, r, z).float()
+                ref_flex = m0.forward_flexible(x, t, r, z).float()
+                for n in (1, 2, 4, 8):
+                    d = (m1(x, t, r, z, n_loops=n).float() - ref).abs().max().item()
+                    df = (m1.forward_flexible(x, t, r, z, n_loops=n).float() - ref_flex).abs().max().item()
+                    print(f'{mode} {dtype_name} n_loops={n}: max|diff| forward={d:.3e} forward_flexible={df:.3e} (|ref| max {ref.abs().max().item():.3f})')
+                    failures += [f'{mode} {dtype_name} n_loops={n} {name} max|diff|={v:.3e}'
+                                 for name, v in (('forward', d), ('forward_flexible', df)) if v != 0]
+    del m1
+    torch.cuda.empty_cache()
+if failures:
+    sys.exit('FAIL zero-fuse equivalence (exact equality expected):\n' + '\n'.join(failures))
+print('PASS: zero-fuse equivalence exact for every mode, n_loops, both forward paths, fp32 and bf16')
diff --git a/tests/test_looped.py b/tests/test_looped.py
new file mode 100644
index 0000000..3bf00ba
--- /dev/null
+++ b/tests/test_looped.py
@@ -0,0 +1,891 @@
+"""CPU unit tests for the looped LightningDiT, the loop-aware losses and the loop-count sampler.
+Run from the VOSR dir:
+  CUDA_VISIBLE_DEVICES="" TORCHDYNAMO_DISABLE=1 PYTHONPATH=. python -m pytest -q tests/test_looped.py
+"""
+import random
+from types import SimpleNamespace
+
+import numpy as np
+import pytest
+import torch
+import torch.nn as nn
+
+from models.lightningdit import LightningDiT
+from models.light_decoder import LightDecoder
+from vosr import VOSR, sample_n_loops
+
+KW = dict(input_size=8, patch_size=2, in_channels=8, out_channels=4, hidden_size=64, depth=2, num_heads=4,
+          z_dims=32, encdim_ratio=1, auxiliary_time_cond=True, use_qknorm=True, use_swiglu=True,
+          use_rope=True, use_rmsnorm=True)
+
+
+@pytest.fixture(autouse=True)
+def _no_cuda_rng(monkeypatch):
+    # the RCGM loss saves/restores the CUDA RNG state; make that a no-op on CPU
+    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda *a, **k: None)
+    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda *a, **k: None)
+
+
+def _models(seed=0):
+    torch.manual_seed(seed)
+    m0 = LightningDiT(**KW)
+    # give the zero-initialised head non-zero weights so outputs depend on the blocks
+    for p in m0.final_layer.parameters():
+        nn.init.normal_(p, std=0.1)
+    m1 = LightningDiT(**KW, loop_fuse=True)
+    m1.load_state_dict(m0.state_dict(), strict=False)
+    return m0, m1
+
+
+def _inputs(B=2, seed=1):
+    g = torch.Generator().manual_seed(seed)
+    x = torch.randn(B, 8, 8, 8, generator=g)
+    t = torch.rand(B, generator=g)
+    r = torch.rand(B, generator=g) * t
+    z = [torch.randn(B, 16, 32, generator=g)]
+    return x, t, r, z
+
+
+def test_default_model_has_no_loop_fuse_and_upstream_keys():
+    m0, m1 = _models()
+    assert m0.loop_fuse is None
+    assert not any(k.startswith("loop_fuse") for k in m0.state_dict())
+    assert set(m1.state_dict()) - set(m0.state_dict()) == {"loop_fuse.weight", "loop_fuse.bias"}
+    assert torch.count_nonzero(m1.loop_fuse.weight) == 0 and torch.count_nonzero(m1.loop_fuse.bias) == 0
+
+
+def test_upstream_state_dict_load_missing_keys():
+    m0, _ = _models()
+    looped = LightningDiT(**KW, loop_fuse=True)
+    msg = looped.load_state_dict(m0.state_dict(), strict=False)
+    assert sorted(msg.missing_keys) == ["loop_fuse.bias", "loop_fuse.weight"] and not msg.unexpected_keys
+    plain = LightningDiT(**KW)
+    msg = plain.load_state_dict(m0.state_dict(), strict=False)
+    assert not msg.missing_keys and not msg.unexpected_keys
+
+
+@pytest.mark.parametrize("flexible", [False, True])
+def test_zero_fuse_equivalence(flexible):
+    m0, m1 = _models()
+    m0.eval(), m1.eval()
+    x, t, r, z = _inputs()
+    with torch.no_grad():
+        f0 = m0.forward_flexible if flexible else m0.forward
+        f1 = m1.forward_flexible if flexible else m1.forward
+        ref = f0(x, t, r, z)
+        for n in (1, 2, 3, 4, 8):
+            assert torch.equal(f1(x, t, r, z, n_loops=n), ref)
+
+
+@pytest.mark.parametrize("flexible", [False, True])
+def test_nonzero_fuse_changes_output_only_for_two_or_more_loops(flexible):
+    m0, m1 = _models()
+    nn.init.normal_(m1.loop_fuse.weight, std=0.1)
+    nn.init.normal_(m1.loop_fuse.bias, std=0.1)
+    x, t, r, z = _inputs()
+    with torch.no_grad():
+        f1 = m1.forward_flexible if flexible else m1.forward
+        ref = m0(x, t, r, z)
+        assert torch.equal(f1(x, t, r, z, n_loops=1), ref)
+        for n in (2, 3):
+            assert (f1(x, t, r, z, n_loops=n) - ref).abs().max() > 1e-4
+
+
+def test_n_loops_without_loop_fuse_raises():
+    m0, _ = _models()
+    x, t, r, z = _inputs()
+    with pytest.raises(ValueError):
+        m0(x, t, r, z, n_loops=2)
+    with pytest.raises(ValueError):
+        m0.forward_flexible(x, t, r, z, n_loops=2)
+
+
+def _record_block_grad_mode(model):
+    seen = []
+    blk = model.blocks[0]
+    orig = blk.forward
+
+    def wrapped(*a, **k):
+        seen.append(torch.is_grad_enabled())
+        return orig(*a, **k)
+    blk.forward = wrapped
+    return seen
+
+
+@pytest.mark.parametrize("use_checkpoint", [False, True])
+def test_gradient_only_through_last_pass(use_checkpoint):
+    _, m1 = _models()
+    m1.use_checkpoint = use_checkpoint
+    nn.init.normal_(m1.loop_fuse.weight, std=0.1)
+    seen = _record_block_grad_mode(m1)
+    x, t, r, z = _inputs()
+    out = m1(x, t, r, z, n_loops=3)
+    # checkpoint(use_reentrant=True) runs the block forward under no_grad, then re-runs it in backward
+    if not use_checkpoint:
+        assert seen == [False, False, True]
+    else:
+        assert seen == [False, False, False]
+    out.square().mean().backward()
+    if use_checkpoint:
+        assert seen[-1] is True  # recomputation in backward happens for the last pass only
+        assert len(seen) == 4
+    assert m1.loop_fuse.weight.grad is not None and m1.loop_fuse.weight.grad.abs().sum() > 0
+    assert m1.x_embedder.proj.weight.grad.abs().sum() > 0
+
+    # the gradient equals that of a manual "previous passes detached" computation
+    g_loop = {n: p.grad.clone() for n, p in m1.named_parameters() if p.grad is not None}
+    m1.zero_grad(set_to_none=True)
+    with torch.no_grad():
+        _, passes = m1(x, t, r, z, n_loops=2, return_passes=True)
+    h_prev = passes["hidden"][-1]
+    orig_fuse = m1.loop_fuse.forward
+    calls = []
+
+    def fuse_from_fixed_h(h):
+        calls.append(1)
+        return orig_fuse(h_prev)
+    m1.loop_fuse.forward = fuse_from_fixed_h
+    out2 = m1(x, t, r, z, n_loops=2)  # pass 2 input = x0 + loop_fuse(h_prev of the 3-loop run)
+    m1.loop_fuse.forward = orig_fuse
+    torch.testing.assert_close(out2, out.detach(), rtol=0, atol=1e-6)
+    out2.square().mean().backward()
+    for n, g in g_loop.items():
+        torch.testing.assert_close(m1.get_parameter(n).grad, g, rtol=1e-5, atol=1e-7)
+
+
+def test_no_grad_respected():
+    _, m1 = _models()
+    seen = _record_block_grad_mode(m1)
+    x, t, r, z = _inputs()
+    with torch.no_grad():
+        out = m1(x, t, r, z, n_loops=3)
+    assert seen == [False, False, False] and not out.requires_grad
+
+
+def test_return_passes():
+    _, m1 = _models()
+    nn.init.normal_(m1.loop_fuse.weight, std=0.1)
+    x, t, r, z = _inputs()
+    out, passes = m1(x, t, r, z, n_loops=3, return_passes=True)
+    assert len(passes["hidden"]) == 3 and len(passes["outputs"]) == 3
+    assert all(not h.requires_grad for h in passes["hidden"] + passes["outputs"])
+    assert out.requires_grad
+    torch.testing.assert_close(passes["outputs"][-1], out.detach())
+    with torch.no_grad():
+        for k in (1, 2):
+            torch.testing.assert_close(passes["outputs"][k - 1], m1(x, t, r, z, n_loops=k))
+
+
+def test_sample_onestep_explicit_noise_and_n_loops():
+    _, m1 = _models()
+    calls = []
+
+    class Rec(nn.Module):
+        def __init__(self, m):
+            super().__init__()
+            self.m = m
+
+        def forward(self, *a, **k):
+            calls.append(k.get("n_loops"))
+            return self.m(*a, **k)
+    vosr = _vosr()
+    lq = torch.randn(2, 4, 8, 8)
+    z = [torch.randn(2, 16, 32)]
+    noise = torch.randn(2, 4, 8, 8)
+    a = vosr.sample_onestep(Rec(m1), lq, venc_fea=z, n_steps=2, n_loops=3, noise=noise)
+    b = vosr.sample_onestep(Rec(m1), lq, venc_fea=z, n_steps=2, n_loops=3, noise=noise.clone())
+    assert torch.equal(a, b) and calls == [3, 3, 3, 3]
+    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False})
+    vosr.args.weak_cond_strength_aelq_list = [0.05, 0.25]
+    c = vosr.sample_multistep_fm(tea, lq, venc_fea=z, n_steps=2, noise=noise)
+    d = vosr.sample_multistep_fm(tea, lq, venc_fea=z, n_steps=2, noise=noise)
+    assert torch.equal(c, d)
+
+
+# ---------------- losses ----------------
+
+def _vosr():
+    args = SimpleNamespace(cond_strength_aelq_list=[5, 1], weak_cond_strength_aelq=0.1,
+                           weak_cond_strength_aelq_list=[0.05, 0.25])
+    return VOSR(u_weight=1.0, time_dist=["uniform", 0, 1.0], cfg_ratio=0.1, cfg_scale=0.5, interp_type="lin",
+                accelerator=SimpleNamespace(device=torch.device("cpu")), args=args)
+
+
+class Recorder(nn.Module):
+    def __init__(self, m, log):
+        super().__init__()
+        self.m, self.log = m, log
+
+    def forward(self, *a, **k):
+        self.log.append(k.get("n_loops", "absent"))
+        return self.m(*a, **k)
+
+
+def _decoder_and_lpips():
+    dec = LightDecoder(block_out_channels=(32, 32), layers_per_block=1)
+    dec.eval().requires_grad_(False)
+    feat = nn.Conv2d(3, 8, 3, padding=1).requires_grad_(False)
+
+    def lpips_fn(a, b):  # differentiable stand-in for pyiqa lpips-vgg (inputs in [0, 1])
+        assert a.dtype == torch.float32 and b.dtype == torch.float32
+        return (feat(a) - feat(b)).abs().mean(dim=(1, 2, 3))
+    return dec, lpips_fn
+
+
+@pytest.mark.parametrize("loss_set", ["A", "B", "C"])
+@pytest.mark.parametrize("n_loops", [1, 3])
+def test_loss_sets_forward_backward_and_n_loops(loss_set, n_loops):
+    torch.manual_seed(0)
+    _, student = _models()
+    nn.init.normal_(student.loop_fuse.weight, std=0.01)
+    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
+    s_log, t_log = [], []
+    s, te = Recorder(student, s_log), Recorder(tea, t_log)
+    vosr = _vosr()
+    dec, lpips_fn = _decoder_and_lpips()
+    B = 2
+    lq, hq = torch.randn(B, 4, 8, 8), torch.randn(B, 4, 8, 8)
+    z = [torch.randn(B, 16, 32)]
+    gt = torch.rand(B, 3, 16, 16) * 2 - 1          # decoder upsamples 2x in this tiny config
+    decode_fn = lambda zl: dec(zl / 0.18215)
+    if loss_set == "A":
+        loss, terms = vosr.loss_recon_onestep(s, lq, z, gt, decode_fn, lpips_fn, n_loops=n_loops)
+        assert set(terms) == {"recon_mse", "recon_lpips"}
+        assert len(s_log) == 1 and not t_log
+    elif loss_set == "B":
+        loss, _, terms = vosr.loss_fm_distill_rcgm_improved(s, lq, hq, z, model_tea=te, n_loops=n_loops, return_terms=True)
+        assert set(terms) == {"v_loss", "u_loss"}
+        assert len(s_log) == 4  # v call, u call, 2 rollout calls
+    else:
+        loss, _, terms = vosr.loss_set_c(s, lq, hq, z, te, gt, decode_fn, lpips_fn, n_loops=n_loops, lambda_recon=0.5)
+        assert {"v_loss", "u_loss", "recon_mse", "recon_lpips", "loss_a", "loss_b"} <= set(terms)
+        torch.testing.assert_close(loss.detach(), terms["loss_b"] + 0.5 * terms["loss_a"])
+        assert len(s_log) == 5
+    assert s_log == [n_loops] * len(s_log)
+    assert all(v == "absent" for v in t_log)        # teacher never gets n_loops
+    assert torch.isfinite(loss)
+    loss.backward()
+    assert student.x_embedder.proj.weight.grad.abs().sum() > 0
+    if n_loops > 1:
+        assert student.loop_fuse.weight.grad.abs().sum() > 0
+    assert all(p.grad is None for p in tea.parameters())
+    assert all(p.grad is None for p in dec.parameters())
+
+
+def test_rcgm_default_call_unchanged_signature():
+    # upstream call shape still works and returns (loss, loss)
+    _, student = _models()
+    vosr = _vosr()
+    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
+    out = vosr.loss_fm_distill_rcgm_improved(student, torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8),
+                                             [torch.randn(2, 16, 32)], model_tea=tea)
+    assert len(out) == 2 and out[0] is out[1]
+
+
+def test_set_a_gradient_reaches_student_not_decoder():
+    torch.manual_seed(0)
+    _, student = _models()
+    dec, lpips_fn = _decoder_and_lpips()
+    vosr = _vosr()
+    lq = torch.randn(2, 4, 8, 8)
+    loss, _ = vosr.loss_recon_onestep(student, lq, [torch.randn(2, 16, 32)], torch.rand(2, 3, 16, 16) * 2 - 1,
+                                      lambda zl: dec(zl / 0.18215), lpips_fn, n_loops=1)
+    loss.backward()
+    assert student.final_layer.linear.weight.grad.abs().sum() > 0
+    assert student.blocks[0].attn.qkv.weight.grad.abs().sum() > 0
+    assert all(p.grad is None for p in dec.parameters())
+    assert student.loop_fuse.weight.grad is None   # unused at n_loops == 1
+
+
+# ---------------- loop-count sampler ----------------
+
+def test_sampler_deterministic_uniform_and_isolated():
+    st = (random.getstate(), np.random.get_state(), torch.get_rng_state())
+    a = [sample_n_loops(42, s, 4) for s in range(4000)]
+    b = [sample_n_loops(42, s, 4) for s in range(4000)]
+    assert a == b
+    assert random.getstate() == st[0]
+    assert all(np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y
+               for x, y in zip(np.random.get_state(), st[1]))
+    assert torch.equal(torch.get_rng_state(), st[2])
+    assert set(a) == {1, 2, 3, 4}
+    counts = np.bincount(a, minlength=5)[1:]
+    assert np.all(np.abs(counts / len(a) - 0.25) < 0.03), counts
+    assert [sample_n_loops(43, s, 4) for s in range(200)] != a[:200]
+    assert all(sample_n_loops(42, s, 1) == 1 for s in range(50))
+
+
+
+# ---------------- DDP: loop_fuse unused on n_loops == 1 steps ----------------
+
+def _ddp_worker(rank, world, port, find_unused, q):
+    import os
+    import torch.distributed as dist
+    from torch.nn.parallel import DistributedDataParallel as DDP
+    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
+    dist.init_process_group("gloo", rank=rank, world_size=world)
+    try:
+        torch.manual_seed(0)
+        m = DDP(LightningDiT(**KW, loop_fuse=True), find_unused_parameters=find_unused)
+        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
+        x, t, r, z = _inputs(seed=10 + rank)
+        for step in range(4):
+            n = sample_n_loops(42, step, 2)  # same on every rank
+            opt.zero_grad(set_to_none=True)
+            m(x, t, r, z, n_loops=n).square().mean().backward()
+            opt.step()
+        w = m.module.loop_fuse.weight.detach().clone()
+        dist.all_reduce(w)
+        q.put((rank, "ok", torch.allclose(w / world, m.module.loop_fuse.weight)))
+    except Exception as e:  # noqa
+        q.put((rank, "err", repr(e)[:200]))
+    finally:
+        dist.destroy_process_group()
+
+
+def test_ddp_unused_loop_fuse_with_find_unused_parameters():
+    import torch.multiprocessing as mp
+    seq = [sample_n_loops(42, s, 2) for s in range(4)]
+    assert 1 in seq and 2 in seq  # the run exercises both an unused and a used loop_fuse step
+    ctx = mp.get_context("spawn")
+    q = ctx.Queue()
+    procs = [ctx.Process(target=_ddp_worker, args=(r, 2, 29511, True, q)) for r in range(2)]
+    [p.start() for p in procs]
+    [p.join(120) for p in procs]
+    res = sorted(q.get(timeout=10) for _ in procs)
+    assert all(s == "ok" and same for _, s, same in res), res
+
+
+# ---------------- loop_state_norm / loop_fuse_lr_mult ----------------
+
+def _models_rms(seed=0):
+    m0, _ = _models(seed)
+    m_rms = LightningDiT(**KW, loop_fuse=True, loop_state_norm="rms")
+    m_rms.load_state_dict(m0.state_dict(), strict=False)
+    return m0, m_rms
+
+
+@pytest.mark.parametrize("flexible", [False, True])
+def test_rms_zero_fuse_equivalence(flexible):
+    m0, m_rms = _models_rms()
+    x, t, r, z = _inputs()
+    with torch.no_grad():
+        ref = (m0.forward_flexible if flexible else m0)(x, t, r, z)
+        f = m_rms.forward_flexible if flexible else m_rms
+        for n in (1, 2, 4):
+            assert torch.equal(f(x, t, r, z, n_loops=n), ref)
+
+
+def test_rms_changes_output_only_with_nonzero_fuse_and_two_or_more_loops():
+    _, m_none = _models()
+    _, m_rms = _models_rms()
+    for m in (m_none, m_rms):
+        torch.manual_seed(5)
+        nn.init.normal_(m.loop_fuse.weight, std=0.1)
+        nn.init.normal_(m.loop_fuse.bias, std=0.1)
+    x, t, r, z = _inputs()
+    with torch.no_grad():
+        assert torch.equal(m_rms(x, t, r, z, n_loops=1), m_none(x, t, r, z, n_loops=1))
+        for n in (2, 3):
+            assert (m_rms(x, t, r, z, n_loops=n) - m_none(x, t, r, z, n_loops=n)).abs().max() > 1e-4
+        # the fused input is the RMS-normalised state
+        _, p = m_rms(x, t, r, z, n_loops=2, return_passes=True)
+        h = p["hidden"][0]
+        hn = m_rms._loop_state(h)
+        torch.testing.assert_close(hn.pow(2).mean(-1), torch.ones_like(hn[..., 0]), rtol=1e-4, atol=1e-4)
+        assert torch.equal(m_none._loop_state(h), h)
+    with pytest.raises(AssertionError):
+        LightningDiT(**KW, loop_fuse=True, loop_state_norm="layer")
+
+
+def test_rms_gradient_only_last_pass():
+    _, m = _models_rms()
+    nn.init.normal_(m.loop_fuse.weight, std=0.1)
+    seen = _record_block_grad_mode(m)
+    x, t, r, z = _inputs()
+    m(x, t, r, z, n_loops=3).square().mean().backward()
+    assert seen == [False, False, True]
+    assert m.loop_fuse.weight.grad.abs().sum() > 0
+
+
+def test_optimizer_param_groups():
+    from train_vosr_distill import optimizer_params
+    _, m = _models()
+    # default: exactly model.parameters() -> one group, as upstream
+    opt = torch.optim.AdamW(optimizer_params(m, 2e-5, 1.0), lr=2e-5)
+    assert len(opt.param_groups) == 1 and len(opt.param_groups[0]["params"]) == len(list(m.parameters()))
+    opt = torch.optim.AdamW(optimizer_params(m, 2e-5, 0.1), lr=2e-5)
+    assert len(opt.param_groups) == 2
+    assert opt.param_groups[0]["lr"] == 2e-5 and opt.param_groups[1]["lr"] == pytest.approx(2e-6)
+    ids = {id(p) for p in opt.param_groups[1]["params"]}
+    assert ids == {id(m.loop_fuse.weight), id(m.loop_fuse.bias)}
+    assert len(opt.param_groups[0]["params"]) + 2 == len(list(m.parameters()))
+    # the scheduler scales each group from its own base lr
+    from diffusers.optimization import get_scheduler
+    sch = get_scheduler("constant_with_warmup", optimizer=opt, num_warmup_steps=0, num_training_steps=10)
+    sch.step()
+    assert sch.get_last_lr() == pytest.approx([2e-5, 2e-6])
+    m0, _ = _models()
+    with pytest.raises(AssertionError):
+        optimizer_params(m0, 2e-5, 0.1)
+
+
+# ---------------- review round 1: strict_init, resume guard/event, reduced step log ----------------
+
+def _train_mod():
+    import train_vosr_distill
+    return train_vosr_distill
+
+
+def test_strict_init_both_ways():
+    T = _train_mod()
+    rope = ["feat_rope.freqs_cos", "feat_rope.freqs_sin"]
+    fuse = ["loop_fuse.weight", "loop_fuse.bias"]
+    T.check_strict_init(rope + fuse, [], [], loop=True)          # looped: exactly loop_fuse.* missing
+    T.check_strict_init(rope, [], [], loop=False)                # control: nothing missing
+    rembed = ["r_embedder.mlp.0.weight", "r_embedder.mlp.0.bias", "r_embedder.mlp.2.weight", "r_embedder.mlp.2.bias"]
+    for missing, unexpected, skipped, loop in [
+            (rope, [], [], True),                    # looped but loop_fuse came from the checkpoint
+            (rope + fuse, [], [], False),            # control missing loop_fuse
+            (rope + rembed, [], [], False),          # upstream config: ms weights into the student
+            (rope + fuse + rembed, [], [], True),
+            (rope, ["x"], [], False), (rope, [], ["teacher_only.w"], False)]:
+        with pytest.raises(ValueError):
+            T.check_strict_init(missing, unexpected, skipped, loop)
+    # default (strict_init false) is upstream's permissive load: the check is not called at all
+    assert T.LOOPED_DEFAULTS["strict_init"] is False
+
+
+def test_strict_init_against_real_state_dicts():
+    T = _train_mod()
+    m0, _ = _models()
+    sd = m0.state_dict()
+    for loop in (False, True):
+        target = LightningDiT(**KW, loop_fuse=loop)
+        msg = target.load_state_dict({k: v for k, v in sd.items() if "rope" not in k}, strict=False)
+        T.check_strict_init(msg.missing_keys, msg.unexpected_keys, [], loop)
+
+
+def test_resume_guard():
+    T = _train_mod()
+    ns = SimpleNamespace
+    T.check_resume_ckpt(ns(strict_init=True, resume_ckpt=None))           # our configs: auto-resume
+    T.check_resume_ckpt(ns(strict_init=False, resume_ckpt="x/ckpt"))      # upstream behaviour untouched
+    T.check_resume_ckpt(ns(strict_init=False, resume_ckpt=""))
+    for v in ("", "/some/checkpoint-00002500"):
+        with pytest.raises(ValueError, match="rerun the identical command"):
+            T.check_resume_ckpt(ns(strict_init=True, resume_ckpt=v))
+
+
+def test_resume_event_record():
+    import json
+    T = _train_mod()
+    args = SimpleNamespace(train_batch_size=32, gradient_accumulation_steps=1)
+    rec = T.resume_event(2500, "/r/checkpoints/checkpoint-00002500", 4, 8, args)
+    json.dumps(rec)
+    assert rec["resumed_from_step"] == 2500 and rec["num_processes"] == 4 and rec["local_batch_size"] == 8
+    assert rec["global_batch_per_optimizer_step"] == 32 and rec["train_batch_size"] == 32
+    assert "unix_time" in rec and rec["resume_path"].endswith("checkpoint-00002500")
+
+
+def test_step_log_terms_single_process():
+    T = _train_mod()
+    terms = [{"loss": torch.tensor(1.0, requires_grad=True) * 1, "v_loss": torch.tensor(0.5)},
+             {"loss": torch.tensor(3.0), "v_loss": torch.tensor(1.5)}]
+    st = (torch.get_rng_state(), random.getstate())
+    out = T.step_log_terms(terms, lambda t: t.clone())
+    assert out == {"loss": 2.0, "v_loss": 1.0}
+    assert torch.equal(torch.get_rng_state(), st[0]) and random.getstate() == st[1]
+
+
+def _reduce_worker(rank, world, port, q):
+    import os
+    import torch.distributed as dist
+    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
+    dist.init_process_group("gloo", rank=rank, world_size=world)
+    try:
+        T = _train_mod()
+        # rank r, two accumulation micro-batches: loss = r + {0, 2} -> local mean r + 1
+        terms = [{"loss": torch.tensor(float(rank)), "u": torch.tensor(10.0 * rank)},
+                 {"loss": torch.tensor(float(rank) + 2), "u": torch.tensor(10.0 * rank)}]
+
+        def reduce_mean(t):
+            t = t.clone()
+            dist.all_reduce(t)
+            return t / world
+        q.put((rank, T.step_log_terms(terms, reduce_mean)))
+    finally:
+        dist.destroy_process_group()
+
+
+def test_step_log_terms_reduced_across_ranks():
+    import torch.multiprocessing as mp
+    ctx = mp.get_context("spawn")
+    q = ctx.Queue()
+    procs = [ctx.Process(target=_reduce_worker, args=(r, 2, 29513, q)) for r in range(2)]
+    [p.start() for p in procs]
+    [p.join(180) for p in procs]
+    res = dict(q.get(timeout=10) for _ in procs)
+    # global mean of local means: ((0+1) + (1+1)) / 2 = 1.5 ; u: (0 + 10) / 2 = 5
+    assert res[0] == res[1] == {"loss": 1.5, "u": 5.0}
+
+
+# ---------------- loop_feedback: 'hidden' (default) / 'hq' / 'both' ----------------
+
+def _models_fb(mode, seed=0):
+    m0, _ = _models(seed)
+    m = LightningDiT(**KW, loop_fuse=True, loop_feedback=mode)
+    msg = m.load_state_dict(m0.state_dict(), strict=False)
+    return m0, m, msg
+
+
+def _inputs_t(B=3, seed=2):
+    x, _, _, z = _inputs(B=B, seed=seed)
+    t = torch.tensor([1.0, 0.6, 0.25])[:B]          # different t per sample
+    r = torch.tensor([0.0, 0.3, 0.25])[:B]          # incl. r > 0 and r == t
+    return x, t, r, z
+
+
+def test_feedback_modules_and_keys_per_mode():
+    expect = {"hidden": {"loop_fuse.weight", "loop_fuse.bias"},
+              "hq": {"loop_embed.proj.weight", "loop_embed.proj.bias"},
+              "both": {"loop_fuse.weight", "loop_fuse.bias", "loop_embed.proj.weight", "loop_embed.proj.bias"}}
+    for mode, keys in expect.items():
+        m0, m, msg = _models_fb(mode)
+        assert set(m.state_dict()) - set(m0.state_dict()) == keys
+        assert set(msg.missing_keys) == keys and not msg.unexpected_keys
+        assert all(torch.count_nonzero(m.get_parameter(k)) == 0 for k in keys)
+        assert (m.loop_fuse is None) == (mode == "hq") and (m.loop_embed is None) == (mode == "hidden")
+    # default ctor == 'hidden'; non-looped model has no feedback modules
+    assert set(LightningDiT(**KW, loop_fuse=True).state_dict()) == set(_models_fb("hidden")[1].state_dict())
+    plain = LightningDiT(**KW)
+    assert plain.loop_fuse is None and plain.loop_embed is None
+    with pytest.raises(AssertionError):
+        LightningDiT(**KW, loop_feedback="hq")       # feedback mode without looping
+    with pytest.raises(AssertionError):
+        LightningDiT(**KW, loop_fuse=True, loop_feedback="pixels")
+
+
+@pytest.mark.parametrize("mode", ["hq", "both"])
+@pytest.mark.parametrize("flexible", [False, True])
+def test_feedback_zero_init_equivalence(mode, flexible):
+    m0, m, _ = _models_fb(mode)
+    x, t, r, z = _inputs_t()
+    with torch.no_grad():
+        ref = (m0.forward_flexible if flexible else m0)(x, t, r, z)
+        f = m.forward_flexible if flexible else m
+        for n in (1, 2, 3, 4):
+            assert torch.equal(f(x, t, r, z, n_loops=n), ref)
+
+
+@pytest.mark.parametrize("flexible", [False, True])
+def test_hq_nonzero_embed_changes_output_only_for_two_or_more_loops(flexible):
+    m0, m, _ = _models_fb("hq")
+    nn.init.normal_(m.loop_embed.proj.weight, std=0.1)
+    nn.init.normal_(m.loop_embed.proj.bias, std=0.1)
+    x, t, r, z = _inputs_t()
+    with torch.no_grad():
+        f = m.forward_flexible if flexible else m
+        ref = m0(x, t, r, z)
+        assert torch.equal(f(x, t, r, z, n_loops=1), ref)
+        for n in (2, 3):
+            assert (f(x, t, r, z, n_loops=n) - ref).abs().max() > 1e-4
+
+
+def test_hq_fed_back_tensor_is_clean_latent_estimate():
+    _, m, _ = _models_fb("both")
+    for p in (m.loop_embed.proj.weight, m.loop_fuse.weight):
+        nn.init.normal_(p, std=0.05)
+    seen = []
+    m.loop_embed.register_forward_pre_hook(lambda mod, inp: seen.append(inp[0].detach().clone()))
+    x, t, r, z = _inputs_t()
+    with torch.no_grad():
+        _, passes = m(x, t, r, z, n_loops=3, return_passes=True)
+    assert len(seen) == 2                                # passes 2 and 3
+    z_t = x[:, -4:]
+    for k in (0, 1):
+        expected = z_t - t.view(-1, 1, 1, 1) * passes["outputs"][k]
+        torch.testing.assert_close(seen[k], expected, rtol=0, atol=1e-6)
+
+
+def test_feedback_gradient_only_through_last_pass():
+    _, m, _ = _models_fb("both")
+    for p in (m.loop_embed.proj.weight, m.loop_embed.proj.bias, m.loop_fuse.weight):
+        nn.init.normal_(p, std=0.05)
+    seen = _record_block_grad_mode(m)
+    x, t, r, z = _inputs_t()
+    out = m(x, t, r, z, n_loops=3)
+    assert seen == [False, False, True]
+    out.square().mean().backward()
+    assert m.loop_embed.proj.weight.grad.abs().sum() > 0 and m.loop_fuse.weight.grad.abs().sum() > 0
+    g_loop = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
+    # same as feeding pass 3 a fixed (detached) pass-2 state: nothing flows into earlier passes
+    m.zero_grad(set_to_none=True)
+    with torch.no_grad():
+        _, passes = m(x, t, r, z, n_loops=2, return_passes=True)
+    h2, u2 = passes["hidden"][-1], passes["outputs"][-1]
+    orig = m._feedback
+    m._feedback = lambda h, u, x_in, t_raw: orig(h2, u2, x_in, t_raw)
+    out2 = m(x, t, r, z, n_loops=2)
+    del m._feedback
+    torch.testing.assert_close(out2, out.detach(), rtol=0, atol=1e-6)
+    out2.square().mean().backward()
+    for n, g in g_loop.items():
+        torch.testing.assert_close(m.get_parameter(n).grad, g, rtol=1e-5, atol=1e-7)
+
+
+def test_feedback_no_grad_respected_and_return_passes():
+    _, m, _ = _models_fb("hq")
+    nn.init.normal_(m.loop_embed.proj.weight, std=0.05)
+    seen = _record_block_grad_mode(m)
+    x, t, r, z = _inputs_t()
+    with torch.no_grad():
+        out = m(x, t, r, z, n_loops=3)
+    assert seen == [False, False, False] and not out.requires_grad
+    out, passes = m(x, t, r, z, n_loops=3, return_passes=True)
+    assert len(passes["hidden"]) == 3 and len(passes["outputs"]) == 3
+    assert all(not v.requires_grad for v in passes["hidden"] + passes["outputs"])
+    torch.testing.assert_close(passes["outputs"][-1], out.detach())
+    with torch.no_grad():
+        for k in (1, 2):
+            torch.testing.assert_close(passes["outputs"][k - 1], m(x, t, r, z, n_loops=k))
+
+
+def _reference_hidden_loop(m, x, t, r, z, n_loops):
+    """The pre-loop_feedback algorithm, written out: x0 + loop_fuse(state(h)) on every later pass."""
+    x0 = m.x_embedder(x)
+    c = m.t_embedder(t) + m.r_embedder(r) * (t - r).unsqueeze(-1)
+    c0 = m.t_block(c)
+    zz = m.mlp_ca(m.layer_norm(z[0]))
+    h = None
+    for _ in range(n_loops):
+        a = x0 if h is None else x0 + m.loop_fuse(m._loop_state(h))
+        for blk in m.blocks:
+            a = blk(a, c0, zz, m.feat_rope)
+        h = a
+    return m.unpatchify(m.final_layer(h, c))
+
+
+@pytest.mark.parametrize("norm", ["none", "rms"])
+def test_default_hidden_mode_matches_previous_algorithm(norm):
+    m0, _ = _models()
+    m = LightningDiT(**KW, loop_fuse=True, loop_state_norm=norm)   # loop_feedback defaults to 'hidden'
+    m.load_state_dict(m0.state_dict(), strict=False)
+    nn.init.normal_(m.loop_fuse.weight, std=0.05)
+    x, t, r, z = _inputs_t()
+    with torch.no_grad():
+        for n in (1, 2, 3):
+            assert torch.equal(m(x, t, r, z, n_loops=n), _reference_hidden_loop(m, x, t, r, z, n))
+
+
+def test_default_model_bit_identical_to_upstream_head(tmp_path):
+    import importlib
+    import shutil
+    import subprocess
+    import sys
+    try:
+        src = subprocess.run(["git", "show", "HEAD:models/lightningdit.py"], capture_output=True, text=True,
+                             check=True).stdout
+    except Exception:
+        pytest.skip("git HEAD not available")
+    pkg = tmp_path / "upstream_models"
+    shutil.copytree("models", pkg)
+    (pkg / "lightningdit.py").write_text(src)
+    sys.path.insert(0, str(tmp_path))
+    try:
+        up = importlib.import_module("upstream_models.lightningdit")
+    finally:
+        sys.path.pop(0)
+    torch.manual_seed(0)
+    mu = up.LightningDiT(**KW)
+    for p in mu.final_layer.parameters():
+        nn.init.normal_(p, std=0.1)
+    m = LightningDiT(**KW)
+    m.load_state_dict(mu.state_dict(), strict=True)
+    assert list(m.state_dict()) == list(mu.state_dict())
+    x, t, r, z = _inputs_t()
+    with torch.no_grad():
+        assert torch.equal(m(x, t, r, z), mu(x, t, r, z))
+        assert torch.equal(m.forward_flexible(x, t, r, z), mu.forward_flexible(x, t, r, z))
+
+
+def test_strict_init_per_feedback_mode():
+    T = _train_mod()
+    m0, _ = _models()
+    sd = {k: v for k, v in m0.state_dict().items() if "rope" not in k}
+    for mode in ("hidden", "hq", "both"):
+        m = LightningDiT(**KW, loop_fuse=True, loop_feedback=mode)
+        msg = m.load_state_dict(sd, strict=False)
+        T.check_strict_init(msg.missing_keys, msg.unexpected_keys, [], True, mode)
+        assert T.feedback_keys(True, mode) == {k for k in m.state_dict() if k.startswith(T.FEEDBACK_PREFIXES)}
+        for other in {"hidden", "hq", "both"} - {mode}:
+            with pytest.raises(ValueError):
+                T.check_strict_init(msg.missing_keys, msg.unexpected_keys, [], True, other)
+        with pytest.raises(ValueError):
+            T.check_strict_init(msg.missing_keys, msg.unexpected_keys, [], False, mode)
+    assert T.feedback_keys(False, "hq") == set()
+
+
+@pytest.mark.parametrize("mode", ["hq", "both"])
+def test_lr_mult_group_contains_loop_embed(mode):
+    T = _train_mod()
+    _, m, _ = _models_fb(mode)
+    opt = torch.optim.AdamW(T.optimizer_params(m, 2e-5, 3.0), lr=2e-5)
+    assert len(opt.param_groups) == 2 and opt.param_groups[1]["lr"] == pytest.approx(6e-5)
+    fb = {id(p) for n, p in m.named_parameters() if n.startswith(("loop_fuse.", "loop_embed."))}
+    assert {id(p) for p in opt.param_groups[1]["params"]} == fb
+    assert {id(m.loop_embed.proj.weight), id(m.loop_embed.proj.bias)} <= fb
+    assert len(opt.param_groups[0]["params"]) + len(fb) == len(list(m.parameters()))
+
+
+def test_loss_set_b_with_hq_feedback_runs():
+    torch.manual_seed(0)
+    _, m, _ = _models_fb("hq")
+    nn.init.normal_(m.loop_embed.proj.weight, std=0.01)
+    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
+    log = []
+    loss, _, _ = _vosr().loss_fm_distill_rcgm_improved(Recorder(m, log), torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8),
+                                                       [torch.randn(2, 16, 32)], model_tea=tea, n_loops=3, return_terms=True)
+    loss.backward()
+    assert log == [3, 3, 3, 3] and torch.isfinite(loss)
+    assert m.loop_embed.proj.weight.grad.abs().sum() > 0
+
+
+def test_all_configs_parse_with_new_default():
+    import glob
+    import yaml
+    T = _train_mod()
+    for f in sorted(glob.glob("configs/looped/*.yml")):
+        cfg = yaml.safe_load(open(f))
+        for k, v in T.LOOPED_DEFAULTS.items():
+            cfg.setdefault(k, v)
+        assert cfg["loop_feedback"] in ("hidden", "hq", "both"), f
+        assert cfg["loop"] or cfg["loop_feedback"] == "hidden", f
+        assert cfg["strict_init"] is True, f
+        assert cfg["output_dir"].startswith("/mnt/sdf/hyunbin/LoopedVOSR/runs/"), f
+        if cfg["loop_fuse_lr_mult"] != 1.0:
+            assert cfg["loop"], f
+    outs = [yaml.safe_load(open(f))["output_dir"] for f in glob.glob("configs/looped/*.yml")]
+    assert len(outs) == len(set(outs))
+
+
+# ---------------- FB-01: bf16 autocast weight-cast cache vs. no-grad earlier passes ----------------
+
+def _bf16():
+    return torch.autocast("cpu", dtype=torch.bfloat16)
+
+
+_GRAD_CHECK = ["blocks.0.attn.qkv.weight", "blocks.1.mlp.w12.weight", "x_embedder.proj.weight",
+               "t_embedder.mlp.0.weight", "r_embedder.mlp.0.weight", "t_block.1.weight", "final_layer.linear.weight"]
+
+
+def _feedback_names(m):
+    return [n for n, _ in m.named_parameters() if n.startswith(("loop_fuse.", "loop_embed."))]
+
+
+def _looped(mode, norm="none"):
+    m0, _ = _models()
+    m = LightningDiT(**KW, loop_fuse=True, loop_feedback=mode, loop_state_norm=norm)
+    m.load_state_dict(m0.state_dict(), strict=False)
+    return m
+
+
+@pytest.mark.parametrize("mode,norm", [("hidden", "none"), ("hidden", "rms"), ("hq", "none"), ("both", "none")])
+@pytest.mark.parametrize("n_loops", [2, 3, 4])
+def test_autocast_bf16_all_gradients_present(mode, norm, n_loops):
+    m = _looped(mode, norm)
+    x, t, r, z = _inputs_t()
+    with _bf16():
+        out = m(x, t, r, z, n_loops=n_loops)
+    out.float().square().mean().backward()
+    for n in _feedback_names(m) + _GRAD_CHECK:
+        if n.endswith("bias") and n.startswith("loop_fuse"):
+            continue  # bias grad is a plain sum; checked through the weight
+        g = m.get_parameter(n).grad
+        assert g is not None and g.abs().sum() > 0, (mode, norm, n_loops, n)
+
+
+def _cos(a, b):
+    a, b = a.flatten().double(), b.flatten().double()
+    return float(a @ b / (a.norm() * b.norm()))
+
+
+@pytest.mark.parametrize("n_loops", [3, 4])
+def test_autocast_gradients_match_fp32_direction(n_loops):
+    grads = {}
+    for amp in (False, True):
+        m = _looped("both")
+        torch.manual_seed(7)
+        for p in (m.loop_fuse.weight, m.loop_embed.proj.weight):
+            nn.init.normal_(p, std=0.02)
+        x, t, r, z = _inputs_t()
+        if amp:
+            with _bf16():
+                out = m(x, t, r, z, n_loops=n_loops)
+        else:
+            out = m(x, t, r, z, n_loops=n_loops)
+        out.float().square().mean().backward()
+        grads[amp] = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
+    assert set(grads[True]) == set(grads[False])
+    for n in ["loop_fuse.weight", "loop_embed.proj.weight", "blocks.1.mlp.w12.weight", "final_layer.linear.weight"]:
+        assert _cos(grads[True][n], grads[False][n]) > 0.98, (n, _cos(grads[True][n], grads[False][n]))
+
+
+@pytest.mark.parametrize("loss_set", ["A", "B", "C"])
+@pytest.mark.parametrize("n_loops", [3, 4])
+def test_loss_sets_under_autocast_train_feedback(loss_set, n_loops):
+    torch.manual_seed(0)
+    m = _looped("both")
+    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
+    vosr = _vosr()
+    dec, lpips_fn = _decoder_and_lpips()
+    lq, hq, z = torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8), [torch.randn(2, 16, 32)]
+    gt = torch.rand(2, 3, 16, 16) * 2 - 1
+    decode_fn = lambda zl: dec(zl / 0.18215)
+    with _bf16():  # one autocast context per micro-batch, as accelerator.autocast() in the training loop
+        if loss_set == "A":
+            loss, _ = vosr.loss_recon_onestep(m, lq, z, gt, decode_fn, lpips_fn, n_loops=n_loops)
+        elif loss_set == "B":
+            loss, _ = vosr.loss_fm_distill_rcgm_improved(m, lq, hq, z, model_tea=tea, n_loops=n_loops)
+        else:
+            loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, decode_fn, lpips_fn, n_loops=n_loops)
+    loss.float().backward()
+    for n in ["loop_fuse.weight", "loop_embed.proj.weight", "blocks.1.mlp.w12.weight", "final_layer.linear.weight"]:
+        g = m.get_parameter(n).grad
+        assert g is not None and g.abs().sum() > 0, (loss_set, n_loops, n)
+
+
+_COMPILED_PROBE = r'''
+import sys, torch
+sys.path[:0] = ["tests", "."]
+import test_looped as T
+bad = []
+for mode, norm in [("hidden", "none"), ("hidden", "rms"), ("hq", "none"), ("both", "none")]:
+    for n_loops in (2, 3, 4):
+        m = T._looped(mode, norm)
+        x, t, r, z = T._inputs_t()
+        with T._bf16():
+            out = m(x, t, r, z, n_loops=n_loops)
+        out.float().square().mean().backward()
+        for n in [k for k in T._feedback_names(m) if k.endswith("weight")] + T._GRAD_CHECK:
+            g = m.get_parameter(n).grad
+            if g is None or g.abs().sum() == 0:
+                bad.append((mode, norm, n_loops, n))
+print("BAD", bad)
+sys.exit(1 if bad else 0)
+'''
+
+
+def test_autocast_gradients_with_torch_compile_cpu(tmp_path):
+    """Same as test_autocast_bf16_all_gradients_present, with the model's @torch.compile active
+    (inductor CPU backend; needs a C++ compiler). Runs in a subprocess without TORCHDYNAMO_DISABLE."""
+    import os
+    import shutil
+    import subprocess
+    import sys
+    if shutil.which("g++") is None:
+        pytest.skip("no C++ compiler for the inductor CPU backend")
+    env = {k: v for k, v in os.environ.items() if k != "TORCHDYNAMO_DISABLE"}
+    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
+    p = subprocess.run([sys.executable, "-c", _COMPILED_PROBE], env=env, capture_output=True, text=True, timeout=1500)
+    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-3000:]
OpenAI Codex v0.175.0
--------
workdir: /mnt/sde/hyunbin/LoopedVOSR
model: gpt-5.6-sol
provider: openai
approval: on-request
sandbox: read-only
reasoning effort: xhigh
reasoning summaries: none
session id: 01a26544-63c4-7d71-b908-b7965a43c2ef
--------
user
You are the independent, adversarial code reviewer for the "Looped VOSR" experiment. You reviewed and passed the training side (round 2) and the evaluation side (round 4) earlier today. Since then the author (a different model family) added one feature across both sides: selectable loop feedback. Review that feature and check it did not break what you passed. Be skeptical and concrete; verify everything against the code on disk.

Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (upstream = HEAD 516f292; nothing is committed, so `git diff HEAD` plus the new files is the whole project diff). Files touched by this feature: `models/lightningdit.py`, `train_vosr_distill.py`, `configs/looped/*.yml` (new: `A_loop_hq.yml`, `A_loop_rms_lr3.yml`), `tests/test_looped.py`, `looped_eval/pipeline.py`, `eval_looped.py`, `stage0/assert_equivalence.py`, `tests/test_eval_core.py`. Your earlier reports are in /mnt/sde/hyunbin/LoopedVOSR/reviews/ (`gate2_train_r{1,2}_out.md`, `gate2_eval_r{1,2,3,4}_out.md`). Specification: /mnt/sde/hyunbin/LoopedVOSR/plan.md sections 5.1, 5.2 and 11 (11.12 describes this feature and why it exists).

## The feature
`LightningDiT(..., loop_fuse=True, loop_feedback='hidden'|'hq'|'both')`; `loop_fuse=True` still means "looping enabled".
- `hidden` (default): unchanged behaviour. Pass k > 1 input = x0 + loop_fuse(state(h_{k-1})), where `state` is identity or per-token RMS normalisation (`loop_state_norm`).
- `hq`: no `loop_fuse` module. After each non-final pass the head is run (no grad, detached inputs) to get u_{k-1}; the clean-latent estimate z_hat = z_t - t * u_{k-1} is formed per sample (z_t = the noisy-latent half of the model input, i.e. the last `out_channels` channels of `cat([lq, z_t], dim=1)`), and pass k input = x0 + loop_embed(z_hat). `loop_embed` is a zero-initialised patch embedding (latent channels -> hidden size, same patch size as `x_embedder`). The use of t rather than (t - r) is deliberate: the fed-back tensor is always a clean-latent estimate; for the one-step case (t=1, r=0) it equals the plan's formula.
- `both`: the two terms added.
- Only the last pass carries gradient; an enclosing no_grad is respected; `n_loops > 1` raises unless a feedback module exists; with zero-initialised feedback every mode equals the un-looped model for any `n_loops`; the default path computes no extra head.
- Training script: `loop_feedback` config key (default `hidden`, recorded in args.json); `strict_init` expects exactly the mode's feedback keys as missing; `loop_fuse_lr_mult` now applies to all `loop_fuse.*` and `loop_embed.*` parameters; DDP `find_unused_parameters=True` for every looped run.
- Evaluation loader: the mode is inferred from which of `loop_fuse.*` / `loop_embed.*` are in the weights, cross-checked against args.json (`loop`, `loop_feedback`), loading stays strict, `model.is_looped` replaces the old has-loop_fuse guards, and `stage0/assert_equivalence.py` takes `--loop_feedback`.

## What to hunt for
1. Correctness of `hq`/`both`: is z_t the right slice of the input for every caller (training losses in vosr.py for sets A, B, C; `sample_onestep` with n_steps > 1; the evaluation pipeline; `forward` and `forward_flexible`)? Is t broadcast per sample correctly, with the right dtype under bf16 autocast? Is the head for non-final passes really gradient-free, and can gradient leak into earlier passes through z_hat, x0, c or the detached inputs? Does the last pass keep every gradient path it should have (x_embedder, time embedders, DINOv2 projection, loop_embed, loop_fuse)? Any shape, channel-count or patch-size assumption that breaks for `forward_flexible` at non-default resolution?
2. Zero-init equivalence in every mode; anything that makes the default `hidden` path differ from what you passed (state-dict keys and order, outputs, gradients, RNG consumption, number of head evaluations).
3. Interaction with the `@torch.compile` decorators: the head is now called on non-final passes. Reason about recompilation and say what you expect; it could not be run on a GPU.
4. Training script: `strict_init` per mode, the optimizer parameter groups (default multiplier 1.0 must still build the same single group so earlier checkpoints resume), EMA and checkpoint contents, DDP unused parameters on n_loops == 1 steps for the new module, args.json contents.
5. Evaluation loader: any way a checkpoint of one mode is built as another mode or as an un-looped model, any way feedback weights are silently dropped or left at zero, any disagreement between args.json and weights that is not caught, strictness, `n_loops > 1` guards, diagnostics, and whether the manifest/resume logic you passed is affected.
6. Configs: do `A_loop_hq.yml` and `A_loop_rms_lr3.yml` implement exactly their arm and differ from `A_loop.yml` / `A_loop_rms.yml` only in the intended keys and output directory?
7. Tests that pass vacuously, in particular the claims "the fed-back tensor equals z_t - t*u_prev" and "gradient reaches loop_embed only through the last pass".

## How to report
Quote file:line. No style, naming or refactoring remarks. For each finding: id (FB-01, ...), severity (BLOCKER = wrong numbers or a broken arm; MAJOR = likely to mislead or fail in a real run; MINOR = worth fixing, does not change conclusions), evidence, a concrete failure scenario, and the smallest fix. Most severe first. Under "Verified correct", one line each for the important things you checked and found right. Under "Regressions against previously passed behaviour" say "none" or list them.

Finish with a final line that begins with the token `G2F-R1-VERDICT-Z5C8:` followed by a space and exactly one word, PASS or FINDINGS.

warning: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.
codex
I’ll audit the feature against the cited specification and earlier gate reports, then run focused tests and inspect the surrounding training/evaluation call paths. I’ll keep the review read-only and report only concrete behavioral findings with file:line evidence.
exec
/bin/bash -lc "pwd && git status --short && git rev-parse HEAD && git diff --stat HEAD && git diff --name-status HEAD && rg --files . | sed -n '1,240p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
/mnt/sde/hyunbin/LoopedVOSR/VOSR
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
 A tests/gpu_zero_fuse_equiv.py
 A tests/test_eval_core.py
 A tests/test_looped.py
 A tools/make_satext_list.py
 M train_vosr_distill.py
 M vosr.py
516f292b99cf23c76fdc33351e86dc4f97711fe8
 configs/looped/A_c1.yml                 | 117 +++++
 configs/looped/A_loop.yml               | 117 +++++
 configs/looped/A_loop_hq.yml            | 118 +++++
 configs/looped/A_loop_rms.yml           | 118 +++++
 configs/looped/A_loop_rms_lr3.yml       | 119 +++++
 configs/looped/B_c1.yml                 | 117 +++++
 configs/looped/B_loop.yml               | 117 +++++
 configs/looped/C_c1.yml                 | 117 +++++
 configs/looped/C_loop.yml               | 117 +++++
 configs/looped/satext_train_dataset.txt |   1 +
 eval_looped.py                          | 271 +++++++++++
 looped_eval/__init__.py                 |   1 +
 looped_eval/data.py                     |  49 ++
 looped_eval/metrics.py                  |  69 +++
 looped_eval/noise.py                    |  21 +
 looped_eval/pipeline.py                 | 276 ++++++++++++
 looped_eval/summarize.py                |  26 ++
 models/lightningdit.py                  | 120 +++--
 stage0/assert_equivalence.py            |  90 ++++
 stage0/block_probe.py                   |  75 ++++
 stage0/common.py                        |  99 ++++
 stage0/crosscheck_upstream.py           |  76 ++++
 stage0/repeat_skip.py                   |  74 +++
 stage0/repro_variants.py                |  65 +++
 stage0/teacher_gap.py                   | 103 +++++
 tests/gpu_zero_fuse_equiv.py            |  52 +++
 tests/test_eval_core.py                 | 531 ++++++++++++++++++++++
 tests/test_looped.py                    | 769 ++++++++++++++++++++++++++++++++
 tools/make_satext_list.py               |  22 +
 train_vosr_distill.py                   | 178 +++++++-
 vosr.py                                 |  59 ++-
 31 files changed, 4031 insertions(+), 53 deletions(-)
A	configs/looped/A_c1.yml
A	configs/looped/A_loop.yml
A	configs/looped/A_loop_hq.yml
A	configs/looped/A_loop_rms.yml
A	configs/looped/A_loop_rms_lr3.yml
A	configs/looped/B_c1.yml
A	configs/looped/B_loop.yml
A	configs/looped/C_c1.yml
A	configs/looped/C_loop.yml
A	configs/looped/satext_train_dataset.txt
A	eval_looped.py
A	looped_eval/__init__.py
A	looped_eval/data.py
A	looped_eval/metrics.py
A	looped_eval/noise.py
A	looped_eval/pipeline.py
A	looped_eval/summarize.py
M	models/lightningdit.py
A	stage0/assert_equivalence.py
A	stage0/block_probe.py
A	stage0/common.py
A	stage0/crosscheck_upstream.py
A	stage0/repeat_skip.py
A	stage0/repro_variants.py
A	stage0/teacher_gap.py
A	tests/gpu_zero_fuse_equiv.py
A	tests/test_eval_core.py
A	tests/test_looped.py
A	tools/make_satext_list.py
M	train_vosr_distill.py
M	vosr.py
./assets/overview.jpg
./assets/vis_comp.jpg
./assets/logo.png
./assets/vosr_comparison_figure.png
./assets/montage_13x10_256px.jpg
./vosr.py
./configs/train_txt/train_dataset_tar.txt
./configs/train_txt/train_dataset_txt.txt
./configs/train_yml/one_step/VOSR_0.5B.yml
./configs/train_yml/one_step/VOSR_1.4B.yml
./configs/train_yml/multi_step/VOSR_0.5B.yml
./configs/train_yml/multi_step/VOSR_1.4B.yml
./configs/looped/satext_train_dataset.txt
./configs/looped/C_c1.yml
./configs/looped/A_loop_hq.yml
./configs/looped/A_loop_rms_lr3.yml
./configs/looped/A_loop_rms.yml
./configs/looped/C_loop.yml
./configs/looped/A_c1.yml
./configs/looped/A_loop.yml
./configs/looped/B_c1.yml
./configs/looped/B_loop.yml
./looped_eval/metrics.py
./looped_eval/data.py
./looped_eval/__init__.py
./looped_eval/pipeline.py
./looped_eval/noise.py
./looped_eval/summarize.py
./dataloaders/realsr_dataset.py
./requirements.txt
./dataloaders/params_realsr.yml
./models/qwenimage_vae2d.py
./models/swiglu_ffn.py
./models/rmsnorm.py
./models/pos_embed.py
./models/light_decoder.py
./dataloaders/realesrgan_gpu.py
./models/__init__.py
./models/lightningdit.py
./train_vosr.py
./LICENSE
./train_vosr_distill.py
./inference_vosr.py
./tiled_vae.py
./eval_looped.py
./inference_vosr_onestep.py
./stage0/repeat_skip.py
./stage0/teacher_gap.py
./stage0/assert_equivalence.py
./README.md
./stage0/block_probe.py
./stage0/common.py
./stage0/repro_variants.py
./stage0/crosscheck_upstream.py
./tools/make_satext_list.py
./tests/gpu_zero_fuse_equiv.py
./tests/test_looped.py
./tests/test_eval_core.py
./preset/datasets/inp_data/Nikon_024_LR4.png

exec
/bin/bash -lc "rg -n '"'^#{1,4} .*5'"\\.1|"'^#{1,4} .*5'"\\.2|"'^#{1,4} .*11|11'"\\.12|loop_feedback|feedback' /mnt/sde/hyunbin/LoopedVOSR/plan.md /mnt/sde/hyunbin/LoopedVOSR/reviews/*.md" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 41ms:
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate1_r1_out.md:147:   111	HQ-estimate feedback: decode the previous pass with the head, form `z_hat = z_t − (t − r)·u_prev` (the HQ latent estimate when t=1, r=0), and add it through a new zero-initialised patch embedding. It stays in latent space, so no VAE pass is needed.
/mnt/sde/hyunbin/LoopedVOSR/plan.md:76:### 5.1 Default loop
/mnt/sde/hyunbin/LoopedVOSR/plan.md:101:### 5.2 Variations
/mnt/sde/hyunbin/LoopedVOSR/plan.md:111:HQ-estimate feedback: decode the previous pass with the head, form `z_hat = z_t − (t − r)·u_prev` (the HQ latent estimate when t=1, r=0), and add it through a new zero-initialised patch embedding. It stays in latent space, so no VAE pass is needed.
/mnt/sde/hyunbin/LoopedVOSR/plan.md:203:## 11. Decisions and verification, 2026-12-11
/mnt/sde/hyunbin/LoopedVOSR/plan.md:207:### 11.1 User decisions
/mnt/sde/hyunbin/LoopedVOSR/plan.md:215:### 11.2 Section 9, checked against VOSR commit `516f292` (2026-09-08)
/mnt/sde/hyunbin/LoopedVOSR/plan.md:227:### 11.3 Corrections to section 5
/mnt/sde/hyunbin/LoopedVOSR/plan.md:235:### 11.4 Evaluation rules fixed before any run [mine]
/mnt/sde/hyunbin/LoopedVOSR/plan.md:245:### 11.5 Coordination with the lipforcing session (agreed 2026-12-11 18:30 KST)
/mnt/sde/hyunbin/LoopedVOSR/plan.md:255:### 11.6 Plan sanity review (Codex, round 1 of at most 2, 2026-12-11)
/mnt/sde/hyunbin/LoopedVOSR/plan.md:262:### 11.7 Stage 0 item 1: reproduction and locked evaluation settings (2026-12-11)
/mnt/sde/hyunbin/LoopedVOSR/plan.md:280:### 11.8 Memory and speed on 48 GB cards (measured 2026-12-11)
/mnt/sde/hyunbin/LoopedVOSR/plan.md:286:### 11.9 Code review log (Codex `gpt-5.6-sol`, xhigh)
/mnt/sde/hyunbin/LoopedVOSR/plan.md:312:### 11.10 Checkpoint retention (user ruling, 2026-12-11 20:55 KST)
/mnt/sde/hyunbin/LoopedVOSR/plan.md:318:### 11.11 Stage 0 results and the try-runs of 2026-12-11 (evening)
/mnt/sde/hyunbin/LoopedVOSR/plan.md:348:- **Plain feedback (plan 5.1 as written) hurts:** the hidden state fed back has RMS about 13 against 0.33 for the input tokens, so the zero-initialised layer grows fast (40% of the input's magnitude after 20 steps). Training loss spikes at steps 200–400, and extra passes are worse than one at steps 500 and 1000.
/mnt/sde/hyunbin/LoopedVOSR/plan.md:349:- **RMS-normalised feedback is neutral:** level with the control at every pass count and step. Two and four passes are identical to three decimals, so the loop settles after one extra pass. No gain yet.
/mnt/sde/hyunbin/LoopedVOSR/plan.md:361:### 11.12 Why the normalised loop is neutral, and what changes for the pilot (2026-12-11, 21:30 KST)
/mnt/sde/hyunbin/LoopedVOSR/plan.md:371:- The layer is the same size in both runs at step 1000: Adam's step size does not depend on the input scale. The plain loop's feedback is 13 times stronger only through its input.
/mnt/sde/hyunbin/LoopedVOSR/plan.md:373:- Extrapolated, the normalised loop reaches about 6% at step 5,000 and about 18% at 50,000. Tonight's two points were strong unstructured feedback (harmful) and weak feedback (no effect).
/mnt/sde/hyunbin/LoopedVOSR/plan.md:378:- Add `A_loop_rms_lr3`: the same with a 3× learning rate on the feedback layer. Not 10×, which would reach the plain loop's magnitude within 1,000 steps.
/mnt/sde/hyunbin/LoopedVOSR/plan.md:380:- At every 1000 steps record the feedback layer's size and the per-pass output change (`--diagnostics`). Extend a pair beyond 5,000 steps only if both are still rising.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_prompt.md:1:You are the independent, adversarial code reviewer for the "Looped VOSR" experiment. You reviewed and passed the training side (round 2) and the evaluation side (round 4) earlier today. Since then the author (a different model family) added one feature across both sides: selectable loop feedback. Review that feature and check it did not break what you passed. Be skeptical and concrete; verify everything against the code on disk.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_prompt.md:3:Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (upstream = HEAD 516f292; nothing is committed, so `git diff HEAD` plus the new files is the whole project diff). Files touched by this feature: `models/lightningdit.py`, `train_vosr_distill.py`, `configs/looped/*.yml` (new: `A_loop_hq.yml`, `A_loop_rms_lr3.yml`), `tests/test_looped.py`, `looped_eval/pipeline.py`, `eval_looped.py`, `stage0/assert_equivalence.py`, `tests/test_eval_core.py`. Your earlier reports are in /mnt/sde/hyunbin/LoopedVOSR/reviews/ (`gate2_train_r{1,2}_out.md`, `gate2_eval_r{1,2,3,4}_out.md`). Specification: /mnt/sde/hyunbin/LoopedVOSR/plan.md sections 5.1, 5.2 and 11 (11.12 describes this feature and why it exists).
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_prompt.md:6:`LightningDiT(..., loop_fuse=True, loop_feedback='hidden'|'hq'|'both')`; `loop_fuse=True` still means "looping enabled".
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_prompt.md:10:- Only the last pass carries gradient; an enclosing no_grad is respected; `n_loops > 1` raises unless a feedback module exists; with zero-initialised feedback every mode equals the un-looped model for any `n_loops`; the default path computes no extra head.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_prompt.md:11:- Training script: `loop_feedback` config key (default `hidden`, recorded in args.json); `strict_init` expects exactly the mode's feedback keys as missing; `loop_fuse_lr_mult` now applies to all `loop_fuse.*` and `loop_embed.*` parameters; DDP `find_unused_parameters=True` for every looped run.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_prompt.md:12:- Evaluation loader: the mode is inferred from which of `loop_fuse.*` / `loop_embed.*` are in the weights, cross-checked against args.json (`loop`, `loop_feedback`), loading stays strict, `model.is_looped` replaces the old has-loop_fuse guards, and `stage0/assert_equivalence.py` takes `--loop_feedback`.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_prompt.md:19:5. Evaluation loader: any way a checkpoint of one mode is built as another mode or as an un-looped model, any way feedback weights are silently dropped or left at zero, any disagreement between args.json and weights that is not caught, strictness, `n_loops > 1` guards, diagnostics, and whether the manifest/resume logic you passed is affected.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md:358:   111	HQ-estimate feedback: decode the previous pass with the head, form `z_hat = z_t − (t − r)·u_prev` (the HQ latent estimate when t=1, r=0), and add it through a new zero-initialised patch embedding. It stays in latent space, so no VAE pass is needed.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r2_out.md:1369:   148	    b.loop_feedback = 'hq'
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:13:You are the independent, adversarial code reviewer for the "Looped VOSR" experiment. You reviewed and passed the training side (round 2) and the evaluation side (round 4) earlier today. Since then the author (a different model family) added one feature across both sides: selectable loop feedback. Review that feature and check it did not break what you passed. Be skeptical and concrete; verify everything against the code on disk.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:15:Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (upstream = HEAD 516f292; nothing is committed, so `git diff HEAD` plus the new files is the whole project diff). Files touched by this feature: `models/lightningdit.py`, `train_vosr_distill.py`, `configs/looped/*.yml` (new: `A_loop_hq.yml`, `A_loop_rms_lr3.yml`), `tests/test_looped.py`, `looped_eval/pipeline.py`, `eval_looped.py`, `stage0/assert_equivalence.py`, `tests/test_eval_core.py`. Your earlier reports are in /mnt/sde/hyunbin/LoopedVOSR/reviews/ (`gate2_train_r{1,2}_out.md`, `gate2_eval_r{1,2,3,4}_out.md`). Specification: /mnt/sde/hyunbin/LoopedVOSR/plan.md sections 5.1, 5.2 and 11 (11.12 describes this feature and why it exists).
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:18:`LightningDiT(..., loop_fuse=True, loop_feedback='hidden'|'hq'|'both')`; `loop_fuse=True` still means "looping enabled".
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:22:- Only the last pass carries gradient; an enclosing no_grad is respected; `n_loops > 1` raises unless a feedback module exists; with zero-initialised feedback every mode equals the un-looped model for any `n_loops`; the default path computes no extra head.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:23:- Training script: `loop_feedback` config key (default `hidden`, recorded in args.json); `strict_init` expects exactly the mode's feedback keys as missing; `loop_fuse_lr_mult` now applies to all `loop_fuse.*` and `loop_embed.*` parameters; DDP `find_unused_parameters=True` for every looped run.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:24:- Evaluation loader: the mode is inferred from which of `loop_fuse.*` / `loop_embed.*` are in the weights, cross-checked against args.json (`loop`, `loop_feedback`), loading stays strict, `model.is_looped` replaces the old has-loop_fuse guards, and `stage0/assert_equivalence.py` takes `--loop_feedback`.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md:31:5. Evaluation loader: any way a checkpoint of one mode is built as another mode or as an un-looped model, any way feedback weights are silently dropped or left at zero, any disagreement between args.json and weights that is not caught, strictness, `n_loops > 1` guards, diagnostics, and whether the manifest/resume logic you passed is affected.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r1_out.md:356:   111	HQ-estimate feedback: decode the previous pass with the head, form `z_hat = z_t − (t − r)·u_prev` (the HQ latent estimate when t=1, r=0), and add it through a new zero-initialised patch embedding. It stays in latent space, so no VAE pass is needed.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:203:   111	HQ-estimate feedback: decode the previous pass with the head, form `z_hat = z_t − (t − r)·u_prev` (the HQ latent estimate when t=1, r=0), and add it through a new zero-initialised patch embedding. It stays in latent space, so no VAE pass is needed.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:1668:   148	    b.loop_feedback = 'hq'
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md:4499:# Looped VOSR pilot, run A_loop_rms: fine-tune VOSR_0.5B_os, loss set A, looped (n_loops ~ U{1..4} per step), fed-back state RMS-normalised (plan 5.2).
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md:1590:+    b.loop_feedback = 'hq'
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r3_out.md:2807:   148	    b.loop_feedback = 'hq'
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r4_out.md:1591:+    b.loop_feedback = 'hq'
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r4_out.md:2094:   111	HQ-estimate feedback: decode the previous pass with the head, form `z_hat = z_t − (t − r)·u_prev` (the HQ latent estimate when t=1, r=0), and add it through a new zero-initialised patch embedding. It stays in latent space, so no VAE pass is needed.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r2_out.md:736:### 5.1 Default loop
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r2_out.md:761:### 5.2 Variations
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r2_out.md:771:HQ-estimate feedback: decode the previous pass with the head, form `z_hat = z_t − (t − r)·u_prev` (the HQ latent estimate when t=1, r=0), and add it through a new zero-initialised patch embedding. It stays in latent space, so no VAE pass is needed.
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r2_out.md:806:## 11. Decisions and verification, 2026-12-11
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r2_out.md:810:### 11.1 User decisions
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r2_out.md:818:### 11.2 Section 9, checked against VOSR commit `516f292` (2026-09-08)
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r2_out.md:830:### 11.3 Corrections to section 5
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r2_out.md:838:### 11.4 Evaluation rules fixed before any run [mine]
/mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r2_out.md:848:### 11.5 Coordination with the lipforcing session (agreed 2026-12-11 18:30 KST)

exec
/bin/bash -lc "tail -n 140 /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_feedback_r1_out.md && nl -ba models/lightningdit.py | sed -n '330,730p' && nl -ba vosr.py | sed -n '1,320p' && rg -n \"autocast|accelerator\\.autocast|model\\(|model_student|model_tea|n_loops|gradient_accum|accumulate|loss_set|loss_v|v_current|u_current|rollout\" train_vosr_distill.py vosr.py" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
configs/looped/A_loop_rms_lr3.yml:54:mixed_precision: bf16
configs/looped/A_loop_rms_lr3.yml:114:loop_fuse_lr_mult: 3.0
train_vosr_distill.py:345:                       loop_state_norm='none', loop_fuse_lr_mult=1.0, strict_init=False, loop_feedback='hidden')
train_vosr_distill.py:399:def optimizer_params(model, lr, loop_fuse_lr_mult=1.0):
train_vosr_distill.py:401:    else two groups with the feedback modules (loop_fuse.*, loop_embed.*) at lr * loop_fuse_lr_mult."""
train_vosr_distill.py:402:    if loop_fuse_lr_mult == 1.0:
train_vosr_distill.py:405:    assert fuse, "loop_fuse_lr_mult != 1 requires loop: true"
train_vosr_distill.py:407:    return [{'params': rest}, {'params': fuse, 'lr': lr * loop_fuse_lr_mult}]
train_vosr_distill.py:481:            kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)] if args.loop else None,
train_vosr_distill.py:624:    params_to_optimize = optimizer_params(model, args.learning_rate, args.loop_fuse_lr_mult)
train_vosr_distill.py:898:                with accelerator.autocast():
train_vosr_distill.py:921:                with accelerator.autocast():
train_vosr_distill.py:1038:                                with accelerator.autocast():
tests/test_looped.py:359:# ---------------- loop_state_norm / loop_fuse_lr_mult ----------------
tests/test_looped.py:611:def test_feedback_gradient_only_through_last_pass():
tests/test_looped.py:620:    assert m.loop_embed.proj.weight.grad.abs().sum() > 0 and m.loop_fuse.weight.grad.abs().sum() > 0
tests/test_looped.py:751:    assert m.loop_embed.proj.weight.grad.abs().sum() > 0
tests/test_looped.py:766:        if cfg["loop_fuse_lr_mult"] != 1.0:
configs/looped/A_loop_hq.yml:54:mixed_precision: bf16
configs/looped/A_loop_hq.yml:113:loop_feedback: hq
models/lightningdit.py:97:@torch.compile
models/lightningdit.py:102:@torch.compile
models/lightningdit.py:209:    # @torch.compile
models/lightningdit.py:293:    @torch.compile
models/lightningdit.py:323:    @torch.compile
models/lightningdit.py:582:            with torch.set_grad_enabled(grad_enabled and last):
models/lightningdit.py:583:                x = xa if h is None else xa + self._feedback(h, u_prev, x_in, t_raw)
models/lightningdit.py:591:                    x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
models/lightningdit.py:595:                        u_prev = self.unpatchify(self.final_layer(h, c.detach())).detach()

codex
## Findings

### FB-01 — BLOCKER — bf16 autocast silently drops feedback gradients at depths 3–4

Evidence: training runs inside `"with accelerator.autocast()"` at [train_vosr_distill.py:921](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:921), with bf16 configured at [A_loop_hq.yml:54](/mnt/sde/hyunbin/LoopedVOSR/VOSR/configs/looped/A_loop_hq.yml:54). Non-final passes disable gradients at [lightningdit.py:582](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:582) but invoke the eager feedback module at [lightningdit.py:583](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:583). For `n_loops >= 3`, pass 2 therefore first autocasts and caches `loop_fuse`/`loop_embed` weights under `no_grad`; the final pass reuses those non-differentiable cached casts.

A CPU bf16 probe with `torch.compile` enabled produced:

```text
blocks.0.attn.qkv.weight grad: True
final_layer.linear.weight grad: True
loop_embed.proj.weight grad: False
```

Thus compilation protects the decorated blocks/head by producing separate grad/no-grad graphs, but not the undecorated feedback modules. The same autocast weight-cache mechanism applies to CUDA. With uniform depths 1–4, feedback parameters receive gradients only on depth-2 steps—25% of steps—instead of every depth 2–4 step—75%. DDP’s unused-parameter setting at [train_vosr_distill.py:481](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:481) makes this silent.

The claimed regression test at [test_looped.py:611](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:611)-[test_looped.py:620](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:620) runs without autocast, so it does not substantiate the production-bf16 gradient claim.

Concrete failure scenario: `A_loop_hq`, `A_loop_rms`, or `A_loop_rms_lr3` samples `n_loops=3` or `4`; the loss changes backbone parameters, but contributes no gradient to `loop_embed` or `loop_fuse`. The HQ and LR-multiplier arms consequently train under a different effective schedule than specified.

Smallest fix: add `AutocastKwargs(cache_enabled=False)` to the Accelerator handlers for looped runs at [train_vosr_distill.py:481](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:481). A cache-disabled bf16 probe restored feedback gradients for hidden, HQ, and both at depth 4. Add an autocast regression test covering depths 3 and 4.

## Verified correct

- HQ feedback takes the last `out_channels`, broadcasts per-sample `t`, preserves the latent dtype, and computes exactly `z_t - t*u_prev` at [lightningdit.py:557](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:557)-[lightningdit.py:559](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:559).
- Sets A/B/C, RCGM rollouts, multi-step sampling, and evaluation consistently place the current noisy latent in the final input channels.
- Non-final hidden/head results are detached and enclosing `no_grad` is respected at [lightningdit.py:581](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:581)-[lightningdit.py:595](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:595); no earlier-pass graph leak was found.
- A non-default 12×12 flexible-resolution bf16 probe produced the correct shape and exact captured HQ feedback formula with unchanged RNG state.
- All feedback modules are zero-initialized at [lightningdit.py:448](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:448)-[lightningdit.py:453](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:453); all modes remain exactly equivalent at zero initialization.
- Hidden remains the constructor default, retains its prior state-dict layout/algorithm, and performs no non-final head evaluation unless diagnostics request pass outputs.
- Strict initialization expects exactly the selected mode’s keys; the default optimizer still forms one group, while the multiplier group includes both feedback prefixes.
- Args recording, EMA copying/updating, clean checkpoints, and looped DDP configuration include the selected feedback module.
- Evaluation infers mode from weight keys, cross-checks `loop` and `loop_feedback`, loads strictly, sets `is_looped`, and rejects multi-loop use of plain checkpoints.
- Weight and args hashes remain in evaluation manifests, so mode changes cannot alias previously completed units.
- `A_loop_hq.yml` and `A_loop_rms_lr3.yml` differ from their parent arms only in the requested mode/LR key, output directory, and descriptive comment.
- The formula test at [test_looped.py:595](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:595)-[test_looped.py:608](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:608) is meaningful and would catch the wrong latent slice, `t-r`, or wrong previous-pass output.
- Full CPU suites passed: 92 tests.
- `torch.compile`: expect separate cached graphs for grad and no-grad calls; HQ adds a no-grad head variant, while loop count alone should not keep recompiling after both variants exist. The CPU compiled probe behaved accordingly. No CUDA runtime was available for a GPU run.

## Regressions against previously passed behaviour

FB-01 also invalidates the earlier hidden-training gradient conclusion: under production bf16, `loop_fuse` receives no gradient on depth-3/4 steps. No state-dict, output, RNG, head-count, evaluation, or manifest regression was found.

G2F-R1-VERDICT-Z5C8: FINDINGS
tokens used
177,269
## Findings

### FB-01 — BLOCKER — bf16 autocast silently drops feedback gradients at depths 3–4

Evidence: training runs inside `"with accelerator.autocast()"` at [train_vosr_distill.py:921](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:921), with bf16 configured at [A_loop_hq.yml:54](/mnt/sde/hyunbin/LoopedVOSR/VOSR/configs/looped/A_loop_hq.yml:54). Non-final passes disable gradients at [lightningdit.py:582](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:582) but invoke the eager feedback module at [lightningdit.py:583](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:583). For `n_loops >= 3`, pass 2 therefore first autocasts and caches `loop_fuse`/`loop_embed` weights under `no_grad`; the final pass reuses those non-differentiable cached casts.

A CPU bf16 probe with `torch.compile` enabled produced:

```text
blocks.0.attn.qkv.weight grad: True
final_layer.linear.weight grad: True
loop_embed.proj.weight grad: False
```

Thus compilation protects the decorated blocks/head by producing separate grad/no-grad graphs, but not the undecorated feedback modules. The same autocast weight-cache mechanism applies to CUDA. With uniform depths 1–4, feedback parameters receive gradients only on depth-2 steps—25% of steps—instead of every depth 2–4 step—75%. DDP’s unused-parameter setting at [train_vosr_distill.py:481](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:481) makes this silent.

The claimed regression test at [test_looped.py:611](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:611)-[test_looped.py:620](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:620) runs without autocast, so it does not substantiate the production-bf16 gradient claim.

Concrete failure scenario: `A_loop_hq`, `A_loop_rms`, or `A_loop_rms_lr3` samples `n_loops=3` or `4`; the loss changes backbone parameters, but contributes no gradient to `loop_embed` or `loop_fuse`. The HQ and LR-multiplier arms consequently train under a different effective schedule than specified.

Smallest fix: add `AutocastKwargs(cache_enabled=False)` to the Accelerator handlers for looped runs at [train_vosr_distill.py:481](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:481). A cache-disabled bf16 probe restored feedback gradients for hidden, HQ, and both at depth 4. Add an autocast regression test covering depths 3 and 4.

## Verified correct

- HQ feedback takes the last `out_channels`, broadcasts per-sample `t`, preserves the latent dtype, and computes exactly `z_t - t*u_prev` at [lightningdit.py:557](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:557)-[lightningdit.py:559](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:559).
- Sets A/B/C, RCGM rollouts, multi-step sampling, and evaluation consistently place the current noisy latent in the final input channels.
- Non-final hidden/head results are detached and enclosing `no_grad` is respected at [lightningdit.py:581](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:581)-[lightningdit.py:595](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:595); no earlier-pass graph leak was found.
- A non-default 12×12 flexible-resolution bf16 probe produced the correct shape and exact captured HQ feedback formula with unchanged RNG state.
- All feedback modules are zero-initialized at [lightningdit.py:448](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:448)-[lightningdit.py:453](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:453); all modes remain exactly equivalent at zero initialization.
- Hidden remains the constructor default, retains its prior state-dict layout/algorithm, and performs no non-final head evaluation unless diagnostics request pass outputs.
- Strict initialization expects exactly the selected mode’s keys; the default optimizer still forms one group, while the multiplier group includes both feedback prefixes.
- Args recording, EMA copying/updating, clean checkpoints, and looped DDP configuration include the selected feedback module.
- Evaluation infers mode from weight keys, cross-checks `loop` and `loop_feedback`, loads strictly, sets `is_looped`, and rejects multi-loop use of plain checkpoints.
- Weight and args hashes remain in evaluation manifests, so mode changes cannot alias previously completed units.
- `A_loop_hq.yml` and `A_loop_rms_lr3.yml` differ from their parent arms only in the requested mode/LR key, output directory, and descriptive comment.
- The formula test at [test_looped.py:595](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:595)-[test_looped.py:608](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:608) is meaningful and would catch the wrong latent slice, `t-r`, or wrong previous-pass output.
- Full CPU suites passed: 92 tests.
- `torch.compile`: expect separate cached graphs for grad and no-grad calls; HQ adds a no-grad head variant, while loop count alone should not keep recompiling after both variants exist. The CPU compiled probe behaved accordingly. No CUDA runtime was available for a GPU run.

## Regressions against previously passed behaviour

FB-01 also invalidates the earlier hidden-training gradient conclusion: under production bf16, `loop_fuse` receives no gradient on depth-3/4 steps. No state-dict, output, RNG, head-count, evaluation, or manifest regression was found.

G2F-R1-VERDICT-Z5C8: FINDINGS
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
   530	        x_in = x
   531	        x = self.x_embedder(x)
   532	        t_raw = t                                                        # (N,) save raw timestep
   533	        t = self.t_embedder(t)                                          # (N, D)
   534	        r = self.r_embedder(r)*(t_raw-r).unsqueeze(-1) if self.r_embedder is not None else 0    # (N, D)
   535	        c = t + r                                                        # (N, D)
   536	
   537	        c0 = self.t_block(c)
   538	
   539	        if self.z_dims is not None:
   540	            z = z[0]
   541	            z = self.layer_norm(z)  
   542	            z = self.mlp_ca(z)  
   543	
   544	        return self._loop_blocks_and_head(x, c0, c, z, self.feat_rope, n_loops, return_passes, x_in, t_raw)
   545	
   546	    def _loop_state(self, h, eps=1e-6):
   547	        if self.loop_state_norm == 'rms':
   548	            hf = h.float()
   549	            return (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(h.dtype)
   550	        return h
   551	
   552	    def _feedback(self, h, u_prev, x_in, t_raw):
   553	        """Added to the anchor on pass k > 1, from pass k-1's hidden state h and head output u_prev."""
   554	        f = None
   555	        if self.loop_fuse is not None:
   556	            f = self.loop_fuse(self._loop_state(h))
   557	        if self.loop_embed is not None:
   558	            # Clean-latent estimate z_t - t * u_prev, z_t = noisy-latent half of the input cat([lq, z_t]).
   559	            # Deliberately t, not (t - r): it is always an estimate of the clean latent, also for calls with
   560	            # r > 0 or r = t; at the one-step point (t=1, r=0) it equals z_t - (t - r) * u.
   561	            z_t = x_in[:, -self.out_channels:]
   562	            z_hat = z_t - t_raw.reshape(-1, 1, 1, 1).to(z_t.dtype) * u_prev
   563	            e = self.loop_embed(z_hat)
   564	            f = e if f is None else f + e
   565	        return f
   566	
   567	    def _loop_blocks_and_head(self, x0, c0, c, z, feat_rope, n_loops=1, return_passes=False, x_in=None, t_raw=None):
   568	        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
   569	        anchor tokens x0 (pass k>1 input: x0 + feedback from pass k-1, see _feedback); head on the
   570	        last pass (and, without gradient, on earlier passes when the feedback or return_passes needs it).
   571	        Only the last pass carries gradient; an enclosing no_grad is respected."""
   572	        n_loops = int(n_loops)
   573	        if n_loops < 1:
   574	            raise ValueError(f"n_loops must be >= 1, got {n_loops}")
   575	        if n_loops > 1 and self.loop_fuse is None and self.loop_embed is None:
   576	            raise ValueError("n_loops > 1 requires a model built with loop_fuse=True")
   577	        use_checkpoint = self.use_checkpoint
   578	        grad_enabled = torch.is_grad_enabled()
   579	        hidden, outputs = [], []
   580	        h = u_prev = None
   581	        for k in range(n_loops):
   582	            last = (k == n_loops - 1)
   583	            # Non-last passes see detached inputs: numerically identical, and they then hit the same
   584	            # torch.compile graphs as other no-grad calls (requires_grad is part of the guards).
   585	            xa, ca, za = (x0, c0, z) if last else (x0.detach(), c0.detach(), _detach(z))
   586	            if last and k > 0 and grad_enabled and _autocast_active():
   587	                # Autocast caches the low-precision cast of a weight at its first use inside the autocast
   588	                # context, also under no_grad. Casts made in the earlier (no-grad) passes carry no graph;
   589	                # reusing them here would cut those weights out of backward. Re-cast for the last pass.
   590	                torch.clear_autocast_cache()
   591	            with torch.set_grad_enabled(grad_enabled and last):
   592	                x = xa if h is None else xa + self._feedback(h, u_prev, x_in, t_raw)
   593	                for block in self.blocks:
   594	                    if use_checkpoint:
   595	                        x = checkpoint(block, x, ca, za, feat_rope, use_reentrant=True)
   596	                    else:
   597	                        x = block(x, ca, za, feat_rope)
   598	                h = x
   599	                if last:
   600	                    x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
   601	                    out = self.unpatchify(x)                  # (N, out_channels, H, W)
   602	                elif self.loop_embed is not None or return_passes:
   603	                    with torch.no_grad():
   604	                        u_prev = self.unpatchify(self.final_layer(h, c.detach())).detach()
   605	                if return_passes:
   606	                    hidden.append(h.detach())
   607	                    outputs.append(out.detach() if last else u_prev)
   608	        if return_passes:
   609	            return out, {"hidden": hidden, "outputs": outputs}
   610	        return out
   611	    
   612	    def _get_dynamic_rope(self, hw_seq_len, device, dtype):
   613	        """
   614	        Dynamically generate RoPE for variable-size inputs.
   615	
   616	        Args:
   617	            hw_seq_len: patch grid side length (H // patch_size)
   618	            device: target device
   619	            dtype: target dtype
   620	        Returns:
   621	            A temporary RoPE forward callable.
   622	        """
   623	        if not self.use_rope:
   624	            return None
   625	
   626	        half_head_dim = self.hidden_size // self.num_heads // 2
   627	        pt_seq_len = self.x_embedder.img_size[0] // self.patch_size
   628	
   629	        from einops import repeat
   630	        theta = 10000
   631	        freqs = 1. / (theta ** (torch.arange(0, half_head_dim, 2, device=device)[:(half_head_dim // 2)].float() / half_head_dim))
   632	
   633	        t = torch.arange(hw_seq_len, device=device).float() / hw_seq_len * pt_seq_len
   634	
   635	        freqs = torch.einsum('..., f -> ... f', t, freqs)
   636	        freqs = repeat(freqs, '... n -> ... (n r)', r=2)
   637	
   638	        from .pos_embed import broadcat
   639	        freqs = broadcat((freqs[:, None, :], freqs[None, :, :]), dim=-1)
   640	
   641	        freqs_cos = freqs.cos().view(-1, freqs.shape[-1]).to(dtype)
   642	        freqs_sin = freqs.sin().view(-1, freqs.shape[-1]).to(dtype)
   643	
   644	        def dynamic_rope_fn(t_input):
   645	            from .pos_embed import rotate_half
   646	            return t_input * freqs_cos + rotate_half(t_input) * freqs_sin
   647	
   648	        return dynamic_rope_fn
   649	
   650	    def forward_flexible(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
   651	        """
   652	        Forward pass that supports variable input sizes.
   653	        Unlike the standard forward, this dynamically generates RoPE
   654	        to accommodate the current input resolution.
   655	        """
   656	        N, C, H, W = x.shape
   657	        assert H == W, "forward_flexible currently only supports square inputs"
   658	
   659	        current_hw_seq_len = H // self.patch_size
   660	
   661	        x_in = x
   662	        x = self.x_embedder(x)   # (N, T, D)
   663	        t_raw = t   
   664	        t = self.t_embedder(t)                                          # (N, D)
   665	        r = self.r_embedder(r)*(t_raw-r).unsqueeze(-1) if self.r_embedder is not None else 0    # (N, D)
   666	        c = t + r                                                        # (N, D)
   667	
   668	        c0 = self.t_block(c)
   669	
   670	        if self.z_dims is not None and z is not None:
   671	            z = z[0]
   672	            z = self.layer_norm(z)  
   673	            z = self.mlp_ca(z)
   674	
   675	        if self.use_rope:
   676	            train_hw_seq_len = self.x_embedder.img_size[0] // self.patch_size
   677	            if current_hw_seq_len != train_hw_seq_len:
   678	                feat_rope = self._get_dynamic_rope(current_hw_seq_len, x.device, x.dtype)
   679	            else:
   680	                feat_rope = self.feat_rope
   681	        else:
   682	            feat_rope = None
   683	
   684	        return self._loop_blocks_and_head(x, c0, c, z, feat_rope, n_loops, return_passes, x_in, t_raw)
   685	
   686	  
   687	
   688	def interpolate_pos_embed_2d(pos_embed, new_size, old_size):
   689	    """
   690	    Interpolate 2D positional embeddings via bicubic resize.
   691	    pos_embed: [1, old_H*old_W, D]
   692	    new_size: (new_H, new_W)
   693	    old_size: (old_H, old_W)
   694	    """
   695	    if new_size == old_size:
   696	        return pos_embed
   697	
   698	    old_H, old_W = old_size
   699	    new_H, new_W = new_size
   700	    D = pos_embed.shape[-1]
   701	
   702	    pos_embed_2d = pos_embed.reshape(1, old_H, old_W, D).permute(0, 3, 1, 2)
   703	
   704	    pos_embed_new = F.interpolate(
   705	        pos_embed_2d,
   706	        size=(new_H, new_W),
   707	        mode='bicubic',
   708	        align_corners=False
   709	    )
   710	
   711	    pos_embed_new = pos_embed_new.permute(0, 2, 3, 1).reshape(1, new_H * new_W, D)
   712	
   713	    return pos_embed_new
   714	
   715	def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
   716	    """
   717	    grid_size: int of the grid height and width
   718	    return:
   719	    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
   720	    """
   721	    grid_h = np.arange(grid_size, dtype=np.float32)
   722	    grid_w = np.arange(grid_size, dtype=np.float32)
   723	    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
   724	    grid = np.stack(grid, axis=0)
   725	
   726	    grid = grid.reshape([2, 1, grid_size, grid_size])
   727	    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
   728	    if cls_token and extra_tokens > 0:
   729	        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
   730	    return pos_embed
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
vosr.py:13:def sample_n_loops(seed, step, max_depth):
vosr.py:129:    def _teacher_target(self, model, model_tea, t, t_, lq_noised, lq_weak, z_t, z_noised, z_weak, z_mixed, v_target):
vosr.py:135:            if model_tea is not None:
vosr.py:136:                v_cond = model_tea(inp_cond, t=t, z=z_noised)
vosr.py:137:                v_weak_pred = model_tea(inp_weak, t=t, z=z_weak)
vosr.py:141:                v_weak_pred = model(inp_weak, t=t, r=t, z=z_weak)
vosr.py:169:        v_current = model(inp, t, z=z_mixed)
vosr.py:170:        v_error = v_current - v
vosr.py:174:    def loss_fm_distill_shortcut_improved(self, model, lq, hq, z=None, model_tea=None):
vosr.py:190:        v = self._teacher_target(model, model_tea, t, t_, lq_noised, lq_weak, z_t, z_noised, z_weak, z_mixed, v_target)
vosr.py:192:        v_current = model(inp_mixed, t=t, r=t, z=z_mixed)
vosr.py:193:        v_loss = ((v_current - v) ** 2).mean()
vosr.py:198:            v1 = model(inp_i, t=t, r=s, z=z_mixed)
vosr.py:202:            v2 = model(inp_i, t=s, r=r, z=z_mixed)
vosr.py:206:        u_current = model(inp_mixed, t, r, z_mixed)
vosr.py:207:        u_loss = ((u_current - stopgrad(integral_approx)) ** 2).mean()
vosr.py:212:    def _rcgm_consistency(self, model, rng_state, inp_mixed, lq_mixed, z_t, z_mixed, t, r, t_, r_, v, DELTA_T, RCGM_N, n_loops=1):
vosr.py:215:        u_current = model(inp_mixed, t=t, r=r, z=z_mixed, n_loops=n_loops)
vosr.py:234:                v_step = model(inp_step, t=t_step_.reshape(-1), r=t_next_.reshape(-1), z=z_mixed, n_loops=n_loops)
vosr.py:244:            correction = (u_current.detach() * cof_l - Ft_tar * cof_r) - v
vosr.py:246:            rcgm_target = u_current.detach() - correction
vosr.py:248:        u_loss = ((u_current - stopgrad(rcgm_target)) ** 2).mean()
vosr.py:251:    def loss_fm_distill_rcgm_improved(self, model, lq, hq, z=None, model_tea=None, n_loops=1, return_terms=False):
vosr.py:269:        v = self._teacher_target(model, model_tea, t, t_, lq_noised, lq_weak, z_t, z_noised, z_weak, z_mixed, v_target)
vosr.py:272:        v_current = model(inp_mixed, t=t, r=t, z=z_mixed, n_loops=n_loops)
vosr.py:273:        v_loss = ((v_current - v) ** 2).mean()
vosr.py:275:        u_loss = self._rcgm_consistency(model, rng_state, inp_mixed, lq_mixed, z_t, z_mixed, t, r, t_, r_, v, DELTA_T, RCGM_N, n_loops=n_loops)
vosr.py:282:    def loss_recon_onestep(self, model, lq, z, gt_pix, decode_fn, lpips_fn, n_loops=1, lpips_weight=2.0):
vosr.py:291:        u = model(torch.cat([lq, eps], dim=1), t=t, r=r, z=z, n_loops=n_loops)
vosr.py:293:        with torch.autocast(device_type=device.type, enabled=False):
vosr.py:301:    def loss_set_c(self, model, lq, hq, z, model_tea, gt_pix, decode_fn, lpips_fn, n_loops=1, lambda_recon=0.5):
vosr.py:303:        from one extra student call at (1, 0) with the same n_loops."""
vosr.py:304:        loss_b, _, terms = self.loss_fm_distill_rcgm_improved(model, lq, hq, z, model_tea=model_tea, n_loops=n_loops, return_terms=True)
vosr.py:305:        loss_a, terms_a = self.loss_recon_onestep(model, lq, z, gt_pix, decode_fn, lpips_fn, n_loops=n_loops)
vosr.py:316:    def sample_onestep(self, model, lq, venc_fea=None, n_steps: int = 8, schedule: str = "linear", n_loops: int = 1, noise=None):
vosr.py:330:            u = model(inp, t_cur.repeat(B), t_next.repeat(B), venc_fea, n_loops=n_loops)
vosr.py:381:            d_cur = model(model_inp, model_t, z=model_venc_fea)
train_vosr_distill.py:9:from vosr import VOSR, sample_n_loops
train_vosr_distill.py:343:LOOPED_DEFAULTS = dict(loss_set='B', loop=False, loop_max_depth=4, lambda_recon=0.5,
train_vosr_distill.py:387:            "gradient_accumulation_steps": args.gradient_accumulation_steps,
train_vosr_distill.py:388:            "global_batch_per_optimizer_step": int(local_batch_size) * int(num_processes) * args.gradient_accumulation_steps}
train_vosr_distill.py:422:    assert config['loss_set'] in ('A', 'B', 'C'), config['loss_set']
train_vosr_distill.py:447:        f'ldit_distill_bs{args.train_batch_size*args.gradient_accumulation_steps:03d}'
train_vosr_distill.py:476:            gradient_accumulation_steps=args.gradient_accumulation_steps,
train_vosr_distill.py:480:            # feedback modules are unused on n_loops == 1 steps: let DDP tolerate it (same n_loops on every rank).
train_vosr_distill.py:525:    model_tea = None if args.loss_set == 'A' else LightningDiT(
train_vosr_distill.py:546:    if tea_ckpt_path is not None and model_tea is not None:
train_vosr_distill.py:552:        load_model_weights_with_interpolation(accelerator, model_tea, tea_state_dict, model_name="Teacher Model")
train_vosr_distill.py:556:    if model_tea is not None:
train_vosr_distill.py:557:        model_tea = model_tea.to(accelerator.device)
train_vosr_distill.py:558:        model_tea.eval()
train_vosr_distill.py:559:        requires_grad(model_tea, False)
train_vosr_distill.py:561:    if accelerator.is_main_process and model_tea is not None:
train_vosr_distill.py:562:        tea_total_params = sum(p.numel() for p in model_tea.parameters())
train_vosr_distill.py:592:    if args.loss_set in ('A', 'C'):
train_vosr_distill.py:619:    def unwrap_model(model):
train_vosr_distill.py:620:        model = accelerator.unwrap_model(model)
train_vosr_distill.py:681:        logger.info(f"  gradient_accumulation_steps = {args.gradient_accumulation_steps}")
train_vosr_distill.py:682:        logger.info(f"  Effective batch size per GPU = {local_batch_size * args.gradient_accumulation_steps}")
train_vosr_distill.py:683:        logger.info(f"  Total effective batch size = {local_batch_size * accelerator.num_processes * args.gradient_accumulation_steps}")
train_vosr_distill.py:684:        logger.info(f"  Expected total batch size = {args.train_batch_size * args.gradient_accumulation_steps}")
train_vosr_distill.py:685:        if local_batch_size * accelerator.num_processes * args.gradient_accumulation_steps != args.train_batch_size * args.gradient_accumulation_steps:
train_vosr_distill.py:780:        unwrapped_model = accelerator.unwrap_model(model)
train_vosr_distill.py:840:        logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
train_vosr_distill.py:866:    unwrapped_model_ae = accelerator.unwrap_model(model_ae)
train_vosr_distill.py:869:    unwrapped_venc = accelerator.unwrap_model(venc)
train_vosr_distill.py:898:                with accelerator.autocast():
train_vosr_distill.py:906:            with accelerator.accumulate(model):
train_vosr_distill.py:911:                n_loops = sample_n_loops(args.seed or 0, global_step, args.loop_max_depth) if args.loop else 1
train_vosr_distill.py:921:                with accelerator.autocast():
train_vosr_distill.py:922:                    if args.loss_set == 'A':
train_vosr_distill.py:923:                        loss, terms = vosr.loss_recon_onestep(model, lq, z, hq_pix, decode_fn, lpips_loss_fn, n_loops=n_loops)
train_vosr_distill.py:925:                    elif args.loss_set == 'C':
train_vosr_distill.py:927:                        loss, loss_backward, terms = vosr.loss_set_c(model, lq, hq, z, model_tea, hq_pix, decode_fn, lpips_loss_fn,
train_vosr_distill.py:928:                                                                     n_loops=n_loops, lambda_recon=args.lambda_recon)
train_vosr_distill.py:931:                        loss, loss_backward = vosr.loss_fm_distill_shortcut_improved(model, lq, hq, z, model_tea=model_tea)
train_vosr_distill.py:933:                        loss, loss_backward, terms = vosr.loss_fm_distill_rcgm_improved(model, lq, hq, z, model_tea=model_tea,
train_vosr_distill.py:934:                                                                                         n_loops=n_loops, return_terms=True)
train_vosr_distill.py:950:                    update_ema(ema, accelerator.unwrap_model(model), args.ema_decay)
train_vosr_distill.py:960:                    rec = {"step": global_step, "n_loops": n_loops, **terms_mean}
train_vosr_distill.py:981:                        unwrapped_model = accelerator.unwrap_model(model)
train_vosr_distill.py:1038:                                with accelerator.autocast():

codex
The fix is present at the claimed model boundary. I’m now checking the harder cache-lifetime cases: multiple student calls within one autocast region, the HQ non-final head, earlier graphs surviving a cache clear, and compiled/eager differences across every parameter family.
exec
/bin/bash -lc "nl -ba models/lightningdit.py | sed -n '1,335p'; nl -ba models/lightningdit.py | sed -n '500,715p'; nl -ba train_vosr_distill.py | sed -n '880,970p'; nl -ba vosr.py | sed -n '120,315p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
   181	            nn.Linear(hidden_size, hidden_size, bias=True),
   182	        )
   183	
   184	    @staticmethod
   185	    def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
   186	        """
   187	        Create sinusoidal timestep embeddings.
   188	        Args:
   189	            t: A 1-D Tensor of N indices, one per batch element. These may be fractional.
   190	            dim: The dimension of the output.
   191	            max_period: Controls the minimum frequency of the embeddings.
   192	        Returns:
   193	            An (N, D) Tensor of positional embeddings.
   194	        """
   195	        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
   196	        half = dim // 2
   197	        freqs = torch.exp(
   198	            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
   199	        ).to(device=t.device)
   200	        
   201	        args = t[:, None].float() * freqs[None]
   202	        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
   203	        
   204	        if dim % 2:
   205	            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
   206	            
   207	        return embedding
   208	    
   209	    # @torch.compile
   210	    def forward(self, t: torch.Tensor) -> torch.Tensor:
   211	        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
   212	        t_emb = self.mlp(t_freq)
   213	        return t_emb
   214	
   215	
   216	class LightningDiTBlock(nn.Module):
   217	    """
   218	    Lightning DiT Block. We add features including: 
   219	    - ROPE
   220	    - QKNorm 
   221	    - RMSNorm
   222	    - SwiGLU
   223	    - No shift AdaLN.
   224	    Not all of them are used in the final model, please refer to the paper for more details.
   225	    """
   226	    def __init__(
   227	        self,
   228	        hidden_size,
   229	        num_heads,
   230	        mlp_ratio=4.0,
   231	        use_qknorm=False,
   232	        use_swiglu=False, 
   233	        use_rmsnorm=False,
   234	        wo_shift=False,
   235	        z_dims=None,
   236	        num_fused_layers=1,
   237	        encdim_ratio=2,
   238	        **block_kwargs
   239	    ):
   240	        super().__init__()
   241	        # Initialize normalization layers
   242	        if not use_rmsnorm:
   243	            self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
   244	            self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
   245	        else:
   246	            self.norm1 = RMSNorm(hidden_size)
   247	            self.norm2 = RMSNorm(hidden_size)
   248	            
   249	        # Initialize attention layer
   250	        self.attn = Attention(
   251	            hidden_size,
   252	            num_heads=num_heads,
   253	            qkv_bias=True,
   254	            qk_norm=use_qknorm,
   255	            use_rmsnorm=use_rmsnorm,
   256	            **block_kwargs
   257	        )
   258	        
   259	        # Initialize MLP layer
   260	        mlp_hidden_dim = int(hidden_size * mlp_ratio)
   261	        approx_gelu = lambda: nn.GELU(approximate="tanh")
   262	        if use_swiglu:
   263	            # here we did not use SwiGLU from xformers because it is not compatible with torch.compile for now.
   264	            self.mlp = SwiGLUFFN(hidden_size, int(2/3 * mlp_hidden_dim))
   265	        else:
   266	            self.mlp = Mlp(
   267	                in_features=hidden_size,
   268	                hidden_features=mlp_hidden_dim,
   269	                act_layer=approx_gelu,
   270	                drop=0
   271	            )
   272	
   273	
   274	        self.scale_shift_table = nn.Parameter(torch.randn(6, hidden_size) / hidden_size**0.5)
   275	
   276	        self.z_dims = z_dims
   277	        if self.z_dims is not None:
   278	            # self.num_fused_layers = num_fused_layers
   279	            # self.layer_weights = nn.Parameter(torch.zeros(num_fused_layers))
   280	            # approx_gelu = lambda: nn.GELU(approximate="tanh")
   281	            # self.layer_norm = nn.LayerNorm(self.z_dims)
   282	            # self.mlp_ca = Mlp(
   283	            #     in_features=self.z_dims,
   284	            #     hidden_features=hidden_size * encdim_ratio,
   285	            #     out_features=hidden_size,
   286	            #     act_layer=approx_gelu,
   287	            #     drop=0
   288	            # )
   289	
   290	            self.cross_attn = MultiHeadCrossAttention(d_model=hidden_size, num_heads=num_heads, qk_norm=use_qknorm)
   291	            # self.cross_attn = MultiHeadCrossAttention(d_model=hidden_size, num_heads=num_heads, qk_norm=use_qknorm, **block_kwargs)
   292	
   293	    @torch.compile
   294	    def forward(self, x, c, z=None, feat_rope=None):
   295	        B, N, C = x.shape
   296	
   297	        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
   298	            self.scale_shift_table[None] + c.reshape(B, 6, -1)
   299	        ).chunk(6, dim=1)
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
   530	        x_in = x
   531	        x = self.x_embedder(x)
   532	        t_raw = t                                                        # (N,) save raw timestep
   533	        t = self.t_embedder(t)                                          # (N, D)
   534	        r = self.r_embedder(r)*(t_raw-r).unsqueeze(-1) if self.r_embedder is not None else 0    # (N, D)
   535	        c = t + r                                                        # (N, D)
   536	
   537	        c0 = self.t_block(c)
   538	
   539	        if self.z_dims is not None:
   540	            z = z[0]
   541	            z = self.layer_norm(z)  
   542	            z = self.mlp_ca(z)  
   543	
   544	        return self._loop_blocks_and_head(x, c0, c, z, self.feat_rope, n_loops, return_passes, x_in, t_raw)
   545	
   546	    def _loop_state(self, h, eps=1e-6):
   547	        if self.loop_state_norm == 'rms':
   548	            hf = h.float()
   549	            return (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(h.dtype)
   550	        return h
   551	
   552	    def _feedback(self, h, u_prev, x_in, t_raw):
   553	        """Added to the anchor on pass k > 1, from pass k-1's hidden state h and head output u_prev."""
   554	        f = None
   555	        if self.loop_fuse is not None:
   556	            f = self.loop_fuse(self._loop_state(h))
   557	        if self.loop_embed is not None:
   558	            # Clean-latent estimate z_t - t * u_prev, z_t = noisy-latent half of the input cat([lq, z_t]).
   559	            # Deliberately t, not (t - r): it is always an estimate of the clean latent, also for calls with
   560	            # r > 0 or r = t; at the one-step point (t=1, r=0) it equals z_t - (t - r) * u.
   561	            z_t = x_in[:, -self.out_channels:]
   562	            z_hat = z_t - t_raw.reshape(-1, 1, 1, 1).to(z_t.dtype) * u_prev
   563	            e = self.loop_embed(z_hat)
   564	            f = e if f is None else f + e
   565	        return f
   566	
   567	    def _loop_blocks_and_head(self, x0, c0, c, z, feat_rope, n_loops=1, return_passes=False, x_in=None, t_raw=None):
   568	        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
   569	        anchor tokens x0 (pass k>1 input: x0 + feedback from pass k-1, see _feedback); head on the
   570	        last pass (and, without gradient, on earlier passes when the feedback or return_passes needs it).
   571	        Only the last pass carries gradient; an enclosing no_grad is respected."""
   572	        n_loops = int(n_loops)
   573	        if n_loops < 1:
   574	            raise ValueError(f"n_loops must be >= 1, got {n_loops}")
   575	        if n_loops > 1 and self.loop_fuse is None and self.loop_embed is None:
   576	            raise ValueError("n_loops > 1 requires a model built with loop_fuse=True")
   577	        use_checkpoint = self.use_checkpoint
   578	        grad_enabled = torch.is_grad_enabled()
   579	        hidden, outputs = [], []
   580	        h = u_prev = None
   581	        for k in range(n_loops):
   582	            last = (k == n_loops - 1)
   583	            # Non-last passes see detached inputs: numerically identical, and they then hit the same
   584	            # torch.compile graphs as other no-grad calls (requires_grad is part of the guards).
   585	            xa, ca, za = (x0, c0, z) if last else (x0.detach(), c0.detach(), _detach(z))
   586	            if last and k > 0 and grad_enabled and _autocast_active():
   587	                # Autocast caches the low-precision cast of a weight at its first use inside the autocast
   588	                # context, also under no_grad. Casts made in the earlier (no-grad) passes carry no graph;
   589	                # reusing them here would cut those weights out of backward. Re-cast for the last pass.
   590	                torch.clear_autocast_cache()
   591	            with torch.set_grad_enabled(grad_enabled and last):
   592	                x = xa if h is None else xa + self._feedback(h, u_prev, x_in, t_raw)
   593	                for block in self.blocks:
   594	                    if use_checkpoint:
   595	                        x = checkpoint(block, x, ca, za, feat_rope, use_reentrant=True)
   596	                    else:
   597	                        x = block(x, ca, za, feat_rope)
   598	                h = x
   599	                if last:
   600	                    x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
   601	                    out = self.unpatchify(x)                  # (N, out_channels, H, W)
   602	                elif self.loop_embed is not None or return_passes:
   603	                    with torch.no_grad():
   604	                        u_prev = self.unpatchify(self.final_layer(h, c.detach())).detach()
   605	                if return_passes:
   606	                    hidden.append(h.detach())
   607	                    outputs.append(out.detach() if last else u_prev)
   608	        if return_passes:
   609	            return out, {"hidden": hidden, "outputs": outputs}
   610	        return out
   611	    
   612	    def _get_dynamic_rope(self, hw_seq_len, device, dtype):
   613	        """
   614	        Dynamically generate RoPE for variable-size inputs.
   615	
   616	        Args:
   617	            hw_seq_len: patch grid side length (H // patch_size)
   618	            device: target device
   619	            dtype: target dtype
   620	        Returns:
   621	            A temporary RoPE forward callable.
   622	        """
   623	        if not self.use_rope:
   624	            return None
   625	
   626	        half_head_dim = self.hidden_size // self.num_heads // 2
   627	        pt_seq_len = self.x_embedder.img_size[0] // self.patch_size
   628	
   629	        from einops import repeat
   630	        theta = 10000
   631	        freqs = 1. / (theta ** (torch.arange(0, half_head_dim, 2, device=device)[:(half_head_dim // 2)].float() / half_head_dim))
   632	
   633	        t = torch.arange(hw_seq_len, device=device).float() / hw_seq_len * pt_seq_len
   634	
   635	        freqs = torch.einsum('..., f -> ... f', t, freqs)
   636	        freqs = repeat(freqs, '... n -> ... (n r)', r=2)
   637	
   638	        from .pos_embed import broadcat
   639	        freqs = broadcat((freqs[:, None, :], freqs[None, :, :]), dim=-1)
   640	
   641	        freqs_cos = freqs.cos().view(-1, freqs.shape[-1]).to(dtype)
   642	        freqs_sin = freqs.sin().view(-1, freqs.shape[-1]).to(dtype)
   643	
   644	        def dynamic_rope_fn(t_input):
   645	            from .pos_embed import rotate_half
   646	            return t_input * freqs_cos + rotate_half(t_input) * freqs_sin
   647	
   648	        return dynamic_rope_fn
   649	
   650	    def forward_flexible(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
   651	        """
   652	        Forward pass that supports variable input sizes.
   653	        Unlike the standard forward, this dynamically generates RoPE
   654	        to accommodate the current input resolution.
   655	        """
   656	        N, C, H, W = x.shape
   657	        assert H == W, "forward_flexible currently only supports square inputs"
   658	
   659	        current_hw_seq_len = H // self.patch_size
   660	
   661	        x_in = x
   662	        x = self.x_embedder(x)   # (N, T, D)
   663	        t_raw = t   
   664	        t = self.t_embedder(t)                                          # (N, D)
   665	        r = self.r_embedder(r)*(t_raw-r).unsqueeze(-1) if self.r_embedder is not None else 0    # (N, D)
   666	        c = t + r                                                        # (N, D)
   667	
   668	        c0 = self.t_block(c)
   669	
   670	        if self.z_dims is not None and z is not None:
   671	            z = z[0]
   672	            z = self.layer_norm(z)  
   673	            z = self.mlp_ca(z)
   674	
   675	        if self.use_rope:
   676	            train_hw_seq_len = self.x_embedder.img_size[0] // self.patch_size
   677	            if current_hw_seq_len != train_hw_seq_len:
   678	                feat_rope = self._get_dynamic_rope(current_hw_seq_len, x.device, x.dtype)
   679	            else:
   680	                feat_rope = self.feat_rope
   681	        else:
   682	            feat_rope = None
   683	
   684	        return self._loop_blocks_and_head(x, c0, c, z, feat_rope, n_loops, return_passes, x_in, t_raw)
   685	
   686	  
   687	
   688	def interpolate_pos_embed_2d(pos_embed, new_size, old_size):
   689	    """
   690	    Interpolate 2D positional embeddings via bicubic resize.
   691	    pos_embed: [1, old_H*old_W, D]
   692	    new_size: (new_H, new_W)
   693	    old_size: (old_H, old_W)
   694	    """
   695	    if new_size == old_size:
   696	        return pos_embed
   697	
   698	    old_H, old_W = old_size
   699	    new_H, new_W = new_size
   700	    D = pos_embed.shape[-1]
   701	
   702	    pos_embed_2d = pos_embed.reshape(1, old_H, old_W, D).permute(0, 3, 1, 2)
   703	
   704	    pos_embed_new = F.interpolate(
   705	        pos_embed_2d,
   706	        size=(new_H, new_W),
   707	        mode='bicubic',
   708	        align_corners=False
   709	    )
   710	
   711	    pos_embed_new = pos_embed_new.permute(0, 2, 3, 1).reshape(1, new_H * new_W, D)
   712	
   713	    return pos_embed_new
   714	
   715	def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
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
   961	                    now = time.time()
   962	                    rec["sec_per_step"] = now - step_t0
   963	                    rec["max_mem_alloc_gb"] = torch.cuda.max_memory_allocated() / 2**30
   964	                    with open(args.step_log, "a") as f:
   965	                        f.write(json.dumps(rec) + "\n")
   966	                    step_t0 = now
   967	                step_terms = []
   968	                global_step += 1
   969	                if global_step % args.checkpointing_steps == 0 and global_step > 0:
   970	                    accelerator.wait_for_everyone()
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

exec
/bin/bash -lc "rg -n \"autocast|clear_autocast|cosine|gradient|grad_check|loss_set|compile|dynamo|negative|cache\" tests/test_looped.py && nl -ba tests/test_looped.py | sed -n '560,895p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
116:def test_gradient_only_through_last_pass(use_checkpoint):
135:    # the gradient equals that of a manual "previous passes detached" computation
235:@pytest.mark.parametrize("loss_set", ["A", "B", "C"])
237:def test_loss_sets_forward_backward_and_n_loops(loss_set, n_loops):
251:    if loss_set == "A":
255:    elif loss_set == "B":
260:        loss, _, terms = vosr.loss_set_c(s, lq, hq, z, te, gt, decode_fn, lpips_fn, n_loops=n_loops, lambda_recon=0.5)
285:def test_set_a_gradient_reaches_student_not_decoder():
401:def test_rms_gradient_only_last_pass():
483:    args = SimpleNamespace(train_batch_size=32, gradient_accumulation_steps=1)
611:def test_feedback_gradient_only_through_last_pass():
741:def test_loss_set_b_with_hq_feedback_runs():
772:# ---------------- FB-01: bf16 autocast weight-cast cache vs. no-grad earlier passes ----------------
775:    return torch.autocast("cpu", dtype=torch.bfloat16)
795:def test_autocast_bf16_all_gradients_present(mode, norm, n_loops):
814:def test_autocast_gradients_match_fp32_direction(n_loops):
834:@pytest.mark.parametrize("loss_set", ["A", "B", "C"])
836:def test_loss_sets_under_autocast_train_feedback(loss_set, n_loops):
845:    with _bf16():  # one autocast context per micro-batch, as accelerator.autocast() in the training loop
846:        if loss_set == "A":
848:        elif loss_set == "B":
851:            loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, decode_fn, lpips_fn, n_loops=n_loops)
855:        assert g is not None and g.abs().sum() > 0, (loss_set, n_loops, n)
879:def test_autocast_gradients_with_torch_compile_cpu(tmp_path):
880:    """Same as test_autocast_bf16_all_gradients_present, with the model's @torch.compile active
881:    (inductor CPU backend; needs a C++ compiler). Runs in a subprocess without TORCHDYNAMO_DISABLE."""
887:        pytest.skip("no C++ compiler for the inductor CPU backend")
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
   736	    assert {id(p) for p in opt.param_groups[1]["params"]} == fb
   737	    assert {id(m.loop_embed.proj.weight), id(m.loop_embed.proj.bias)} <= fb
   738	    assert len(opt.param_groups[0]["params"]) + len(fb) == len(list(m.parameters()))
   739	
   740	
   741	def test_loss_set_b_with_hq_feedback_runs():
   742	    torch.manual_seed(0)
   743	    _, m, _ = _models_fb("hq")
   744	    nn.init.normal_(m.loop_embed.proj.weight, std=0.01)
   745	    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
   746	    log = []
   747	    loss, _, _ = _vosr().loss_fm_distill_rcgm_improved(Recorder(m, log), torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8),
   748	                                                       [torch.randn(2, 16, 32)], model_tea=tea, n_loops=3, return_terms=True)
   749	    loss.backward()
   750	    assert log == [3, 3, 3, 3] and torch.isfinite(loss)
   751	    assert m.loop_embed.proj.weight.grad.abs().sum() > 0
   752	
   753	
   754	def test_all_configs_parse_with_new_default():
   755	    import glob
   756	    import yaml
   757	    T = _train_mod()
   758	    for f in sorted(glob.glob("configs/looped/*.yml")):
   759	        cfg = yaml.safe_load(open(f))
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

exec
/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 python -c \"import torch; print('torch', torch.__version__, 'cuda_available', torch.cuda.is_available(), 'bf16_cpu_autocast', hasattr(torch, 'clear_autocast_cache'))\" && PYTHONDONTWRITEBYTECODE=1 TORCHDYNAMO_DISABLE=1 PYTHONPATH=. pytest -q tests/test_looped.py -k 'autocast_bf16_all_gradients_present or autocast_gradients_match_fp32_direction or loss_sets_under_autocast_train_feedback' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 975ms:
/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63: FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead. If you did not install pynvml directly, please report this to the maintainers of the package that installed pynvml for you.
  import pynvml  # type: ignore[import]
Traceback (most recent call last):
  File "<string>", line 1, in <module>
    import torch; print('torch', torch.__version__, 'cuda_available', torch.cuda.is_available(), 'bf16_cpu_autocast', hasattr(torch, 'clear_autocast_cache'))
    ^^^^^^^^^^^^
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
/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 python -c \"import torch; print('torch', torch.__version__, 'cuda_available', torch.cuda.is_available(), 'clear_cache', hasattr(torch, 'clear_autocast_cache'))\" && PYTHONDONTWRITEBYTECODE=1 TORCHDYNAMO_DISABLE=1 PYTHONPATH=. pytest -q tests/test_looped.py -k 'autocast_bf16_all_gradients_present or autocast_gradients_match_fp32_direction or loss_sets_under_autocast_train_feedback' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 2 in 5230ms:
/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63: FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead. If you did not install pynvml directly, please report this to the maintainers of the package that installed pynvml for you.
  import pynvml  # type: ignore[import]
torch 2.9.1+cu128 cuda_available True clear_cache True

==================================== ERRORS ====================================
____________________ ERROR collecting tests/test_looped.py _____________________
ImportError while importing test module '/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py'.
Hint: make sure your test modules/packages have valid Python names.
Traceback:
/home/cvlab20/anaconda3/lib/python3.13/importlib/__init__.py:88: in import_module
    return _bootstrap._gcd_import(name[level:], package, level)
tests/test_looped.py:13: in <module>
    from models.lightningdit import LightningDiT
models/lightningdit.py:24: in <module>
    from .rmsnorm import RMSNorm
models/rmsnorm.py:8: in <module>
    import fairscale.nn.model_parallel.initialize as fs_init
E   ModuleNotFoundError: No module named 'fairscale'
=========================== short test summary info ============================
ERROR tests/test_looped.py
!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!
1 warning, 1 error in 2.90s

exec
/bin/bash -lc "which -a python python3 pytest; conda env list; rg -n \"fairscale|pytest\" requirements.txt README.md configs -g '*.yml' -g '*.txt' | head -80; ls -la /mnt/sde/hyunbin/LoopedVOSR" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 745ms:
/home/cvlab20/anaconda3/bin/python
/home/cvlab20/anaconda3/bin/python3
/usr/bin/python3
/bin/python3
/home/cvlab20/anaconda3/bin/pytest

# conda environments:
#
base                 * /home/cvlab20/anaconda3
4dgt_eb                /home/cvlab20/anaconda3/envs/4dgt_eb
NEF                    /home/cvlab20/anaconda3/envs/NEF
TESTR_tair             /home/cvlab20/anaconda3/envs/TESTR_tair
VideoReward            /home/cvlab20/anaconda3/envs/VideoReward
abcnet_tair            /home/cvlab20/anaconda3/envs/abcnet_tair
ai504                  /home/cvlab20/anaconda3/envs/ai504
anyflow_sf             /home/cvlab20/anaconda3/envs/anyflow_sf
c4g_eb                 /home/cvlab20/anaconda3/envs/c4g_eb
cl_BCI                 /home/cvlab20/anaconda3/envs/cl_BCI
cl_easi3r              /home/cvlab20/anaconda3/envs/cl_easi3r
cl_multinerf           /home/cvlab20/anaconda3/envs/cl_multinerf
cl_mvinpainter         /home/cvlab20/anaconda3/envs/cl_mvinpainter
cl_restormer           /home/cvlab20/anaconda3/envs/cl_restormer
cl_spotless            /home/cvlab20/anaconda3/envs/cl_spotless
cl_vgtw                /home/cvlab20/anaconda3/envs/cl_vgtw
cotracker3             /home/cvlab20/anaconda3/envs/cotracker3
cvr-eval               /home/cvlab20/anaconda3/envs/cvr-eval
cvr-gen                /home/cvlab20/anaconda3/envs/cvr-gen
da3                    /home/cvlab20/anaconda3/envs/da3
depthcues              /home/cvlab20/anaconda3/envs/depthcues
desplat                /home/cvlab20/anaconda3/envs/desplat
dynpose_v2d            /home/cvlab20/anaconda3/envs/dynpose_v2d
fmri_py311             /home/cvlab20/anaconda3/envs/fmri_py311
gam-libero             /home/cvlab20/anaconda3/envs/gam-libero
gard-dfrecon           /home/cvlab20/anaconda3/envs/gard-dfrecon
gaussian_splatting     /home/cvlab20/anaconda3/envs/gaussian_splatting
gr00t_n17              /home/cvlab20/anaconda3/envs/gr00t_n17
hb_ar                  /home/cvlab20/anaconda3/envs/hb_ar
je_cosmos              /home/cvlab20/anaconda3/envs/je_cosmos
kubric                 /home/cvlab20/anaconda3/envs/kubric
lagernvs               /home/cvlab20/anaconda3/envs/lagernvs
lagernvs_eb            /home/cvlab20/anaconda3/envs/lagernvs_eb
mgld-vsr               /home/cvlab20/anaconda3/envs/mgld-vsr
movies_eb              /home/cvlab20/anaconda3/envs/movies_eb
mvgenmaster_yeji       /home/cvlab20/anaconda3/envs/mvgenmaster_yeji
mvr                    /home/cvlab20/anaconda3/envs/mvr
neoverse_eb            /home/cvlab20/anaconda3/envs/neoverse_eb
nopo4d_eb              /home/cvlab20/anaconda3/envs/nopo4d_eb
pho_cosmos             /home/cvlab20/anaconda3/envs/pho_cosmos
pho_dit4sr             /home/cvlab20/anaconda3/envs/pho_dit4sr
pho_fmri_eeg           /home/cvlab20/anaconda3/envs/pho_fmri_eeg
pho_mvr                /home/cvlab20/anaconda3/envs/pho_mvr
pho_robocasa           /home/cvlab20/anaconda3/envs/pho_robocasa
pho_tair               /home/cvlab20/anaconda3/envs/pho_tair
pho_unit               /home/cvlab20/anaconda3/envs/pho_unit
re10k                  /home/cvlab20/anaconda3/envs/re10k
reflex                 /home/cvlab20/anaconda3/envs/reflex
robocasa_bench         /home/cvlab20/anaconda3/envs/robocasa_bench
robotwin_bench         /home/cvlab20/anaconda3/envs/robotwin_bench
robust_vggt            /home/cvlab20/anaconda3/envs/robust_vggt
self_forcing           /home/cvlab20/anaconda3/envs/self_forcing
som                    /home/cvlab20/anaconda3/envs/som
sonjooho               /home/cvlab20/anaconda3/envs/sonjooho
synth_distractor_bproc   /home/cvlab20/anaconda3/envs/synth_distractor_bproc
trackcraft3r           /home/cvlab20/anaconda3/envs/trackcraft3r
vbench                 /home/cvlab20/anaconda3/envs/vbench
vggt                   /home/cvlab20/anaconda3/envs/vggt
vggt4d                 /home/cvlab20/anaconda3/envs/vggt4d
vggt_yeji              /home/cvlab20/anaconda3/envs/vggt_yeji
vggt_yeji_facescape    /home/cvlab20/anaconda3/envs/vggt_yeji_facescape
videophy               /home/cvlab20/anaconda3/envs/videophy
vidqual                /home/cvlab20/anaconda3/envs/vidqual
waft                   /home/cvlab20/anaconda3/envs/waft
                       /mnt/sde/eunbeen/envs/neoverse_eb
                       /mnt/sde/hyuna_data/envs/monst3r
                       /mnt/sde/hyunbin/lipforcing/env
                       /mnt/sde/m_jaewon/iclr27/envs/cosmos-robocasa
                       /mnt/sde/seokyeong/conda_envs/da3
                       /mnt/sde/seokyeong/conda_envs/delta
                       /mnt/sde/seokyeong/conda_envs/delta_training
                       /mnt/sde/seokyeong/conda_envs/kdgap
                       /mnt/sde/seokyeong/conda_envs/kdgap4d
                       /mnt/sde/seokyeong/conda_envs/moge3
                       /mnt/sde/seokyeong/conda_envs/promo3d
                       /mnt/sde/seokyeong/conda_envs/sam3
                       /mnt/sde/seokyeong/conda_envs/slides
                       /mnt/sde/seokyeong/conda_envs/tapip3d
                       /mnt/sde/seokyeong/conda_envs/tfo
                       /mnt/sde/sonjooho/envs/mosca
                       /mnt/sde/sonjooho/envs/mosca310

requirements.txt:9:fairscale==0.4.13
total 112
drwxrwxr-x  13 cvlab20 cvlab20  4096 Dec 11 21:02 .
drwxrwxr-x  12 cvlab20 cvlab20  4096 Dec 11 18:13 ..
drwxrwxr-x   4 cvlab20 cvlab20  4096 Dec 11 18:42 .cache
drwxrwxr-x   4 cvlab20 cvlab20  4096 Dec 11 19:26 .hf_cache
drwxrwxr-x   4 cvlab20 cvlab20  4096 Dec 11 18:21 .hf_home
drwxrwxr-x 334 cvlab20 cvlab20 20480 Dec 11 22:43 .tmp
drwxrwxr-x   8 cvlab20 cvlab20  4096 Dec 11 18:32 .uv_cache
drwxrwxr-x  14 cvlab20 cvlab20  4096 Dec 11 20:46 VOSR
drwxrwxr-x   8 cvlab20 cvlab20  4096 Dec 11 18:36 VOSR_upstream
drwxrwxr-x   3 cvlab20 cvlab20  4096 Dec 11 18:38 data
drwxrwxr-x   5 cvlab20 cvlab20  4096 Dec 11 18:32 env
drwxrwxr-x   2 cvlab20 cvlab20  4096 Dec 11 21:02 logs
-rw-rw-r--   1 cvlab20 cvlab20 33855 Dec 11 22:12 plan.md
-rwxrwxr-x   1 cvlab20 cvlab20  3042 Dec 11 20:56 prune_ckpts.sh
-rwxrwxr-x   1 cvlab20 cvlab20  3113 Dec 11 21:02 release_gpus.sh
drwxrwxr-x   2 cvlab20 cvlab20  4096 Dec 11 22:45 reviews

exec
/bin/bash -lc 'ls -l /mnt/sde/hyunbin/LoopedVOSR/env/bin/python /mnt/sde/hyunbin/LoopedVOSR/env/bin/pytest; /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c "import torch, fairscale, timm, pytest; print(torch.__version__, torch.cuda.is_available(), fairscale.__version__)"' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 664ms:
-rwxrwxr-x 1 cvlab20 cvlab20 340 Dec 11 18:32 /mnt/sde/hyunbin/LoopedVOSR/env/bin/pytest
lrwxrwxrwx 1 cvlab20 cvlab20  19 Dec 11 18:21 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -> /usr/bin/python3.10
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
/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c \"import torch, fairscale, timm, pytest; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'fairscale', fairscale.__version__)\" && PYTHONDONTWRITEBYTECODE=1 TORCHDYNAMO_DISABLE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/pytest -q tests/test_looped.py -k 'autocast_bf16_all_gradients_present or autocast_gradients_match_fp32_direction or loss_sets_under_autocast_train_feedback' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 31901ms:
torch 2.5.1+cu121 cuda True fairscale 0.4.13
....................                                                     [100%]
20 passed, 52 deselected in 27.24s

exec
/bin/bash -lc "rg -n \"use_checkpoint|gradient_checkpoint\" configs/looped/*.yml train_vosr_distill.py; nl -ba configs/looped/A_loop.yml | sed -n '1,130p'; nl -ba configs/looped/B_loop.yml | sed -n '1,130p'; nl -ba configs/looped/C_loop.yml | sed -n '1,130p'; sed -n '270,315p' /mnt/sde/hyunbin/LoopedVOSR/plan.md" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	# Looped VOSR pilot, run A_loop: fine-tune VOSR_0.5B_os, loss set A, looped (n_loops ~ U{1..4} per step).
     2	# Generated from configs/train_yml/one_step/VOSR_0.5B.yml; only the keys below the marker and the
     3	# dataset/steps/ckpt/ema/output keys differ.
     4	train_dataset_config: configs/looped/satext_train_dataset.txt
     5	suffix: ''
     6	
     7	test_lq_dir: preset/datasets/RealSR/test_LR
     8	test_gt_dir: preset/datasets/RealSR/test_HR
     9	test_upscale: 4
    10	
    11	infer_steps: 1
    12	resolution: 512
    13	train_batch_size: 16   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 4/card x accumulation 2 = 32. One card: --set train_batch_size=4 gradient_accumulation_steps=8 (micro-batch 8 OOMs in the decoder+LPIPS backward)
    14	gradient_accumulation_steps: 2
    15	dataloader_num_workers: 8
    16	
    17	# Model configuration
    18	
    19	patch_size: 2
    20	mlp_ratio: 4
    21	use_qknorm: True
    22	use_swiglu: True
    23	use_rope: True
    24	use_rmsnorm: True
    25	wo_shift: False
    26	
    27	dim: 1024
    28	depth: 28
    29	num_heads: 16
    30	
    31	use_8bit_adam: False
    32	
    33	
    34	ae_type: sd2
    35	ae_path: preset/ckpts/stable-diffusion-2-1-base
    36	lwdecoder_path: preset/ckpts/sd21_lwdecoder.pth
    37	
    38	
    39	# Training configuration
    40	learning_rate: 2.0e-5
    41	max_train_steps: 5000
    42	checkpointing_steps: 2500
    43	inference_steps: 5000
    44	adam_beta1: 0.9
    45	adam_beta2: 0.95
    46	adam_weight_decay: 1.0e-2
    47	adam_epsilon: 1.0e-08
    48	max_grad_norm: 1.0
    49	lr_scheduler: constant_with_warmup 
    50	lr_warmup_steps: 0
    51	lr_num_cycles: 1
    52	
    53	use_ema: True
    54	mixed_precision: bf16
    55	tracker_project_name: vosr
    56	seed: 42
    57	ema_decay: 0.999
    58	
    59	time_dist: ['uniform', 0, 1.0]
    60	
    61	
    62	
    63	cfg_ratio: 0.1
    64	cfg_scale: 0.5
    65	
    66	teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
    67	
    68	
    69	
    70	weak_cond_strength_aelq: 0.1
    71	weak_cond_strength_aelq_list: [0.05, 0.25]
    72	
    73	
    74	
    75	cond_strength_aelq_list: [5, 1]
    76	
    77	
    78	dinov2_size: 448
    79	enc_type: dinov2b
    80	enc_dim: 768
    81	layer_dinov2b_list: [8] # [2,5,8,11]
    82	
    83	interp_type: lin
    84	
    85	u_weight: 1.0
    86	a: 1.0
    87	b: 1.0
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
   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop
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
   111	loop: true
   112	loop_max_depth: 4
   113	lambda_recon: 0.5
   114	inloop_eval: false
   115	step_log: step_log.jsonl
   116	save_full_state: true
   117	strict_init: true
     1	# Looped VOSR pilot, run B_loop: fine-tune VOSR_0.5B_os, loss set B, looped (n_loops ~ U{1..4} per step).
     2	# Generated from configs/train_yml/one_step/VOSR_0.5B.yml; only the keys below the marker and the
     3	# dataset/steps/ckpt/ema/output keys differ.
     4	train_dataset_config: configs/looped/satext_train_dataset.txt
     5	suffix: ''
     6	
     7	test_lq_dir: preset/datasets/RealSR/test_LR
     8	test_gt_dir: preset/datasets/RealSR/test_HR
     9	test_upscale: 4
    10	
    11	infer_steps: 1
    12	resolution: 512
    13	train_batch_size: 32   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 8/card, accumulation 1. One card: --set train_batch_size=8 gradient_accumulation_steps=4
    14	gradient_accumulation_steps: 1
    15	dataloader_num_workers: 8
    16	
    17	# Model configuration
    18	
    19	patch_size: 2
    20	mlp_ratio: 4
    21	use_qknorm: True
    22	use_swiglu: True
    23	use_rope: True
    24	use_rmsnorm: True
    25	wo_shift: False
    26	
    27	dim: 1024
    28	depth: 28
    29	num_heads: 16
    30	
    31	use_8bit_adam: False
    32	
    33	
    34	ae_type: sd2
    35	ae_path: preset/ckpts/stable-diffusion-2-1-base
    36	lwdecoder_path: preset/ckpts/sd21_lwdecoder.pth
    37	
    38	
    39	# Training configuration
    40	learning_rate: 2.0e-5
    41	max_train_steps: 5000
    42	checkpointing_steps: 2500
    43	inference_steps: 5000
    44	adam_beta1: 0.9
    45	adam_beta2: 0.95
    46	adam_weight_decay: 1.0e-2
    47	adam_epsilon: 1.0e-08
    48	max_grad_norm: 1.0
    49	lr_scheduler: constant_with_warmup 
    50	lr_warmup_steps: 0
    51	lr_num_cycles: 1
    52	
    53	use_ema: True
    54	mixed_precision: bf16
    55	tracker_project_name: vosr
    56	seed: 42
    57	ema_decay: 0.999
    58	
    59	time_dist: ['uniform', 0, 1.0]
    60	
    61	
    62	
    63	cfg_ratio: 0.1
    64	cfg_scale: 0.5
    65	
    66	teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
    67	
    68	
    69	
    70	weak_cond_strength_aelq: 0.1
    71	weak_cond_strength_aelq_list: [0.05, 0.25]
    72	
    73	
    74	
    75	cond_strength_aelq_list: [5, 1]
    76	
    77	
    78	dinov2_size: 448
    79	enc_type: dinov2b
    80	enc_dim: 768
    81	layer_dinov2b_list: [8] # [2,5,8,11]
    82	
    83	interp_type: lin
    84	
    85	u_weight: 1.0
    86	a: 1.0
    87	b: 1.0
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
   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/B_loop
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
   111	loop: true
   112	loop_max_depth: 4
   113	lambda_recon: 0.5
   114	inloop_eval: false
   115	step_log: step_log.jsonl
   116	save_full_state: true
   117	strict_init: true
     1	# Looped VOSR pilot, run C_loop: fine-tune VOSR_0.5B_os, loss set C, looped (n_loops ~ U{1..4} per step).
     2	# Generated from configs/train_yml/one_step/VOSR_0.5B.yml; only the keys below the marker and the
     3	# dataset/steps/ckpt/ema/output keys differ.
     4	train_dataset_config: configs/looped/satext_train_dataset.txt
     5	suffix: ''
     6	
     7	test_lq_dir: preset/datasets/RealSR/test_LR
     8	test_gt_dir: preset/datasets/RealSR/test_HR
     9	test_upscale: 4
    10	
    11	infer_steps: 1
    12	resolution: 512
    13	train_batch_size: 8   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 2/card x accumulation 4 = 32. One card: --set train_batch_size=2 gradient_accumulation_steps=16 (micro-batch 2 peaks at 34.9 GB; 4 does not fit)
    14	gradient_accumulation_steps: 4
    15	dataloader_num_workers: 8
    16	
    17	# Model configuration
    18	
    19	patch_size: 2
    20	mlp_ratio: 4
    21	use_qknorm: True
    22	use_swiglu: True
    23	use_rope: True
    24	use_rmsnorm: True
    25	wo_shift: False
    26	
    27	dim: 1024
    28	depth: 28
    29	num_heads: 16
    30	
    31	use_8bit_adam: False
    32	
    33	
    34	ae_type: sd2
    35	ae_path: preset/ckpts/stable-diffusion-2-1-base
    36	lwdecoder_path: preset/ckpts/sd21_lwdecoder.pth
    37	
    38	
    39	# Training configuration
    40	learning_rate: 2.0e-5
    41	max_train_steps: 5000
    42	checkpointing_steps: 2500
    43	inference_steps: 5000
    44	adam_beta1: 0.9
    45	adam_beta2: 0.95
    46	adam_weight_decay: 1.0e-2
    47	adam_epsilon: 1.0e-08
    48	max_grad_norm: 1.0
    49	lr_scheduler: constant_with_warmup 
    50	lr_warmup_steps: 0
    51	lr_num_cycles: 1
    52	
    53	use_ema: True
    54	mixed_precision: bf16
    55	tracker_project_name: vosr
    56	seed: 42
    57	ema_decay: 0.999
    58	
    59	time_dist: ['uniform', 0, 1.0]
    60	
    61	
    62	
    63	cfg_ratio: 0.1
    64	cfg_scale: 0.5
    65	
    66	teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
    67	
    68	
    69	
    70	weak_cond_strength_aelq: 0.1
    71	weak_cond_strength_aelq_list: [0.05, 0.25]
    72	
    73	
    74	
    75	cond_strength_aelq_list: [5, 1]
    76	
    77	
    78	dinov2_size: 448
    79	enc_type: dinov2b
    80	enc_dim: 768
    81	layer_dinov2b_list: [8] # [2,5,8,11]
    82	
    83	interp_type: lin
    84	
    85	u_weight: 1.0
    86	a: 1.0
    87	b: 1.0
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
   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/C_loop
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
   111	loop: true
   112	loop_max_depth: 4
   113	lambda_recon: 0.5
   114	inloop_eval: false
   115	step_log: step_log.jsonl
   116	save_full_state: true
   117	strict_init: true
| RealSR | light decoder, wavelet | 24.84 | 0.7117 | 0.2878 | 0.2106 | 69.91 |
| RealSR | light decoder, no fix | 24.44 | 0.7112 | 0.2862 | 0.2087 | 69.95 |
| ScreenSR | Paper | 21.94 | 0.6142 | 0.2198 | 0.1405 | 71.93 |
| ScreenSR | light decoder, adain | 21.89 | 0.6127 | 0.2216 | 0.1421 | 72.04 |
| ScreenSR | light decoder, wavelet | 21.88 | 0.6129 | 0.2155 | 0.1373 | 72.07 |

- **Locked for every later evaluation:** adain colour fix, light decoder, PSNR and SSIM on the Y channel of BT.601 YCbCr (`pyiqa` `color_space='ycbcr'`; its default Y is YIQ and reads about 1.3 dB lower).
- **Stop-gate:** passed. Both benchmarks are inside the 11.4 tolerances with the locked settings.
- **Notes:** the released script's default is wavelet, which leaves RealSR PSNR 0.58 dB low. ScreenSR is evaluated at scale 1 (its LR images are already 512²). VAE posterior sample versus mode makes no difference to 4 decimals.

### 11.8 Memory and speed on 48 GB cards (measured 2026-12-11)

- The released training script runs out of memory at 32 and at 16 images per card. 8 per card fits for set B; set A needs 4 per card because the pixel loss backpropagates through the decoder.
- Released set B without the loop: about 8 GPU-seconds per optimizer step at global batch 32. Looped set B on one card: 7.5 s (1 pass) to 14.1 s (4 passes), about 10.9 s on average.
- Set A on four cards: about 2.7 s per step looped. On two cards: about 4.2 s per step for the control.

### 11.9 Code review log (Codex `gpt-5.6-sol`, xhigh)

**Training side** (`models/lightningdit.py`, `vosr.py`, `train_vosr_distill.py`, `configs/looped/`, `tools/`, `tests/test_looped.py`, `tests/gpu_zero_fuse_equiv.py`): **PASS at round 2**, 2026-12-11 19:53 KST. Outputs in `reviews/gate2_train_r{1,2}_out.md`.

- Round 1: no blockers. Verified correct: loop semantics and gradient paths, default path bit-identical to upstream, loop-count plumbing, set A/B/C conventions, sampler isolation, EMA, all seven configs.
- Round 1 findings and outcome:
  - TR-01 (major): strict weight-loading check aborted the unchanged upstream config. Fixed with opt-in `strict_init`, set in our configs.
  - TR-02 (major): a resume restarts data order and crops, so a resumed run loses pairing with its partner. Accepted as a limit; every resume is recorded in `<run>/resume_events.jsonl`. **Run each pilot pair without interruption, or treat a resumed pair as unpaired.**
  - TR-03 (major): upstream's `_resume` suffix moves the output folder when `resume_ckpt` is set. Guarded: our configs refuse it. Resume by rerunning the identical command.
  - TR-04 (minor): step log held one rank's loss. Now reduced across ranks.
  - TR-05 (minor): GPU equivalence script could not fail. Now asserts.
- Runs started before this review (try-runs, 2026-12-11 evening): `A_loop`, `A_c1`, `A_loop_rms` under `/mnt/sdf/hyunbin/LoopedVOSR/runs/`. None of the five findings changes what those runs compute, but `A_c1` was resumed once and the arms used different GPU layouts, so they are unpaired.

**Evaluation side** (`eval_looped.py`, `looped_eval/`, `stage0/`, `tests/test_eval_core.py`): **PASS at round 4**, 2026-12-11 20:50 KST. Outputs in `reviews/gate2_eval_r{1,2,3,4}_out.md`.

- Round 1 verified correct: pairing, per-image noise, the match to the released non-tiled path, AdaIN source, strict loading and loop-option propagation, `n_steps`/`n_loops` plumbing, the Y definition, per-image averaging, block-probe formula and indices, the 8-19 span.
- Findings and outcome:
  - EV-01 (blocker): a finished unit was identified without the checkpoint, and every run's default tag was the same directory name, so two runs at one step could alias. Fixed: default tag carries the run name; each unit has a manifest of content hashes and options, compared before any skip; older units need `--accept_legacy`.
  - EV-02 (blocker as rated; a defaults issue): defaults were one seed and wavelet. Now `--seeds 0 1 2` and adain.
  - EV-03 (blocker as rated): teacher-gap guidance 0.5 versus the teacher's default 2.0. Rebutted and accepted: the student was distilled toward omega 0.5 with weak strength 0.1, so that is the teacher that measures set B's headroom. Default weak strength changed from the sampler's 0.15 to 0.1. **Rerun `teacher_gap.py` with the new default before quoting its numbers.**
  - EV-04 (major): NIQE/MANIQA followed seed value 0. Now the first requested seed; negative seeds rejected.
  - EV-05 (major): the cross-check against the released script could not fail. Now asserts.
  - EV-06 (major): non-finite values could be recorded. Now rejected everywhere.
  - EV-R3-01 (major, introduced in round 2's fixes): a shadowed name crashed `assert_equivalence.py`. Fixed, with end-to-end tests of its main path.
- Results written before the manifest existed (all of 2026-12-11 evening) used explicit unique tags and correct settings. They are valid but carry no manifest.

### 11.10 Checkpoint retention (user ruling, 2026-12-11 20:55 KST)

- Training saves a resumable checkpoint every 500 steps, on `/mnt/sdf/hyunbin/LoopedVOSR/runs/`. Only the 1000-step checkpoints are kept: a checkpoint at a step ending in 500 is deleted as soon as the next 1000-step checkpoint is completely written.
- `prune_ckpts.sh watch` enforces this. It deletes by explicit file name and `rmdir`, never recursively, skips anything a running process has open, and leaves unexpected contents in place. Log: `logs/prune.log`.

exec
/bin/bash -lc "nl -ba tests/test_looped.py | sed -n '200,310p'; nl -ba tests/test_looped.py | sed -n '772,895p'; nl -ba models/light_decoder.py | sed -n '1,220p'; nl -ba models/rmsnorm.py | sed -n '1,180p'; nl -ba models/swiglu_ffn.py | sed -n '1,160p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
   236	@pytest.mark.parametrize("n_loops", [1, 3])
   237	def test_loss_sets_forward_backward_and_n_loops(loss_set, n_loops):
   238	    torch.manual_seed(0)
   239	    _, student = _models()
   240	    nn.init.normal_(student.loop_fuse.weight, std=0.01)
   241	    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
   242	    s_log, t_log = [], []
   243	    s, te = Recorder(student, s_log), Recorder(tea, t_log)
   244	    vosr = _vosr()
   245	    dec, lpips_fn = _decoder_and_lpips()
   246	    B = 2
   247	    lq, hq = torch.randn(B, 4, 8, 8), torch.randn(B, 4, 8, 8)
   248	    z = [torch.randn(B, 16, 32)]
   249	    gt = torch.rand(B, 3, 16, 16) * 2 - 1          # decoder upsamples 2x in this tiny config
   250	    decode_fn = lambda zl: dec(zl / 0.18215)
   251	    if loss_set == "A":
   252	        loss, terms = vosr.loss_recon_onestep(s, lq, z, gt, decode_fn, lpips_fn, n_loops=n_loops)
   253	        assert set(terms) == {"recon_mse", "recon_lpips"}
   254	        assert len(s_log) == 1 and not t_log
   255	    elif loss_set == "B":
   256	        loss, _, terms = vosr.loss_fm_distill_rcgm_improved(s, lq, hq, z, model_tea=te, n_loops=n_loops, return_terms=True)
   257	        assert set(terms) == {"v_loss", "u_loss"}
   258	        assert len(s_log) == 4  # v call, u call, 2 rollout calls
   259	    else:
   260	        loss, _, terms = vosr.loss_set_c(s, lq, hq, z, te, gt, decode_fn, lpips_fn, n_loops=n_loops, lambda_recon=0.5)
   261	        assert {"v_loss", "u_loss", "recon_mse", "recon_lpips", "loss_a", "loss_b"} <= set(terms)
   262	        torch.testing.assert_close(loss.detach(), terms["loss_b"] + 0.5 * terms["loss_a"])
   263	        assert len(s_log) == 5
   264	    assert s_log == [n_loops] * len(s_log)
   265	    assert all(v == "absent" for v in t_log)        # teacher never gets n_loops
   266	    assert torch.isfinite(loss)
   267	    loss.backward()
   268	    assert student.x_embedder.proj.weight.grad.abs().sum() > 0
   269	    if n_loops > 1:
   270	        assert student.loop_fuse.weight.grad.abs().sum() > 0
   271	    assert all(p.grad is None for p in tea.parameters())
   272	    assert all(p.grad is None for p in dec.parameters())
   273	
   274	
   275	def test_rcgm_default_call_unchanged_signature():
   276	    # upstream call shape still works and returns (loss, loss)
   277	    _, student = _models()
   278	    vosr = _vosr()
   279	    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
   280	    out = vosr.loss_fm_distill_rcgm_improved(student, torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8),
   281	                                             [torch.randn(2, 16, 32)], model_tea=tea)
   282	    assert len(out) == 2 and out[0] is out[1]
   283	
   284	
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
     1	# coding=utf-8
     2	"""
     3	Lightweight SD2 VAE Decoder with halved channel dimensions.
     4	
     5	Original SD2 VAE Decoder:
     6	    block_out_channels = [128, 256, 512, 512]
     7	    layers_per_block = 2  (results in 3 resnets per UpBlock)
     8	    mid_block: 2 ResnetBlock2D + 1 Attention (512-dim)
     9	    conv_in: 4 -> 512
    10	    conv_out: 128 -> 3
    11	
    12	Light Decoder (this file):
    13	    block_out_channels = [64, 128, 256, 256]
    14	    layers_per_block = 2  (results in 3 resnets per UpBlock, same structure)
    15	    mid_block: 2 ResnetBlock2D + 1 Attention (256-dim)
    16	    conv_in: 4 -> 256
    17	    conv_out: 64 -> 3
    18	
    19	Self-attention in mid_block is preserved. Channel dimensions are halved.
    20	"""
    21	
    22	import torch
    23	import torch.nn as nn
    24	from diffusers.models.unets.unet_2d_blocks import UpDecoderBlock2D, UNetMidBlock2D
    25	
    26	
    27	class LightDecoder(nn.Module):
    28	    """
    29	    Lightweight VAE Decoder for SD2 with halved channels.
    30	    
    31	    Accepts latent z of shape [B, 4, H/8, W/8] and outputs RGB image [B, 3, H, W].
    32	    """
    33	
    34	    def __init__(
    35	        self,
    36	        in_channels: int = 4,
    37	        out_channels: int = 3,
    38	        block_out_channels=(64, 128, 256, 256),
    39	        layers_per_block: int = 2,
    40	        norm_num_groups: int = 32,
    41	        act_fn: str = "silu",
    42	        mid_block_add_attention: bool = True,
    43	    ):
    44	        super().__init__()
    45	
    46	        self.in_channels = in_channels
    47	        self.out_channels = out_channels
    48	        self.block_out_channels = block_out_channels
    49	        self.layers_per_block = layers_per_block
    50	
    51	        # Reversed block_out_channels for decoder (goes from deepest to shallowest)
    52	        reversed_block_out_channels = list(reversed(block_out_channels))
    53	
    54	        # conv_in: latent_channels -> deepest channel dim
    55	        self.conv_in = nn.Conv2d(
    56	            in_channels,
    57	            reversed_block_out_channels[0],
    58	            kernel_size=3,
    59	            stride=1,
    60	            padding=1,
    61	        )
    62	
    63	        # Mid block with attention
    64	        # attention_head_dim should match in_channels (single-head attention),
    65	        # consistent with diffusers Decoder which uses attention_head_dim=block_out_channels[-1]
    66	        self.mid_block = UNetMidBlock2D(
    67	            in_channels=reversed_block_out_channels[0],
    68	            temb_channels=None,
    69	            dropout=0.0,
    70	            num_layers=1,
    71	            resnet_eps=1e-6,
    72	            resnet_act_fn=act_fn,
    73	            resnet_groups=norm_num_groups,
    74	            add_attention=mid_block_add_attention,
    75	            attention_head_dim=reversed_block_out_channels[0],
    76	        )
    77	
    78	        # Up blocks
    79	        self.up_blocks = nn.ModuleList([])
    80	        output_channel = reversed_block_out_channels[0]
    81	        for i, up_block_out_channel in enumerate(reversed_block_out_channels):
    82	            prev_output_channel = output_channel
    83	            output_channel = up_block_out_channel
    84	            is_final_block = i == len(reversed_block_out_channels) - 1
    85	
    86	            up_block = UpDecoderBlock2D(
    87	                in_channels=prev_output_channel,
    88	                out_channels=output_channel,
    89	                num_layers=layers_per_block + 1,  # diffusers convention: layers_per_block + 1 resnets
    90	                resnet_eps=1e-6,
    91	                resnet_act_fn=act_fn,
    92	                resnet_groups=norm_num_groups,
    93	                add_upsample=not is_final_block,
    94	            )
    95	            self.up_blocks.append(up_block)
    96	
    97	        # Output layers
    98	        self.conv_norm_out = nn.GroupNorm(
    99	            num_channels=block_out_channels[0],
   100	            num_groups=norm_num_groups,
   101	            eps=1e-6,
   102	        )
   103	        self.conv_act = nn.SiLU()
   104	        self.conv_out = nn.Conv2d(
   105	            block_out_channels[0],
   106	            out_channels,
   107	            kernel_size=3,
   108	            stride=1,
   109	            padding=1,
   110	        )
   111	
   112	    def forward(self, z: torch.Tensor) -> torch.Tensor:
   113	        """
   114	        Args:
   115	            z: Latent tensor of shape [B, in_channels, H', W']
   116	        Returns:
   117	            Decoded image of shape [B, out_channels, H, W]
   118	        """
   119	        # conv_in
   120	        h = self.conv_in(z)
   121	
   122	        # mid block
   123	        h = self.mid_block(h)
   124	
   125	        # up blocks
   126	        for up_block in self.up_blocks:
   127	            h = up_block(h)
   128	
   129	        # output
   130	        h = self.conv_norm_out(h)
   131	        h = self.conv_act(h)
   132	        h = self.conv_out(h)
   133	
   134	        return h
     1	# Copyright (c) Meta Platforms, Inc. and affiliates.
     2	# This software may be used and distributed according to the terms of the Llama 2 Community License Agreement.
     3	
     4	import math
     5	from dataclasses import dataclass
     6	from typing import Optional, Tuple
     7	
     8	import fairscale.nn.model_parallel.initialize as fs_init
     9	import torch
    10	import torch.nn.functional as F
    11	from fairscale.nn.model_parallel.layers import (
    12	    ColumnParallelLinear,
    13	    ParallelEmbedding,
    14	    RowParallelLinear,
    15	)
    16	from torch import nn
    17	
    18	
    19	@dataclass
    20	class ModelArgs:
    21	    dim: int = 4096
    22	    n_layers: int = 32
    23	    n_heads: int = 32
    24	    n_kv_heads: Optional[int] = None
    25	    vocab_size: int = -1  # defined later by tokenizer
    26	    multiple_of: int = 256  # make SwiGLU hidden layer size multiple of large power of 2
    27	    ffn_dim_multiplier: Optional[float] = None
    28	    norm_eps: float = 1e-5
    29	
    30	    max_batch_size: int = 32
    31	    max_seq_len: int = 2048
    32	
    33	
    34	class RMSNorm(torch.nn.Module):
    35	    def __init__(self, dim: int, eps: float = 1e-6):
    36	        """
    37	        Initialize the RMSNorm normalization layer.
    38	
    39	        Args:
    40	            dim (int): The dimension of the input tensor.
    41	            eps (float, optional): A small value added to the denominator for numerical stability. Default is 1e-6.
    42	
    43	        Attributes:
    44	            eps (float): A small value added to the denominator for numerical stability.
    45	            weight (nn.Parameter): Learnable scaling parameter.
    46	
    47	        """
    48	        super().__init__()
    49	        self.eps = eps
    50	        self.weight = nn.Parameter(torch.ones(dim))
    51	
    52	    def _norm(self, x):
    53	        """
    54	        Apply the RMSNorm normalization to the input tensor.
    55	
    56	        Args:
    57	            x (torch.Tensor): The input tensor.
    58	
    59	        Returns:
    60	            torch.Tensor: The normalized tensor.
    61	
    62	        """
    63	        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
    64	
    65	    def forward(self, x):
    66	        """
    67	        Forward pass through the RMSNorm layer.
    68	
    69	        Args:
    70	            x (torch.Tensor): The input tensor.
    71	
    72	        Returns:
    73	            torch.Tensor: The output tensor after applying RMSNorm.
    74	
    75	        """
    76	        output = self._norm(x.float()).type_as(x)
    77	        return output * self.weight
    78	
    79	
    80	def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    81	    """
    82	    Precompute the frequency tensor for complex exponentials (cis) with given dimensions.
    83	
    84	    This function calculates a frequency tensor with complex exponentials using the given dimension 'dim'
    85	    and the end index 'end'. The 'theta' parameter scales the frequencies.
    86	    The returned tensor contains complex values in complex64 data type.
    87	
    88	    Args:
    89	        dim (int): Dimension of the frequency tensor.
    90	        end (int): End index for precomputing frequencies.
    91	        theta (float, optional): Scaling factor for frequency computation. Defaults to 10000.0.
    92	
    93	    Returns:
    94	        torch.Tensor: Precomputed frequency tensor with complex exponentials.
    95	
    96	    
    97	        
    98	
    99	    """
   100	    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
   101	    t = torch.arange(end, device=freqs.device)  # type: ignore
   102	    freqs = torch.outer(t, freqs).float()  # type: ignore
   103	    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
   104	    return freqs_cis
   105	
   106	
   107	def reshape_for_broadcast(freqs_cis: torch.Tensor, x: torch.Tensor):
   108	    """
   109	    Reshape frequency tensor for broadcasting it with another tensor.
   110	
   111	    This function reshapes the frequency tensor to have the same shape as the target tensor 'x'
   112	    for the purpose of broadcasting the frequency tensor during element-wise operations.
   113	
   114	    Args:
   115	        freqs_cis (torch.Tensor): Frequency tensor to be reshaped.
   116	        x (torch.Tensor): Target tensor for broadcasting compatibility.
   117	
   118	    Returns:
   119	        torch.Tensor: Reshaped frequency tensor.
   120	
   121	    Raises:
   122	        AssertionError: If the frequency tensor doesn't match the expected shape.
   123	        AssertionError: If the target tensor 'x' doesn't have the expected number of dimensions.
   124	    """
   125	    ndim = x.ndim
   126	    assert 0 <= 1 < ndim
   127	    assert freqs_cis.shape == (x.shape[1], x.shape[-1])
   128	    shape = [d if i == 1 or i == ndim - 1 else 1 for i, d in enumerate(x.shape)]
   129	    return freqs_cis.view(*shape)
   130	
   131	
   132	def apply_rotary_emb(
   133	    xq: torch.Tensor,
   134	    xk: torch.Tensor,
   135	    freqs_cis: torch.Tensor,
   136	) -> Tuple[torch.Tensor, torch.Tensor]:
   137	    """
   138	    Apply rotary embeddings to input tensors using the given frequency tensor.
   139	
   140	    This function applies rotary embeddings to the given query 'xq' and key 'xk' tensors using the provided
   141	    frequency tensor 'freqs_cis'. The input tensors are reshaped as complex numbers, and the frequency tensor
   142	    is reshaped for broadcasting compatibility. The resulting tensors contain rotary embeddings and are
   143	    returned as real tensors.
   144	
   145	    Args:
   146	        xq (torch.Tensor): Query tensor to apply rotary embeddings.
   147	        xk (torch.Tensor): Key tensor to apply rotary embeddings.
   148	        freqs_cis (torch.Tensor): Precomputed frequency tensor for complex exponentials.
   149	
   150	    Returns:
   151	        Tuple[torch.Tensor, torch.Tensor]: Tuple of modified query tensor and key tensor with rotary embeddings.
   152	
   153	        
   154	
   155	    """
   156	    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
   157	    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
   158	    freqs_cis = reshape_for_broadcast(freqs_cis, xq_)
   159	    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
   160	    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
   161	    return xq_out.type_as(xq), xk_out.type_as(xk)
   162	
   163	
   164	def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
   165	    """torch.repeat_interleave(x, dim=2, repeats=n_rep)"""
   166	    bs, slen, n_kv_heads, head_dim = x.shape
   167	    if n_rep == 1:
   168	        return x
   169	    return (
   170	        x[:, :, :, None, :]
   171	        .expand(bs, slen, n_kv_heads, n_rep, head_dim)
   172	        .reshape(bs, slen, n_kv_heads * n_rep, head_dim)
   173	    )
   174	
   175	
   176	class Attention(nn.Module):
   177	    """Multi-head attention module."""
   178	    def __init__(self, args: ModelArgs):
   179	        """
   180	        Initialize the Attention module.
     1	# Copyright (c) Meta Platforms, Inc. and affiliates.
     2	#
     3	# This source code is licensed under the Apache License, Version 2.0
     4	# found in the LICENSE file in the root directory of this source tree.
     5	
     6	import os
     7	import torch
     8	from typing import Callable, Optional
     9	import warnings
    10	
    11	from torch import Tensor, nn
    12	import torch.nn.functional as F
    13	
    14	
    15	class SwiGLUFFN(nn.Module):
    16	    def __init__(
    17	        self,
    18	        in_features: int,
    19	        hidden_features: Optional[int] = None,
    20	        out_features: Optional[int] = None,
    21	        act_layer: Callable[..., nn.Module] = None,
    22	        drop: float = 0.0,
    23	        bias: bool = True,
    24	    ) -> None:
    25	        super().__init__()
    26	        out_features = out_features or in_features
    27	        hidden_features = hidden_features or in_features
    28	        self.w12 = nn.Linear(in_features, 2 * hidden_features, bias=bias)
    29	        self.w3 = nn.Linear(hidden_features, out_features, bias=bias)
    30	
    31	    @torch.compile
    32	    def forward(self, x: Tensor) -> Tensor:
    33	        x12 = self.w12(x)
    34	        x1, x2 = x12.chunk(2, dim=-1)
    35	        hidden = F.silu(x1) * x2
    36	        return self.w3(hidden)
    37	
    38	
    39	XFORMERS_ENABLED = os.environ.get("XFORMERS_DISABLED") is None
    40	try:
    41	    if XFORMERS_ENABLED:
    42	        from xformers.ops import SwiGLU
    43	
    44	        XFORMERS_AVAILABLE = True
    45	        # warnings.warn("xFormers is available (SwiGLU)")
    46	    else:
    47	        # warnings.warn("xFormers is disabled (SwiGLU)")
    48	        raise ImportError
    49	except ImportError:
    50	    SwiGLU = SwiGLUFFN
    51	    XFORMERS_AVAILABLE = False
    52	
    53	    # warnings.warn("xFormers is not available (SwiGLU)")
    54	
    55	
    56	class SwiGLUFFNFused(SwiGLU):
    57	    def __init__(
    58	        self,
    59	        in_features: int,
    60	        hidden_features: Optional[int] = None,
    61	        out_features: Optional[int] = None,
    62	        act_layer: Callable[..., nn.Module] = None,
    63	        drop: float = 0.0,
    64	        bias: bool = True,
    65	    ) -> None:
    66	        out_features = out_features or in_features
    67	        hidden_features = hidden_features or in_features
    68	        hidden_features = (int(hidden_features * 2 / 3) + 7) // 8 * 8
    69	        super().__init__(
    70	            in_features=in_features,
    71	            hidden_features=hidden_features,
    72	            out_features=out_features,
    73	            bias=bias,
    74	        )

exec
/bin/bash -lc "/mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c \"\\nimport sys, torch\\nsys.path[:0] = [\\\"tests\\\", \\\".\\\"]\\nimport test_looped as T\\nnames = [\\\"x_embedder.proj.weight\\\",\\\"t_embedder.mlp.0.weight\\\",\\\"r_embedder.mlp.0.weight\\\",\\\"t_block.1.weight\\\",\\\"layer_norm.weight\\\",\\\"mlp_ca.fc1.weight\\\",\\\"blocks.0.attn.qkv.weight\\\",\\\"blocks.1.mlp.w12.weight\\\",\\\"final_layer.linear.weight\\\",\\\"loop_fuse.weight\\\",\\\"loop_embed.proj.weight\\\"]\\nfor n_loops in (1,2,3,4):\\n    torch.manual_seed(0)\\n    m=T._looped(\\\"both\\\")\\n    tea=T.LightningDiT(**{**T.KW, \\\"auxiliary_time_cond\\\": False}).requires_grad_(False)\\n    v=T._vosr(); dec,lp=T._decoder_and_lpips()\\n    lq,hq,z=torch.randn(2,4,8,8),torch.randn(2,4,8,8),[torch.randn(2,16,32)]\\n    gt=torch.rand(2,3,16,16)*2-1\\n    with T._bf16():\\n        lb,_=v.loss_fm_distill_rcgm_improved(m,lq,hq,z,model_tea=tea,n_loops=n_loops)\\n        la,_=v.loss_recon_onestep(m,lq,z,gt,lambda q: dec(q/0.18215),lp,n_loops=n_loops)\\n    try:\\n        la.float().backward()\\n        status={n:(m.get_parameter(n).grad is not None and bool(m.get_parameter(n).grad.abs().sum())) for n in names}\\n        print(\\\"n\\\",n_loops,\\\"la_requires_grad\\\",la.requires_grad,status,flush=True)\\n    except Exception as e:\\n        print(\\\"n\\\",n_loops,\\\"la_requires_grad\\\",la.requires_grad,\\\"BACKWARD_ERROR\\\",type(e).__name__,str(e),flush=True)\\n\"" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 0ms:
  File "<string>", line 1
    \nimport sys, torch\nsys.path[:0] = ["tests", "."]\nimport test_looped as T\nnames = ["x_embedder.proj.weight","t_embedder.mlp.0.weight","r_embedder.mlp.0.weight","t_block.1.weight","layer_norm.weight","mlp_ca.fc1.weight","blocks.0.attn.qkv.weight","blocks.1.mlp.w12.weight","final_layer.linear.weight","loop_fuse.weight","loop_embed.proj.weight"]\nfor n_loops in (1,2,3,4):\n    torch.manual_seed(0)\n    m=T._looped("both")\n    tea=T.LightningDiT(**{**T.KW, "auxiliary_time_cond": False}).requires_grad_(False)\n    v=T._vosr(); dec,lp=T._decoder_and_lpips()\n    lq,hq,z=torch.randn(2,4,8,8),torch.randn(2,4,8,8),[torch.randn(2,16,32)]\n    gt=torch.rand(2,3,16,16)*2-1\n    with T._bf16():\n        lb,_=v.loss_fm_distill_rcgm_improved(m,lq,hq,z,model_tea=tea,n_loops=n_loops)\n        la,_=v.loss_recon_onestep(m,lq,z,gt,lambda q: dec(q/0.18215),lp,n_loops=n_loops)\n    try:\n        la.float().backward()\n        status={n:(m.get_parameter(n).grad is not None and bool(m.get_parameter(n).grad.abs().sum())) for n in names}\n        print("n",n_loops,"la_requires_grad",la.requires_grad,status,flush=True)\n    except Exception as e:\n        print("n",n_loops,"la_requires_grad",la.requires_grad,"BACKWARD_ERROR",type(e).__name__,str(e),flush=True)\n
     ^
SyntaxError: unexpected character after line continuation character

exec
/bin/bash -lc "/mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c '
import sys, torch
sys.path[:0] = [\"tests\", \".\"]
import test_looped as T
names = [\"x_embedder.proj.weight\",\"t_embedder.mlp.0.weight\",\"r_embedder.mlp.0.weight\",\"t_block.1.weight\",\"layer_norm.weight\",\"mlp_ca.fc1.weight\",\"blocks.0.attn.qkv.weight\",\"blocks.1.mlp.w12.weight\",\"final_layer.linear.weight\",\"loop_fuse.weight\",\"loop_embed.proj.weight\"]
for n_loops in (1,2,3,4):
    torch.manual_seed(0)
    m=T._looped(\"both\")
    tea=T.LightningDiT(**{**T.KW, \"auxiliary_time_cond\": False}).requires_grad_(False)
    v=T._vosr(); dec,lp=T._decoder_and_lpips()
    lq,hq,z=torch.randn(2,4,8,8),torch.randn(2,4,8,8),[torch.randn(2,16,32)]
    gt=torch.rand(2,3,16,16)*2-1
    with T._bf16():
        lb,_=v.loss_fm_distill_rcgm_improved(m,lq,hq,z,model_tea=tea,n_loops=n_loops)
        la,_=v.loss_recon_onestep(m,lq,z,gt,lambda q: dec(q/0.18215),lp,n_loops=n_loops)
    try:
        la.float().backward()
        status={n:(m.get_parameter(n).grad is not None and bool(m.get_parameter(n).grad.abs().sum())) for n in names}
        print(\"n\",n_loops,\"la_requires_grad\",la.requires_grad,status,flush=True)
    except Exception as e:
        print(\"n\",n_loops,\"la_requires_grad\",la.requires_grad,\"BACKWARD_ERROR\",type(e).__name__,str(e),flush=True)
'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 71459ms:
n 1 la_requires_grad True {'x_embedder.proj.weight': True, 't_embedder.mlp.0.weight': True, 'r_embedder.mlp.0.weight': True, 't_block.1.weight': True, 'layer_norm.weight': True, 'mlp_ca.fc1.weight': True, 'blocks.0.attn.qkv.weight': True, 'blocks.1.mlp.w12.weight': True, 'final_layer.linear.weight': True, 'loop_fuse.weight': False, 'loop_embed.proj.weight': False}
n 2 la_requires_grad True {'x_embedder.proj.weight': False, 't_embedder.mlp.0.weight': False, 'r_embedder.mlp.0.weight': False, 't_block.1.weight': False, 'layer_norm.weight': True, 'mlp_ca.fc1.weight': False, 'blocks.0.attn.qkv.weight': True, 'blocks.1.mlp.w12.weight': True, 'final_layer.linear.weight': True, 'loop_fuse.weight': True, 'loop_embed.proj.weight': True}
n 3 la_requires_grad True {'x_embedder.proj.weight': False, 't_embedder.mlp.0.weight': False, 'r_embedder.mlp.0.weight': False, 't_block.1.weight': False, 'layer_norm.weight': True, 'mlp_ca.fc1.weight': False, 'blocks.0.attn.qkv.weight': True, 'blocks.1.mlp.w12.weight': True, 'final_layer.linear.weight': True, 'loop_fuse.weight': True, 'loop_embed.proj.weight': True}
n 4 la_requires_grad True {'x_embedder.proj.weight': False, 't_embedder.mlp.0.weight': False, 'r_embedder.mlp.0.weight': False, 't_block.1.weight': False, 'layer_norm.weight': True, 'mlp_ca.fc1.weight': False, 'blocks.0.attn.qkv.weight': True, 'blocks.1.mlp.w12.weight': True, 'final_layer.linear.weight': True, 'loop_fuse.weight': True, 'loop_embed.proj.weight': True}

codex
The focused tests pass, but an adversarial set-C probe exposed a gap the added assertions mask: after set B’s no-grad rollouts, the following set-A call loses reconstruction gradients to the student’s pre-loop embedders/projections for `n_loops=2–4`. I’m validating that result under compiled and CUDA execution and checking whether it affects the final classification.
exec
/bin/bash -lc 'nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free,compute_mode --format=csv,noheader; test -f preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors && ls -lh preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors || true; test -f preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors && ls -lh preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors || true' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
0, NVIDIA RTX 5880 Ada Generation, 49140 MiB, 23040 MiB, 25481 MiB, Default
1, NVIDIA RTX 5880 Ada Generation, 49140 MiB, 23054 MiB, 25467 MiB, Default
2, NVIDIA RTX 5880 Ada Generation, 49140 MiB, 23038 MiB, 25483 MiB, Default
3, NVIDIA RTX 5880 Ada Generation, 49140 MiB, 23054 MiB, 25467 MiB, Default
4, NVIDIA RTX 5880 Ada Generation, 49140 MiB, 23038 MiB, 25483 MiB, Default
5, NVIDIA RTX 5880 Ada Generation, 49140 MiB, 23054 MiB, 25467 MiB, Default
6, NVIDIA RTX 5880 Ada Generation, 49140 MiB, 23038 MiB, 25483 MiB, Default
7, NVIDIA RTX 5880 Ada Generation, 49140 MiB, 23054 MiB, 25467 MiB, Default
-rw-rw-r-- 1 cvlab20 cvlab20 1.9G Dec 11 18:23 preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
-rw-rw-r-- 1 cvlab20 cvlab20 1.9G Dec 11 18:23 preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors

exec
/bin/bash -lc "CUDA_VISIBLE_DEVICES=0 TORCHDYNAMO_DISABLE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c '
import sys, torch
sys.path[:0]=[\"tests\",\".\"]
import test_looped as T
torch.set_num_threads(1)
dev=torch.device(\"cuda\")
checks=T._GRAD_CHECK+[\"layer_norm.weight\",\"mlp_ca.fc1.weight\"]
for mode,norm in [(\"hidden\",\"none\"),(\"hidden\",\"rms\"),(\"hq\",\"none\"),(\"both\",\"none\")]:
  for n in (2,3,4):
    m=T._looped(mode,norm).to(dev)
    x,t,r,z=T._inputs_t(); x,t,r=x.to(dev),t.to(dev),r.to(dev); z=[q.to(dev) for q in z]
    with torch.autocast(\"cuda\",dtype=torch.bfloat16):
      out=m(x,t,r,z,n_loops=n)
    out.float().square().mean().backward()
    bad=[]
    for name in [q for q in T._feedback_names(m) if q.endswith(\"weight\")]+checks:
      g=m.get_parameter(name).grad
      if g is None or not bool(g.abs().sum()): bad.append(name)
    print(\"simple\",mode,norm,n,\"BAD\",bad,flush=True)
    del m,out
for n in (1,2,3,4):
  m=T._looped(\"both\").to(dev)
  tea=T.LightningDiT(**{**T.KW,\"auxiliary_time_cond\":False}).requires_grad_(False).to(dev)
  v=T._vosr(); v.accelerator.device=dev
  dec,lp=T._decoder_and_lpips(); dec=dec.to(dev)
  lq,hq,z=torch.randn(2,4,8,8,device=dev),torch.randn(2,4,8,8,device=dev),[torch.randn(2,16,32,device=dev)]
  gt=torch.rand(2,3,16,16,device=dev)*2-1
  with torch.autocast(\"cuda\",dtype=torch.bfloat16):
    lb,_=v.loss_fm_distill_rcgm_improved(m,lq,hq,z,model_tea=tea,n_loops=n)
    la,_=v.loss_recon_onestep(m,lq,z,gt,lambda q: dec(q/0.18215),lp,n_loops=n)
  la.float().backward()
  ns=[\"x_embedder.proj.weight\",\"t_embedder.mlp.0.weight\",\"r_embedder.mlp.0.weight\",\"t_block.1.weight\",\"layer_norm.weight\",\"mlp_ca.fc1.weight\",\"blocks.0.attn.qkv.weight\",\"final_layer.linear.weight\",\"loop_fuse.weight\",\"loop_embed.proj.weight\"]
  print(\"setC_Aonly\",n,{q:(m.get_parameter(q).grad is not None and bool(m.get_parameter(q).grad.abs().sum())) for q in ns},flush=True)
  del m,tea,dec,lb,la
'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 6714ms:
simple hidden none 2 BAD []
simple hidden none 3 BAD []
simple hidden none 4 BAD []
simple hidden rms 2 BAD []
simple hidden rms 3 BAD []
simple hidden rms 4 BAD []
simple hq none 2 BAD []
simple hq none 3 BAD []
simple hq none 4 BAD []
simple both none 2 BAD []
simple both none 3 BAD []
simple both none 4 BAD []
Traceback (most recent call last):
  File "<string>", line 24, in <module>
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/nn/modules/module.py", line 1931, in __getattr__
    raise AttributeError(
AttributeError: 'VOSR' object has no attribute 'accelerator'

exec
/bin/bash -lc "nl -ba vosr.py | sed -n '1,120p'; rg -n \"accelerator|self\\.acc\" vosr.py" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
49:        accelerator = None,
61:        self.device = accelerator.device

exec
/bin/bash -lc "CUDA_VISIBLE_DEVICES=0 TORCHDYNAMO_DISABLE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c '
import sys, torch
sys.path[:0]=[\"tests\",\".\"]
import test_looped as T
torch.set_num_threads(1); dev=torch.device(\"cuda\")
for n in (1,2,3,4):
  m=T._looped(\"both\").to(dev)
  tea=T.LightningDiT(**{**T.KW,\"auxiliary_time_cond\":False}).requires_grad_(False).to(dev)
  v=T._vosr(); v.device=dev
  dec,lp=T._decoder_and_lpips(); dec=dec.to(dev)
  lq,hq,z=torch.randn(2,4,8,8,device=dev),torch.randn(2,4,8,8,device=dev),[torch.randn(2,16,32,device=dev)]
  gt=torch.rand(2,3,16,16,device=dev)*2-1
  with torch.autocast(\"cuda\",dtype=torch.bfloat16):
    lb,_=v.loss_fm_distill_rcgm_improved(m,lq,hq,z,model_tea=tea,n_loops=n)
    la,_=v.loss_recon_onestep(m,lq,z,gt,lambda q: dec(q/0.18215),lp,n_loops=n)
  la.float().backward()
  ns=[\"x_embedder.proj.weight\",\"t_embedder.mlp.0.weight\",\"r_embedder.mlp.0.weight\",\"t_block.1.weight\",\"layer_norm.weight\",\"mlp_ca.fc1.weight\",\"blocks.0.attn.qkv.weight\",\"final_layer.linear.weight\",\"loop_fuse.weight\",\"loop_embed.proj.weight\"]
  print(\"setC_Aonly\",n,{q:(m.get_parameter(q).grad is not None and bool(m.get_parameter(q).grad.abs().sum())) for q in ns},flush=True)
  del m,tea,dec,lb,la
'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 6915ms:
Traceback (most recent call last):
  File "<string>", line 15, in <module>
  File "/mnt/sde/hyunbin/LoopedVOSR/VOSR/./vosr.py", line 297, in loss_recon_onestep
    lp = lpips_fn(((pred + 1) / 2).clamp(0, 1), ((gt + 1) / 2).clamp(0, 1)).mean()
  File "/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py", line 231, in lpips_fn
    return (feat(a) - feat(b)).abs().mean(dim=(1, 2, 3))
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/nn/modules/module.py", line 1736, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/nn/modules/module.py", line 1747, in _call_impl
    return forward_call(*args, **kwargs)
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/nn/modules/conv.py", line 554, in forward
    return self._conv_forward(input, self.weight, self.bias)
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/nn/modules/conv.py", line 549, in _conv_forward
    return F.conv2d(
RuntimeError: Input type (torch.cuda.FloatTensor) and weight type (torch.FloatTensor) should be the same

exec
/bin/bash -lc "CUDA_VISIBLE_DEVICES=0 TORCHDYNAMO_DISABLE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c '
import sys, torch
sys.path[:0]=[\"tests\",\".\"]
import test_looped as T
torch.set_num_threads(1); dev=torch.device(\"cuda\")
for n in (1,2,3,4):
  m=T._looped(\"both\").to(dev)
  tea=T.LightningDiT(**{**T.KW,\"auxiliary_time_cond\":False}).requires_grad_(False).to(dev)
  v=T._vosr(); v.device=dev
  dec,_=T._decoder_and_lpips(); dec=dec.to(dev)
  lp=lambda a,b: (a-b).square().mean(dim=(1,2,3))
  lq,hq,z=torch.randn(2,4,8,8,device=dev),torch.randn(2,4,8,8,device=dev),[torch.randn(2,16,32,device=dev)]
  gt=torch.rand(2,3,16,16,device=dev)*2-1
  with torch.autocast(\"cuda\",dtype=torch.bfloat16):
    lb,_=v.loss_fm_distill_rcgm_improved(m,lq,hq,z,model_tea=tea,n_loops=n)
    la,_=v.loss_recon_onestep(m,lq,z,gt,lambda q: dec(q/0.18215),lp,n_loops=n)
  la.float().backward()
  ns=[\"x_embedder.proj.weight\",\"t_embedder.mlp.0.weight\",\"r_embedder.mlp.0.weight\",\"t_block.1.weight\",\"layer_norm.weight\",\"mlp_ca.fc1.weight\",\"blocks.0.attn.qkv.weight\",\"final_layer.linear.weight\",\"loop_fuse.weight\",\"loop_embed.proj.weight\"]
  print(\"setC_Aonly\",n,{q:(m.get_parameter(q).grad is not None and bool(m.get_parameter(q).grad.abs().sum())) for q in ns},flush=True)
  del m,tea,dec,lb,la
'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 6850ms:
setC_Aonly 1 {'x_embedder.proj.weight': True, 't_embedder.mlp.0.weight': True, 'r_embedder.mlp.0.weight': True, 't_block.1.weight': True, 'layer_norm.weight': True, 'mlp_ca.fc1.weight': True, 'blocks.0.attn.qkv.weight': True, 'final_layer.linear.weight': True, 'loop_fuse.weight': False, 'loop_embed.proj.weight': False}
setC_Aonly 2 {'x_embedder.proj.weight': False, 't_embedder.mlp.0.weight': False, 'r_embedder.mlp.0.weight': False, 't_block.1.weight': False, 'layer_norm.weight': True, 'mlp_ca.fc1.weight': False, 'blocks.0.attn.qkv.weight': True, 'final_layer.linear.weight': True, 'loop_fuse.weight': True, 'loop_embed.proj.weight': True}
setC_Aonly 3 {'x_embedder.proj.weight': False, 't_embedder.mlp.0.weight': False, 'r_embedder.mlp.0.weight': False, 't_block.1.weight': False, 'layer_norm.weight': True, 'mlp_ca.fc1.weight': False, 'blocks.0.attn.qkv.weight': True, 'final_layer.linear.weight': True, 'loop_fuse.weight': True, 'loop_embed.proj.weight': True}
setC_Aonly 4 {'x_embedder.proj.weight': False, 't_embedder.mlp.0.weight': False, 'r_embedder.mlp.0.weight': False, 't_block.1.weight': False, 'layer_norm.weight': True, 'mlp_ca.fc1.weight': False, 'blocks.0.attn.qkv.weight': True, 'final_layer.linear.weight': True, 'loop_fuse.weight': True, 'loop_embed.proj.weight': True}

exec
/bin/bash -lc 'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/pytest -q tests/test_looped.py::test_autocast_gradients_with_torch_compile_cpu --disable-warnings' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 64455ms:
.                                                                        [100%]
1 passed in 63.44s (0:01:03)

exec
/bin/bash -lc "rg -n \"clear_autocast_cache|monkeypatch.*clear|stub|negative control\" tests models . -g '*.py'; git diff --unified=30 models/lightningdit.py | sed -n '200,360p'; git diff --no-index /dev/null tests/test_looped.py | tail -n 160" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
models/lightningdit.py:590:                torch.clear_autocast_cache()
./inference_vosr_onestep.py:125:def _inference_accelerator_stub():
./inference_vosr_onestep.py:363:    accelerator = _inference_accelerator_stub()
./looped_eval/pipeline.py:188:        stub = argparse.Namespace(device=torch.device(device))
./looped_eval/pipeline.py:191:                         accelerator=stub, t_start=getattr(args, 't_start', 0.0),
./models/lightningdit.py:590:                torch.clear_autocast_cache()
./inference_vosr.py:125:def _inference_accelerator_stub():
./inference_vosr.py:359:    accelerator = _inference_accelerator_stub()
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
+    _, m, _ = _models_fb(mode)
+    opt = torch.optim.AdamW(T.optimizer_params(m, 2e-5, 3.0), lr=2e-5)
+    assert len(opt.param_groups) == 2 and opt.param_groups[1]["lr"] == pytest.approx(6e-5)
+    fb = {id(p) for n, p in m.named_parameters() if n.startswith(("loop_fuse.", "loop_embed."))}
+    assert {id(p) for p in opt.param_groups[1]["params"]} == fb
+    assert {id(m.loop_embed.proj.weight), id(m.loop_embed.proj.bias)} <= fb
+    assert len(opt.param_groups[0]["params"]) + len(fb) == len(list(m.parameters()))
+
+
+def test_loss_set_b_with_hq_feedback_runs():
+    torch.manual_seed(0)
+    _, m, _ = _models_fb("hq")
+    nn.init.normal_(m.loop_embed.proj.weight, std=0.01)
+    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
+    log = []
+    loss, _, _ = _vosr().loss_fm_distill_rcgm_improved(Recorder(m, log), torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8),
+                                                       [torch.randn(2, 16, 32)], model_tea=tea, n_loops=3, return_terms=True)
+    loss.backward()
+    assert log == [3, 3, 3, 3] and torch.isfinite(loss)
+    assert m.loop_embed.proj.weight.grad.abs().sum() > 0
+
+
+def test_all_configs_parse_with_new_default():
+    import glob
+    import yaml
+    T = _train_mod()
+    for f in sorted(glob.glob("configs/looped/*.yml")):
+        cfg = yaml.safe_load(open(f))
+        for k, v in T.LOOPED_DEFAULTS.items():
+            cfg.setdefault(k, v)
+        assert cfg["loop_feedback"] in ("hidden", "hq", "both"), f
+        assert cfg["loop"] or cfg["loop_feedback"] == "hidden", f
+        assert cfg["strict_init"] is True, f
+        assert cfg["output_dir"].startswith("/mnt/sdf/hyunbin/LoopedVOSR/runs/"), f
+        if cfg["loop_fuse_lr_mult"] != 1.0:
+            assert cfg["loop"], f
+    outs = [yaml.safe_load(open(f))["output_dir"] for f in glob.glob("configs/looped/*.yml")]
+    assert len(outs) == len(set(outs))
+
+
+# ---------------- FB-01: bf16 autocast weight-cast cache vs. no-grad earlier passes ----------------
+
+def _bf16():
+    return torch.autocast("cpu", dtype=torch.bfloat16)
+
+
+_GRAD_CHECK = ["blocks.0.attn.qkv.weight", "blocks.1.mlp.w12.weight", "x_embedder.proj.weight",
+               "t_embedder.mlp.0.weight", "r_embedder.mlp.0.weight", "t_block.1.weight", "final_layer.linear.weight"]
+
+
+def _feedback_names(m):
+    return [n for n, _ in m.named_parameters() if n.startswith(("loop_fuse.", "loop_embed."))]
+
+
+def _looped(mode, norm="none"):
+    m0, _ = _models()
+    m = LightningDiT(**KW, loop_fuse=True, loop_feedback=mode, loop_state_norm=norm)
+    m.load_state_dict(m0.state_dict(), strict=False)
+    return m
+
+
+@pytest.mark.parametrize("mode,norm", [("hidden", "none"), ("hidden", "rms"), ("hq", "none"), ("both", "none")])
+@pytest.mark.parametrize("n_loops", [2, 3, 4])
+def test_autocast_bf16_all_gradients_present(mode, norm, n_loops):
+    m = _looped(mode, norm)
+    x, t, r, z = _inputs_t()
+    with _bf16():
+        out = m(x, t, r, z, n_loops=n_loops)
+    out.float().square().mean().backward()
+    for n in _feedback_names(m) + _GRAD_CHECK:
+        if n.endswith("bias") and n.startswith("loop_fuse"):
+            continue  # bias grad is a plain sum; checked through the weight
+        g = m.get_parameter(n).grad
+        assert g is not None and g.abs().sum() > 0, (mode, norm, n_loops, n)
+
+
+def _cos(a, b):
+    a, b = a.flatten().double(), b.flatten().double()
+    return float(a @ b / (a.norm() * b.norm()))
+
+
+@pytest.mark.parametrize("n_loops", [3, 4])
+def test_autocast_gradients_match_fp32_direction(n_loops):
+    grads = {}
+    for amp in (False, True):
+        m = _looped("both")
+        torch.manual_seed(7)
+        for p in (m.loop_fuse.weight, m.loop_embed.proj.weight):
+            nn.init.normal_(p, std=0.02)
+        x, t, r, z = _inputs_t()
+        if amp:
+            with _bf16():
+                out = m(x, t, r, z, n_loops=n_loops)
+        else:
+            out = m(x, t, r, z, n_loops=n_loops)
+        out.float().square().mean().backward()
+        grads[amp] = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
+    assert set(grads[True]) == set(grads[False])
+    for n in ["loop_fuse.weight", "loop_embed.proj.weight", "blocks.1.mlp.w12.weight", "final_layer.linear.weight"]:
+        assert _cos(grads[True][n], grads[False][n]) > 0.98, (n, _cos(grads[True][n], grads[False][n]))
+
+
+@pytest.mark.parametrize("loss_set", ["A", "B", "C"])
+@pytest.mark.parametrize("n_loops", [3, 4])
+def test_loss_sets_under_autocast_train_feedback(loss_set, n_loops):
+    torch.manual_seed(0)
+    m = _looped("both")
+    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
+    vosr = _vosr()
+    dec, lpips_fn = _decoder_and_lpips()
+    lq, hq, z = torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8), [torch.randn(2, 16, 32)]
+    gt = torch.rand(2, 3, 16, 16) * 2 - 1
+    decode_fn = lambda zl: dec(zl / 0.18215)
+    with _bf16():  # one autocast context per micro-batch, as accelerator.autocast() in the training loop
+        if loss_set == "A":
+            loss, _ = vosr.loss_recon_onestep(m, lq, z, gt, decode_fn, lpips_fn, n_loops=n_loops)
+        elif loss_set == "B":
+            loss, _ = vosr.loss_fm_distill_rcgm_improved(m, lq, hq, z, model_tea=tea, n_loops=n_loops)
+        else:
+            loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, decode_fn, lpips_fn, n_loops=n_loops)
+    loss.float().backward()
+    for n in ["loop_fuse.weight", "loop_embed.proj.weight", "blocks.1.mlp.w12.weight", "final_layer.linear.weight"]:
+        g = m.get_parameter(n).grad
+        assert g is not None and g.abs().sum() > 0, (loss_set, n_loops, n)
+
+
+_COMPILED_PROBE = r'''
+import sys, torch
+sys.path[:0] = ["tests", "."]
+import test_looped as T
+bad = []
+for mode, norm in [("hidden", "none"), ("hidden", "rms"), ("hq", "none"), ("both", "none")]:
+    for n_loops in (2, 3, 4):
+        m = T._looped(mode, norm)
+        x, t, r, z = T._inputs_t()
+        with T._bf16():
+            out = m(x, t, r, z, n_loops=n_loops)
+        out.float().square().mean().backward()
+        for n in [k for k in T._feedback_names(m) if k.endswith("weight")] + T._GRAD_CHECK:
+            g = m.get_parameter(n).grad
+            if g is None or g.abs().sum() == 0:
+                bad.append((mode, norm, n_loops, n))
+print("BAD", bad)
+sys.exit(1 if bad else 0)
+'''
+
+
+def test_autocast_gradients_with_torch_compile_cpu(tmp_path):
+    """Same as test_autocast_bf16_all_gradients_present, with the model's @torch.compile active
+    (inductor CPU backend; needs a C++ compiler). Runs in a subprocess without TORCHDYNAMO_DISABLE."""
+    import os
+    import shutil
+    import subprocess
+    import sys
+    if shutil.which("g++") is None:
+        pytest.skip("no C++ compiler for the inductor CPU backend")
+    env = {k: v for k, v in os.environ.items() if k != "TORCHDYNAMO_DISABLE"}
+    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
+    p = subprocess.run([sys.executable, "-c", _COMPILED_PROBE], env=env, capture_output=True, text=True, timeout=1500)
+    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-3000:]

exec
/bin/bash -lc "rg -n \"RNG|rng|random.*state|zero_init_equivalence|bit_identical|head.*count|default.*head\" tests/test_looped.py; nl -ba tests/test_looped.py | sed -n '80,170p'; nl -ba tests/gpu_feedback_grad_check.py; nl -ba tests/gpu_zero_fuse_equiv.py" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
23:def _no_cuda_rng(monkeypatch):
24:    # the RCGM loss saves/restores the CUDA RNG state; make that a no-op on CPU
25:    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda *a, **k: None)
26:    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda *a, **k: None)
303:    st = (random.getstate(), np.random.get_state(), torch.get_rng_state())
307:    assert random.getstate() == st[0]
309:               for x, y in zip(np.random.get_state(), st[1]))
310:    assert torch.equal(torch.get_rng_state(), st[2])
495:    st = (torch.get_rng_state(), random.getstate())
498:    assert torch.equal(torch.get_rng_state(), st[0]) and random.getstate() == st[1]
571:def test_feedback_zero_init_equivalence(mode, flexible):
681:def test_default_model_bit_identical_to_upstream_head(tmp_path):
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
   126	    else:
   127	        assert seen == [False, False, False]
   128	    out.square().mean().backward()
   129	    if use_checkpoint:
   130	        assert seen[-1] is True  # recomputation in backward happens for the last pass only
   131	        assert len(seen) == 4
   132	    assert m1.loop_fuse.weight.grad is not None and m1.loop_fuse.weight.grad.abs().sum() > 0
   133	    assert m1.x_embedder.proj.weight.grad.abs().sum() > 0
   134	
   135	    # the gradient equals that of a manual "previous passes detached" computation
   136	    g_loop = {n: p.grad.clone() for n, p in m1.named_parameters() if p.grad is not None}
   137	    m1.zero_grad(set_to_none=True)
   138	    with torch.no_grad():
   139	        _, passes = m1(x, t, r, z, n_loops=2, return_passes=True)
   140	    h_prev = passes["hidden"][-1]
   141	    orig_fuse = m1.loop_fuse.forward
   142	    calls = []
   143	
   144	    def fuse_from_fixed_h(h):
   145	        calls.append(1)
   146	        return orig_fuse(h_prev)
   147	    m1.loop_fuse.forward = fuse_from_fixed_h
   148	    out2 = m1(x, t, r, z, n_loops=2)  # pass 2 input = x0 + loop_fuse(h_prev of the 3-loop run)
   149	    m1.loop_fuse.forward = orig_fuse
   150	    torch.testing.assert_close(out2, out.detach(), rtol=0, atol=1e-6)
   151	    out2.square().mean().backward()
   152	    for n, g in g_loop.items():
   153	        torch.testing.assert_close(m1.get_parameter(n).grad, g, rtol=1e-5, atol=1e-7)
   154	
   155	
   156	def test_no_grad_respected():
   157	    _, m1 = _models()
   158	    seen = _record_block_grad_mode(m1)
   159	    x, t, r, z = _inputs()
   160	    with torch.no_grad():
   161	        out = m1(x, t, r, z, n_loops=3)
   162	    assert seen == [False, False, False] and not out.requires_grad
   163	
   164	
   165	def test_return_passes():
   166	    _, m1 = _models()
   167	    nn.init.normal_(m1.loop_fuse.weight, std=0.1)
   168	    x, t, r, z = _inputs()
   169	    out, passes = m1(x, t, r, z, n_loops=3, return_passes=True)
   170	    assert len(passes["hidden"]) == 3 and len(passes["outputs"]) == 3
     1	"""GPU check for FB-01 (not collected by pytest; run first when GPUs return): the released VOSR_0.5B_os
     2	student, looped in each feedback mode, under bf16 autocast with the model's torch.compile ON (do not set
     3	TORCHDYNAMO_DISABLE), one backward per n_loops in {2,3,4}. Asserts non-zero gradients for every feedback
     4	weight, a mid-stack block weight, x_embedder and the head; exits non-zero otherwise.
     5	Run from the VOSR dir: PYTHONPATH=. CUDA_VISIBLE_DEVICES=<one free GPU> python tests/gpu_feedback_grad_check.py"""
     6	import os
     7	import sys
     8	
     9	import torch
    10	import yaml
    11	from argparse import Namespace
    12	from safetensors.torch import load_file
    13	from models.lightningdit import LightningDiT
    14	
    15	assert os.environ.get('TORCHDYNAMO_DISABLE', '0') in ('', '0'), 'run with torch.compile enabled'
    16	args = Namespace(**yaml.safe_load(open('configs/looped/A_loop.yml')))
    17	sd = load_file(args.pretrained_ckpt)
    18	CHECK = ['blocks.14.mlp.w12.weight', 'blocks.14.attn.qkv.weight', 'x_embedder.proj.weight', 'final_layer.linear.weight']
    19	g = torch.Generator(device='cuda').manual_seed(0)
    20	B = 2
    21	x = torch.randn(B, 8, 64, 64, device='cuda', generator=g)
    22	z = [torch.randn(B, 1024, 768, device='cuda', generator=g)]
    23	t = torch.tensor([1.0, 0.5], device='cuda')
    24	r = torch.tensor([0.0, 0.25], device='cuda')
    25	bad = []
    26	for mode, norm in [('hidden', 'none'), ('hidden', 'rms'), ('hq', 'none'), ('both', 'none')]:
    27	    m = LightningDiT(input_size=args.resolution // 8, patch_size=args.patch_size, in_channels=8, out_channels=4,
    28	                     hidden_size=args.dim, depth=args.depth, num_heads=args.num_heads, mlp_ratio=args.mlp_ratio,
    29	                     z_dims=args.enc_dim, encdim_ratio=args.encdim_ratio, auxiliary_time_cond=True,
    30	                     use_qknorm=args.use_qknorm, use_swiglu=args.use_swiglu, use_rope=args.use_rope,
    31	                     use_rmsnorm=args.use_rmsnorm, wo_shift=args.wo_shift, num_fused_layers=len(args.layer_dinov2b_list),
    32	                     loop_fuse=True, loop_feedback=mode, loop_state_norm=norm)
    33	    m.load_state_dict(sd, strict=False)
    34	    m = m.cuda().train()
    35	    fb = [n for n, _ in m.named_parameters() if n.startswith(('loop_fuse.', 'loop_embed.')) and n.endswith('weight')]
    36	    for n_loops in (2, 3, 4):
    37	        m.zero_grad(set_to_none=True)
    38	        with torch.autocast('cuda', dtype=torch.bfloat16):
    39	            out = m(x, t, r, z, n_loops=n_loops)
    40	        out.float().square().mean().backward()
    41	        res = {n: (None if m.get_parameter(n).grad is None else m.get_parameter(n).grad.abs().sum().item()) for n in fb + CHECK}
    42	        print(mode, norm, n_loops, {k: (None if v is None else f'{v:.3e}') for k, v in res.items()}, flush=True)
    43	        bad += [(mode, norm, n_loops, k) for k, v in res.items() if not v]
    44	    del m
    45	    torch.cuda.empty_cache()
    46	if bad:
    47	    sys.exit(f'FAIL: missing/zero gradients: {bad}')
    48	print('PASS: all feedback, block, embedder and head weights get gradient under bf16 autocast + compile')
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
/bin/bash -lc "nl -ba train_vosr_distill.py | sed -n '490,565p'; rg -n \"use_checkpoint\" . -g '*.py' -g '*.yml' -g '*.yaml'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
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
./tests/test_looped.py:115:@pytest.mark.parametrize("use_checkpoint", [False, True])
./tests/test_looped.py:116:def test_gradient_only_through_last_pass(use_checkpoint):
./tests/test_looped.py:118:    m1.use_checkpoint = use_checkpoint
./tests/test_looped.py:124:    if not use_checkpoint:
./tests/test_looped.py:129:    if use_checkpoint:
./models/lightningdit.py:359:        use_checkpoint=False,
./models/lightningdit.py:378:        self.use_checkpoint = use_checkpoint
./models/lightningdit.py:577:        use_checkpoint = self.use_checkpoint
./models/lightningdit.py:594:                    if use_checkpoint:

exec
/bin/bash -lc 'PYTHONDONTWRITEBYTECODE=1 TORCHDYNAMO_DISABLE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/pytest -q tests/test_looped.py --disable-warnings' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 278416ms:
........................................................................ [100%]
72 passed, 3 warnings in 277.22s (0:04:37)

codex
The full eager suite passes (72/72), and the standalone eager and compiled single-call gradient checks are genuine. The remaining defect is specifically cross-call: the set-C test only asks whether aggregate gradients exist, so set B’s gradient hides the missing set-A contribution to `x_embedder`, timestep/auxiliary-time embedders, `t_block`, and `mlp_ca`. CUDA bf16 reproduced the same loss for depths 2–4.
exec
/bin/bash -lc "TORCHDYNAMO_DISABLE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c '
import sys, torch
sys.path[:0]=[\"tests\",\".\"]
import test_looped as T
torch.manual_seed(7)
m=T._looped(\"both\")
for p in (m.loop_fuse.weight,m.loop_embed.proj.weight): torch.nn.init.normal_(p,std=.02)
state={k:v.clone() for k,v in m.state_dict().items()}
x,t,r,z=T._inputs_t()
rng0=torch.get_rng_state().clone()
with T._bf16(): y=m(x,t,r,z,n_loops=4)
rng1=torch.get_rng_state().clone()
m2=T._looped(\"both\"); m2.load_state_dict(state)
orig=torch.clear_autocast_cache
torch.clear_autocast_cache=lambda:None
with T._bf16(): y0=m2(x,t,r,z,n_loops=4)
torch.clear_autocast_cache=orig
print(\"value_equal_without_clear\",torch.equal(y,y0),\"rng_unchanged\",torch.equal(rng0,rng1))
y0.float().square().mean().backward()
print(\"negative_control_feedback_grads\",m2.loop_fuse.weight.grad is not None,m2.loop_embed.proj.weight.grad is not None)
m3=T._looped(\"both\"); m3.load_state_dict(state)
with T._bf16():
  a=m3(x,t,r,z,n_loops=3)
  b=m3(x,t,r,z,n_loops=3)
a.float().square().mean().backward()
bad=[n for n,p in m3.named_parameters() if p.requires_grad and (p.grad is None or not bool(p.grad.abs().sum()))]
print(\"earlier_graph_after_later_clear_BAD\",bad)
'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 6293ms:
value_equal_without_clear True rng_unchanged True
negative_control_feedback_grads False False
earlier_graph_after_later_clear_BAD []

exec
/bin/bash -lc "TORCHDYNAMO_DISABLE=1 /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c '
import sys,torch
sys.path[:0]=[\"tests\",\".\"]
import test_looped as T
torch.manual_seed(0); m=T._looped(\"both\")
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
