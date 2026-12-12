OpenAI Codex v0.175.0
--------
workdir: /mnt/sde/hyunbin/LoopedVOSR
model: gpt-5.6-sol
provider: openai
approval: on-request
sandbox: read-only
reasoning effort: xhigh
reasoning summaries: none
session id: 01a264b6-96a4-7070-b831-0ad0747e9a71
--------
user
You are the independent, adversarial code reviewer for the TRAINING side of the "Looped VOSR" experiment, round 2 (confirmation of fixes). You reviewed this code in round 1; the author (a different model family) has responded to your five findings. Verify the fixes against the code on disk. Do not take the author's word for anything.

Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (upstream = HEAD 516f292, nothing committed on top). Scope: `git -C /mnt/sde/hyunbin/LoopedVOSR/VOSR diff HEAD -- models/lightningdit.py vosr.py train_vosr_distill.py`, plus new files `configs/looped/*`, `tools/make_satext_list.py`, `tests/test_looped.py`, `tests/gpu_zero_fuse_equiv.py`. Specification: /mnt/sde/hyunbin/LoopedVOSR/plan.md sections 5.1, 5.3, 5.4, 11. Your round-1 report: /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r1_out.md (final answer near the end of the file).
Out of scope: `eval_looped.py`, `looped_eval/`, `stage0/`, `tests/test_eval_core.py`.

Author's response to round 1:
- TR-01 (strict loading broke the unchanged upstream config): replaced by an opt-in key `strict_init` (default false = upstream's permissive load, nothing checked). With `strict_init: true` (set in all seven configs/looped/*.yml) `check_strict_init` requires a looped run to miss exactly `loop_fuse.weight`/`loop_fuse.bias` and a control to miss nothing, RoPE buffers excluded, any unexpected or skipped key raises.
- TR-02 (resume restarts data order / crops, pairing lost): accepted as a documented limitation by the project lead; NOT fixed with a stateful dataloader. Instead every resume appends one line to `<output_dir>/<exp_name>/resume_events.jsonl` and logs a warning, so the analysis can tell which runs lost pairing. Judge only whether the marker is written correctly and cannot be missed; do not re-raise the limitation itself.
- TR-03 (`_resume` naming trap): upstream naming untouched by decision; a guard `check_resume_ckpt` raises when `strict_init` is true and `resume_ckpt` is not None (including ""), telling the user to rerun the identical command for auto-resume.
- TR-04 (step log was rank-0-local): `step_log_terms()` averages over accumulation micro-batches per rank, then `accelerator.reduce(..., reduction="mean")` across ranks on every optimizer step; only the main process writes; built from detached tensors, no RNG draws.
- TR-05 (GPU equivalence script could not fail): now asserts max|diff| == 0 for n_loops in {1,2,4,8}, both forward paths, fp32 and bf16, and the expected missing keys; exits non-zero otherwise.

Your tasks:
1. For each of TR-01..TR-05: is the fix present, correct, and complete? Quote file:line. Mark each RESOLVED, PARTIAL (say what remains) or NOT RESOLVED.
2. Regressions: did any fix change training behaviour for the pilot configs (model, losses, optimizer construction, n_loops draw, RNG consumption, DDP behaviour, checkpoint contents) or the upstream-default path? In particular: does the cross-rank reduction in the step log add collective calls that could deadlock or desynchronise when ranks disagree on whether an optimizer step happened; can it run on a rank where the logged tensors are missing; does it touch the autograd graph?
3. Anything NEW and material that you can now see (BLOCKER/MAJOR only; no new minors, no style).

Format: one block per finding id with status and evidence; then "Regressions" and "New issues" (say "none" if none). Finish with a final line that begins with the token `G2T-R2-VERDICT-P8D3:` followed by a space and exactly one word, PASS or FINDINGS. PASS means every round-1 item is RESOLVED (TR-02 judged on the marker only) and there are no new BLOCKER/MAJOR issues.

warning: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.
codex
I’ll independently inspect the scoped diff, the four specified plan sections, the prior report, and the relevant tests/scripts. I’ll keep this read-only and trace each conclusion to exact lines.
exec
/bin/bash -lc 'tail -n 220 reviews/gate2_train_r1_out.md' in /mnt/sde/hyunbin/LoopedVOSR
 succeeded in 0ms:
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
   346	def test_ddp_unused_loop_fuse_with_find_unused_parameters():
   347	    import torch.multiprocessing as mp
   348	    seq = [sample_n_loops(42, s, 2) for s in range(4)]
   349	    assert 1 in seq and 2 in seq  # the run exercises both an unused and a used loop_fuse step
   350	    ctx = mp.get_context("spawn")
   351	    q = ctx.Queue()
   352	    procs = [ctx.Process(target=_ddp_worker, args=(r, 2, 29511, True, q)) for r in range(2)]
   353	    [p.start() for p in procs]
   354	    [p.join(120) for p in procs]
   355	    res = sorted(q.get(timeout=10) for _ in procs)
   356	    assert all(s == "ok" and same for _, s, same in res), res
   357	
   358	
   359	# ---------------- loop_state_norm / loop_fuse_lr_mult ----------------
   360	
   361	def _models_rms(seed=0):
   362	    m0, _ = _models(seed)
   363	    m_rms = LightningDiT(**KW, loop_fuse=True, loop_state_norm="rms")
   364	    m_rms.load_state_dict(m0.state_dict(), strict=False)
   365	    return m0, m_rms
   366	
   367	
   368	@pytest.mark.parametrize("flexible", [False, True])
   369	def test_rms_zero_fuse_equivalence(flexible):
   370	    m0, m_rms = _models_rms()
   371	    x, t, r, z = _inputs()
   372	    with torch.no_grad():
   373	        ref = (m0.forward_flexible if flexible else m0)(x, t, r, z)
   374	        f = m_rms.forward_flexible if flexible else m_rms
   375	        for n in (1, 2, 4):
   376	            assert torch.equal(f(x, t, r, z, n_loops=n), ref)
   377	
   378	
   379	def test_rms_changes_output_only_with_nonzero_fuse_and_two_or_more_loops():
   380	    _, m_none = _models()
   381	    _, m_rms = _models_rms()
   382	    for m in (m_none, m_rms):
   383	        torch.manual_seed(5)
   384	        nn.init.normal_(m.loop_fuse.weight, std=0.1)
   385	        nn.init.normal_(m.loop_fuse.bias, std=0.1)
   386	    x, t, r, z = _inputs()
   387	    with torch.no_grad():
   388	        assert torch.equal(m_rms(x, t, r, z, n_loops=1), m_none(x, t, r, z, n_loops=1))
   389	        for n in (2, 3):
   390	            assert (m_rms(x, t, r, z, n_loops=n) - m_none(x, t, r, z, n_loops=n)).abs().max() > 1e-4
   391	        # the fused input is the RMS-normalised state
   392	        _, p = m_rms(x, t, r, z, n_loops=2, return_passes=True)
   393	        h = p["hidden"][0]
   394	        hn = m_rms._loop_state(h)
   395	        torch.testing.assert_close(hn.pow(2).mean(-1), torch.ones_like(hn[..., 0]), rtol=1e-4, atol=1e-4)
   396	        assert torch.equal(m_none._loop_state(h), h)
   397	    with pytest.raises(AssertionError):
   398	        LightningDiT(**KW, loop_fuse=True, loop_state_norm="layer")
   399	
   400	
   401	def test_rms_gradient_only_last_pass():
   402	    _, m = _models_rms()
   403	    nn.init.normal_(m.loop_fuse.weight, std=0.1)
   404	    seen = _record_block_grad_mode(m)
   405	    x, t, r, z = _inputs()
   406	    m(x, t, r, z, n_loops=3).square().mean().backward()
   407	    assert seen == [False, False, True]
   408	    assert m.loop_fuse.weight.grad.abs().sum() > 0
   409	
   410	
   411	def test_optimizer_param_groups():
   412	    from train_vosr_distill import optimizer_params
   413	    _, m = _models()
   414	    # default: exactly model.parameters() -> one group, as upstream
   415	    opt = torch.optim.AdamW(optimizer_params(m, 2e-5, 1.0), lr=2e-5)
   416	    assert len(opt.param_groups) == 1 and len(opt.param_groups[0]["params"]) == len(list(m.parameters()))
   417	    opt = torch.optim.AdamW(optimizer_params(m, 2e-5, 0.1), lr=2e-5)
   418	    assert len(opt.param_groups) == 2
   419	    assert opt.param_groups[0]["lr"] == 2e-5 and opt.param_groups[1]["lr"] == pytest.approx(2e-6)
   420	    ids = {id(p) for p in opt.param_groups[1]["params"]}
   421	    assert ids == {id(m.loop_fuse.weight), id(m.loop_fuse.bias)}
   422	    assert len(opt.param_groups[0]["params"]) + 2 == len(list(m.parameters()))
   423	    # the scheduler scales each group from its own base lr
   424	    from diffusers.optimization import get_scheduler
   425	    sch = get_scheduler("constant_with_warmup", optimizer=opt, num_warmup_steps=0, num_training_steps=10)
   426	    sch.step()
   427	    assert sch.get_last_lr() == pytest.approx([2e-5, 2e-6])
   428	    m0, _ = _models()
   429	    with pytest.raises(AssertionError):
   430	        optimizer_params(m0, 2e-5, 0.1)

codex
Reviewed the on-disk snapshot including both new options. `loop_state_norm` supports `none`/`rms`; the untracked `A_loop_rms.yml` uses `rms`. `loop_fuse_lr_mult` is implemented with default `1.0`; no reviewed config sets a non-default multiplier.

## Findings

### TR-01 — MAJOR — New strict loading breaks the unchanged upstream default

Evidence: the default remains `loop=False` ([train_vosr_distill.py:343](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:343)), but non-looped loading now requires no missing keys after excluding RoPE ([train_vosr_distill.py:720](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:720)). The unchanged upstream config loads `VOSR_0.5B_ms` ([VOSR_0.5B.yml:92](/mnt/sde/hyunbin/LoopedVOSR/VOSR/configs/train_yml/one_step/VOSR_0.5B.yml:92)) into a student constructed with `auxiliary_time_cond=True` ([train_vosr_distill.py:513](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:513)). I inspected both released checkpoint headers: `VOSR_0.5B_ms` lacks exactly the four `r_embedder.mlp.{0,2}.{weight,bias}` keys present in `VOSR_0.5B_os`.

Failure scenario: running the original upstream config with none of the new keys reaches the assertion with those four missing keys and aborts before training. This violates the requirement that absent new keys preserve upstream behavior.

Smallest fix: enforce the exact `loop_fuse.*` missing-key assertion only for looped student initialization, or make the allowed baseline missing-key set checkpoint-aware. Preserve upstream permissive loading for ordinary non-looped configs.

### TR-02 — MAJOR — Resume does not restore the data/crop position

Evidence: training uses a normal shuffled, multi-worker DataLoader ([train_vosr_distill.py:638](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:638)); the Accelerator is created without a stateful DataLoader configuration ([train_vosr_distill.py:423](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:423)). Resume loads model/optimizer/RNG state ([train_vosr_distill.py:703](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:703)), but no epoch or consumed-microbatch offset is retained, and training immediately starts a new `for batch in train_dataloader` iteration ([train_vosr_distill.py:826](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:826)). Random crops also use worker-local Python RNG ([realsr_dataset.py:43](/mnt/sde/hyunbin/LoopedVOSR/VOSR/dataloaders/realsr_dataset.py:43)).

Failure scenario: checkpoint 2500 occurs mid-epoch. After interruption, step 2500 resumes with a new shuffled permutation and restarted worker crop streams, while CUDA noise resumes from the saved state. Samples, degradations, and noise are therefore rematched differently. If only one member of a loop/control pair is resumed, pairing is lost.

Smallest fix: use Accelerate’s stateful DataLoader support and checkpoint its state, or persist epoch plus microbatch offset and resume through a deterministic sampler while consuming skipped worker batches. Add an interrupted-versus-uninterrupted equivalence test.

### TR-03 — MAJOR — The `_resume` naming trap remains

Evidence: any non-`None` `resume_ckpt`, including `""`, adds `_resume` to the experiment name ([train_vosr_distill.py:390](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:390)), changing the checkpoint root at [train_vosr_distill.py:416](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:416). Explicit paths are always preferred over auto-discovery ([train_vosr_distill.py:119](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:119)).

Failure scenario: `resume_ckpt: ""` searches the new `_resume` tree, finds no previous checkpoint, and starts over. With an explicit checkpoint, continuation writes to a second experiment tree; rerunning the same command reloads the originally pinned checkpoint rather than the newer continuation.

Smallest fix: do not include resume state in experiment identity. Keep the original output directory, and define whether an explicit checkpoint is a one-time lower bound or a permanently pinned state.

### TR-04 — MINOR — Step losses are main-rank-local, not global-batch losses

Evidence: only the main process writes the record, and values are explicitly averaged over “this process” ([train_vosr_distill.py:900](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:900)).

Failure scenario: on four ranks with different local examples, `step_log.jsonl` reports rank 0’s microbatch mean rather than the loss corresponding to the global batch whose gradients were averaged. Training curves can therefore be misleading.

Smallest fix: have every rank reduce each accumulated term with `accelerator.reduce(..., reduction="mean")`, then let the main rank write it.

### TR-05 — MINOR — The GPU equivalence check cannot fail

Evidence: the script calculates differences but only prints them ([gpu_zero_fuse_equiv.py:33](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/gpu_zero_fuse_equiv.py:33)); there is no assertion or nonzero exit.

Failure scenario: a bf16/GPU regression producing a large zero-fuse difference still exits successfully.

Smallest fix: assert exact equality where required, or assert an explicitly justified tolerance for each forward variant and loop depth.

## Verified correct

- The shared loop embeds anchor/time/DINO once, detaches non-final passes, preserves outer `no_grad`, and leaves gradient paths through final-pass anchor, conditioning, DINO projection, and `loop_fuse` ([lightningdit.py:535](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:535)).
- A direct tiny-model comparison against `git show HEAD:models/lightningdit.py` produced bit-identical default outputs and gradients.
- Zero-initialized fusion, `n_loops > 1` validation, `forward_flexible`, and RMS zero-fuse equivalence are implemented correctly.
- Set B passes the same `n_loops` to both gradient calls and all rollout calls, preserves CUDA RNG resets, and never loops the teacher ([vosr.py:212](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:212)).
- Set A uses pure noise at `(1,0)`, clean LQ latent/full DINO features, `z_hat = eps-u`, float32 light decoding, `[-1,1]` pixel MSE, and `[0,1]` LPIPS-VGG; decoder and LPIPS parameters are frozen ([vosr.py:282](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:282), [train_vosr_distill.py:536](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:536)).
- Set C adds one extra A call with the same loop count and correct λ scaling ([vosr.py:301](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:301)).
- Loop-count sampling is isolated from global RNG, rank-independent, and constant across accumulation microbatches because it is keyed by unchanged `global_step` ([vosr.py:13](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:13), [train_vosr_distill.py:853](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:853)).
- EMA contains `loop_fuse`; clean raw/EMA weights and populated `args.json` are saved.
- All six requested pilot configs have the correct loss/loop pairing, unique output roots, EMA 0.999, and effective global batch 32. The seventh RMS config also has batch 32.
- The core isolated loop/loss checks passed 25 tests; a real four-forward RCGM DDP smoke test also completed for loop counts 1 and 2. The repository’s unmodified pytest command could not collect in the current default shell because its installed dependency environment lacks `fairscale` and has an incompatible `diffusers` stack.

G2T-R1-VERDICT-M4X9: FINDINGS
tokens used
202,157
Reviewed the on-disk snapshot including both new options. `loop_state_norm` supports `none`/`rms`; the untracked `A_loop_rms.yml` uses `rms`. `loop_fuse_lr_mult` is implemented with default `1.0`; no reviewed config sets a non-default multiplier.

## Findings

### TR-01 — MAJOR — New strict loading breaks the unchanged upstream default

Evidence: the default remains `loop=False` ([train_vosr_distill.py:343](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:343)), but non-looped loading now requires no missing keys after excluding RoPE ([train_vosr_distill.py:720](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:720)). The unchanged upstream config loads `VOSR_0.5B_ms` ([VOSR_0.5B.yml:92](/mnt/sde/hyunbin/LoopedVOSR/VOSR/configs/train_yml/one_step/VOSR_0.5B.yml:92)) into a student constructed with `auxiliary_time_cond=True` ([train_vosr_distill.py:513](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:513)). I inspected both released checkpoint headers: `VOSR_0.5B_ms` lacks exactly the four `r_embedder.mlp.{0,2}.{weight,bias}` keys present in `VOSR_0.5B_os`.

Failure scenario: running the original upstream config with none of the new keys reaches the assertion with those four missing keys and aborts before training. This violates the requirement that absent new keys preserve upstream behavior.

Smallest fix: enforce the exact `loop_fuse.*` missing-key assertion only for looped student initialization, or make the allowed baseline missing-key set checkpoint-aware. Preserve upstream permissive loading for ordinary non-looped configs.

### TR-02 — MAJOR — Resume does not restore the data/crop position

Evidence: training uses a normal shuffled, multi-worker DataLoader ([train_vosr_distill.py:638](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:638)); the Accelerator is created without a stateful DataLoader configuration ([train_vosr_distill.py:423](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:423)). Resume loads model/optimizer/RNG state ([train_vosr_distill.py:703](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:703)), but no epoch or consumed-microbatch offset is retained, and training immediately starts a new `for batch in train_dataloader` iteration ([train_vosr_distill.py:826](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:826)). Random crops also use worker-local Python RNG ([realsr_dataset.py:43](/mnt/sde/hyunbin/LoopedVOSR/VOSR/dataloaders/realsr_dataset.py:43)).

Failure scenario: checkpoint 2500 occurs mid-epoch. After interruption, step 2500 resumes with a new shuffled permutation and restarted worker crop streams, while CUDA noise resumes from the saved state. Samples, degradations, and noise are therefore rematched differently. If only one member of a loop/control pair is resumed, pairing is lost.

Smallest fix: use Accelerate’s stateful DataLoader support and checkpoint its state, or persist epoch plus microbatch offset and resume through a deterministic sampler while consuming skipped worker batches. Add an interrupted-versus-uninterrupted equivalence test.

### TR-03 — MAJOR — The `_resume` naming trap remains

Evidence: any non-`None` `resume_ckpt`, including `""`, adds `_resume` to the experiment name ([train_vosr_distill.py:390](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:390)), changing the checkpoint root at [train_vosr_distill.py:416](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:416). Explicit paths are always preferred over auto-discovery ([train_vosr_distill.py:119](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:119)).

Failure scenario: `resume_ckpt: ""` searches the new `_resume` tree, finds no previous checkpoint, and starts over. With an explicit checkpoint, continuation writes to a second experiment tree; rerunning the same command reloads the originally pinned checkpoint rather than the newer continuation.

Smallest fix: do not include resume state in experiment identity. Keep the original output directory, and define whether an explicit checkpoint is a one-time lower bound or a permanently pinned state.

### TR-04 — MINOR — Step losses are main-rank-local, not global-batch losses

Evidence: only the main process writes the record, and values are explicitly averaged over “this process” ([train_vosr_distill.py:900](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:900)).

Failure scenario: on four ranks with different local examples, `step_log.jsonl` reports rank 0’s microbatch mean rather than the loss corresponding to the global batch whose gradients were averaged. Training curves can therefore be misleading.

Smallest fix: have every rank reduce each accumulated term with `accelerator.reduce(..., reduction="mean")`, then let the main rank write it.

### TR-05 — MINOR — The GPU equivalence check cannot fail

Evidence: the script calculates differences but only prints them ([gpu_zero_fuse_equiv.py:33](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/gpu_zero_fuse_equiv.py:33)); there is no assertion or nonzero exit.

Failure scenario: a bf16/GPU regression producing a large zero-fuse difference still exits successfully.

Smallest fix: assert exact equality where required, or assert an explicitly justified tolerance for each forward variant and loop depth.

## Verified correct

- The shared loop embeds anchor/time/DINO once, detaches non-final passes, preserves outer `no_grad`, and leaves gradient paths through final-pass anchor, conditioning, DINO projection, and `loop_fuse` ([lightningdit.py:535](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:535)).
- A direct tiny-model comparison against `git show HEAD:models/lightningdit.py` produced bit-identical default outputs and gradients.
- Zero-initialized fusion, `n_loops > 1` validation, `forward_flexible`, and RMS zero-fuse equivalence are implemented correctly.
- Set B passes the same `n_loops` to both gradient calls and all rollout calls, preserves CUDA RNG resets, and never loops the teacher ([vosr.py:212](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:212)).
- Set A uses pure noise at `(1,0)`, clean LQ latent/full DINO features, `z_hat = eps-u`, float32 light decoding, `[-1,1]` pixel MSE, and `[0,1]` LPIPS-VGG; decoder and LPIPS parameters are frozen ([vosr.py:282](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:282), [train_vosr_distill.py:536](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:536)).
- Set C adds one extra A call with the same loop count and correct λ scaling ([vosr.py:301](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:301)).
- Loop-count sampling is isolated from global RNG, rank-independent, and constant across accumulation microbatches because it is keyed by unchanged `global_step` ([vosr.py:13](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:13), [train_vosr_distill.py:853](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:853)).
- EMA contains `loop_fuse`; clean raw/EMA weights and populated `args.json` are saved.
- All six requested pilot configs have the correct loss/loop pairing, unique output roots, EMA 0.999, and effective global batch 32. The seventh RMS config also has batch 32.
- The core isolated loop/loss checks passed 25 tests; a real four-forward RCGM DDP smoke test also completed for loop counts 1 and 2. The repository’s unmodified pytest command could not collect in the current default shell because its installed dependency environment lacks `fairscale` and has an incompatible `diffusers` stack.

G2T-R1-VERDICT-M4X9: FINDINGS

exec
/bin/bash -lc "find configs/looped -maxdepth 1 -type f -printf '%f\\n' | sort && wc -l models/lightningdit.py vosr.py train_vosr_distill.py tools/make_satext_list.py tests/test_looped.py tests/gpu_zero_fuse_equiv.py" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc 'git status --short && git diff --stat HEAD -- models/lightningdit.py vosr.py train_vosr_distill.py && git diff --name-status HEAD -- models/lightningdit.py vosr.py train_vosr_distill.py && git ls-files --others --exclude-standard -- configs/looped tools/make_satext_list.py tests/test_looped.py tests/gpu_zero_fuse_equiv.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
A_c1.yml
A_loop.yml
A_loop_rms.yml
B_c1.yml
B_loop.yml
C_c1.yml
C_loop.yml
satext_train_dataset.txt
   725 models/lightningdit.py
   389 vosr.py
  1106 train_vosr_distill.py
    22 tools/make_satext_list.py
   530 tests/test_looped.py
    52 tests/gpu_zero_fuse_equiv.py
  2824 total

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
 models/lightningdit.py |  91 +++++++++++++++++++--------
 train_vosr_distill.py  | 162 +++++++++++++++++++++++++++++++++++++++++++------
 vosr.py                |  59 ++++++++++++++----
 3 files changed, 259 insertions(+), 53 deletions(-)
M	models/lightningdit.py
M	train_vosr_distill.py
M	vosr.py
configs/looped/A_loop_rms.yml

exec
/bin/bash -lc "rg -n '"'^#{1,4} .*5'"\\.1|"'^#{1,4} .*5'"\\.3|"'^#{1,4} .*5'"\\.4|"'^#{1,4} .*11|TR-0[1-5]|G2T-R1'"' plan.md reviews/gate2_train_r1_out.md" in /mnt/sde/hyunbin/LoopedVOSR
 succeeded in 0ms:
plan.md:76:### 5.1 Default loop
plan.md:113:### 5.3 Noise and determinism
plan.md:121:### 5.4 Loss sets
plan.md:203:## 11. Decisions and verification, 2026-12-11
plan.md:207:### 11.1 User decisions
plan.md:215:### 11.2 Section 9, checked against VOSR commit `516f292` (2026-09-08)
plan.md:227:### 11.3 Corrections to section 5
plan.md:235:### 11.4 Evaluation rules fixed before any run [mine]
plan.md:245:### 11.5 Coordination with the lipforcing session (agreed 2026-12-11 18:30 KST)
plan.md:255:### 11.6 Plan sanity review (Codex, round 1 of at most 2, 2026-12-11)
plan.md:262:### 11.7 Stage 0 item 1: reproduction and locked evaluation settings (2026-12-11)
plan.md:280:### 11.8 Memory and speed on 48 GB cards (measured 2026-12-11)
reviews/gate2_train_r1_out.md:56:Finish with a final line that begins with the token `G2T-R1-VERDICT-M4X9:` followed by a space and exactly one word, PASS or FINDINGS.
reviews/gate2_train_r1_out.md:10089:### TR-01 — MAJOR — New strict loading breaks the unchanged upstream default
reviews/gate2_train_r1_out.md:10097:### TR-02 — MAJOR — Resume does not restore the data/crop position
reviews/gate2_train_r1_out.md:10105:### TR-03 — MAJOR — The `_resume` naming trap remains
reviews/gate2_train_r1_out.md:10113:### TR-04 — MINOR — Step losses are main-rank-local, not global-batch losses
reviews/gate2_train_r1_out.md:10121:### TR-05 — MINOR — The GPU equivalence check cannot fail
reviews/gate2_train_r1_out.md:10142:G2T-R1-VERDICT-M4X9: FINDINGS
reviews/gate2_train_r1_out.md:10149:### TR-01 — MAJOR — New strict loading breaks the unchanged upstream default
reviews/gate2_train_r1_out.md:10157:### TR-02 — MAJOR — Resume does not restore the data/crop position
reviews/gate2_train_r1_out.md:10165:### TR-03 — MAJOR — The `_resume` naming trap remains
reviews/gate2_train_r1_out.md:10173:### TR-04 — MINOR — Step losses are main-rank-local, not global-batch losses
reviews/gate2_train_r1_out.md:10181:### TR-05 — MINOR — The GPU equivalence check cannot fail
reviews/gate2_train_r1_out.md:10202:G2T-R1-VERDICT-M4X9: FINDINGS

codex
The intended files are the only training changes; the working tree also contains the explicitly out-of-scope evaluation/stage-0 files, which I’m excluding. I’ve confirmed there are seven pilot YAMLs plus the dataset list. Next I’m checking the exact control flow around initialization, resume marking, accumulation, and reduction—not just the helper functions in isolation.
exec
/bin/bash -lc 'git diff --no-ext-diff --unified=80 HEAD -- vosr.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
diff --git a/vosr.py b/vosr.py
index 1dacc0a..0089e72 100644
--- a/vosr.py
+++ b/vosr.py
@@ -1,92 +1,98 @@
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
         self.t_start = t_start
         self.t_end = t_end
 
 
 
     def interpolate(self, cond, uncond, alpha, interp_type='linear'):
         if interp_type == 'sph':
             return alpha * cond + (1 - alpha**2)**0.5 * uncond
         elif interp_type == 'lin':
             return alpha * cond + (1 - alpha) * uncond
 
     def sample_t_r_v1(self, B, device):
         samples = torch.rand(B, 2, device=device)
         t_raw, r_raw = samples[:, 0], samples[:, 1]
         t = torch.maximum(t_raw, r_raw)
         g = _beta_ratio((B,), self.a, self.b, device)
         r = t.detach() * (1. - g)
         return t, r
 
     def _prepare_cfg_conditions(self, B, device, lq, z, cond_strength_aelq):
         """Prepare lq_weak/lq_noised/lq_mixed and z_weak/z_noised/z_mixed for CFG training.
         Fixed: use_aelq=True, use_venc=True, weak_cond_strength_venc=0, cond_strength_venc=1.
         """
         cfg_mask = torch.rand(B, device=device) < self.cfg_ratio
         cfg_indices = (cfg_mask > 0).nonzero(as_tuple=True)[0]
 
         weak_cond_strength_aelq = random.uniform(self.args.weak_cond_strength_aelq_list[0], self.args.weak_cond_strength_aelq_list[1])
         lq_weak = self.interpolate(lq, torch.zeros_like(lq), weak_cond_strength_aelq, self.interp_type)
         lq_noised = self.interpolate(lq, torch.randn_like(lq), cond_strength_aelq, interp_type='sph')
         lq_mixed = lq_noised.clone()
         lq_mixed[cfg_indices] = lq_weak[cfg_indices]
 
         # weak_cond_strength_venc=0 => z_weak is zeros
         z_weak = _zero_like(z)
         # cond_strength_venc=1, sph interp with alpha=1 => z_noised = z
@@ -126,227 +132,258 @@ class VOSR(nn.Module):
             inp_cond = torch.cat([lq_noised, z_t], dim=1)
             inp_weak = torch.cat([lq_weak, z_t], dim=1)
             omega = torch.where((t_ >= self.t_start) & (t_ <= self.t_end), self.cfg_scale, 1.0)
             if model_tea is not None:
                 v_cond = model_tea(inp_cond, t=t, z=z_noised)
                 v_weak_pred = model_tea(inp_weak, t=t, z=z_weak)
                 v = v_weak_pred + omega * (v_cond - v_weak_pred)
             else:
                 v_cond = v_target
                 v_weak_pred = model(inp_weak, t=t, r=t, z=z_weak)
                 v = v_weak_pred + omega * (v_cond - v_weak_pred)
         return v
 
     # ──────────────────── Training losses ──────────────────── #
 
     def loss_fm(self, model, lq, hq, z=None, weight_dtype=None):
         B, device = hq.size(0), hq.device
         if self.time_dist[0] == 'uniform':
             t = torch.rand(B, device=device)
         elif self.time_dist[0] == 'lognorm':
             mu, sigma = self.time_dist[-2], self.time_dist[-1]
             rnd_normal = torch.randn(B, device=device)
             t = torch.sigmoid(rnd_normal * sigma + mu)
 
         t_ = rearrange(t, "b -> b 1 1 1")
 
         cond_strength_aelq = torch.sigmoid(torch.randn(B, device=device) * self.args.cond_strength_aelq_list[1] + self.args.cond_strength_aelq_list[0])
         cond_strength_aelq = rearrange(cond_strength_aelq, "b -> b 1 1 1")
 
         eps = torch.randn_like(lq)
 
         _, _, _, lq_mixed, _, _, z_mixed = self._prepare_cfg_conditions(B, device, lq, z, cond_strength_aelq)
 
         z_t = (1 - t_) * hq + t_ * eps
         inp = torch.cat([lq_mixed, z_t], dim=1)
 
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
 
             z = z - dt * d_cur
 
         return z

exec
/bin/bash -lc "sed -n '70,145p' plan.md && sed -n '203,305p' plan.md" in /mnt/sde/hyunbin/LoopedVOSR
 succeeded in 0ms:
| RealSR | 25.42 | 0.7220 | 0.2856 | 0.2110 | 69.78 |
| LSDIR-val | 19.39 | 0.4300 | 0.3888 | 0.2079 | 72.42 |
| ScreenSR | 21.94 | 0.6142 | 0.2198 | 0.1405 | 71.93 |

## 5. Design

### 5.1 Default loop

```python
def forward(self, x, t, r=None, z=None, n_loops=1):
    x0 = self.x_embedder(x)                     # anchor: tokens of cat([lq, z_t]), computed once
    c  = self.t_embedder(t) + self.r_embedder(r) * (t - r).unsqueeze(-1)
    c0 = self.t_block(c)
    z  = self.mlp_ca(self.layer_norm(z[0]))     # DINOv2 tokens, computed once

    h = None
    for k in range(n_loops):
        last = (k == n_loops - 1)
        with torch.set_grad_enabled(last and self.training):
            a = x0 if h is None else x0 + self.loop_fuse(h)   # Linear(D, D), weight and bias zero-initialised
            for block in self.blocks:
                a = block(a, c0, z, self.feat_rope)
            h = a
    return self.unpatchify(self.final_layer(h, c))
```

- With `loop_fuse` at zero, every pass reproduces the released model, for any `n_loops`. Assert this numerically before training.
- Time conditioning is identical on every pass. There is no pass index.
- Training samples `n_loops` uniformly from 1–4 per step. Only the last pass carries gradients.
- The VAE and DINOv2 run once. Only the transformer blocks loop.

### 5.2 Variations

| Axis | Default | Variations |
|---|---|---|
| What is fed back | Hidden state after the last looped block | (a) HQ estimate only; (b) hidden state and HQ estimate |
| Loop span | All 28 blocks | Blocks 14–27, with 0–13 run once; blocks 8–19, with prefix and suffix run once |
| State normalisation | None | RMS-normalise the fed-back state before `loop_fuse` |
| Maximum training depth | 4 | 2 |
| Negative control | n/a | No anchor: later passes receive only the fed-back state |

HQ-estimate feedback: decode the previous pass with the head, form `z_hat = z_t − (t − r)·u_prev` (the HQ latent estimate when t=1, r=0), and add it through a new zero-initialised patch embedding. It stays in latent space, so no VAE pass is needed.

### 5.3 Noise and determinism

- **Within a forward pass:** the noise is part of the anchor and is identical on every pass. Never resample between passes.
- **Training:** fresh noise per sample, as in VOSR. Do not switch to zero or constant noise by default; the pretrained student expects Gaussian noise.
- **Evaluation:** fixed seeds, with per-image noise derived from seed and image index. Use the same noise for every model and every loop count. Run 3 seeds and report mean and standard deviation.
- **Loss set A:** the noise carries no information about the target at t=1, so the model will learn to ignore it. Report output variance across seeds as a diagnostic. Zero-noise input is an optional variation.
- **Random-number state:** `_rcgm_consistency` resets the CUDA generator state before student calls. Find out why before inserting extra passes, and keep that behaviour intact.

### 5.4 Loss sets

All runs start from `VOSR_0.5B_os`. Each loss set is run twice: looped, and single-pass control.

| Set | Loss | Sampled times | Teacher |
|---|---|---|---|
| A | MSE + 2·LPIPS against ground truth, on the decoded one-step output | t=1, r=0 only | None |
| B | VOSR's distillation loss, unchanged | As released | `VOSR_0.5B_ms` |
| C | B plus λ·A, with A computed on one extra student call at t=1, r=0 | As released, plus (1, 0) | `VOSR_0.5B_ms` |

- **Set A:** weights follow OSEDiff (LPIPS weight 2). Disable the weak-condition mixing. If backpropagating through the VAE decoder is too costly, use latent MSE plus pixel LPIPS on a smaller batch.
- **Set B:** every student call in a training step (the two gradient calls and the two rollout calls) uses the same sampled loop count. The teacher is never looped.
- **Set C:** start with λ = 0.5. This value is untuned [mine].
- **Not included:** regression on precomputed teacher outputs. It is a possible fourth set.

### 5.5 Controls

| Control | What it is | What it rules out |
|---|---|---|
| C0 | Released `VOSR_0.5B_os`, untouched | Evaluation mismatch |
| C1 | Single pass, same loss, steps and data | Gains from fine-tuning itself |
| C2 | C0 and C1 sampled with 2 and 4 steps (`sample_onestep`, `n_steps`) | Gains available from extra compute without a loop. Not meaningful for set A |
| C3 | Two copies of the block stack with separate weights, joined by the same fusion layer | Gains from capacity, not iteration |

## 6. Stages
## 11. Decisions and verification, 2026-12-11

This section overrides earlier sections where they conflict.

### 11.1 User decisions

- **Training data:** SA-Text train, 105,328 clean 512² crops at `/mnt/nvme1n1/unit_dataset/satext/train`. No stored low-quality inputs exist for this split. Low-quality inputs are synthesized on the fly with VOSR's own `RealESRGAN_degradation` and `params_realsr.yml`, unchanged.
- **Deciding benchmarks:** SA-Text test lv1, lv2, lv3 (1,000 pairs each: `satext_test_level_deg/lv{1,2,3}` 128² against `satext/test` 512²) and Real-Text (847 pairs, `real_text/{LQ,HQ}`), all under `/mnt/nvme1n1/unit_dataset`. Seven image metrics, no OCR metric.
- **Secondary benchmarks:** RealSR (`/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128`) and ScreenSR (`data/ScreenSR`). LSDIR-val is dropped: it is not on this machine.
- **GPUs:** at most 4 of the 8 RTX 5880 Ada (48 GB). Yield any card another user starts using.
- **Check-in:** report after the stage 1 pilot. Stop earlier only if a stop rule fires.

### 11.2 Section 9, checked against VOSR commit `516f292` (2026-09-08)

- [x] **Forward pass and function names:** as section 4 describes. `inference_vosr_onestep.py` replaces `model.forward` with `forward_flexible`, so the loop must live in one routine that both call.
- [x] **Flags:** the released `args.json` files carry no `auxiliary_time_cond`. The inference script defaults it to true for the student; the training script builds the teacher with false. Student: `distill_type: rcgm`, `cfg_scale: 0.5`, window 0–1, `weak_cond_strength_aelq: 0.1`. Teacher `cfg_scale: 2.0`.
- [x] **Metric code:** none in the repo beyond LPIPS and MUSIQ through `pyiqa` in the training loop. Use `pyiqa` for all seven.
- [x] **Decoder:** inference loads `sd21_lwdecoder.pth` for the 0.5B model. The training-loop evaluation uses the stock decoder. Set A and all evaluation use the lightweight decoder, frozen.
- [x] **Batch size:** `train_batch_size` is the global batch (`local = train_batch_size // num_processes`), so 32 matches the paper.
- [x] **Data loader:** `dataset_type: txt` reads a text file of image paths, not a folder as the README says.
- [x] **Random-number state:** the model has no dropout, so its forward pass draws no random numbers and the `set_rng_state` calls do nothing as released. The loop count must be drawn outside the forward pass and passed in.
- [ ] **`torch.compile`:** test by running. Open.
- [ ] **Literature rows:** not rechecked. They motivate the design and do not change what is built.

### 11.3 Corrections to section 5

- **Gradient switch:** `torch.set_grad_enabled(last and self.training)` would turn gradients back on inside the loss's `no_grad` blocks. Use `torch.is_grad_enabled() and last`.
- **Loop count:** one draw per optimizer step from a generator seeded by (seed, global step). Same value on every GPU and for every student call in that step.
- **Pairing:** a looped run and its control share the seed, so they see the same images, degradations and noise.
- **Single-pass control:** built without `loop_fuse`.
- **Set A inputs:** clean low-quality latent and full DINOv2 features, as at inference. Loss is pixel MSE plus 2 × LPIPS-VGG. Evaluation LPIPS is the `pyiqa` default (AlexNet), a different network.

### 11.4 Evaluation rules fixed before any run [mine]

- **Noise:** per-image noise from (seed, image index), identical across models, loop counts and step counts. Three seeds.
- **Weights:** EMA with decay 0.999 is primary for the pilot. Raw weights are reported beside it.
- **Metrics per seed:** PSNR, SSIM, LPIPS, DISTS and MUSIQ on all three seeds. NIQE and MANIQA on the first seed only, to bound cost.
- **Post-processing:** stage 0 runs the released student on RealSR with and without the wavelet colour fix, and with PSNR/SSIM on the Y channel and on RGB. The combination closest to section 4's RealSR row is locked for every later evaluation.
- **Reproduction tolerance:** RealSR PSNR within 0.3 dB, LPIPS within 0.01, MUSIQ within 1.0 of section 4. ScreenSR the same. Outside that, stop.
- **The loop works** if, at 4 passes against the single-pass control: LPIPS and DISTS both improve by more than twice the seed standard deviation on at least three of the four deciding benchmarks; PSNR averaged over the four does not fall; MUSIQ averaged over the four falls by no more than 1 point.
- **Known limit:** the seed standard deviation covers evaluation noise only. Each pilot arm is trained once, so run-to-run training variance is not measured.

### 11.5 Coordination with the lipforcing session (agreed 2026-12-11 18:30 KST)

The lipforcing project has full priority on GPUs and storage, always (user ruling). Message that session before every GPU launch.

- **GPUs tonight:** indices 4–7 only, short interruptible work only, until lipforcing's release message (expected about 20:30 KST, possibly 20:00–21:30). Never 0–3.
- **Blackout:** from that release message until lipforcing's all-clear (expected Sun Dec 13, 10:00–12:00 KST) nothing of ours runs on any GPU. Its 8-GPU run peaks within a few GB of the 48 GB limit per card.
- **Disk:** LoopedVOSR stays under 35 GB total on `/mnt/sde` until the all-clear. No optimizer state saved there. Keep sustained writes modest. The disk will still be tight afterwards; settle the pilot's checkpoint policy before launch.
- **Host RAM:** stay under 100 GB.
- **Consequence:** the stage 1 pilot cannot start before the all-clear. Section 6's checkpoint settings must change: final clean weights only.

### 11.6 Plan sanity review (Codex, round 1 of at most 2, 2026-12-11)

Verdict: two findings, both confirmed and fixed in place. Output in `reviews/gate1_r1_out.md`.

- **F1:** section 4 called the teacher's first branch "full condition" without saying its LQ latent is lightly noised. Wording fixed. Set B uses the released loss unchanged, so nothing built changes.
- **F2:** Real-Text has 847 pairs, not 849. My count had included the two directory entries. Fixed in 11.1.

### 11.7 Stage 0 item 1: reproduction and locked evaluation settings (2026-12-11)

Released `VOSR_0.5B_os`, seed 0, one step, through `eval_looped.py`. The pipeline is pixel-identical to the unmodified released script on 8 RealSR images (max difference 0).

| Benchmark | Setting | PSNR-Y | SSIM-Y | LPIPS | DISTS | MUSIQ |
|---|---|---|---|---|---|---|
| RealSR | Paper | 25.42 | 0.7220 | 0.2856 | 0.2110 | 69.78 |
| RealSR | light decoder, adain | 25.23 | 0.7196 | 0.2845 | 0.2088 | 69.78 |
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

exec
/bin/bash -lc 'git diff --no-ext-diff --unified=80 HEAD -- models/lightningdit.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc 'git diff --no-ext-diff --unified=60 HEAD -- train_vosr_distill.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
diff --git a/models/lightningdit.py b/models/lightningdit.py
index 9fc2020..d1cdc89 100644
--- a/models/lightningdit.py
+++ b/models/lightningdit.py
@@ -251,434 +251,475 @@ class LightningDiTBlock(nn.Module):
             hidden_size,
             num_heads=num_heads,
             qkv_bias=True,
             qk_norm=use_qknorm,
             use_rmsnorm=use_rmsnorm,
             **block_kwargs
         )
         
         # Initialize MLP layer
         mlp_hidden_dim = int(hidden_size * mlp_ratio)
         approx_gelu = lambda: nn.GELU(approximate="tanh")
         if use_swiglu:
             # here we did not use SwiGLU from xformers because it is not compatible with torch.compile for now.
             self.mlp = SwiGLUFFN(hidden_size, int(2/3 * mlp_hidden_dim))
         else:
             self.mlp = Mlp(
                 in_features=hidden_size,
                 hidden_features=mlp_hidden_dim,
                 act_layer=approx_gelu,
                 drop=0
             )
 
 
         self.scale_shift_table = nn.Parameter(torch.randn(6, hidden_size) / hidden_size**0.5)
 
         self.z_dims = z_dims
         if self.z_dims is not None:
             # self.num_fused_layers = num_fused_layers
             # self.layer_weights = nn.Parameter(torch.zeros(num_fused_layers))
             # approx_gelu = lambda: nn.GELU(approximate="tanh")
             # self.layer_norm = nn.LayerNorm(self.z_dims)
             # self.mlp_ca = Mlp(
             #     in_features=self.z_dims,
             #     hidden_features=hidden_size * encdim_ratio,
             #     out_features=hidden_size,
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
+        self.loop_fuse = nn.Linear(hidden_size, hidden_size) if loop_fuse else None
+        # 'rms': fed-back state is RMS-normalised per token (no parameters) before loop_fuse.
+        assert loop_state_norm in ('none', 'rms'), loop_state_norm
+        self.loop_state_norm = loop_state_norm
+
         self.initialize_weights()
+        if self.loop_fuse is not None:
+            nn.init.zeros_(self.loop_fuse.weight)
+            nn.init.zeros_(self.loop_fuse.bias)
 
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
+        return self._loop_blocks_and_head(x, c0, c, z, self.feat_rope, n_loops, return_passes)
+
+    def _loop_state(self, h, eps=1e-6):
+        if self.loop_state_norm == 'rms':
+            hf = h.float()
+            return (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(h.dtype)
+        return h
+
+    def _loop_blocks_and_head(self, x0, c0, c, z, feat_rope, n_loops=1, return_passes=False):
+        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
+        anchor tokens x0 (pass k>1 input: x0 + loop_fuse(h_{k-1})); head on the last pass.
+        Only the last pass carries gradient; an enclosing no_grad is respected."""
+        n_loops = int(n_loops)
+        if n_loops < 1:
+            raise ValueError(f"n_loops must be >= 1, got {n_loops}")
+        if n_loops > 1 and self.loop_fuse is None:
+            raise ValueError("n_loops > 1 requires a model built with loop_fuse=True")
+        use_checkpoint = self.use_checkpoint
+        grad_enabled = torch.is_grad_enabled()
+        hidden, outputs = [], []
+        h = None
+        for k in range(n_loops):
+            last = (k == n_loops - 1)
+            # Non-last passes see detached inputs: numerically identical, and they then hit the same
+            # torch.compile graphs as other no-grad calls (requires_grad is part of the guards).
+            xa, ca, za = (x0, c0, z) if last else (x0.detach(), c0.detach(), _detach(z))
+            with torch.set_grad_enabled(grad_enabled and last):
+                x = xa if h is None else xa + self.loop_fuse(self._loop_state(h))
+                for block in self.blocks:
+                    if use_checkpoint:
+                        x = checkpoint(block, x, ca, za, feat_rope, use_reentrant=True)
+                    else:
+                        x = block(x, ca, za, feat_rope)
+                h = x
+                if last:
+                    x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
+                    out = self.unpatchify(x)                  # (N, out_channels, H, W)
+                if return_passes:
+                    hidden.append(h.detach())
+                    if last:
+                        outputs.append(out.detach())
+                    else:
+                        with torch.no_grad():
+                            outputs.append(self.unpatchify(self.final_layer(h, c.detach())).detach())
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
+        return self._loop_blocks_and_head(x, c0, c, z, feat_rope, n_loops, return_passes)
 
   
 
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
     return pos_embed
 
 
 def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
     assert embed_dim % 2 == 0
 
     # use half of dimensions to encode grid_h
     emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
     emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)
 
     emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
     return emb
 
 
 def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
     """
     embed_dim: output dimension for each position
     pos: a list of positions to be encoded: size (M,)
     out: (M, D)
     """
     assert embed_dim % 2 == 0
     omega = np.arange(embed_dim // 2, dtype=np.float64)
     omega /= embed_dim / 2.
     omega = 1. / 10000**omega  # (D/2,)
 
     pos = pos.reshape(-1)  # (M,)
     out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product
 
     emb_sin = np.sin(out) # (M, D/2)
     emb_cos = np.cos(out) # (M, D/2)
 
     emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
     return emb
 

 succeeded in 0ms:
diff --git a/train_vosr_distill.py b/train_vosr_distill.py
index 820c12f..398f6ab 100644
--- a/train_vosr_distill.py
+++ b/train_vosr_distill.py
@@ -1,144 +1,146 @@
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
             except ValueError:
                 step = 0
             return resume_ckpt, step
         else:
             print(f"resume_ckpt does not exist: {resume_ckpt}. Will try auto-discovery.")
 
     elif os.path.exists(checkpoint_dir):
         subdirs = [d for d in os.listdir(checkpoint_dir) if d.startswith("checkpoint-")]
         if len(subdirs) > 0:
             subdirs.sort(key=lambda x: int(x.split("-")[-1]))
             latest_ckpt_name = subdirs[-1]
             resume_path = os.path.join(checkpoint_dir, latest_ckpt_name)
             
             try:
                 ckpt_files = os.listdir(resume_path)
@@ -281,297 +283,386 @@ def load_dinov2(args, device):
         features = {}
         layer_indices = list(range(len(self.blocks)))
 
         if isinstance(x, list):
             return self.forward_features_list(x, masks)
 
         x = self.prepare_tokens_with_masks(x, masks)
 
         for i, blk in enumerate(self.blocks):
             x = blk(x)
             if i in layer_indices:
                 features[f'layer_{i}'] = x[:, 1:]
         
         x_norm = self.norm(x)
         # print(f'++++> x_norm size is {x_norm.shape}')
         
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
+                       loop_state_norm='none', loop_fuse_lr_mult=1.0, strict_init=False)
+
+ROPE_BUFFERS = {'feat_rope.freqs_cos', 'feat_rope.freqs_sin'}  # skipped by the loader on purpose
+
+
+def check_strict_init(missing_keys, unexpected_keys, skipped_keys, loop):
+    """strict_init: a looped student misses exactly loop_fuse.*, a control misses nothing
+    (rope buffers excluded); no unexpected or skipped keys in either case."""
+    missing = set(missing_keys) - ROPE_BUFFERS
+    expected = {'loop_fuse.weight', 'loop_fuse.bias'} if loop else set()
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
+    else two groups with loop_fuse.* at lr * loop_fuse_lr_mult."""
+    if loop_fuse_lr_mult == 1.0:
+        return model.parameters()
+    fuse = [p for n, p in model.named_parameters() if n.startswith('loop_fuse.')]
+    assert fuse, "loop_fuse_lr_mult != 1 requires loop: true"
+    rest = [p for n, p in model.named_parameters() if not n.startswith('loop_fuse.')]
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
+            # loop_fuse is unused on n_loops == 1 steps: let DDP tolerate it (same n_loops on every rank).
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
         set_seed(seed_to_use)
         if accelerator.is_main_process:
             logger.info(f"Seed set to {seed_to_use} (Base {args.seed} + Step {current_step})")
     
     local_batch_size = int(args.train_batch_size // accelerator.num_processes)
     
     if accelerator.is_main_process:
         logger.info(f"===========> Batch Size Debug Info (DDP):")
         logger.info(f"  args.train_batch_size (global) = {args.train_batch_size}")
         logger.info(f"  accelerator.num_processes (total GPUs) = {accelerator.num_processes}")
         logger.info(f"  local_batch_size (per GPU) = {local_batch_size}")
         logger.info(f"  gradient_accumulation_steps = {args.gradient_accumulation_steps}")
         logger.info(f"  Effective batch size per GPU = {local_batch_size * args.gradient_accumulation_steps}")
         logger.info(f"  Total effective batch size = {local_batch_size * accelerator.num_processes * args.gradient_accumulation_steps}")
         logger.info(f"  Expected total batch size = {args.train_batch_size * args.gradient_accumulation_steps}")
@@ -594,385 +685,422 @@ def main(config_path):
             persistent_workers=True if num_workers > 0 else False,
             prefetch_factor=prefetch_factor
         )
     elif args.dataset_type == 'webdataset':
         from dataloaders.realsr_dataset import build_webdataset_pipeline
         train_dataset = build_webdataset_pipeline(args, split='train')
         
         train_dataloader = DataLoader(
             train_dataset,
             batch_size=local_batch_size,
             shuffle=False,  # IterableDataset
             num_workers=args.dataloader_num_workers,
             pin_memory=True,
             drop_last=True,
             persistent_workers=True if args.dataloader_num_workers > 0 else False,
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
+            check_strict_init(load_msg.missing_keys, load_msg.unexpected_keys, skipped_keys, args.loop)
 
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
             project_name=args.tracker_project_name, 
             config=tracker_config,
             init_kwargs=init_kwargs,
         )
 
     # Train!
     total_batch_size = args.train_batch_size 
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
                                     sr_m11 = vosr.sample_onestep(ema, lq, n_steps=args.infer_steps, venc_fea=z)
                                     sr_m11 = sr_m11 / latents_std + latents_mean
                                     sr_m11 = unwrapped_model_ae.decode(sr_m11, return_dict=False)[0].clamp(-1, 1)
                                 elif args.ae_type == 'sd2':
                                     lq = unwrapped_model_ae.encode(lq).latent_dist.sample() * unwrapped_model_ae.config.scaling_factor
                                     sr_m11 = vosr.sample_onestep(ema, lq, n_steps=args.infer_steps, venc_fea=z)
                                     sr_m11 = sr_m11 / unwrapped_model_ae.config.scaling_factor
                                     sr_m11 = unwrapped_model_ae.decode(sr_m11, return_dict=False)[0].clamp(-1, 1)
                                     
                                 sr_01 = (sr_m11 + 1.0) / 2.0
                                 sr_01 = sr_01.clamp(0, 1)
                                 to_pil(sr_01.squeeze(0).cpu()).save(sr_dir / f"{name}.png")
                                 sr_01 = (sr_01 * 255).clamp(0, 255).byte()  # uint8 [0, 255]
                                 sr_01 = sr_01.float() / 255.0      # float [0, 1]
                                 
                                 lpips_sum += iqa_lpips(gt_01, sr_01.clip(0, 1))
                                 musiq_sum += iqa_musiq(sr_01.clip(0, 1))
                                 n_img += 1
 
                         if n_img:
                             lpips_avg = lpips_sum.float().item() / n_img
                             musiq_avg = musiq_sum.float().item() / n_img
 
                         logger.info(
                             f"[Eval @ step {global_step}] "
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

exec
/bin/bash -lc "nl -ba train_vosr_distill.py | sed -n '230,500p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
   230	            pass
   231	
   232	    def emit(self, record):
   233	        try:
   234	            super().emit(record)
   235	        except OSError:
   236	            pass
   237	
   238	def create_logger(logging_dir):
   239	    """
   240	    Create a logger that writes to a log file and stdout.
   241	    """
   242	    logging.basicConfig(
   243	        level=logging.INFO,
   244	        format='[\033[34m%(asctime)s\033[0m] %(message)s',
   245	        datefmt='%Y-%m-%d %H:%M:%S',
   246	        handlers=[logging.StreamHandler(), SafeFileHandler(f"{logging_dir}/log.txt")]
   247	    )
   248	    logger = logging.getLogger(__name__)
   249	    return logger
   250	
   251	
   252	@torch.no_grad()
   253	def update_ema(ema_model, model, decay=0.9999):
   254	    """
   255	    Step the EMA model towards the current model.
   256	    Strips DDP (module.) and torch.compile (_orig_mod.) name prefixes.
   257	    """
   258	    ema_params = OrderedDict(ema_model.named_parameters())
   259	    model_params = OrderedDict(model.named_parameters())
   260	
   261	    for name, param in model_params.items():
   262	        name = name.replace("module.", "")
   263	        name = name.replace("_orig_mod.", "")
   264	        # TODO: Consider applying only to params that require_grad to avoid small numerical changes of pos_embed
   265	        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)
   266	
   267	
   268	def load_dinov2(args, device):
   269	    if args.enc_type == 'dinov2b':
   270	        encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
   271	    elif args.enc_type == 'dinov2l':
   272	        encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14')
   273	    elif args.enc_type == 'dinov2g':
   274	        encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitg14')
   275	        # encoder.load_state_dict(checkpoint, strict=False)
   276	
   277	    del encoder.head
   278	
   279	    encoder.head = torch.nn.Identity()
   280	
   281	    def forward_with_features(self, x, masks=None):
   282	        # print(f'++++> x_input size is {x.shape}')
   283	        features = {}
   284	        layer_indices = list(range(len(self.blocks)))
   285	
   286	        if isinstance(x, list):
   287	            return self.forward_features_list(x, masks)
   288	
   289	        x = self.prepare_tokens_with_masks(x, masks)
   290	
   291	        for i, blk in enumerate(self.blocks):
   292	            x = blk(x)
   293	            if i in layer_indices:
   294	                features[f'layer_{i}'] = x[:, 1:]
   295	        
   296	        x_norm = self.norm(x)
   297	        # print(f'++++> x_norm size is {x_norm.shape}')
   298	        
   299	        return features, x_norm[:, 1:]
   300	    
   301	    import types
   302	    encoder.forward_with_features = types.MethodType(forward_with_features, encoder)
   303	
   304	    encoder = encoder.to(device)
   305	    encoder.eval()
   306	
   307	    return encoder
   308	
   309	
   310	def preprocess_raw_image(x, args):
   311	    x = x / 255.
   312	    x = torch.nn.functional.interpolate(x, args.dinov2_size, mode='bicubic').clip(0., 1.)
   313	    x = Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)(x)
   314	    return x
   315	
   316	
   317	def load_config(config_path):
   318	    with open(config_path, 'r') as f:
   319	        config = yaml.safe_load(f)
   320	    return config
   321	
   322	
   323	def load_dataset_config(path):
   324	    txt_paths = []
   325	    probs = []
   326	    with open(path, "r") as f:
   327	        for line in f:
   328	            line = line.strip()
   329	            if not line or line.startswith("#"):
   330	                continue
   331	            parts = [x.strip() for x in line.split(",")]
   332	            if len(parts) == 1:
   333	                dataset_path, repeat = parts[0], 1
   334	            elif len(parts) == 2:
   335	                dataset_path, repeat = parts[0], int(parts[1])
   336	            else:
   337	                raise ValueError(f"Invalid line format: {line}")
   338	            txt_paths.append(dataset_path)
   339	            probs.append(repeat)
   340	    return txt_paths, probs
   341	
   342	
   343	LOOPED_DEFAULTS = dict(loss_set='B', loop=False, loop_max_depth=4, lambda_recon=0.5,
   344	                       inloop_eval=True, step_log=None, save_full_state=True,
   345	                       loop_state_norm='none', loop_fuse_lr_mult=1.0, strict_init=False)
   346	
   347	ROPE_BUFFERS = {'feat_rope.freqs_cos', 'feat_rope.freqs_sin'}  # skipped by the loader on purpose
   348	
   349	
   350	def check_strict_init(missing_keys, unexpected_keys, skipped_keys, loop):
   351	    """strict_init: a looped student misses exactly loop_fuse.*, a control misses nothing
   352	    (rope buffers excluded); no unexpected or skipped keys in either case."""
   353	    missing = set(missing_keys) - ROPE_BUFFERS
   354	    expected = {'loop_fuse.weight', 'loop_fuse.bias'} if loop else set()
   355	    if missing != expected or unexpected_keys or skipped_keys:
   356	        raise ValueError(f"strict_init: pretrained load mismatch: missing={sorted(missing)} expected={sorted(expected)} "
   357	                         f"unexpected={list(unexpected_keys)} skipped={list(skipped_keys)}")
   358	
   359	
   360	def check_resume_ckpt(args):
   361	    """Our configs (strict_init) must auto-resume: upstream appends '_resume' to exp_name whenever
   362	    resume_ckpt is not None, which silently moves the output directory."""
   363	    if args.strict_init and getattr(args, 'resume_ckpt', None) is not None:
   364	        raise ValueError("resume_ckpt is set (adds '_resume' to the output dir). To resume, leave resume_ckpt "
   365	                         "unset and rerun the identical command: the latest checkpoint is found automatically.")
   366	
   367	
   368	def resume_event(step, resume_path, num_processes, local_batch_size, args):
   369	    return {"resumed_from_step": int(step), "resume_path": str(resume_path), "unix_time": time.time(),
   370	            "time": time.strftime('%Y-%m-%d %H:%M:%S %Z'), "num_processes": int(num_processes),
   371	            "local_batch_size": int(local_batch_size), "train_batch_size": args.train_batch_size,
   372	            "gradient_accumulation_steps": args.gradient_accumulation_steps,
   373	            "global_batch_per_optimizer_step": int(local_batch_size) * int(num_processes) * args.gradient_accumulation_steps}
   374	
   375	
   376	def step_log_terms(step_terms, reduce_mean):
   377	    """Mean of each logged term over this process's accumulation micro-batches, then over processes
   378	    (reduce_mean: one collective on a stacked, detached tensor; called on every rank)."""
   379	    keys = list(step_terms[0])
   380	    local = torch.stack([torch.stack([d[k].detach().float() for d in step_terms]).mean() for k in keys])
   381	    return dict(zip(keys, reduce_mean(local).tolist()))
   382	
   383	
   384	def optimizer_params(model, lr, loop_fuse_lr_mult=1.0):
   385	    """Parameters for the optimizer: model.parameters() exactly as upstream when the multiplier is 1,
   386	    else two groups with loop_fuse.* at lr * loop_fuse_lr_mult."""
   387	    if loop_fuse_lr_mult == 1.0:
   388	        return model.parameters()
   389	    fuse = [p for n, p in model.named_parameters() if n.startswith('loop_fuse.')]
   390	    assert fuse, "loop_fuse_lr_mult != 1 requires loop: true"
   391	    rest = [p for n, p in model.named_parameters() if not n.startswith('loop_fuse.')]
   392	    return [{'params': rest}, {'params': fuse, 'lr': lr * loop_fuse_lr_mult}]
   393	
   394	
   395	def main(config_path, overrides=()):
   396	    
   397	    
   398	    # Load configuration
   399	    import os
   400	    from argparse import Namespace
   401	    config = load_config(config_path)
   402	    for kv in overrides:  # --set key=value (value parsed as YAML)
   403	        k, v = kv.split('=', 1)
   404	        config[k] = yaml.safe_load(v)
   405	    for k, v in LOOPED_DEFAULTS.items():
   406	        config.setdefault(k, v)
   407	    assert config['loss_set'] in ('A', 'B', 'C'), config['loss_set']
   408	    args = Namespace(**config)
   409	    check_resume_ckpt(args)
   410	    args.report_to = normalize_report_to(getattr(args, "report_to", None))
   411	
   412	
   413	
   414	    if args.train_dataset_config is not None:
   415	        txt_paths, probs = load_dataset_config(args.train_dataset_config)
   416	        args.train_dataset_txt_paths_list = txt_paths
   417	        args.train_dataset_prob_paths_list = probs
   418	
   419	    weak_cond_strength_aelq = f'{args.weak_cond_strength_aelq_list[0]}-{args.weak_cond_strength_aelq_list[1]}'
   420	    cfg_param = f's{args.cfg_scale}-r{args.cfg_ratio}-wc{weak_cond_strength_aelq}'
   421	
   422	    if args.time_dist[0] == 'uniform':
   423	        td = 'uni'
   424	    elif args.time_dist[0] == 'lognorm':
   425	        td = f'ln_{args.time_dist[1]}_{args.time_dist[2]}'
   426	
   427	    resume = '_resume' if args.resume_ckpt is not None else ''
   428	
   429	    downsample_scale = 8
   430	    channel = 4 if args.ae_type == 'sd2' else 16
   431	    args.exp_name = (
   432	        f'ldit_distill_bs{args.train_batch_size*args.gradient_accumulation_steps:03d}'
   433	        f'_{args.ae_type}f{downsample_scale}c{channel}'
   434	        f'_size{args.resolution}'
   435	        f'_ps{args.patch_size}_psr1'
   436	        f'_d{args.dim}'
   437	        f'_b{args.depth}'
   438	        f'_h{args.num_heads}'
   439	        f'_uw{args.u_weight}'
   440	        f'_cfg{cfg_param}'
   441	        f'_ts{args.t_start}e{args.t_end}'
   442	        f'_edr{args.encdim_ratio}'
   443	        f'_td{td}'
   444	        f'_type{args.dataset_type}'
   445	        f'_dist{args.distill_type}'
   446	        f"{resume}"
   447	        f"{args.suffix}"
   448	    )
   449	
   450	                    
   451	    print(f'===> expname is {args.exp_name}')
   452	
   453	    args.output_dir = os.path.join(args.output_dir, args.exp_name)
   454	    if args.step_log and not os.path.isabs(args.step_log):
   455	        args.step_log = os.path.join(args.output_dir, args.step_log)
   456	    
   457	    logging_out_dir = Path(args.output_dir, args.logging_dir)
   458	    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=str(args.logging_dir))
   459	
   460	    accelerator = Accelerator(
   461	            gradient_accumulation_steps=args.gradient_accumulation_steps,
   462	            mixed_precision=args.mixed_precision,
   463	            log_with=args.report_to,
   464	            project_config=accelerator_project_config,
   465	            # loop_fuse is unused on n_loops == 1 steps: let DDP tolerate it (same n_loops on every rank).
   466	            kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)] if args.loop else None,
   467	        )
   468	
   469	    print(f'===> choose {len(args.layer_dinov2b_list)} layer fea for CA.')
   470	    venc = load_dinov2(args, device=accelerator.device)
   471	    print('===> loading vision encoder')
   472	    checkpoint_dir = f"{args.output_dir}/checkpoints"  # Stores saved model checkpoints
   473	    if accelerator.is_main_process:
   474	        if args.output_dir is not None:
   475	            os.makedirs(args.output_dir, exist_ok=True)
   476	        
   477	        args_dict = vars(args)
   478	        # Save to a JSON file
   479	        json_dir = os.path.join(args.output_dir, "args.json")
   480	        with open(json_dir, 'w') as f:
   481	            json.dump(args_dict, f, indent=4)
   482	        # checkpoint_dir = f"{args.output_dir}/checkpoints"  # Stores saved model checkpoints
   483	        os.makedirs(checkpoint_dir, exist_ok=True)
   484	        logger = create_logger(args.output_dir)
   485	        logger.info(f"Experiment directory created at {args.output_dir}")
   486	
   487	        iqa_lpips = pyiqa.create_metric('lpips', device='cuda')
   488	        iqa_musiq = pyiqa.create_metric('musiq', device='cuda')
   489	            
   490	    if args.ae_type == "qwen":
   491	        from models.qwenimage_vae2d import AutoencoderKLQwenImage2D
   492	        model_ae = AutoencoderKLQwenImage2D.from_pretrained(args.ae_path)
   493	    elif args.ae_type == "sd2":
   494	        from diffusers import AutoencoderKL
   495	        model_ae = AutoencoderKL.from_pretrained(args.ae_path, subfolder="vae")
   496	
   497	    model_ae = model_ae.to(accelerator.device)
   498	    model_ae.eval()
   499	    
   500	    # If passed along, set the training seed now.

exec
/bin/bash -lc "nl -ba train_vosr_distill.py | sed -n '810,1020p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
   810	            }
   811	
   812	        accelerator.init_trackers(
   813	            project_name=args.tracker_project_name, 
   814	            config=tracker_config,
   815	            init_kwargs=init_kwargs,
   816	        )
   817	
   818	    # Train!
   819	    total_batch_size = args.train_batch_size 
   820	    if accelerator.is_main_process:
   821	        logger.info("***** Running training *****")
   822	        logger.info(f"  Instantaneous batch size per device = {local_batch_size}")
   823	        logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
   824	        logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
   825	        logger.info(f"  Total optimization steps = {args.max_train_steps}")
   826	        logger.info(f"  Number of processes (GPUs) = {accelerator.num_processes}")
   827	        logger.info(f"  Number of nodes = {accelerator.num_processes // 8 if accelerator.num_processes >= 8 else 1} (assuming 8 GPUs per node)")
   828	        logger.info(f"  Distributed type = {accelerator.distributed_type}")
   829	        logger.info(f"  ⚠️ DDP uses all-reduce for gradient synchronization")
   830	        logger.info(f"  ⚠️ If communication bandwidth is high, communication time can be hidden by computation")
   831	        logger.info(f" EXP = {args.exp_name}")
   832	    # Training variables
   833	    # global_step = 0
   834	    losses = 0.0
   835	    mse_losses = 0.0
   836	
   837	    # initial_global_step = 0
   838	    initial_global_step = global_step 
   839	
   840	    # Training loop
   841	    progress_bar = tqdm(
   842	        range(0, args.max_train_steps),
   843	        initial=initial_global_step,
   844	        desc="Steps",
   845	        # Only show the progress bar once on each machine.
   846	        disable=not accelerator.is_local_main_process,
   847	    )
   848	    progress_bar.set_description("Training")
   849	    epoch = 0
   850	    unwrapped_model_ae = accelerator.unwrap_model(model_ae)
   851	    
   852	    
   853	    unwrapped_venc = accelerator.unwrap_model(venc)
   854	    if args.ae_type == "qwen":
   855	        latents_mean = (
   856	            torch.tensor(unwrapped_model_ae.config.latents_mean)
   857	            .view(1, unwrapped_model_ae.config.z_dim, 1, 1)
   858	            .to(unwrapped_model_ae.device, unwrapped_model_ae.dtype)
   859	        )
   860	        latents_std = 1.0 / torch.tensor(unwrapped_model_ae.config.latents_std).view(1, unwrapped_model_ae.config.z_dim, 1, 1).to(
   861	            unwrapped_model_ae.device, unwrapped_model_ae.dtype
   862	        )
   863	
   864	    gc.disable()
   865	    step_terms, step_t0 = [], time.time()
   866	    
   867	    while global_step < args.max_train_steps:
   868	        epoch += 1
   869	        
   870	        if epoch > 1:
   871	            gc.collect()
   872	            torch.cuda.empty_cache()
   873	            
   874	        for batch in train_dataloader:
   875	
   876	            hq = batch["hq"].to(accelerator.device, non_blocking=True)
   877	            with torch.no_grad():
   878	                _, lq = degradation.degrade_process(hq, resize_bak=True)
   879	                hq, lq = hq*2-1, lq*2-1
   880	
   881	            with torch.no_grad():
   882	                with accelerator.autocast():
   883	                    raw_image = (0.5*lq + 0.5)*255 
   884	                    raw_image_ = preprocess_raw_image(raw_image, args)
   885	                    features, x_norm = unwrapped_venc.forward_with_features(raw_image_)
   886	                    z = [v for k, v in features.items() if k.startswith('layer_')]
   887	                    z[-1] = x_norm
   888	                    z = [z[i] for i in args.layer_dinov2b_list]
   889	                    
   890	            with accelerator.accumulate(model):
   891	                if global_step >= args.max_train_steps:
   892	                    break
   893	                    
   894	                hq_pix = hq  # ground-truth pixels in [-1, 1] (loss sets A/C)
   895	                n_loops = sample_n_loops(args.seed or 0, global_step, args.loop_max_depth) if args.loop else 1
   896	                with torch.no_grad():
   897	                    combined = torch.cat([lq, hq], dim=0)
   898	                    if args.ae_type == 'qwen':
   899	                        combined_latent = (unwrapped_model_ae.encode(combined).latent_dist.sample() - latents_mean) * latents_std
   900	                    elif args.ae_type == 'sd2':
   901	                        combined_latent = unwrapped_model_ae.encode(combined.to(unwrapped_model_ae.dtype)).latent_dist.sample() * unwrapped_model_ae.config.scaling_factor
   902	                    lq, hq = combined_latent.chunk(2, dim=0)
   903	                
   904	                terms = {}
   905	                with accelerator.autocast():
   906	                    if args.loss_set == 'A':
   907	                        loss, terms = vosr.loss_recon_onestep(model, lq, z, hq_pix, decode_fn, lpips_loss_fn, n_loops=n_loops)
   908	                        loss_backward = loss
   909	                    elif args.loss_set == 'C':
   910	                        assert args.distill_type == 'rcgm'
   911	                        loss, loss_backward, terms = vosr.loss_set_c(model, lq, hq, z, model_tea, hq_pix, decode_fn, lpips_loss_fn,
   912	                                                                     n_loops=n_loops, lambda_recon=args.lambda_recon)
   913	                    elif args.distill_type == 'shortcut':
   914	                        assert not args.loop, "looping is implemented for the rcgm loss only"
   915	                        loss, loss_backward = vosr.loss_fm_distill_shortcut_improved(model, lq, hq, z, model_tea=model_tea)
   916	                    elif args.distill_type == 'rcgm':
   917	                        loss, loss_backward, terms = vosr.loss_fm_distill_rcgm_improved(model, lq, hq, z, model_tea=model_tea,
   918	                                                                                         n_loops=n_loops, return_terms=True)
   919	                    else:
   920	                        raise ValueError(f"Invalid distill type: {args.distill_type}")
   921	                if args.step_log:
   922	                    step_terms.append({"loss": loss.detach(), **terms})
   923	
   924	                # Backward and optimize
   925	                accelerator.backward(loss_backward)
   926	                
   927	                if accelerator.sync_gradients and args.max_grad_norm > 0:
   928	                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
   929	                
   930	                optimizer.step()
   931	                optimizer.zero_grad(set_to_none=True)
   932	
   933	                if accelerator.sync_gradients:
   934	                    update_ema(ema, accelerator.unwrap_model(model), args.ema_decay)
   935	                    # update_ema(ema, model)
   936	                
   937	            # Checks if the accelerator has performed an optimization step behind the scenes
   938	            if accelerator.sync_gradients:
   939	                lr_scheduler.step()              
   940	                progress_bar.update(1)
   941	                if args.step_log:  # every rank joins the reduction; the main process writes
   942	                    terms_mean = step_log_terms(step_terms, lambda t: accelerator.reduce(t, reduction="mean"))
   943	                if args.step_log and accelerator.is_main_process:
   944	                    rec = {"step": global_step, "n_loops": n_loops, **terms_mean}
   945	                    now = time.time()
   946	                    rec["sec_per_step"] = now - step_t0
   947	                    rec["max_mem_alloc_gb"] = torch.cuda.max_memory_allocated() / 2**30
   948	                    with open(args.step_log, "a") as f:
   949	                        f.write(json.dumps(rec) + "\n")
   950	                    step_t0 = now
   951	                step_terms = []
   952	                global_step += 1
   953	                if global_step % args.checkpointing_steps == 0 and global_step > 0:
   954	                    accelerator.wait_for_everyone()
   955	                    gc.collect()
   956	                    torch.cuda.empty_cache()
   957	                    ckpt_dir = f"{checkpoint_dir}/checkpoint-{global_step:08d}"
   958	                    
   959	                    if args.save_full_state:
   960	                        accelerator.save_state(ckpt_dir)
   961	                    
   962	                    if accelerator.is_main_process:
   963	                        import threading
   964	                        
   965	                        unwrapped_model = accelerator.unwrap_model(model)
   966	                        model_state_cpu = {k: v.cpu().clone() for k, v in unwrapped_model.state_dict().items()}
   967	                        ema_state_cpu = {k: v.cpu().clone() for k, v in ema.state_dict().items()} if args.use_ema else None
   968	                        
   969	                        def save_clean_weights(model_state, ema_state, save_dir):
   970	                            os.makedirs(save_dir, exist_ok=True)
   971	                            clean_model_dir = f"{save_dir}/clean_weights"
   972	                            os.makedirs(clean_model_dir, exist_ok=True)
   973	                            
   974	                            save_file(model_state, f"{clean_model_dir}/model.safetensors")
   975	                            if ema_state is not None:
   976	                                save_file(ema_state, f"{clean_model_dir}/ema_model.safetensors")
   977	                        
   978	                        save_thread = threading.Thread(
   979	                            target=save_clean_weights, 
   980	                            args=(model_state_cpu, ema_state_cpu, ckpt_dir),
   981	                            daemon=False  # avoid thread killed mid-write on process exit
   982	                        )
   983	                        save_thread.start()
   984	                        
   985	                    accelerator.wait_for_everyone()
   986	                    torch.cuda.empty_cache()
   987	                if args.inloop_eval and global_step % args.inference_steps == 1 and global_step > 0:
   988	                    if accelerator.is_main_process:   
   989	                        model.eval()
   990	                        lq_dir   = Path(args.test_lq_dir)
   991	                        gt_dir   = Path(args.test_gt_dir)
   992	
   993	                        sr_dir   = Path(args.output_dir, "sr", f"{global_step:08d}")
   994	                        sr_dir.mkdir(parents=True, exist_ok=True)
   995	
   996	
   997	                        lpips_sum, musiq_sum, n_img = 0.0, 0.0, 0
   998	
   999	                        with torch.no_grad():
  1000	                            for lq_path in sorted(lq_dir.glob("*.png")):
  1001	                                name = lq_path.stem
  1002	                                gt_path = gt_dir / f"{name}.png"
  1003	                                if not gt_path.exists():
  1004	                                    continue
  1005	
  1006	                                # lq_img = Image.open(lq_path).convert("RGB")
  1007	                                with Image.open(lq_path) as img:
  1008	                                    lq_img = img.convert("RGB")
  1009	                                if hasattr(args, 'test_upscale') and args.test_upscale > 1:
  1010	                                    w, h = lq_img.size
  1011	                                    lq_img = lq_img.resize((w * args.test_upscale, h * args.test_upscale), Image.LANCZOS)
  1012	
  1013	                                lq = to_tensor(lq_img).unsqueeze(0).to(accelerator.device)  # 0-1
  1014	                                lq = lq * 2.0 - 1.0                                                         # -1-1
  1015	
  1016	
  1017	                                with Image.open(gt_path) as img:
  1018	                                    rgb_img = img.convert("RGB")
  1019	                                    gt_01 = to_tensor(rgb_img).unsqueeze(0).to(accelerator.device)
  1020	                                # gt_m11 = gt_01 * 2.0 - 1.0                                                             # -1-1

exec
/bin/bash -lc "nl -ba train_vosr_distill.py | sed -n '500,810p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc "nl -ba train_vosr_distill.py | sed -n '1,230p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	import os
     2	import yaml
     3	import copy, glob
     4	import logging
     5	from collections import OrderedDict
     6	from tqdm import tqdm
     7	from models.lightningdit import LightningDiT
     8	from pathlib import Path
     9	from vosr import VOSR, sample_n_loops
    10	from datasets import load_dataset
    11	from dataloaders.realsr_dataset import TxtPairDataset
    12	import gc
    13	
    14	
    15	import torch, timm
    16	from torch.utils.data import DataLoader
    17	from torchvision.utils import make_grid, save_image
    18	from accelerate import Accelerator
    19	from accelerate.logging import get_logger
    20	from accelerate.utils import DistributedType, ProjectConfiguration, set_seed, DistributedDataParallelKwargs
    21	from safetensors.torch import save_file
    22	from diffusers.optimization import get_scheduler
    23	from diffusers.utils import check_min_version, make_image_grid
    24	my_torch_cache_root = 'preset/ckpts/torch_cache'
    25	os.makedirs(my_torch_cache_root, exist_ok=True)
    26	torch.hub.set_dir(my_torch_cache_root)
    27	import torchvision
    28	from torchvision import transforms
    29	from torchvision.transforms import Normalize
    30	from PIL import Image
    31	import math, json, time
    32	from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
    33	import pyiqa
    34	import os, random
    35	import numpy as np
    36	from dataloaders.realesrgan_gpu import RealESRGAN_degradation
    37	
    38	import os
    39	import logging
    40	
    41	
    42	torch.set_float32_matmul_precision("high")  # PyTorch 2.x
    43	torch.backends.cuda.matmul.allow_tf32 = True
    44	torch.backends.cudnn.allow_tf32 = True
    45	torch.backends.cudnn.benchmark = True
    46	torch.backends.cudnn.deterministic = False
    47	
    48	if hasattr(torch, '_C') and hasattr(torch._C, '_cuda_setDeviceAllocator'):
    49	    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    50	
    51	def load_model_weights_with_interpolation(accelerator, target_model, state_dict, model_name="model"):
    52	    target_model_state = target_model.state_dict()
    53	    new_state_dict = {}
    54	    
    55	    for k, v in state_dict.items():
    56	        if k in target_model_state:
    57	            if "pos_embed" in k and v.shape != target_model_state[k].shape:
    58	                if accelerator.is_main_process:
    59	                    print(f"[{model_name}] Resizing {k} from {v.shape} to {target_model_state[k].shape}")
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
   176	
   177	
   178	logger = get_logger(__name__)
   179	
   180	
   181	def normalize_report_to(report_to):
   182	    if report_to is None:
   183	        return None
   184	    if isinstance(report_to, str):
   185	        value = report_to.strip()
   186	        if value.lower() in {"", "none", "null", "false", "off", "no"}:
   187	            return None
   188	        return value
   189	    return report_to
   190	
   191	
   192	def report_to_wandb(report_to):
   193	    if report_to is None:
   194	        return False
   195	    if isinstance(report_to, str):
   196	        return report_to.lower() in {"wandb", "all"}
   197	    return any(str(item).lower() in {"wandb", "all"} for item in report_to)
   198	
   199	def filter_collate_fn(batch):
   200	    """
   201	    Collate that keeps only Tensor (and numeric) fields and drops strings.
   202	    Prevents metadata like 'base_name' from breaking accelerate.
   203	    """
   204	    if not batch:
   205	        return {}
   206	        
   207	    filtered_batch = []
   208	    for item in batch:
   209	        clean_item = {}
   210	        for k, v in item.items():
   211	            if isinstance(v, (torch.Tensor, int, float, np.ndarray)):
   212	                clean_item[k] = v
   213	        filtered_batch.append(clean_item)
   214	    
   215	    return torch.utils.data.default_collate(filtered_batch)
   216	
   217	def requires_grad(model, flag=True):
   218	    """
   219	    Set requires_grad flag for all parameters in a model.
   220	    """
   221	    for p in model.parameters():
   222	        p.requires_grad = flag
   223	
   224	class SafeFileHandler(logging.FileHandler):
   225	    """FileHandler that silently ignores flush errors on filesystems that don't support it."""
   226	    def flush(self):
   227	        try:
   228	            super().flush()
   229	        except OSError:
   230	            pass

 succeeded in 0ms:
   500	    # If passed along, set the training seed now.
   501	    
   502	    
   503	    if accelerator.is_main_process:
   504	        if args.output_dir is not None:
   505	            os.makedirs(args.output_dir, exist_ok=True)
   506	    
   507	    base_channel = 4 if args.ae_type == 'sd2' else 16
   508	
   509	    # Teacher: multi-step flow matching, same architecture as student, no auxiliary_time_cond
   510	    model_tea = None if args.loss_set == 'A' else LightningDiT(
   511	        input_size=args.resolution // 8,
   512	        patch_size=args.patch_size,
   513	        in_channels=2*base_channel,
   514	        out_channels=base_channel,
   515	        hidden_size=args.dim,
   516	        depth=args.depth,
   517	        num_heads=args.num_heads,
   518	        mlp_ratio=args.mlp_ratio,
   519	        z_dims=args.enc_dim,
   520	        encdim_ratio=args.encdim_ratio,
   521	        auxiliary_time_cond=False,
   522	        use_qknorm=args.use_qknorm,
   523	        use_swiglu=args.use_swiglu,
   524	        use_rope=args.use_rope,
   525	        use_rmsnorm=args.use_rmsnorm,
   526	        wo_shift=args.wo_shift,
   527	        num_fused_layers=len(args.layer_dinov2b_list), 
   528	    )
   529	
   530	    tea_ckpt_path = getattr(args, 'teacher_ckpt', None)
   531	    if tea_ckpt_path is not None and model_tea is not None:
   532	        from safetensors.torch import load_file as _load_file
   533	        if tea_ckpt_path.endswith(".safetensors"):
   534	            tea_state_dict = _load_file(tea_ckpt_path)
   535	        else:
   536	            tea_state_dict = torch.load(tea_ckpt_path, map_location="cpu")
   537	        load_model_weights_with_interpolation(accelerator, model_tea, tea_state_dict, model_name="Teacher Model")
   538	        if accelerator.is_main_process:
   539	            print(f'=======> Loaded teacher weights from {tea_ckpt_path}')
   540	    
   541	    if model_tea is not None:
   542	        model_tea = model_tea.to(accelerator.device)
   543	        model_tea.eval()
   544	        requires_grad(model_tea, False)
   545	
   546	    if accelerator.is_main_process and model_tea is not None:
   547	        tea_total_params = sum(p.numel() for p in model_tea.parameters())
   548	        logger.info(f"===========> Teacher parameters: {tea_total_params} ({tea_total_params / 1e9:.3f} B)")
   549	
   550	    # Student: with auxiliary_time_cond
   551	    model = LightningDiT(
   552	        input_size=args.resolution // 8,
   553	        patch_size=args.patch_size,
   554	        in_channels=2*base_channel,
   555	        out_channels=base_channel,
   556	        hidden_size=args.dim,
   557	        depth=args.depth,
   558	        num_heads=args.num_heads,
   559	        mlp_ratio=args.mlp_ratio,
   560	        z_dims=args.enc_dim,
   561	        encdim_ratio=args.encdim_ratio,
   562	        auxiliary_time_cond=True,
   563	        use_qknorm=args.use_qknorm,
   564	        use_swiglu=args.use_swiglu,
   565	        use_rope=args.use_rope,
   566	        use_rmsnorm=args.use_rmsnorm,
   567	        wo_shift=args.wo_shift,
   568	        num_fused_layers=len(args.layer_dinov2b_list), 
   569	        loop_fuse=args.loop,
   570	        loop_state_norm=args.loop_state_norm,
   571	    )
   572	
   573	    # Sets A/C: frozen light decoder (as in inference_vosr_onestep.py) and LPIPS-VGG loss.
   574	    # Built before set_seed, so their init-time RNG draws do not affect data/noise pairing.
   575	    decode_fn = lpips_loss_fn = None
   576	    if args.loss_set in ('A', 'C'):
   577	        assert args.ae_type == 'sd2', "loss sets A/C use the SD2 light decoder"
   578	        from models.light_decoder import LightDecoder
   579	        lw_ckpt = torch.load(getattr(args, 'lwdecoder_path', 'preset/ckpts/sd21_lwdecoder.pth'), map_location="cpu")
   580	        dec_config = lw_ckpt["config"]
   581	        light_decoder = LightDecoder(
   582	            in_channels=dec_config["in_channels"],
   583	            out_channels=dec_config["out_channels"],
   584	            block_out_channels=tuple(dec_config["block_out_channels"]),
   585	            layers_per_block=dec_config["layers_per_block"],
   586	        )
   587	        light_decoder.load_state_dict(lw_ckpt["model_state_dict"])
   588	        light_decoder = light_decoder.to(accelerator.device).eval()
   589	        requires_grad(light_decoder, False)
   590	        ae_scaling_factor = model_ae.config.scaling_factor
   591	        decode_fn = lambda zl: light_decoder(zl / ae_scaling_factor)  # same as tiled_vae.decode_latent, without clamp
   592	        lpips_loss_fn = pyiqa.create_metric('lpips-vgg', device=accelerator.device, as_loss=True)
   593	        lpips_loss_fn.eval()
   594	        requires_grad(lpips_loss_fn, False)
   595	
   596	    total_params = sum(p.numel() for p in model.parameters())
   597	    total_params_in_billion = total_params / 1e9
   598	    if accelerator.is_main_process:
   599	        logger.info(f"===========> Student parameters: {total_params} ({total_params_in_billion:.3f} B)")
   600	
   601	    model.train()
   602	
   603	    def unwrap_model(model):
   604	        model = accelerator.unwrap_model(model)
   605	        return model
   606	
   607	    # Optimizer creation
   608	    params_to_optimize = optimizer_params(model, args.learning_rate, args.loop_fuse_lr_mult)
   609	
   610	    if args.use_8bit_adam:
   611	        try:
   612	            import bitsandbytes as bnb
   613	        except ImportError:
   614	            raise ImportError(
   615	                "To use 8-bit Adam, please install the bitsandbytes library: `pip install bitsandbytes`."
   616	            )
   617	
   618	        optimizer_class = bnb.optim.AdamW8bit
   619	    else:
   620	        optimizer_class = torch.optim.AdamW
   621	
   622	    optimizer = optimizer_class(
   623	            params_to_optimize,
   624	            lr=args.learning_rate,
   625	            betas=(args.adam_beta1, args.adam_beta2),
   626	            weight_decay=args.adam_weight_decay,
   627	            eps=args.adam_epsilon,
   628	        )
   629	
   630	    lr_scheduler = get_scheduler(
   631	        args.lr_scheduler,
   632	        optimizer=optimizer,
   633	        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
   634	        num_training_steps=args.max_train_steps * accelerator.num_processes,
   635	        num_cycles=args.lr_num_cycles,
   636	        # power=args.lr_power,
   637	    )
   638	
   639	    weight_dtype = torch.float32
   640	    if accelerator.mixed_precision == "fp16":
   641	        weight_dtype = torch.float16
   642	    elif accelerator.mixed_precision == "bf16":
   643	        weight_dtype = torch.bfloat16
   644	
   645	    degradation = RealESRGAN_degradation('params_realsr.yml', device=accelerator.device)
   646	    
   647	
   648	    global_step = 0
   649	
   650	    resume_path, current_step = find_latest_checkpoint(args)
   651	    
   652	    if args.seed is not None:
   653	        seed_to_use = args.seed + current_step
   654	        set_seed(seed_to_use)
   655	        if accelerator.is_main_process:
   656	            logger.info(f"Seed set to {seed_to_use} (Base {args.seed} + Step {current_step})")
   657	    
   658	    local_batch_size = int(args.train_batch_size // accelerator.num_processes)
   659	    
   660	    if accelerator.is_main_process:
   661	        logger.info(f"===========> Batch Size Debug Info (DDP):")
   662	        logger.info(f"  args.train_batch_size (global) = {args.train_batch_size}")
   663	        logger.info(f"  accelerator.num_processes (total GPUs) = {accelerator.num_processes}")
   664	        logger.info(f"  local_batch_size (per GPU) = {local_batch_size}")
   665	        logger.info(f"  gradient_accumulation_steps = {args.gradient_accumulation_steps}")
   666	        logger.info(f"  Effective batch size per GPU = {local_batch_size * args.gradient_accumulation_steps}")
   667	        logger.info(f"  Total effective batch size = {local_batch_size * accelerator.num_processes * args.gradient_accumulation_steps}")
   668	        logger.info(f"  Expected total batch size = {args.train_batch_size * args.gradient_accumulation_steps}")
   669	        if local_batch_size * accelerator.num_processes * args.gradient_accumulation_steps != args.train_batch_size * args.gradient_accumulation_steps:
   670	            logger.warning(f"  ⚠️ WARNING: Batch size mismatch! This may cause training issues.")
   671	    
   672	    num_workers = args.dataloader_num_workers
   673	    prefetch_factor = 4 if args.dataloader_num_workers > 0 else None
   674	    
   675	    # Create dataset
   676	    if args.dataset_type == 'txt':
   677	        train_dataset = TxtPairDataset(split='train', args=args)
   678	        train_dataloader = DataLoader(
   679	            train_dataset,
   680	            batch_size=local_batch_size,
   681	            shuffle=True,
   682	            num_workers=num_workers,
   683	            pin_memory=True,
   684	            drop_last=True,
   685	            persistent_workers=True if num_workers > 0 else False,
   686	            prefetch_factor=prefetch_factor
   687	        )
   688	    elif args.dataset_type == 'webdataset':
   689	        from dataloaders.realsr_dataset import build_webdataset_pipeline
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
   731	        ema.eval()
   732	        accelerator.register_for_checkpointing(ema)
   733	
   734	    model, model_ae, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
   735	        model, model_ae, optimizer, train_dataloader, lr_scheduler
   736	    )
   737	
   738	    
   739	    
   740	    if resume_path:
   741	        global_step = current_step
   742	        if accelerator.is_main_process:
   743	            logger.info(f"Loading state from {resume_path}")
   744	        accelerator.load_state(resume_path)
   745	        if accelerator.is_main_process:
   746	            # Resume restarts the shuffled DataLoader / worker crop streams: the run is no longer
   747	            # sample-paired with its partner from this step on. Record it for the analysis.
   748	            with open(os.path.join(args.output_dir, "resume_events.jsonl"), "a") as f:
   749	                f.write(json.dumps(resume_event(current_step, resume_path, accelerator.num_processes, local_batch_size, args)) + "\n")
   750	            logger.warning(f"RESUMED at step {current_step}: data order/crops restart, so loop/control pairing is lost "
   751	                           f"from here (logged to resume_events.jsonl)")
   752	    elif args.pretrained_ckpt:
   753	        pretrained_path = args.pretrained_ckpt
   754	        if accelerator.is_main_process:
   755	            print(f'=======> Loading pretrained weights from {pretrained_path}')
   756	        
   757	        from safetensors.torch import load_file
   758	
   759	        if pretrained_path.endswith(".safetensors"):
   760	            state_dict = load_file(pretrained_path)
   761	        else:
   762	            state_dict = torch.load(pretrained_path, map_location="cpu")
   763	
   764	        unwrapped_model = accelerator.unwrap_model(model)
   765	        load_msg, skipped_keys = load_model_weights_with_interpolation(accelerator, unwrapped_model, state_dict, model_name="Main Model")
   766	        if args.strict_init:  # off by default: upstream configs load ms weights into the student (r_embedder missing)
   767	            check_strict_init(load_msg.missing_keys, load_msg.unexpected_keys, skipped_keys, args.loop)
   768	
   769	        if args.use_ema:
   770	            if accelerator.is_main_process:
   771	                print("=======> Re-initializing EMA from loaded model weights")
   772	            ema.load_state_dict(unwrapped_model.state_dict())
   773	
   774	        global_step = 0
   775	        if accelerator.is_main_process:
   776	            print("=======> Optimizer and Scheduler reset. Global step set to 0.")
   777	    else:
   778	        global_step = 0
   779	        
   780	    if accelerator.is_main_process and args.report_to is not None:
   781	        tracker_config = vars(copy.deepcopy(args))
   782	        
   783	        for key, value in tracker_config.items():
   784	            if isinstance(value, list):
   785	                tracker_config[key] = str(value)
   786	
   787	        init_kwargs = {}
   788	        if report_to_wandb(args.report_to):
   789	            wandb_id_file = os.path.join(args.output_dir, "wandb_id.txt")
   790	            wandb_id = None
   791	
   792	            if os.path.exists(wandb_id_file):
   793	                with open(wandb_id_file, 'r') as f:
   794	                    wandb_id = f.read().strip()
   795	                print(f"=======> Resuming WandB run with ID: {wandb_id}")
   796	
   797	            if wandb_id is None or wandb_id == "":
   798	                import uuid
   799	                wandb_id = uuid.uuid4().hex
   800	                os.makedirs(args.output_dir, exist_ok=True)
   801	                with open(wandb_id_file, 'w') as f:
   802	                    f.write(wandb_id)
   803	                print(f"=======> Created new WandB run with ID: {wandb_id}")
   804	
   805	            init_kwargs["wandb"] = {
   806	                "name": f"{args.exp_name}",
   807	                "dir": args.output_dir,
   808	                "id": wandb_id,
   809	                "resume": "allow"
   810	            }

exec
/bin/bash -lc "nl -ba train_vosr_distill.py | sed -n '525,675p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
   525	        use_rmsnorm=args.use_rmsnorm,
   526	        wo_shift=args.wo_shift,
   527	        num_fused_layers=len(args.layer_dinov2b_list), 
   528	    )
   529	
   530	    tea_ckpt_path = getattr(args, 'teacher_ckpt', None)
   531	    if tea_ckpt_path is not None and model_tea is not None:
   532	        from safetensors.torch import load_file as _load_file
   533	        if tea_ckpt_path.endswith(".safetensors"):
   534	            tea_state_dict = _load_file(tea_ckpt_path)
   535	        else:
   536	            tea_state_dict = torch.load(tea_ckpt_path, map_location="cpu")
   537	        load_model_weights_with_interpolation(accelerator, model_tea, tea_state_dict, model_name="Teacher Model")
   538	        if accelerator.is_main_process:
   539	            print(f'=======> Loaded teacher weights from {tea_ckpt_path}')
   540	    
   541	    if model_tea is not None:
   542	        model_tea = model_tea.to(accelerator.device)
   543	        model_tea.eval()
   544	        requires_grad(model_tea, False)
   545	
   546	    if accelerator.is_main_process and model_tea is not None:
   547	        tea_total_params = sum(p.numel() for p in model_tea.parameters())
   548	        logger.info(f"===========> Teacher parameters: {tea_total_params} ({tea_total_params / 1e9:.3f} B)")
   549	
   550	    # Student: with auxiliary_time_cond
   551	    model = LightningDiT(
   552	        input_size=args.resolution // 8,
   553	        patch_size=args.patch_size,
   554	        in_channels=2*base_channel,
   555	        out_channels=base_channel,
   556	        hidden_size=args.dim,
   557	        depth=args.depth,
   558	        num_heads=args.num_heads,
   559	        mlp_ratio=args.mlp_ratio,
   560	        z_dims=args.enc_dim,
   561	        encdim_ratio=args.encdim_ratio,
   562	        auxiliary_time_cond=True,
   563	        use_qknorm=args.use_qknorm,
   564	        use_swiglu=args.use_swiglu,
   565	        use_rope=args.use_rope,
   566	        use_rmsnorm=args.use_rmsnorm,
   567	        wo_shift=args.wo_shift,
   568	        num_fused_layers=len(args.layer_dinov2b_list), 
   569	        loop_fuse=args.loop,
   570	        loop_state_norm=args.loop_state_norm,
   571	    )
   572	
   573	    # Sets A/C: frozen light decoder (as in inference_vosr_onestep.py) and LPIPS-VGG loss.
   574	    # Built before set_seed, so their init-time RNG draws do not affect data/noise pairing.
   575	    decode_fn = lpips_loss_fn = None
   576	    if args.loss_set in ('A', 'C'):
   577	        assert args.ae_type == 'sd2', "loss sets A/C use the SD2 light decoder"
   578	        from models.light_decoder import LightDecoder
   579	        lw_ckpt = torch.load(getattr(args, 'lwdecoder_path', 'preset/ckpts/sd21_lwdecoder.pth'), map_location="cpu")
   580	        dec_config = lw_ckpt["config"]
   581	        light_decoder = LightDecoder(
   582	            in_channels=dec_config["in_channels"],
   583	            out_channels=dec_config["out_channels"],
   584	            block_out_channels=tuple(dec_config["block_out_channels"]),
   585	            layers_per_block=dec_config["layers_per_block"],
   586	        )
   587	        light_decoder.load_state_dict(lw_ckpt["model_state_dict"])
   588	        light_decoder = light_decoder.to(accelerator.device).eval()
   589	        requires_grad(light_decoder, False)
   590	        ae_scaling_factor = model_ae.config.scaling_factor
   591	        decode_fn = lambda zl: light_decoder(zl / ae_scaling_factor)  # same as tiled_vae.decode_latent, without clamp
   592	        lpips_loss_fn = pyiqa.create_metric('lpips-vgg', device=accelerator.device, as_loss=True)
   593	        lpips_loss_fn.eval()
   594	        requires_grad(lpips_loss_fn, False)
   595	
   596	    total_params = sum(p.numel() for p in model.parameters())
   597	    total_params_in_billion = total_params / 1e9
   598	    if accelerator.is_main_process:
   599	        logger.info(f"===========> Student parameters: {total_params} ({total_params_in_billion:.3f} B)")
   600	
   601	    model.train()
   602	
   603	    def unwrap_model(model):
   604	        model = accelerator.unwrap_model(model)
   605	        return model
   606	
   607	    # Optimizer creation
   608	    params_to_optimize = optimizer_params(model, args.learning_rate, args.loop_fuse_lr_mult)
   609	
   610	    if args.use_8bit_adam:
   611	        try:
   612	            import bitsandbytes as bnb
   613	        except ImportError:
   614	            raise ImportError(
   615	                "To use 8-bit Adam, please install the bitsandbytes library: `pip install bitsandbytes`."
   616	            )
   617	
   618	        optimizer_class = bnb.optim.AdamW8bit
   619	    else:
   620	        optimizer_class = torch.optim.AdamW
   621	
   622	    optimizer = optimizer_class(
   623	            params_to_optimize,
   624	            lr=args.learning_rate,
   625	            betas=(args.adam_beta1, args.adam_beta2),
   626	            weight_decay=args.adam_weight_decay,
   627	            eps=args.adam_epsilon,
   628	        )
   629	
   630	    lr_scheduler = get_scheduler(
   631	        args.lr_scheduler,
   632	        optimizer=optimizer,
   633	        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
   634	        num_training_steps=args.max_train_steps * accelerator.num_processes,
   635	        num_cycles=args.lr_num_cycles,
   636	        # power=args.lr_power,
   637	    )
   638	
   639	    weight_dtype = torch.float32
   640	    if accelerator.mixed_precision == "fp16":
   641	        weight_dtype = torch.float16
   642	    elif accelerator.mixed_precision == "bf16":
   643	        weight_dtype = torch.bfloat16
   644	
   645	    degradation = RealESRGAN_degradation('params_realsr.yml', device=accelerator.device)
   646	    
   647	
   648	    global_step = 0
   649	
   650	    resume_path, current_step = find_latest_checkpoint(args)
   651	    
   652	    if args.seed is not None:
   653	        seed_to_use = args.seed + current_step
   654	        set_seed(seed_to_use)
   655	        if accelerator.is_main_process:
   656	            logger.info(f"Seed set to {seed_to_use} (Base {args.seed} + Step {current_step})")
   657	    
   658	    local_batch_size = int(args.train_batch_size // accelerator.num_processes)
   659	    
   660	    if accelerator.is_main_process:
   661	        logger.info(f"===========> Batch Size Debug Info (DDP):")
   662	        logger.info(f"  args.train_batch_size (global) = {args.train_batch_size}")
   663	        logger.info(f"  accelerator.num_processes (total GPUs) = {accelerator.num_processes}")
   664	        logger.info(f"  local_batch_size (per GPU) = {local_batch_size}")
   665	        logger.info(f"  gradient_accumulation_steps = {args.gradient_accumulation_steps}")
   666	        logger.info(f"  Effective batch size per GPU = {local_batch_size * args.gradient_accumulation_steps}")
   667	        logger.info(f"  Total effective batch size = {local_batch_size * accelerator.num_processes * args.gradient_accumulation_steps}")
   668	        logger.info(f"  Expected total batch size = {args.train_batch_size * args.gradient_accumulation_steps}")
   669	        if local_batch_size * accelerator.num_processes * args.gradient_accumulation_steps != args.train_batch_size * args.gradient_accumulation_steps:
   670	            logger.warning(f"  ⚠️ WARNING: Batch size mismatch! This may cause training issues.")
   671	    
   672	    num_workers = args.dataloader_num_workers
   673	    prefetch_factor = 4 if args.dataloader_num_workers > 0 else None
   674	    
   675	    # Create dataset

exec
/bin/bash -lc "nl -ba tests/gpu_zero_fuse_equiv.py && nl -ba tests/test_looped.py | sed -n '1,220p' && nl -ba tests/test_looped.py | sed -n '220,530p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	"""GPU check (not collected by pytest): looped student with loop_fuse loaded from the released
     2	VOSR_0.5B_os checkpoint (loop_fuse stays zero) reproduces the un-looped model for n_loops in {1,2,4,8}.
     3	Run from the VOSR dir: python tests/gpu_zero_fuse_equiv.py"""
     4	import sys
     5	
     6	import torch
     7	import yaml
     8	from argparse import Namespace
     9	from safetensors.torch import load_file
    10	from models.lightningdit import LightningDiT
    11	
    12	args = Namespace(**yaml.safe_load(open('configs/looped/B_loop.yml')))
    13	sd = load_file(args.pretrained_ckpt)
    14	
    15	
    16	def build(loop_fuse):
    17	    m = LightningDiT(input_size=args.resolution // 8, patch_size=args.patch_size, in_channels=8, out_channels=4,
    18	                     hidden_size=args.dim, depth=args.depth, num_heads=args.num_heads, mlp_ratio=args.mlp_ratio,
    19	                     z_dims=args.enc_dim, encdim_ratio=args.encdim_ratio, auxiliary_time_cond=True,
    20	                     use_qknorm=args.use_qknorm, use_swiglu=args.use_swiglu, use_rope=args.use_rope,
    21	                     use_rmsnorm=args.use_rmsnorm, wo_shift=args.wo_shift,
    22	                     num_fused_layers=len(args.layer_dinov2b_list), loop_fuse=loop_fuse)
    23	    msg = m.load_state_dict(sd, strict=False)
    24	    print(f'loop_fuse={loop_fuse}: missing={msg.missing_keys} unexpected={msg.unexpected_keys}')
    25	    expected = ['loop_fuse.bias', 'loop_fuse.weight'] if loop_fuse else []
    26	    if sorted(msg.missing_keys) != expected or msg.unexpected_keys:
    27	        sys.exit(f'FAIL load keys: missing={msg.missing_keys} unexpected={msg.unexpected_keys}')
    28	    return m.cuda().eval()
    29	
    30	
    31	m0, m1 = build(False), build(True)
    32	g = torch.Generator(device='cuda').manual_seed(0)
    33	B = 2
    34	x = torch.randn(B, 8, 64, 64, device='cuda', generator=g)
    35	z = [torch.randn(B, 1024, 768, device='cuda', generator=g)]
    36	t = torch.ones(B, device='cuda')
    37	r = torch.zeros(B, device='cuda')
    38	failures = []
    39	with torch.no_grad():
    40	    for dtype_name, ctx in [('fp32', torch.autocast('cuda', enabled=False)),
    41	                            ('bf16-autocast', torch.autocast('cuda', dtype=torch.bfloat16))]:
    42	        with ctx:
    43	            ref = m0(x, t, r, z).float()
    44	            ref_flex = m0.forward_flexible(x, t, r, z).float()
    45	            for n in (1, 2, 4, 8):
    46	                d = (m1(x, t, r, z, n_loops=n).float() - ref).abs().max().item()
    47	                df = (m1.forward_flexible(x, t, r, z, n_loops=n).float() - ref_flex).abs().max().item()
    48	                print(f'{dtype_name} n_loops={n}: max|diff| forward={d:.3e} forward_flexible={df:.3e} (|ref| max {ref.abs().max().item():.3f})')
    49	                failures += [f'{dtype_name} n_loops={n} {name} max|diff|={v:.3e}' for name, v in (('forward', d), ('forward_flexible', df)) if v != 0]
    50	if failures:
    51	    sys.exit('FAIL zero-fuse equivalence (exact equality expected):\n' + '\n'.join(failures))
    52	print('PASS: zero-fuse equivalence exact for every n_loops, both forward paths, fp32 and bf16')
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
   171	    assert all(not h.requires_grad for h in passes["hidden"] + passes["outputs"])
   172	    assert out.requires_grad
   173	    torch.testing.assert_close(passes["outputs"][-1], out.detach())
   174	    with torch.no_grad():
   175	        for k in (1, 2):
   176	            torch.testing.assert_close(passes["outputs"][k - 1], m1(x, t, r, z, n_loops=k))
   177	
   178	
   179	def test_sample_onestep_explicit_noise_and_n_loops():
   180	    _, m1 = _models()
   181	    calls = []
   182	
   183	    class Rec(nn.Module):
   184	        def __init__(self, m):
   185	            super().__init__()
   186	            self.m = m
   187	
   188	        def forward(self, *a, **k):
   189	            calls.append(k.get("n_loops"))
   190	            return self.m(*a, **k)
   191	    vosr = _vosr()
   192	    lq = torch.randn(2, 4, 8, 8)
   193	    z = [torch.randn(2, 16, 32)]
   194	    noise = torch.randn(2, 4, 8, 8)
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
   321	def _ddp_worker(rank, world, port, find_unused, q):
   322	    import os
   323	    import torch.distributed as dist
   324	    from torch.nn.parallel import DistributedDataParallel as DDP
   325	    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
   326	    dist.init_process_group("gloo", rank=rank, world_size=world)
   327	    try:
   328	        torch.manual_seed(0)
   329	        m = DDP(LightningDiT(**KW, loop_fuse=True), find_unused_parameters=find_unused)
   330	        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
   331	        x, t, r, z = _inputs(seed=10 + rank)
   332	        for step in range(4):
   333	            n = sample_n_loops(42, step, 2)  # same on every rank
   334	            opt.zero_grad(set_to_none=True)
   335	            m(x, t, r, z, n_loops=n).square().mean().backward()
   336	            opt.step()
   337	        w = m.module.loop_fuse.weight.detach().clone()
   338	        dist.all_reduce(w)
   339	        q.put((rank, "ok", torch.allclose(w / world, m.module.loop_fuse.weight)))
   340	    except Exception as e:  # noqa
   341	        q.put((rank, "err", repr(e)[:200]))
   342	    finally:
   343	        dist.destroy_process_group()
   344	
   345	
   346	def test_ddp_unused_loop_fuse_with_find_unused_parameters():
   347	    import torch.multiprocessing as mp
   348	    seq = [sample_n_loops(42, s, 2) for s in range(4)]
   349	    assert 1 in seq and 2 in seq  # the run exercises both an unused and a used loop_fuse step
   350	    ctx = mp.get_context("spawn")
   351	    q = ctx.Queue()
   352	    procs = [ctx.Process(target=_ddp_worker, args=(r, 2, 29511, True, q)) for r in range(2)]
   353	    [p.start() for p in procs]
   354	    [p.join(120) for p in procs]
   355	    res = sorted(q.get(timeout=10) for _ in procs)
   356	    assert all(s == "ok" and same for _, s, same in res), res
   357	
   358	
   359	# ---------------- loop_state_norm / loop_fuse_lr_mult ----------------
   360	
   361	def _models_rms(seed=0):
   362	    m0, _ = _models(seed)
   363	    m_rms = LightningDiT(**KW, loop_fuse=True, loop_state_norm="rms")
   364	    m_rms.load_state_dict(m0.state_dict(), strict=False)
   365	    return m0, m_rms
   366	
   367	
   368	@pytest.mark.parametrize("flexible", [False, True])
   369	def test_rms_zero_fuse_equivalence(flexible):
   370	    m0, m_rms = _models_rms()
   371	    x, t, r, z = _inputs()
   372	    with torch.no_grad():
   373	        ref = (m0.forward_flexible if flexible else m0)(x, t, r, z)
   374	        f = m_rms.forward_flexible if flexible else m_rms
   375	        for n in (1, 2, 4):
   376	            assert torch.equal(f(x, t, r, z, n_loops=n), ref)
   377	
   378	
   379	def test_rms_changes_output_only_with_nonzero_fuse_and_two_or_more_loops():
   380	    _, m_none = _models()
   381	    _, m_rms = _models_rms()
   382	    for m in (m_none, m_rms):
   383	        torch.manual_seed(5)
   384	        nn.init.normal_(m.loop_fuse.weight, std=0.1)
   385	        nn.init.normal_(m.loop_fuse.bias, std=0.1)
   386	    x, t, r, z = _inputs()
   387	    with torch.no_grad():
   388	        assert torch.equal(m_rms(x, t, r, z, n_loops=1), m_none(x, t, r, z, n_loops=1))
   389	        for n in (2, 3):
   390	            assert (m_rms(x, t, r, z, n_loops=n) - m_none(x, t, r, z, n_loops=n)).abs().max() > 1e-4
   391	        # the fused input is the RMS-normalised state
   392	        _, p = m_rms(x, t, r, z, n_loops=2, return_passes=True)
   393	        h = p["hidden"][0]
   394	        hn = m_rms._loop_state(h)
   395	        torch.testing.assert_close(hn.pow(2).mean(-1), torch.ones_like(hn[..., 0]), rtol=1e-4, atol=1e-4)
   396	        assert torch.equal(m_none._loop_state(h), h)
   397	    with pytest.raises(AssertionError):
   398	        LightningDiT(**KW, loop_fuse=True, loop_state_norm="layer")
   399	
   400	
   401	def test_rms_gradient_only_last_pass():
   402	    _, m = _models_rms()
   403	    nn.init.normal_(m.loop_fuse.weight, std=0.1)
   404	    seen = _record_block_grad_mode(m)
   405	    x, t, r, z = _inputs()
   406	    m(x, t, r, z, n_loops=3).square().mean().backward()
   407	    assert seen == [False, False, True]
   408	    assert m.loop_fuse.weight.grad.abs().sum() > 0
   409	
   410	
   411	def test_optimizer_param_groups():
   412	    from train_vosr_distill import optimizer_params
   413	    _, m = _models()
   414	    # default: exactly model.parameters() -> one group, as upstream
   415	    opt = torch.optim.AdamW(optimizer_params(m, 2e-5, 1.0), lr=2e-5)
   416	    assert len(opt.param_groups) == 1 and len(opt.param_groups[0]["params"]) == len(list(m.parameters()))
   417	    opt = torch.optim.AdamW(optimizer_params(m, 2e-5, 0.1), lr=2e-5)
   418	    assert len(opt.param_groups) == 2
   419	    assert opt.param_groups[0]["lr"] == 2e-5 and opt.param_groups[1]["lr"] == pytest.approx(2e-6)
   420	    ids = {id(p) for p in opt.param_groups[1]["params"]}
   421	    assert ids == {id(m.loop_fuse.weight), id(m.loop_fuse.bias)}
   422	    assert len(opt.param_groups[0]["params"]) + 2 == len(list(m.parameters()))
   423	    # the scheduler scales each group from its own base lr
   424	    from diffusers.optimization import get_scheduler
   425	    sch = get_scheduler("constant_with_warmup", optimizer=opt, num_warmup_steps=0, num_training_steps=10)
   426	    sch.step()
   427	    assert sch.get_last_lr() == pytest.approx([2e-5, 2e-6])
   428	    m0, _ = _models()
   429	    with pytest.raises(AssertionError):
   430	        optimizer_params(m0, 2e-5, 0.1)
   431	
   432	
   433	# ---------------- review round 1: strict_init, resume guard/event, reduced step log ----------------
   434	
   435	def _train_mod():
   436	    import train_vosr_distill
   437	    return train_vosr_distill
   438	
   439	
   440	def test_strict_init_both_ways():
   441	    T = _train_mod()
   442	    rope = ["feat_rope.freqs_cos", "feat_rope.freqs_sin"]
   443	    fuse = ["loop_fuse.weight", "loop_fuse.bias"]
   444	    T.check_strict_init(rope + fuse, [], [], loop=True)          # looped: exactly loop_fuse.* missing
   445	    T.check_strict_init(rope, [], [], loop=False)                # control: nothing missing
   446	    rembed = ["r_embedder.mlp.0.weight", "r_embedder.mlp.0.bias", "r_embedder.mlp.2.weight", "r_embedder.mlp.2.bias"]
   447	    for missing, unexpected, skipped, loop in [
   448	            (rope, [], [], True),                    # looped but loop_fuse came from the checkpoint
   449	            (rope + fuse, [], [], False),            # control missing loop_fuse
   450	            (rope + rembed, [], [], False),          # upstream config: ms weights into the student
   451	            (rope + fuse + rembed, [], [], True),
   452	            (rope, ["x"], [], False), (rope, [], ["teacher_only.w"], False)]:
   453	        with pytest.raises(ValueError):
   454	            T.check_strict_init(missing, unexpected, skipped, loop)
   455	    # default (strict_init false) is upstream's permissive load: the check is not called at all
   456	    assert T.LOOPED_DEFAULTS["strict_init"] is False
   457	
   458	
   459	def test_strict_init_against_real_state_dicts():
   460	    T = _train_mod()
   461	    m0, _ = _models()
   462	    sd = m0.state_dict()
   463	    for loop in (False, True):
   464	        target = LightningDiT(**KW, loop_fuse=loop)
   465	        msg = target.load_state_dict({k: v for k, v in sd.items() if "rope" not in k}, strict=False)
   466	        T.check_strict_init(msg.missing_keys, msg.unexpected_keys, [], loop)
   467	
   468	
   469	def test_resume_guard():
   470	    T = _train_mod()
   471	    ns = SimpleNamespace
   472	    T.check_resume_ckpt(ns(strict_init=True, resume_ckpt=None))           # our configs: auto-resume
   473	    T.check_resume_ckpt(ns(strict_init=False, resume_ckpt="x/ckpt"))      # upstream behaviour untouched
   474	    T.check_resume_ckpt(ns(strict_init=False, resume_ckpt=""))
   475	    for v in ("", "/some/checkpoint-00002500"):
   476	        with pytest.raises(ValueError, match="rerun the identical command"):
   477	            T.check_resume_ckpt(ns(strict_init=True, resume_ckpt=v))
   478	
   479	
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
   511	
   512	        def reduce_mean(t):
   513	            t = t.clone()
   514	            dist.all_reduce(t)
   515	            return t / world
   516	        q.put((rank, T.step_log_terms(terms, reduce_mean)))
   517	    finally:
   518	        dist.destroy_process_group()
   519	
   520	
   521	def test_step_log_terms_reduced_across_ranks():
   522	    import torch.multiprocessing as mp
   523	    ctx = mp.get_context("spawn")
   524	    q = ctx.Queue()
   525	    procs = [ctx.Process(target=_reduce_worker, args=(r, 2, 29513, q)) for r in range(2)]
   526	    [p.start() for p in procs]
   527	    [p.join(180) for p in procs]
   528	    res = dict(q.get(timeout=10) for _ in procs)
   529	    # global mean of local means: ((0+1) + (1+1)) / 2 = 1.5 ; u: (0 + 10) / 2 = 5
   530	    assert res[0] == res[1] == {"loss": 1.5, "u": 5.0}

exec
/bin/bash -lc "nl -ba train_vosr_distill.py | sed -n '395,525p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
   395	def main(config_path, overrides=()):
   396	    
   397	    
   398	    # Load configuration
   399	    import os
   400	    from argparse import Namespace
   401	    config = load_config(config_path)
   402	    for kv in overrides:  # --set key=value (value parsed as YAML)
   403	        k, v = kv.split('=', 1)
   404	        config[k] = yaml.safe_load(v)
   405	    for k, v in LOOPED_DEFAULTS.items():
   406	        config.setdefault(k, v)
   407	    assert config['loss_set'] in ('A', 'B', 'C'), config['loss_set']
   408	    args = Namespace(**config)
   409	    check_resume_ckpt(args)
   410	    args.report_to = normalize_report_to(getattr(args, "report_to", None))
   411	
   412	
   413	
   414	    if args.train_dataset_config is not None:
   415	        txt_paths, probs = load_dataset_config(args.train_dataset_config)
   416	        args.train_dataset_txt_paths_list = txt_paths
   417	        args.train_dataset_prob_paths_list = probs
   418	
   419	    weak_cond_strength_aelq = f'{args.weak_cond_strength_aelq_list[0]}-{args.weak_cond_strength_aelq_list[1]}'
   420	    cfg_param = f's{args.cfg_scale}-r{args.cfg_ratio}-wc{weak_cond_strength_aelq}'
   421	
   422	    if args.time_dist[0] == 'uniform':
   423	        td = 'uni'
   424	    elif args.time_dist[0] == 'lognorm':
   425	        td = f'ln_{args.time_dist[1]}_{args.time_dist[2]}'
   426	
   427	    resume = '_resume' if args.resume_ckpt is not None else ''
   428	
   429	    downsample_scale = 8
   430	    channel = 4 if args.ae_type == 'sd2' else 16
   431	    args.exp_name = (
   432	        f'ldit_distill_bs{args.train_batch_size*args.gradient_accumulation_steps:03d}'
   433	        f'_{args.ae_type}f{downsample_scale}c{channel}'
   434	        f'_size{args.resolution}'
   435	        f'_ps{args.patch_size}_psr1'
   436	        f'_d{args.dim}'
   437	        f'_b{args.depth}'
   438	        f'_h{args.num_heads}'
   439	        f'_uw{args.u_weight}'
   440	        f'_cfg{cfg_param}'
   441	        f'_ts{args.t_start}e{args.t_end}'
   442	        f'_edr{args.encdim_ratio}'
   443	        f'_td{td}'
   444	        f'_type{args.dataset_type}'
   445	        f'_dist{args.distill_type}'
   446	        f"{resume}"
   447	        f"{args.suffix}"
   448	    )
   449	
   450	                    
   451	    print(f'===> expname is {args.exp_name}')
   452	
   453	    args.output_dir = os.path.join(args.output_dir, args.exp_name)
   454	    if args.step_log and not os.path.isabs(args.step_log):
   455	        args.step_log = os.path.join(args.output_dir, args.step_log)
   456	    
   457	    logging_out_dir = Path(args.output_dir, args.logging_dir)
   458	    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=str(args.logging_dir))
   459	
   460	    accelerator = Accelerator(
   461	            gradient_accumulation_steps=args.gradient_accumulation_steps,
   462	            mixed_precision=args.mixed_precision,
   463	            log_with=args.report_to,
   464	            project_config=accelerator_project_config,
   465	            # loop_fuse is unused on n_loops == 1 steps: let DDP tolerate it (same n_loops on every rank).
   466	            kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)] if args.loop else None,
   467	        )
   468	
   469	    print(f'===> choose {len(args.layer_dinov2b_list)} layer fea for CA.')
   470	    venc = load_dinov2(args, device=accelerator.device)
   471	    print('===> loading vision encoder')
   472	    checkpoint_dir = f"{args.output_dir}/checkpoints"  # Stores saved model checkpoints
   473	    if accelerator.is_main_process:
   474	        if args.output_dir is not None:
   475	            os.makedirs(args.output_dir, exist_ok=True)
   476	        
   477	        args_dict = vars(args)
   478	        # Save to a JSON file
   479	        json_dir = os.path.join(args.output_dir, "args.json")
   480	        with open(json_dir, 'w') as f:
   481	            json.dump(args_dict, f, indent=4)
   482	        # checkpoint_dir = f"{args.output_dir}/checkpoints"  # Stores saved model checkpoints
   483	        os.makedirs(checkpoint_dir, exist_ok=True)
   484	        logger = create_logger(args.output_dir)
   485	        logger.info(f"Experiment directory created at {args.output_dir}")
   486	
   487	        iqa_lpips = pyiqa.create_metric('lpips', device='cuda')
   488	        iqa_musiq = pyiqa.create_metric('musiq', device='cuda')
   489	            
   490	    if args.ae_type == "qwen":
   491	        from models.qwenimage_vae2d import AutoencoderKLQwenImage2D
   492	        model_ae = AutoencoderKLQwenImage2D.from_pretrained(args.ae_path)
   493	    elif args.ae_type == "sd2":
   494	        from diffusers import AutoencoderKL
   495	        model_ae = AutoencoderKL.from_pretrained(args.ae_path, subfolder="vae")
   496	
   497	    model_ae = model_ae.to(accelerator.device)
   498	    model_ae.eval()
   499	    
   500	    # If passed along, set the training seed now.
   501	    
   502	    
   503	    if accelerator.is_main_process:
   504	        if args.output_dir is not None:
   505	            os.makedirs(args.output_dir, exist_ok=True)
   506	    
   507	    base_channel = 4 if args.ae_type == 'sd2' else 16
   508	
   509	    # Teacher: multi-step flow matching, same architecture as student, no auxiliary_time_cond
   510	    model_tea = None if args.loss_set == 'A' else LightningDiT(
   511	        input_size=args.resolution // 8,
   512	        patch_size=args.patch_size,
   513	        in_channels=2*base_channel,
   514	        out_channels=base_channel,
   515	        hidden_size=args.dim,
   516	        depth=args.depth,
   517	        num_heads=args.num_heads,
   518	        mlp_ratio=args.mlp_ratio,
   519	        z_dims=args.enc_dim,
   520	        encdim_ratio=args.encdim_ratio,
   521	        auxiliary_time_cond=False,
   522	        use_qknorm=args.use_qknorm,
   523	        use_swiglu=args.use_swiglu,
   524	        use_rope=args.use_rope,
   525	        use_rmsnorm=args.use_rmsnorm,

exec
/bin/bash -lc 'for f in configs/looped/*.yml; do echo "$f"; nl -ba "$f" | rg '"'strict_init|step_log|save_full_state|resume_ckpt|loop:|loss_set|loop_max_depth|output_dir|exp_name|seed|gradient_accumulation_steps|train_batch_size'; done" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
configs/looped/A_c1.yml
    13	train_batch_size: 16   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 4/card x accumulation 2 = 32. One card: --set train_batch_size=4 gradient_accumulation_steps=8 (micro-batch 8 OOMs in the decoder+LPIPS backward)
    14	gradient_accumulation_steps: 2
    56	seed: 42
    94	resume_ckpt: ~
   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1
   110	loss_set: A
   111	loop: false
   112	loop_max_depth: 4
   115	step_log: step_log.jsonl
   116	save_full_state: true
   117	strict_init: true
configs/looped/A_loop.yml
     1	# Looped VOSR pilot, run A_loop: fine-tune VOSR_0.5B_os, loss set A, looped (n_loops ~ U{1..4} per step).
    13	train_batch_size: 16   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 4/card x accumulation 2 = 32. One card: --set train_batch_size=4 gradient_accumulation_steps=8 (micro-batch 8 OOMs in the decoder+LPIPS backward)
    14	gradient_accumulation_steps: 2
    56	seed: 42
    94	resume_ckpt: ~
   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop
   110	loss_set: A
   111	loop: true
   112	loop_max_depth: 4
   115	step_log: step_log.jsonl
   116	save_full_state: true
   117	strict_init: true
configs/looped/A_loop_rms.yml
    13	train_batch_size: 16   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 4/card x accumulation 2 = 32. One card: --set train_batch_size=4 gradient_accumulation_steps=8 (micro-batch 8 OOMs in the decoder+LPIPS backward)
    14	gradient_accumulation_steps: 2
    56	seed: 42
    94	resume_ckpt: ~
   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms
   110	loss_set: A
   111	loop: true
   112	loop_max_depth: 4
   116	step_log: step_log.jsonl
   117	save_full_state: true
   118	strict_init: true
configs/looped/B_c1.yml
    13	train_batch_size: 32   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 8/card, accumulation 1. One card: --set train_batch_size=8 gradient_accumulation_steps=4
    14	gradient_accumulation_steps: 1
    56	seed: 42
    94	resume_ckpt: ~
   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/B_c1
   110	loss_set: B
   111	loop: false
   112	loop_max_depth: 4
   115	step_log: step_log.jsonl
   116	save_full_state: true
   117	strict_init: true
configs/looped/B_loop.yml
     1	# Looped VOSR pilot, run B_loop: fine-tune VOSR_0.5B_os, loss set B, looped (n_loops ~ U{1..4} per step).
    13	train_batch_size: 32   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 8/card, accumulation 1. One card: --set train_batch_size=8 gradient_accumulation_steps=4
    14	gradient_accumulation_steps: 1
    56	seed: 42
    94	resume_ckpt: ~
   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/B_loop
   110	loss_set: B
   111	loop: true
   112	loop_max_depth: 4
   115	step_log: step_log.jsonl
   116	save_full_state: true
   117	strict_init: true
configs/looped/C_c1.yml
    13	train_batch_size: 8   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 2/card x accumulation 4 = 32. One card: --set train_batch_size=2 gradient_accumulation_steps=16 (micro-batch 2 peaks at 34.9 GB; 4 does not fit)
    14	gradient_accumulation_steps: 4
    56	seed: 42
    94	resume_ckpt: ~
   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/C_c1
   110	loss_set: C
   111	loop: false
   112	loop_max_depth: 4
   115	step_log: step_log.jsonl
   116	save_full_state: true
   117	strict_init: true
configs/looped/C_loop.yml
     1	# Looped VOSR pilot, run C_loop: fine-tune VOSR_0.5B_os, loss set C, looped (n_loops ~ U{1..4} per step).
    13	train_batch_size: 8   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 2/card x accumulation 4 = 32. One card: --set train_batch_size=2 gradient_accumulation_steps=16 (micro-batch 2 peaks at 34.9 GB; 4 does not fit)
    14	gradient_accumulation_steps: 4
    56	seed: 42
    94	resume_ckpt: ~
   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/C_loop
   110	loss_set: C
   111	loop: true
   112	loop_max_depth: 4
   115	step_log: step_log.jsonl
   116	save_full_state: true
   117	strict_init: true

codex
The fixes are wired into the live path, not merely covered by helper tests. One important detail checks out so far: the new reduction is guarded only by the shared `step_log` setting and `accelerator.sync_gradients`, while the log terms are appended unconditionally on every rank before backward. I’m now validating detachedness/key consistency and exercising the available CPU tests without writing caches.
exec
/bin/bash -lc "nl -ba models/lightningdit.py | sed -n '400,650p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc "nl -ba vosr.py | sed -n '1,335p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
   400	                     use_qknorm=use_qknorm, 
   401	                     use_swiglu=use_swiglu, 
   402	                     use_rmsnorm=use_rmsnorm,
   403	                     wo_shift=wo_shift,
   404	                     z_dims=z_dims,
   405	                     num_fused_layers=num_fused_layers,
   406	                     encdim_ratio=encdim_ratio,
   407	                     ) for _ in range(depth)
   408	        ])
   409	        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels, use_rmsnorm=use_rmsnorm)
   410	
   411	        self.z_dims = z_dims
   412	        if self.z_dims is not None:
   413	            self.num_fused_layers = num_fused_layers
   414	            # self.layer_weights = nn.Parameter(torch.zeros(num_fused_layers))
   415	            approx_gelu = lambda: nn.GELU(approximate="tanh")
   416	            self.layer_norm = nn.LayerNorm(self.z_dims)
   417	            self.mlp_ca = Mlp(
   418	                in_features=self.z_dims,
   419	                hidden_features=hidden_size * encdim_ratio,
   420	                out_features=hidden_size,
   421	                act_layer=approx_gelu,
   422	                drop=0
   423	            )
   424	            
   425	        self.auxiliary_time_cond = auxiliary_time_cond
   426	        if auxiliary_time_cond:
   427	            self.r_embedder = TimestepEmbedder(hidden_size)
   428	        else:
   429	            self.r_embedder = None
   430	
   431	        # Looping: zero-initialised Linear(D, D) that feeds the previous pass's final hidden
   432	        # state back into the anchor tokens. Absent by default (exactly upstream).
   433	        self.loop_fuse = nn.Linear(hidden_size, hidden_size) if loop_fuse else None
   434	        # 'rms': fed-back state is RMS-normalised per token (no parameters) before loop_fuse.
   435	        assert loop_state_norm in ('none', 'rms'), loop_state_norm
   436	        self.loop_state_norm = loop_state_norm
   437	
   438	        self.initialize_weights()
   439	        if self.loop_fuse is not None:
   440	            nn.init.zeros_(self.loop_fuse.weight)
   441	            nn.init.zeros_(self.loop_fuse.bias)
   442	
   443	    def initialize_weights(self):
   444	        # Initialize transformer layers:
   445	        def _basic_init(module):
   446	            if isinstance(module, nn.Linear):
   447	                torch.nn.init.xavier_uniform_(module.weight)
   448	                if module.bias is not None:
   449	                    nn.init.constant_(module.bias, 0)
   450	        self.apply(_basic_init)
   451	
   452	        # Initialize (and freeze) pos_embed by sin-cos embedding:
   453	        # pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
   454	        # self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
   455	
   456	        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
   457	        w = self.x_embedder.proj.weight.data
   458	        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
   459	        nn.init.constant_(self.x_embedder.proj.bias, 0)
   460	
   461	        # Initialize label embedding table:
   462	        # nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)
   463	
   464	        # Initialize timestep embedding MLP:
   465	        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
   466	        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
   467	        if self.auxiliary_time_cond:
   468	            nn.init.normal_(self.r_embedder.mlp[0].weight, std=0.02)
   469	            nn.init.normal_(self.r_embedder.mlp[2].weight, std=0.02)
   470	
   471	
   472	        nn.init.normal_(self.t_block[1].weight, std=0.02)
   473	
   474	        # Zero-out output layers:
   475	        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
   476	        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
   477	        nn.init.constant_(self.final_layer.linear.weight, 0)
   478	        nn.init.constant_(self.final_layer.linear.bias, 0)
   479	
   480	    def unpatchify(self, x):
   481	        """
   482	        x: (N, T, patch_size**2 * C)
   483	        imgs: (N, H, W, C)
   484	        """
   485	        c = self.out_channels
   486	        p = self.x_embedder.patch_size[0]
   487	        h = w = int(x.shape[1] ** 0.5)
   488	        assert h * w == x.shape[1]
   489	
   490	        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
   491	        x = torch.einsum('nhwpqc->nchpwq', x)
   492	        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
   493	        return imgs
   494	
   495	    def enable_fused_attn(self):
   496	        for block in self.blocks:
   497	            block.attn.fused_attn = True
   498	            block.cross_attn.fused_attn = True
   499	            
   500	    
   501	    def disable_fused_attn(self):
   502	        for block in self.blocks:
   503	            block.attn.fused_attn = False
   504	            block.cross_attn.fused_attn = False
   505	
   506	    def forward(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
   507	        """
   508	        Forward pass of LightningDiT.
   509	        x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
   510	        t: (N,) tensor of diffusion timesteps
   511	        r: (N,) tensor of auxiliary timesteps (shortcut endpoint)
   512	        """
   513	
   514	        x = self.x_embedder(x)
   515	        t_raw = t                                                        # (N,) save raw timestep
   516	        t = self.t_embedder(t)                                          # (N, D)
   517	        r = self.r_embedder(r)*(t_raw-r).unsqueeze(-1) if self.r_embedder is not None else 0    # (N, D)
   518	        c = t + r                                                        # (N, D)
   519	
   520	        c0 = self.t_block(c)
   521	
   522	        if self.z_dims is not None:
   523	            z = z[0]
   524	            z = self.layer_norm(z)  
   525	            z = self.mlp_ca(z)  
   526	
   527	        return self._loop_blocks_and_head(x, c0, c, z, self.feat_rope, n_loops, return_passes)
   528	
   529	    def _loop_state(self, h, eps=1e-6):
   530	        if self.loop_state_norm == 'rms':
   531	            hf = h.float()
   532	            return (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(h.dtype)
   533	        return h
   534	
   535	    def _loop_blocks_and_head(self, x0, c0, c, z, feat_rope, n_loops=1, return_passes=False):
   536	        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
   537	        anchor tokens x0 (pass k>1 input: x0 + loop_fuse(h_{k-1})); head on the last pass.
   538	        Only the last pass carries gradient; an enclosing no_grad is respected."""
   539	        n_loops = int(n_loops)
   540	        if n_loops < 1:
   541	            raise ValueError(f"n_loops must be >= 1, got {n_loops}")
   542	        if n_loops > 1 and self.loop_fuse is None:
   543	            raise ValueError("n_loops > 1 requires a model built with loop_fuse=True")
   544	        use_checkpoint = self.use_checkpoint
   545	        grad_enabled = torch.is_grad_enabled()
   546	        hidden, outputs = [], []
   547	        h = None
   548	        for k in range(n_loops):
   549	            last = (k == n_loops - 1)
   550	            # Non-last passes see detached inputs: numerically identical, and they then hit the same
   551	            # torch.compile graphs as other no-grad calls (requires_grad is part of the guards).
   552	            xa, ca, za = (x0, c0, z) if last else (x0.detach(), c0.detach(), _detach(z))
   553	            with torch.set_grad_enabled(grad_enabled and last):
   554	                x = xa if h is None else xa + self.loop_fuse(self._loop_state(h))
   555	                for block in self.blocks:
   556	                    if use_checkpoint:
   557	                        x = checkpoint(block, x, ca, za, feat_rope, use_reentrant=True)
   558	                    else:
   559	                        x = block(x, ca, za, feat_rope)
   560	                h = x
   561	                if last:
   562	                    x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
   563	                    out = self.unpatchify(x)                  # (N, out_channels, H, W)
   564	                if return_passes:
   565	                    hidden.append(h.detach())
   566	                    if last:
   567	                        outputs.append(out.detach())
   568	                    else:
   569	                        with torch.no_grad():
   570	                            outputs.append(self.unpatchify(self.final_layer(h, c.detach())).detach())
   571	        if return_passes:
   572	            return out, {"hidden": hidden, "outputs": outputs}
   573	        return out
   574	    
   575	    def _get_dynamic_rope(self, hw_seq_len, device, dtype):
   576	        """
   577	        Dynamically generate RoPE for variable-size inputs.
   578	
   579	        Args:
   580	            hw_seq_len: patch grid side length (H // patch_size)
   581	            device: target device
   582	            dtype: target dtype
   583	        Returns:
   584	            A temporary RoPE forward callable.
   585	        """
   586	        if not self.use_rope:
   587	            return None
   588	
   589	        half_head_dim = self.hidden_size // self.num_heads // 2
   590	        pt_seq_len = self.x_embedder.img_size[0] // self.patch_size
   591	
   592	        from einops import repeat
   593	        theta = 10000
   594	        freqs = 1. / (theta ** (torch.arange(0, half_head_dim, 2, device=device)[:(half_head_dim // 2)].float() / half_head_dim))
   595	
   596	        t = torch.arange(hw_seq_len, device=device).float() / hw_seq_len * pt_seq_len
   597	
   598	        freqs = torch.einsum('..., f -> ... f', t, freqs)
   599	        freqs = repeat(freqs, '... n -> ... (n r)', r=2)
   600	
   601	        from .pos_embed import broadcat
   602	        freqs = broadcat((freqs[:, None, :], freqs[None, :, :]), dim=-1)
   603	
   604	        freqs_cos = freqs.cos().view(-1, freqs.shape[-1]).to(dtype)
   605	        freqs_sin = freqs.sin().view(-1, freqs.shape[-1]).to(dtype)
   606	
   607	        def dynamic_rope_fn(t_input):
   608	            from .pos_embed import rotate_half
   609	            return t_input * freqs_cos + rotate_half(t_input) * freqs_sin
   610	
   611	        return dynamic_rope_fn
   612	
   613	    def forward_flexible(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
   614	        """
   615	        Forward pass that supports variable input sizes.
   616	        Unlike the standard forward, this dynamically generates RoPE
   617	        to accommodate the current input resolution.
   618	        """
   619	        N, C, H, W = x.shape
   620	        assert H == W, "forward_flexible currently only supports square inputs"
   621	
   622	        current_hw_seq_len = H // self.patch_size
   623	
   624	        x = self.x_embedder(x)   # (N, T, D)
   625	        t_raw = t   
   626	        t = self.t_embedder(t)                                          # (N, D)
   627	        r = self.r_embedder(r)*(t_raw-r).unsqueeze(-1) if self.r_embedder is not None else 0    # (N, D)
   628	        c = t + r                                                        # (N, D)
   629	
   630	        c0 = self.t_block(c)
   631	
   632	        if self.z_dims is not None and z is not None:
   633	            z = z[0]
   634	            z = self.layer_norm(z)  
   635	            z = self.mlp_ca(z)
   636	
   637	        if self.use_rope:
   638	            train_hw_seq_len = self.x_embedder.img_size[0] // self.patch_size
   639	            if current_hw_seq_len != train_hw_seq_len:
   640	                feat_rope = self._get_dynamic_rope(current_hw_seq_len, x.device, x.dtype)
   641	            else:
   642	                feat_rope = self.feat_rope
   643	        else:
   644	            feat_rope = None
   645	
   646	        return self._loop_blocks_and_head(x, c0, c, z, feat_rope, n_loops, return_passes)
   647	
   648	  
   649	
   650	def interpolate_pos_embed_2d(pos_embed, new_size, old_size):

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

exec
/bin/bash -lc "git show HEAD:train_vosr_distill.py | nl -ba | sed -n '40,180p'; git show HEAD:train_vosr_distill.py | nl -ba | sed -n '300,800p' | rg -n 'resume|load_model_weights|accelerator.prepare|optimizer =|with accelerator.accumulate|sync_gradients|save_state' -C 3" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
    40	
    41	
    42	torch.set_float32_matmul_precision("high")  # PyTorch 2.x
    43	torch.backends.cuda.matmul.allow_tf32 = True
    44	torch.backends.cudnn.allow_tf32 = True
    45	torch.backends.cudnn.benchmark = True
    46	torch.backends.cudnn.deterministic = False
    47	
    48	if hasattr(torch, '_C') and hasattr(torch._C, '_cuda_setDeviceAllocator'):
    49	    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    50	
    51	def load_model_weights_with_interpolation(accelerator, target_model, state_dict, model_name="model"):
    52	    target_model_state = target_model.state_dict()
    53	    new_state_dict = {}
    54	    
    55	    for k, v in state_dict.items():
    56	        if k in target_model_state:
    57	            if "pos_embed" in k and v.shape != target_model_state[k].shape:
    58	                if accelerator.is_main_process:
    59	                    print(f"[{model_name}] Resizing {k} from {v.shape} to {target_model_state[k].shape}")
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
    85	         
    86	
    87	def _resolve_ckpt_dir(weight_file_path):
    88	    """
    89	    Given a weight file like .../checkpoint-00010000/clean_weights/ema_model.safetensors,
    90	    walk up to find the checkpoint-XXXXXXXX directory and parse global_step.
    91	    Returns: (ckpt_dir, global_step)  or  (None, 0).
    92	    """
    93	    cur = os.path.abspath(weight_file_path)
    94	    for _ in range(5):
    95	        cur = os.path.dirname(cur)
    96	        basename = os.path.basename(cur)
    97	        if basename.startswith("checkpoint-"):
    98	            try:
    99	                step = int(basename.split("-")[-1])
   100	            except ValueError:
   101	                step = 0
   102	            return cur, step
   103	    return None, 0
   104	
   105	
   106	def find_latest_checkpoint(args):
   107	    """
   108	    Resolve checkpoint path and parse global step.
   109	    - If args.resume_ckpt is a .safetensors / .pth file, trace up to find
   110	      the checkpoint-XXXXXXXX directory for accelerator.load_state().
   111	    - Otherwise auto-discover the latest checkpoint directory.
   112	    Returns: (resume_dir, global_step)
   113	    """
   114	    checkpoint_dir = f"{args.output_dir}/checkpoints"
   115	    resume_ckpt = args.resume_ckpt
   116	
   117	    if resume_ckpt is not None and resume_ckpt != "":
   118	        if os.path.isfile(resume_ckpt):
   119	            ckpt_dir, step = _resolve_ckpt_dir(resume_ckpt)
   120	            if ckpt_dir is not None:
   121	                print(f"resume_ckpt file: {resume_ckpt} -> checkpoint dir: {ckpt_dir} (Step {step})")
   122	                return ckpt_dir, step
   123	            else:
   124	                raise ValueError(
   125	                    f"Cannot locate checkpoint-XXXXXXXX directory from: {resume_ckpt}"
   126	                )
   127	        elif os.path.isdir(resume_ckpt):
   128	            try:
   129	                step = int(os.path.basename(os.path.normpath(resume_ckpt)).split("-")[-1])
   130	            except ValueError:
   131	                step = 0
   132	            return resume_ckpt, step
   133	        else:
   134	            print(f"resume_ckpt does not exist: {resume_ckpt}. Will try auto-discovery.")
   135	
   136	    elif os.path.exists(checkpoint_dir):
   137	        subdirs = [d for d in os.listdir(checkpoint_dir) if d.startswith("checkpoint-")]
   138	        if len(subdirs) > 0:
   139	            subdirs.sort(key=lambda x: int(x.split("-")[-1]))
   140	            latest_ckpt_name = subdirs[-1]
   141	            resume_path = os.path.join(checkpoint_dir, latest_ckpt_name)
   142	            
   143	            try:
   144	                ckpt_files = os.listdir(resume_path)
   145	                has_model_file = any(f in ckpt_files for f in ["pytorch_model.bin", "model.safetensors", "pytorch_model.bin.index.json"])
   146	                if not has_model_file:
   147	                    raise ValueError(f"Checkpoint directory missing model files: {resume_path}")
   148	                
   149	                global_step = int(latest_ckpt_name.split("-")[-1])
   150	                print(f"Found latest checkpoint: {resume_path} (Step {global_step})")
   151	                return resume_path, global_step
   152	            except (ValueError, Exception) as e:
   153	                if len(subdirs) >= 2:
   154	                    second_latest_ckpt_name = subdirs[-2]
   155	                    resume_path = os.path.join(checkpoint_dir, second_latest_ckpt_name)
   156	                    try:
   157	                        global_step = int(second_latest_ckpt_name.split("-")[-1])
   158	                        print(f"Latest checkpoint failed ({str(e)}). Using second-latest: {resume_path} (Step {global_step})")
   159	                        return resume_path, global_step
   160	                    except ValueError:
   161	                        global_step = 0
   162	                        print(f"Using second-latest checkpoint: {resume_path} (Step {global_step})")
   163	                        return resume_path, global_step
   164	                else:
   165	                    try:
   166	                        global_step = int(latest_ckpt_name.split("-")[-1])
   167	                    except ValueError:
   168	                        global_step = 0
   169	                    print(f"Warning: latest checkpoint validation failed ({str(e)}), still using: {resume_path} (Step {global_step})")
   170	                    return resume_path, global_step
   171	
   172	    return None, 0
   173	
   174	
   175	
   176	logger = get_logger(__name__)
   177	
   178	
   179	def normalize_report_to(report_to):
   180	    if report_to is None:
64-   363	    elif args.time_dist[0] == 'lognorm':
65-   364	        td = f'ln_{args.time_dist[1]}_{args.time_dist[2]}'
66-   365	
67:   366	    resume = '_resume' if args.resume_ckpt is not None else ''
68-   367	
69-   368	    downsample_scale = 8
70-   369	    channel = 4 if args.ae_type == 'sd2' else 16
--
83-   382	        f'_td{td}'
84-   383	        f'_type{args.dataset_type}'
85-   384	        f'_dist{args.distill_type}'
86:   385	        f"{resume}"
87-   386	        f"{args.suffix}"
88-   387	    )
89-   388	
--
170-   469	            tea_state_dict = _load_file(tea_ckpt_path)
171-   470	        else:
172-   471	            tea_state_dict = torch.load(tea_ckpt_path, map_location="cpu")
173:   472	        load_model_weights_with_interpolation(accelerator, model_tea, tea_state_dict, model_name="Teacher Model")
174-   473	        if accelerator.is_main_process:
175-   474	            print(f'=======> Loaded teacher weights from {tea_ckpt_path}')
176-   475	    
--
229-   528	    else:
230-   529	        optimizer_class = torch.optim.AdamW
231-   530	
232:   531	    optimizer = optimizer_class(
233-   532	            params_to_optimize,
234-   533	            lr=args.learning_rate,
235-   534	            betas=(args.adam_beta1, args.adam_beta2),
--
257-   556	
258-   557	    global_step = 0
259-   558	
260:   559	    resume_path, current_step = find_latest_checkpoint(args)
261-   560	    
262-   561	    if args.seed is not None:
263-   562	        seed_to_use = args.seed + current_step
--
341-   640	        ema.eval()
342-   641	        accelerator.register_for_checkpointing(ema)
343-   642	
344:   643	    model, model_ae, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
345-   644	        model, model_ae, optimizer, train_dataloader, lr_scheduler
346-   645	    )
347-   646	
348-   647	    
349-   648	    
350:   649	    if resume_path:
351-   650	        global_step = current_step
352-   651	        if accelerator.is_main_process:
353:   652	            logger.info(f"Loading state from {resume_path}")
354:   653	        accelerator.load_state(resume_path)
355-   654	    elif args.pretrained_ckpt:
356-   655	        pretrained_path = args.pretrained_ckpt
357-   656	        if accelerator.is_main_process:
--
365-   664	            state_dict = torch.load(pretrained_path, map_location="cpu")
366-   665	
367-   666	        unwrapped_model = accelerator.unwrap_model(model)
368:   667	        load_model_weights_with_interpolation(accelerator, unwrapped_model, state_dict, model_name="Main Model")
369-   668	
370-   669	        if args.use_ema:
371-   670	            if accelerator.is_main_process:
--
407-   706	                "name": f"{args.exp_name}",
408-   707	                "dir": args.output_dir,
409-   708	                "id": wandb_id,
410:   709	                "resume": "allow"
411-   710	            }
412-   711	
413-   712	        accelerator.init_trackers(
--
487-   786	                    z[-1] = x_norm
488-   787	                    z = [z[i] for i in args.layer_dinov2b_list]
489-   788	                    
490:   789	            with accelerator.accumulate(model):
491-   790	                if global_step >= args.max_train_steps:
492-   791	                    break
493-   792	                    

exec
/bin/bash -lc "for f in configs/looped/*.yml; do printf '%s: ' \""'$f"; rg -o '"'"'^strict_init:'"\\s*\\S+' \""'$f"; done; rg -n '"'"'^pretrained_ckpt:|''^teacher_ckpt:|''^loop_state_norm:|''^loop_fuse_lr_mult:'"' configs/looped/*.yml" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
configs/looped/A_c1.yml: strict_init: true
configs/looped/A_loop.yml: strict_init: true
configs/looped/A_loop_rms.yml: strict_init: true
configs/looped/B_c1.yml: strict_init: true
configs/looped/B_loop.yml: strict_init: true
configs/looped/C_c1.yml: strict_init: true
configs/looped/C_loop.yml: strict_init: true
configs/looped/C_loop.yml:66:teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
configs/looped/C_loop.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
configs/looped/B_loop.yml:66:teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
configs/looped/B_loop.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
configs/looped/A_loop_rms.yml:66:teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
configs/looped/A_loop_rms.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
configs/looped/A_loop_rms.yml:113:loop_state_norm: rms
configs/looped/C_c1.yml:66:teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
configs/looped/C_c1.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
configs/looped/B_c1.yml:66:teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
configs/looped/B_c1.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
configs/looped/A_c1.yml:66:teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
configs/looped/A_c1.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
configs/looped/A_loop.yml:66:teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
configs/looped/A_loop.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors

exec
/bin/bash -lc "CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python -m pytest -q -p no:cacheprovider tests/test_looped.py" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 591ms:
Traceback (most recent call last):
  File "<frozen runpy>", line 198, in _run_module_as_main
  File "<frozen runpy>", line 88, in _run_code
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pytest/__main__.py", line 9, in <module>
    raise SystemExit(pytest.console_main())
                     ~~~~~~~~~~~~~~~~~~~^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/config/__init__.py", line 201, in console_main
    code = main()
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/config/__init__.py", line 156, in main
    config = _prepareconfig(args, plugins)
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/config/__init__.py", line 341, in _prepareconfig
    config = pluginmanager.hook.pytest_cmdline_parse(
        pluginmanager=pluginmanager, args=args
    )
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_hooks.py", line 513, in __call__
    return self._hookexec(self.name, self._hookimpls.copy(), kwargs, firstresult)
           ~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_manager.py", line 120, in _hookexec
    return self._inner_hookexec(hook_name, methods, kwargs, firstresult)
           ~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_callers.py", line 139, in _multicall
    raise exception.with_traceback(exception.__traceback__)
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_callers.py", line 122, in _multicall
    teardown.throw(exception)  # type: ignore[union-attr]
    ~~~~~~~~~~~~~~^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/helpconfig.py", line 105, in pytest_cmdline_parse
    config = yield
             ^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_callers.py", line 103, in _multicall
    res = hook_impl.function(*args)
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/config/__init__.py", line 1140, in pytest_cmdline_parse
    self.parse(args)
    ~~~~~~~~~~^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/config/__init__.py", line 1494, in parse
    self._preparse(args, addopts=addopts)
    ~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/config/__init__.py", line 1398, in _preparse
    self.hook.pytest_load_initial_conftests(
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^
        early_config=self, args=args, parser=self._parser
        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    )
    ^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_hooks.py", line 513, in __call__
    return self._hookexec(self.name, self._hookimpls.copy(), kwargs, firstresult)
           ~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_manager.py", line 120, in _hookexec
    return self._inner_hookexec(hook_name, methods, kwargs, firstresult)
           ~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_callers.py", line 139, in _multicall
    raise exception.with_traceback(exception.__traceback__)
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_callers.py", line 122, in _multicall
    teardown.throw(exception)  # type: ignore[union-attr]
    ~~~~~~~~~~~~~~^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/warnings.py", line 151, in pytest_load_initial_conftests
    return (yield)
            ^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_callers.py", line 98, in _multicall
    next(function_gen)  # first yield
    ~~~~^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/capture.py", line 151, in pytest_load_initial_conftests
    capman.start_global_capturing()
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/capture.py", line 753, in start_global_capturing
    self._global_capturing = _get_multicapture(self._method)
                             ~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/capture.py", line 694, in _get_multicapture
    return MultiCapture(in_=FDCapture(0), out=FDCapture(1), err=FDCapture(2))
                                              ~~~~~~~~~^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/capture.py", line 473, in __init__
    TemporaryFile(buffering=0),
    ~~~~~~~~~~~~~^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/tempfile.py", line 631, in TemporaryFile
    prefix, suffix, dir, output_type = _sanitize_params(prefix, suffix, dir)
                                       ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/tempfile.py", line 126, in _sanitize_params
    dir = gettempdir()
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
/bin/bash -lc "CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python -m pytest -q -s -p no:cacheprovider tests/test_looped.py" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 2 in 1756ms:

==================================== ERRORS ====================================
____________________ ERROR collecting tests/test_looped.py _____________________
tests/test_looped.py:10: in <module>
    import torch
/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/__init__.py:2161: in <module>
    from torch import _VF as _VF, functional as functional  # usort: skip
/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/functional.py:8: in <module>
    import torch.nn.functional as F
/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/nn/__init__.py:8: in <module>
    from torch.nn.modules import *  # usort: skip # noqa: F403
/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/nn/modules/__init__.py:1: in <module>
    from .module import Module  # usort: skip
/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/nn/modules/module.py:17: in <module>
    from torch.utils._python_dispatch import is_traceable_wrapper_subclass
/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/__init__.py:8: in <module>
    from torch.utils import (
/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/__init__.py:1: in <module>
    from torch.utils.data.dataloader import (
/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/dataloader.py:24: in <module>
    import torch.utils.data.graph_settings
/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/graph_settings.py:8: in <module>
    from torch.utils.data.datapipes.iter.sharding import (
/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/__init__.py:1: in <module>
    from torch.utils.data.datapipes import dataframe as dataframe, iter as iter, map as map
/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/dataframe/__init__.py:1: in <module>
    from torch.utils.data.datapipes.dataframe.dataframes import (
/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/dataframe/dataframes.py:4: in <module>
    from torch.utils.data.datapipes._decorator import functional_datapipe
/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/_decorator.py:7: in <module>
    from torch.utils.data.datapipes.datapipe import IterDataPipe, MapDataPipe
/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/datapipe.py:17: in <module>
    dill = import_dill()
/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/_import_utils.py:31: in import_dill
    import dill
/home/cvlab20/anaconda3/lib/python3.13/site-packages/dill/__init__.py:33: in <module>
    from .session import (
/home/cvlab20/anaconda3/lib/python3.13/site-packages/dill/session.py:25: in <module>
    TEMPDIR = pathlib.PurePath(tempfile.gettempdir())
/home/cvlab20/anaconda3/lib/python3.13/tempfile.py:315: in gettempdir
    return _os.fsdecode(_gettempdir())
/home/cvlab20/anaconda3/lib/python3.13/tempfile.py:308: in _gettempdir
    tempdir = _get_default_tempdir()
/home/cvlab20/anaconda3/lib/python3.13/tempfile.py:223: in _get_default_tempdir
    raise FileNotFoundError(_errno.ENOENT,
E   FileNotFoundError: [Errno 2] No usable temporary directory found in ['/tmp', '/var/tmp', '/usr/tmp', '/mnt/sde/hyunbin/LoopedVOSR/VOSR']
=============================== warnings summary ===============================
../../../../../home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63
  /home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63: FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead. If you did not install pynvml directly, please report this to the maintainers of the package that installed pynvml for you.
    import pynvml  # type: ignore[import]

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
=========================== short test summary info ============================
ERROR tests/test_looped.py - FileNotFoundError: [Errno 2] No usable temporary...
!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!
1 warning, 1 error in 1.23s

exec
/bin/bash -lc "CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python -m pytest -q -p no:cacheprovider tests/test_looped.py" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 2 in 3591ms:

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
=============================== warnings summary ===============================
../../../../../home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63
  /home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63: FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead. If you did not install pynvml directly, please report this to the maintainers of the package that installed pynvml for you.
    import pynvml  # type: ignore[import]

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
=========================== short test summary info ============================
ERROR tests/test_looped.py
!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!
1 warning, 1 error in 2.70s

codex
The test runner reaches collection but the default Python environment lacks `fairscale`, matching the prior environment limitation; this is not a code failure. I’ll still validate the new pure helpers and syntax through targeted import stubs/static checks, and I’ll report the full-suite limitation explicitly rather than treating it as passing evidence.
exec
/bin/bash -lc 'find /home/cvlab20/anaconda3/envs -maxdepth 2 -type f -name python -o -name pytest 2>/dev/null | sort | head -100' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
exec
/bin/bash -lc 'git diff --check HEAD -- models/lightningdit.py vosr.py train_vosr_distill.py && git diff --check --no-index /dev/null tests/test_looped.py && git diff --check --no-index /dev/null tests/gpu_zero_fuse_equiv.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 0ms:
exec
/bin/bash -lc 'conda env list' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 994ms:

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


exec
/bin/bash -lc 'git diff --check HEAD -- models/lightningdit.py vosr.py train_vosr_distill.py; git diff --check --no-index /dev/null tests/test_looped.py || true; git diff --check --no-index /dev/null tests/gpu_zero_fuse_equiv.py || true' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
exec
/bin/bash -lc "rg -n 'conda|activate|python .*test_looped|fairscale|VOSR' README.md plan.md reviews -g '*.md' | head -200" in /mnt/sde/hyunbin/LoopedVOSR
 succeeded in 0ms:
rg: README.md: No such file or directory (os error 2)
plan.md:1:# Looped VOSR: experiment plan
plan.md:11:**Base model:** VOSR-0.5B one-step (`VOSR_0.5B_os`).
plan.md:21:- **[code]** read directly in VOSR's source on 2026-12-11.
plan.md:47:## 4. VOSR facts
plan.md:49:- **Paper:** "VOSR: A Vision-Only Generative Model for Image Super-Resolution", CVPR 2026, arXiv 2604.03225. [paper-auto]
plan.md:50:- **Code and weights:** github.com/cswry/VOSR (Apache-2.0), huggingface.co/CSWRY/VOSR. Training and distillation scripts are released. Training data is not. [paper-auto]
plan.md:51:- **Checkpoints needed:** `VOSR_0.5B_os` (student) and `VOSR_0.5B_ms` (25-step teacher).
plan.md:58:- **One-step inference, `VOSR.sample_onestep`:** `z = randn`, then `z = z - (t_cur - t_next) * model(cat([lq, z]), t_cur, t_next, dino)`. One step is t=1, r=0. The same function runs 2 or 4 steps. [code]
plan.md:59:- **Distillation loss, `VOSR.loss_fm_distill_rcgm_improved`:** [code]
plan.md:66:- **Reference metrics for `VOSR_0.5B_os`:** [paper-auto]
plan.md:116:- **Training:** fresh noise per sample, as in VOSR. Do not switch to zero or constant noise by default; the pretrained student expects Gaussian noise.
plan.md:123:All runs start from `VOSR_0.5B_os`. Each loss set is run twice: looped, and single-pass control.
plan.md:128:| B | VOSR's distillation loss, unchanged | As released | `VOSR_0.5B_ms` |
plan.md:129:| C | B plus λ·A, with A computed on one extra student call at t=1, r=0 | As released, plus (1, 0) | `VOSR_0.5B_ms` |
plan.md:140:| C0 | Released `VOSR_0.5B_os`, untouched | Evaluation mismatch |
plan.md:168:- **Benchmarks:** RealSR, LSDIR-val (250 images) and ScreenSR (130 pairs), ×4, 512² crops, no tiling, following VOSR's protocol.
plan.md:169:- **Metrics:** PSNR, SSIM, LPIPS, DISTS, NIQE, MUSIQ, MANIQA, with VOSR's settings.
plan.md:185:- [ ] Whether RealSR, LSDIR-val and ScreenSR test sets and VOSR's metric code are available.
plan.md:186:- [ ] A training set: VOSR's is unreleased. Candidate: LSDIR plus FFHQ with Real-ESRGAN degradation, as OSEDiff uses.
plan.md:199:- VOSR: arxiv.org/abs/2604.03225, github.com/cswry/VOSR
plan.md:209:- **Training data:** SA-Text train, 105,328 clean 512² crops at `/mnt/nvme1n1/unit_dataset/satext/train`. No stored low-quality inputs exist for this split. Low-quality inputs are synthesized on the fly with VOSR's own `RealESRGAN_degradation` and `params_realsr.yml`, unchanged.
plan.md:211:- **Secondary benchmarks:** RealSR (`/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128`) and ScreenSR (`data/ScreenSR`). LSDIR-val is dropped: it is not on this machine.
plan.md:215:### 11.2 Section 9, checked against VOSR commit `516f292` (2026-09-08)
plan.md:251:- **Disk:** LoopedVOSR stays under 35 GB total on `/mnt/sde` until the all-clear. No optimizer state saved there. Keep sustained writes modest. The disk will still be tight afterwards; settle the pilot's checkpoint policy before launch.
plan.md:264:Released `VOSR_0.5B_os`, seed 0, one step, through `eval_looped.py`. The pipeline is pixel-identical to the unmodified released script on 8 RealSR images (max difference 0).
reviews/gate2_train_r1_prompt.md:1:You are the independent, adversarial code reviewer for the TRAINING side of an experiment ("Looped VOSR"). The code was written by a different model family; your job is to find real defects before its numbers are trusted. Be skeptical and concrete. Do not rubber-stamp.
reviews/gate2_train_r1_prompt.md:4:Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (clone of github.com/cswry/VOSR; upstream is commit HEAD = 516f292; nothing is committed on top).
reviews/gate2_train_r1_prompt.md:6:- `git -C /mnt/sde/hyunbin/LoopedVOSR/VOSR diff HEAD -- models/lightningdit.py vosr.py train_vosr_distill.py`
reviews/gate2_train_r1_prompt.md:9:Upstream reference for any file: `git -C /mnt/sde/hyunbin/LoopedVOSR/VOSR show HEAD:<path>`.
reviews/gate2_train_r1_prompt.md:10:Specification: /mnt/sde/hyunbin/LoopedVOSR/plan.md, sections 5.1, 5.3, 5.4 and 11 (section 11 overrides earlier sections; 11.3 corrects 5.1's pseudo-code).
reviews/gate2_train_r2_prompt.md:1:You are the independent, adversarial code reviewer for the TRAINING side of the "Looped VOSR" experiment, round 2 (confirmation of fixes). You reviewed this code in round 1; the author (a different model family) has responded to your five findings. Verify the fixes against the code on disk. Do not take the author's word for anything.
reviews/gate2_train_r2_prompt.md:3:Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (upstream = HEAD 516f292, nothing committed on top). Scope: `git -C /mnt/sde/hyunbin/LoopedVOSR/VOSR diff HEAD -- models/lightningdit.py vosr.py train_vosr_distill.py`, plus new files `configs/looped/*`, `tools/make_satext_list.py`, `tests/test_looped.py`, `tests/gpu_zero_fuse_equiv.py`. Specification: /mnt/sde/hyunbin/LoopedVOSR/plan.md sections 5.1, 5.3, 5.4, 11. Your round-1 report: /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r1_out.md (final answer near the end of the file).
reviews/gate2_train_r2_out.md:3:workdir: /mnt/sde/hyunbin/LoopedVOSR
reviews/gate2_train_r2_out.md:13:You are the independent, adversarial code reviewer for the TRAINING side of the "Looped VOSR" experiment, round 2 (confirmation of fixes). You reviewed this code in round 1; the author (a different model family) has responded to your five findings. Verify the fixes against the code on disk. Do not take the author's word for anything.
reviews/gate2_train_r2_out.md:15:Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (upstream = HEAD 516f292, nothing committed on top). Scope: `git -C /mnt/sde/hyunbin/LoopedVOSR/VOSR diff HEAD -- models/lightningdit.py vosr.py train_vosr_distill.py`, plus new files `configs/looped/*`, `tools/make_satext_list.py`, `tests/test_looped.py`, `tests/gpu_zero_fuse_equiv.py`. Specification: /mnt/sde/hyunbin/LoopedVOSR/plan.md sections 5.1, 5.3, 5.4, 11. Your round-1 report: /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r1_out.md (final answer near the end of the file).
reviews/gate2_train_r2_out.md:36:/bin/bash -lc 'tail -n 220 reviews/gate2_train_r1_out.md' in /mnt/sde/hyunbin/LoopedVOSR
reviews/gate2_train_r2_out.md:146:Evidence: the default remains `loop=False` ([train_vosr_distill.py:343](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:343)), but non-looped loading now requires no missing keys after excluding RoPE ([train_vosr_distill.py:720](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:720)). The unchanged upstream config loads `VOSR_0.5B_ms` ([VOSR_0.5B.yml:92](/mnt/sde/hyunbin/LoopedVOSR/VOSR/configs/train_yml/one_step/VOSR_0.5B.yml:92)) into a student constructed with `auxiliary_time_cond=True` ([train_vosr_distill.py:513](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:513)). I inspected both released checkpoint headers: `VOSR_0.5B_ms` lacks exactly the four `r_embedder.mlp.{0,2}.{weight,bias}` keys present in `VOSR_0.5B_os`.
reviews/gate2_train_r2_out.md:154:Evidence: training uses a normal shuffled, multi-worker DataLoader ([train_vosr_distill.py:638](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:638)); the Accelerator is created without a stateful DataLoader configuration ([train_vosr_distill.py:423](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:423)). Resume loads model/optimizer/RNG state ([train_vosr_distill.py:703](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:703)), but no epoch or consumed-microbatch offset is retained, and training immediately starts a new `for batch in train_dataloader` iteration ([train_vosr_distill.py:826](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:826)). Random crops also use worker-local Python RNG ([realsr_dataset.py:43](/mnt/sde/hyunbin/LoopedVOSR/VOSR/dataloaders/realsr_dataset.py:43)).
reviews/gate2_train_r2_out.md:162:Evidence: any non-`None` `resume_ckpt`, including `""`, adds `_resume` to the experiment name ([train_vosr_distill.py:390](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:390)), changing the checkpoint root at [train_vosr_distill.py:416](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:416). Explicit paths are always preferred over auto-discovery ([train_vosr_distill.py:119](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:119)).
reviews/gate2_train_r2_out.md:170:Evidence: only the main process writes the record, and values are explicitly averaged over “this process” ([train_vosr_distill.py:900](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:900)).
reviews/gate2_train_r2_out.md:178:Evidence: the script calculates differences but only prints them ([gpu_zero_fuse_equiv.py:33](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/gpu_zero_fuse_equiv.py:33)); there is no assertion or nonzero exit.
reviews/gate2_train_r2_out.md:186:- The shared loop embeds anchor/time/DINO once, detaches non-final passes, preserves outer `no_grad`, and leaves gradient paths through final-pass anchor, conditioning, DINO projection, and `loop_fuse` ([lightningdit.py:535](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:535)).
reviews/gate2_train_r2_out.md:189:- Set B passes the same `n_loops` to both gradient calls and all rollout calls, preserves CUDA RNG resets, and never loops the teacher ([vosr.py:212](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:212)).
reviews/gate2_train_r2_out.md:190:- Set A uses pure noise at `(1,0)`, clean LQ latent/full DINO features, `z_hat = eps-u`, float32 light decoding, `[-1,1]` pixel MSE, and `[0,1]` LPIPS-VGG; decoder and LPIPS parameters are frozen ([vosr.py:282](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:282), [train_vosr_distill.py:536](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:536)).
reviews/gate2_train_r2_out.md:191:- Set C adds one extra A call with the same loop count and correct λ scaling ([vosr.py:301](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:301)).
reviews/gate2_train_r2_out.md:192:- Loop-count sampling is isolated from global RNG, rank-independent, and constant across accumulation microbatches because it is keyed by unchanged `global_step` ([vosr.py:13](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:13), [train_vosr_distill.py:853](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:853)).
reviews/gate2_train_r2_out.md:195:- The core isolated loop/loss checks passed 25 tests; a real four-forward RCGM DDP smoke test also completed for loop counts 1 and 2. The repository’s unmodified pytest command could not collect in the current default shell because its installed dependency environment lacks `fairscale` and has an incompatible `diffusers` stack.
reviews/gate2_train_r2_out.md:206:Evidence: the default remains `loop=False` ([train_vosr_distill.py:343](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:343)), but non-looped loading now requires no missing keys after excluding RoPE ([train_vosr_distill.py:720](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:720)). The unchanged upstream config loads `VOSR_0.5B_ms` ([VOSR_0.5B.yml:92](/mnt/sde/hyunbin/LoopedVOSR/VOSR/configs/train_yml/one_step/VOSR_0.5B.yml:92)) into a student constructed with `auxiliary_time_cond=True` ([train_vosr_distill.py:513](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:513)). I inspected both released checkpoint headers: `VOSR_0.5B_ms` lacks exactly the four `r_embedder.mlp.{0,2}.{weight,bias}` keys present in `VOSR_0.5B_os`.
reviews/gate2_train_r2_out.md:214:Evidence: training uses a normal shuffled, multi-worker DataLoader ([train_vosr_distill.py:638](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:638)); the Accelerator is created without a stateful DataLoader configuration ([train_vosr_distill.py:423](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:423)). Resume loads model/optimizer/RNG state ([train_vosr_distill.py:703](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:703)), but no epoch or consumed-microbatch offset is retained, and training immediately starts a new `for batch in train_dataloader` iteration ([train_vosr_distill.py:826](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:826)). Random crops also use worker-local Python RNG ([realsr_dataset.py:43](/mnt/sde/hyunbin/LoopedVOSR/VOSR/dataloaders/realsr_dataset.py:43)).
reviews/gate2_train_r2_out.md:222:Evidence: any non-`None` `resume_ckpt`, including `""`, adds `_resume` to the experiment name ([train_vosr_distill.py:390](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:390)), changing the checkpoint root at [train_vosr_distill.py:416](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:416). Explicit paths are always preferred over auto-discovery ([train_vosr_distill.py:119](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:119)).
reviews/gate2_train_r2_out.md:230:Evidence: only the main process writes the record, and values are explicitly averaged over “this process” ([train_vosr_distill.py:900](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:900)).
reviews/gate2_train_r2_out.md:238:Evidence: the script calculates differences but only prints them ([gpu_zero_fuse_equiv.py:33](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/gpu_zero_fuse_equiv.py:33)); there is no assertion or nonzero exit.
reviews/gate2_train_r2_out.md:246:- The shared loop embeds anchor/time/DINO once, detaches non-final passes, preserves outer `no_grad`, and leaves gradient paths through final-pass anchor, conditioning, DINO projection, and `loop_fuse` ([lightningdit.py:535](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:535)).
reviews/gate2_train_r2_out.md:249:- Set B passes the same `n_loops` to both gradient calls and all rollout calls, preserves CUDA RNG resets, and never loops the teacher ([vosr.py:212](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:212)).
reviews/gate2_train_r2_out.md:250:- Set A uses pure noise at `(1,0)`, clean LQ latent/full DINO features, `z_hat = eps-u`, float32 light decoding, `[-1,1]` pixel MSE, and `[0,1]` LPIPS-VGG; decoder and LPIPS parameters are frozen ([vosr.py:282](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:282), [train_vosr_distill.py:536](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:536)).
reviews/gate2_train_r2_out.md:251:- Set C adds one extra A call with the same loop count and correct λ scaling ([vosr.py:301](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:301)).
reviews/gate2_train_r2_out.md:252:- Loop-count sampling is isolated from global RNG, rank-independent, and constant across accumulation microbatches because it is keyed by unchanged `global_step` ([vosr.py:13](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:13), [train_vosr_distill.py:853](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:853)).
reviews/gate2_train_r2_out.md:255:- The core isolated loop/loss checks passed 25 tests; a real four-forward RCGM DDP smoke test also completed for loop counts 1 and 2. The repository’s unmodified pytest command could not collect in the current default shell because its installed dependency environment lacks `fairscale` and has an incompatible `diffusers` stack.
reviews/gate2_train_r2_out.md:260:/bin/bash -lc "find configs/looped -maxdepth 1 -type f -printf '%f\\n' | sort && wc -l models/lightningdit.py vosr.py train_vosr_distill.py tools/make_satext_list.py tests/test_looped.py tests/gpu_zero_fuse_equiv.py" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
reviews/gate2_train_r2_out.md:262:/bin/bash -lc 'git status --short && git diff --stat HEAD -- models/lightningdit.py vosr.py train_vosr_distill.py && git diff --name-status HEAD -- models/lightningdit.py vosr.py train_vosr_distill.py && git ls-files --others --exclude-standard -- configs/looped tools/make_satext_list.py tests/test_looped.py tests/gpu_zero_fuse_equiv.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
reviews/gate2_train_r2_out.md:320:/bin/bash -lc "rg -n '"'^#{1,4} .*5'"\\.1|"'^#{1,4} .*5'"\\.3|"'^#{1,4} .*5'"\\.4|"'^#{1,4} .*11|TR-0[1-5]|G2T-R1'"' plan.md reviews/gate2_train_r1_out.md" in /mnt/sde/hyunbin/LoopedVOSR
reviews/gate2_train_r2_out.md:327:plan.md:215:### 11.2 Section 9, checked against VOSR commit `516f292` (2026-09-08)
reviews/gate2_train_r2_out.md:351:/bin/bash -lc 'git diff --no-ext-diff --unified=80 HEAD -- vosr.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
reviews/gate2_train_r2_out.md:396: class VOSR(nn.Module):
reviews/gate2_train_r2_out.md:456:@@ -126,227 +132,258 @@ class VOSR(nn.Module):
reviews/gate2_train_r2_out.md:728:/bin/bash -lc "sed -n '70,145p' plan.md && sed -n '203,305p' plan.md" in /mnt/sde/hyunbin/LoopedVOSR
reviews/gate2_train_r2_out.md:776:- **Training:** fresh noise per sample, as in VOSR. Do not switch to zero or constant noise by default; the pretrained student expects Gaussian noise.
reviews/gate2_train_r2_out.md:783:All runs start from `VOSR_0.5B_os`. Each loss set is run twice: looped, and single-pass control.
reviews/gate2_train_r2_out.md:788:| B | VOSR's distillation loss, unchanged | As released | `VOSR_0.5B_ms` |
reviews/gate2_train_r2_out.md:789:| C | B plus λ·A, with A computed on one extra student call at t=1, r=0 | As released, plus (1, 0) | `VOSR_0.5B_ms` |
reviews/gate2_train_r2_out.md:800:| C0 | Released `VOSR_0.5B_os`, untouched | Evaluation mismatch |
reviews/gate2_train_r2_out.md:812:- **Training data:** SA-Text train, 105,328 clean 512² crops at `/mnt/nvme1n1/unit_dataset/satext/train`. No stored low-quality inputs exist for this split. Low-quality inputs are synthesized on the fly with VOSR's own `RealESRGAN_degradation` and `params_realsr.yml`, unchanged.
reviews/gate2_train_r2_out.md:814:- **Secondary benchmarks:** RealSR (`/mnt/sdb/text_restoration/StableSR_testsets/RealSRVal_crop128`) and ScreenSR (`data/ScreenSR`). LSDIR-val is dropped: it is not on this machine.
reviews/gate2_train_r2_out.md:818:### 11.2 Section 9, checked against VOSR commit `516f292` (2026-09-08)
reviews/gate2_train_r2_out.md:854:- **Disk:** LoopedVOSR stays under 35 GB total on `/mnt/sde` until the all-clear. No optimizer state saved there. Keep sustained writes modest. The disk will still be tight afterwards; settle the pilot's checkpoint policy before launch.
reviews/gate2_train_r2_out.md:867:Released `VOSR_0.5B_os`, seed 0, one step, through `eval_looped.py`. The pipeline is pixel-identical to the unmodified released script on 8 RealSR images (max difference 0).
reviews/gate2_train_r2_out.md:890:/bin/bash -lc 'git diff --no-ext-diff --unified=80 HEAD -- models/lightningdit.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
reviews/gate2_train_r2_out.md:892:/bin/bash -lc 'git diff --no-ext-diff --unified=60 HEAD -- train_vosr_distill.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
reviews/gate2_train_r2_out.md:1414:-from vosr import VOSR
reviews/gate2_train_r2_out.md:1415:+from vosr import VOSR, sample_n_loops
reviews/gate2_train_r2_out.md:1978:     vosr = VOSR(
reviews/gate2_train_r2_out.md:2381:/bin/bash -lc "nl -ba train_vosr_distill.py | sed -n '230,500p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
reviews/gate2_train_r2_out.md:2656:/bin/bash -lc "nl -ba train_vosr_distill.py | sed -n '810,1020p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
reviews/gate2_train_r2_out.md:2871:/bin/bash -lc "nl -ba train_vosr_distill.py | sed -n '500,810p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
reviews/gate2_train_r2_out.md:2873:/bin/bash -lc "nl -ba train_vosr_distill.py | sed -n '1,230p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
reviews/gate2_train_r2_out.md:2883:     9	from vosr import VOSR, sample_n_loops
reviews/gate2_train_r2_out.md:3319:   712	    vosr = VOSR(
reviews/gate2_train_r2_out.md:3420:/bin/bash -lc "nl -ba train_vosr_distill.py | sed -n '525,675p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
reviews/gate2_train_r2_out.md:3575:/bin/bash -lc "nl -ba tests/gpu_zero_fuse_equiv.py && nl -ba tests/test_looped.py | sed -n '1,220p' && nl -ba tests/test_looped.py | sed -n '220,530p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
reviews/gate2_train_r2_out.md:3578:     2	VOSR_0.5B_os checkpoint (loop_fuse stays zero) reproduces the un-looped model for n_loops in {1,2,4,8}.
reviews/gate2_train_r2_out.md:3579:     3	Run from the VOSR dir: python tests/gpu_zero_fuse_equiv.py"""
reviews/gate2_train_r2_out.md:3630:     2	Run from the VOSR dir:
reviews/gate2_train_r2_out.md:3631:     3	  CUDA_VISIBLE_DEVICES="" TORCHDYNAMO_DISABLE=1 PYTHONPATH=. python -m pytest -q tests/test_looped.py
reviews/gate2_train_r2_out.md:3643:    15	from vosr import VOSR, sample_n_loops
reviews/gate2_train_r2_out.md:3838:   210	    return VOSR(u_weight=1.0, time_dist=["uniform", 0, 1.0], cfg_ratio=0.1, cfg_scale=0.5, interp_type="lin",
reviews/gate2_train_r2_out.md:4162:/bin/bash -lc "nl -ba train_vosr_distill.py | sed -n '395,525p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
reviews/gate2_train_r2_out.md:4297:/bin/bash -lc 'for f in configs/looped/*.yml; do echo "$f"; nl -ba "$f" | rg '"'strict_init|step_log|save_full_state|resume_ckpt|loop:|loss_set|loop_max_depth|output_dir|exp_name|seed|gradient_accumulation_steps|train_batch_size'; done" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
reviews/gate2_train_r2_out.md:4304:   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1
reviews/gate2_train_r2_out.md:4312:     1	# Looped VOSR pilot, run A_loop: fine-tune VOSR_0.5B_os, loss set A, looped (n_loops ~ U{1..4} per step).
reviews/gate2_train_r2_out.md:4317:   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop
reviews/gate2_train_r2_out.md:4329:   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms
reviews/gate2_train_r2_out.md:4341:   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/B_c1
reviews/gate2_train_r2_out.md:4349:     1	# Looped VOSR pilot, run B_loop: fine-tune VOSR_0.5B_os, loss set B, looped (n_loops ~ U{1..4} per step).
reviews/gate2_train_r2_out.md:4354:   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/B_loop
reviews/gate2_train_r2_out.md:4366:   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/C_c1
reviews/gate2_train_r2_out.md:4374:     1	# Looped VOSR pilot, run C_loop: fine-tune VOSR_0.5B_os, loss set C, looped (n_loops ~ U{1..4} per step).
reviews/gate2_train_r2_out.md:4379:   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/C_loop
reviews/gate2_train_r2_out.md:4390:/bin/bash -lc "nl -ba models/lightningdit.py | sed -n '400,650p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
reviews/gate2_train_r2_out.md:4392:/bin/bash -lc "nl -ba vosr.py | sed -n '1,335p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
reviews/gate2_train_r2_out.md:4685:    39	class VOSR(nn.Module):
reviews/gate2_train_r2_out.md:4984:/bin/bash -lc "git show HEAD:train_vosr_distill.py | nl -ba | sed -n '40,180p'; git show HEAD:train_vosr_distill.py | nl -ba | sed -n '300,800p' | rg -n 'resume|load_model_weights|accelerator.prepare|optimizer =|with accelerator.accumulate|sync_gradients|save_state' -C 3" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
reviews/gate2_train_r2_out.md:5210:/bin/bash -lc "for f in configs/looped/*.yml; do printf '%s: ' \""'$f"; rg -o '"'"'^strict_init:'"\\s*\\S+' \""'$f"; done; rg -n '"'"'^pretrained_ckpt:|''^teacher_ckpt:|''^loop_state_norm:|''^loop_fuse_lr_mult:'"' configs/looped/*.yml" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
reviews/gate2_train_r2_out.md:5219:configs/looped/C_loop.yml:66:teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
reviews/gate2_train_r2_out.md:5220:configs/looped/C_loop.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
reviews/gate2_train_r2_out.md:5221:configs/looped/B_loop.yml:66:teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
reviews/gate2_train_r2_out.md:5222:configs/looped/B_loop.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
reviews/gate2_train_r2_out.md:5223:configs/looped/A_loop_rms.yml:66:teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
reviews/gate2_train_r2_out.md:5224:configs/looped/A_loop_rms.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
reviews/gate2_train_r2_out.md:5226:configs/looped/C_c1.yml:66:teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
reviews/gate2_train_r2_out.md:5227:configs/looped/C_c1.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
reviews/gate2_train_r2_out.md:5228:configs/looped/B_c1.yml:66:teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
reviews/gate2_train_r2_out.md:5229:configs/looped/B_c1.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
reviews/gate2_train_r2_out.md:5230:configs/looped/A_c1.yml:66:teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
reviews/gate2_train_r2_out.md:5231:configs/looped/A_c1.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
reviews/gate2_train_r2_out.md:5232:configs/looped/A_loop.yml:66:teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
reviews/gate2_train_r2_out.md:5233:configs/looped/A_loop.yml:95:pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
reviews/gate2_train_r2_out.md:5236:/bin/bash -lc "CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python -m pytest -q -p no:cacheprovider tests/test_looped.py" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
reviews/gate2_train_r2_out.md:5241:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pytest/__main__.py", line 9, in <module>
reviews/gate2_train_r2_out.md:5244:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/config/__init__.py", line 201, in console_main
reviews/gate2_train_r2_out.md:5246:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/config/__init__.py", line 156, in main
reviews/gate2_train_r2_out.md:5248:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/config/__init__.py", line 341, in _prepareconfig
reviews/gate2_train_r2_out.md:5252:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_hooks.py", line 513, in __call__
reviews/gate2_train_r2_out.md:5255:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_manager.py", line 120, in _hookexec
reviews/gate2_train_r2_out.md:5258:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_callers.py", line 139, in _multicall
reviews/gate2_train_r2_out.md:5260:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_callers.py", line 122, in _multicall
reviews/gate2_train_r2_out.md:5263:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/helpconfig.py", line 105, in pytest_cmdline_parse
reviews/gate2_train_r2_out.md:5266:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_callers.py", line 103, in _multicall
reviews/gate2_train_r2_out.md:5268:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/config/__init__.py", line 1140, in pytest_cmdline_parse
reviews/gate2_train_r2_out.md:5271:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/config/__init__.py", line 1494, in parse
reviews/gate2_train_r2_out.md:5274:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/config/__init__.py", line 1398, in _preparse
reviews/gate2_train_r2_out.md:5281:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_hooks.py", line 513, in __call__
reviews/gate2_train_r2_out.md:5284:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_manager.py", line 120, in _hookexec
reviews/gate2_train_r2_out.md:5287:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_callers.py", line 139, in _multicall
reviews/gate2_train_r2_out.md:5289:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_callers.py", line 122, in _multicall
reviews/gate2_train_r2_out.md:5292:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/warnings.py", line 151, in pytest_load_initial_conftests
reviews/gate2_train_r2_out.md:5295:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_callers.py", line 98, in _multicall
reviews/gate2_train_r2_out.md:5298:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/capture.py", line 151, in pytest_load_initial_conftests
reviews/gate2_train_r2_out.md:5301:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/capture.py", line 753, in start_global_capturing
reviews/gate2_train_r2_out.md:5304:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/capture.py", line 694, in _get_multicapture
reviews/gate2_train_r2_out.md:5307:  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/capture.py", line 473, in __init__
reviews/gate2_train_r2_out.md:5310:  File "/home/cvlab20/anaconda3/lib/python3.13/tempfile.py", line 631, in TemporaryFile
reviews/gate2_train_r2_out.md:5313:  File "/home/cvlab20/anaconda3/lib/python3.13/tempfile.py", line 126, in _sanitize_params
reviews/gate2_train_r2_out.md:5315:  File "/home/cvlab20/anaconda3/lib/python3.13/tempfile.py", line 315, in gettempdir
reviews/gate2_train_r2_out.md:5318:  File "/home/cvlab20/anaconda3/lib/python3.13/tempfile.py", line 308, in _gettempdir
reviews/gate2_train_r2_out.md:5320:  File "/home/cvlab20/anaconda3/lib/python3.13/tempfile.py", line 223, in _get_default_tempdir
reviews/gate2_train_r2_out.md:5324:FileNotFoundError: [Errno 2] No usable temporary directory found in ['/tmp', '/var/tmp', '/usr/tmp', '/mnt/sde/hyunbin/LoopedVOSR/VOSR']
reviews/gate2_train_r2_out.md:5327:/bin/bash -lc "CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python -m pytest -q -s -p no:cacheprovider tests/test_looped.py" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
reviews/gate2_train_r2_out.md:5334:/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/__init__.py:2161: in <module>
reviews/gate2_train_r2_out.md:5336:/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/functional.py:8: in <module>
reviews/gate2_train_r2_out.md:5338:/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/nn/__init__.py:8: in <module>
reviews/gate2_train_r2_out.md:5340:/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/nn/modules/__init__.py:1: in <module>
reviews/gate2_train_r2_out.md:5342:/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/nn/modules/module.py:17: in <module>
reviews/gate2_train_r2_out.md:5344:/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/__init__.py:8: in <module>
reviews/gate2_train_r2_out.md:5346:/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/__init__.py:1: in <module>
reviews/gate2_train_r2_out.md:5348:/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/dataloader.py:24: in <module>
reviews/gate2_train_r2_out.md:5350:/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/graph_settings.py:8: in <module>
reviews/gate2_train_r2_out.md:5352:/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/__init__.py:1: in <module>
reviews/gate2_train_r2_out.md:5354:/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/dataframe/__init__.py:1: in <module>
reviews/gate2_train_r2_out.md:5356:/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/dataframe/dataframes.py:4: in <module>
reviews/gate2_train_r2_out.md:5358:/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/_decorator.py:7: in <module>
reviews/gate2_train_r2_out.md:5360:/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/datapipe.py:17: in <module>
reviews/gate2_train_r2_out.md:5362:/home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/utils/_import_utils.py:31: in import_dill
reviews/gate2_train_r2_out.md:5364:/home/cvlab20/anaconda3/lib/python3.13/site-packages/dill/__init__.py:33: in <module>
reviews/gate2_train_r2_out.md:5366:/home/cvlab20/anaconda3/lib/python3.13/site-packages/dill/session.py:25: in <module>
reviews/gate2_train_r2_out.md:5368:/home/cvlab20/anaconda3/lib/python3.13/tempfile.py:315: in gettempdir
reviews/gate2_train_r2_out.md:5370:/home/cvlab20/anaconda3/lib/python3.13/tempfile.py:308: in _gettempdir
reviews/gate2_train_r2_out.md:5372:/home/cvlab20/anaconda3/lib/python3.13/tempfile.py:223: in _get_default_tempdir
reviews/gate2_train_r2_out.md:5374:E   FileNotFoundError: [Errno 2] No usable temporary directory found in ['/tmp', '/var/tmp', '/usr/tmp', '/mnt/sde/hyunbin/LoopedVOSR/VOSR']
reviews/gate2_train_r2_out.md:5376:../../../../../home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63
reviews/gate2_train_r2_out.md:5377:  /home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63: FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead. If you did not install pynvml directly, please report this to the maintainers of the package that installed pynvml for you.
reviews/gate2_train_r2_out.md:5387:/bin/bash -lc "CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python -m pytest -q -p no:cacheprovider tests/test_looped.py" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
reviews/gate2_train_r2_out.md:5392:ImportError while importing test module '/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py'.
reviews/gate2_train_r2_out.md:5395:/home/cvlab20/anaconda3/lib/python3.13/importlib/__init__.py:88: in import_module
reviews/gate2_train_r2_out.md:5402:    import fairscale.nn.model_parallel.initialize as fs_init
reviews/gate2_train_r2_out.md:5403:E   ModuleNotFoundError: No module named 'fairscale'
reviews/gate2_train_r2_out.md:5405:../../../../../home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63
reviews/gate2_train_r2_out.md:5406:  /home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63: FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead. If you did not install pynvml directly, please report this to the maintainers of the package that installed pynvml for you.
reviews/gate2_train_r2_out.md:5416:The test runner reaches collection but the default Python environment lacks `fairscale`, matching the prior environment limitation; this is not a code failure. I’ll still validate the new pure helpers and syntax through targeted import stubs/static checks, and I’ll report the full-suite limitation explicitly rather than treating it as passing evidence.
reviews/gate2_train_r2_out.md:5418:/bin/bash -lc 'find /home/cvlab20/anaconda3/envs -maxdepth 2 -type f -name python -o -name pytest 2>/dev/null | sort | head -100' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
reviews/gate2_train_r2_out.md:5421:/bin/bash -lc 'git diff --check HEAD -- models/lightningdit.py vosr.py train_vosr_distill.py && git diff --check --no-index /dev/null tests/test_looped.py && git diff --check --no-index /dev/null tests/gpu_zero_fuse_equiv.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
reviews/gate2_train_r2_out.md:5424:/bin/bash -lc 'conda env list' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
reviews/gate2_train_r2_out.md:5427:# conda environments:
reviews/gate2_train_r2_out.md:5429:base                 * /home/cvlab20/anaconda3
reviews/gate2_train_r2_out.md:5430:4dgt_eb                /home/cvlab20/anaconda3/envs/4dgt_eb
reviews/gate2_train_r2_out.md:5431:NEF                    /home/cvlab20/anaconda3/envs/NEF
reviews/gate2_train_r2_out.md:5432:TESTR_tair             /home/cvlab20/anaconda3/envs/TESTR_tair
reviews/gate2_train_r2_out.md:5433:VideoReward            /home/cvlab20/anaconda3/envs/VideoReward
reviews/gate2_train_r2_out.md:5434:abcnet_tair            /home/cvlab20/anaconda3/envs/abcnet_tair
reviews/gate2_train_r2_out.md:5435:ai504                  /home/cvlab20/anaconda3/envs/ai504
reviews/gate2_train_r2_out.md:5436:anyflow_sf             /home/cvlab20/anaconda3/envs/anyflow_sf

exec
/bin/bash -lc 'for d in /home/cvlab20/anaconda3/envs/* /mnt/sde/hyunbin/lipforcing/env; do if [ -x "$d/bin/python" ]; then printf '"'%s ' \""'$d"; "$d/bin/python" -c '"'import importlib.util; print(bool(importlib.util.find_spec(\"fairscale\")), bool(importlib.util.find_spec(\"diffusers\")), bool(importlib.util.find_spec(\"pytest\")))' 2>/dev/null || echo error; fi; done" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 python -c \"import ast, pathlib; files=['train_vosr_distill.py','vosr.py','models/lightningdit.py','tests/test_looped.py','tests/gpu_zero_fuse_equiv.py','tools/make_satext_list.py']; [ast.parse(pathlib.Path(f).read_text(), filename=f) for f in files]; print('AST parse OK:', len(files), 'files')\"" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
AST parse OK: 6 files

 succeeded in 1556ms:
/home/cvlab20/anaconda3/envs/4dgt_eb False False False
/home/cvlab20/anaconda3/envs/NEF False False False
/home/cvlab20/anaconda3/envs/TESTR_tair False False False
/home/cvlab20/anaconda3/envs/VideoReward False False False
/home/cvlab20/anaconda3/envs/abcnet_tair False False False
/home/cvlab20/anaconda3/envs/ai504 False False False
/home/cvlab20/anaconda3/envs/anyflow_sf False True True
/home/cvlab20/anaconda3/envs/c4g_eb False False False
/home/cvlab20/anaconda3/envs/cl_BCI False True False
/home/cvlab20/anaconda3/envs/cl_easi3r False False False
/home/cvlab20/anaconda3/envs/cl_multinerf False False False
/home/cvlab20/anaconda3/envs/cl_mvinpainter False True False
/home/cvlab20/anaconda3/envs/cl_restormer False False False
/home/cvlab20/anaconda3/envs/cl_spotless False True False
/home/cvlab20/anaconda3/envs/cl_vgtw False False False
/home/cvlab20/anaconda3/envs/cotracker3 False False False
/home/cvlab20/anaconda3/envs/cvr-eval False False True
/home/cvlab20/anaconda3/envs/cvr-gen False True True
/home/cvlab20/anaconda3/envs/da3 False False False
/home/cvlab20/anaconda3/envs/depthcues False True False
/home/cvlab20/anaconda3/envs/desplat False False False
/home/cvlab20/anaconda3/envs/dynpose_v2d False False False
/home/cvlab20/anaconda3/envs/fmri_py311 False False False
/home/cvlab20/anaconda3/envs/gam-libero False False True
/home/cvlab20/anaconda3/envs/gaussian_splatting False False False
/home/cvlab20/anaconda3/envs/gr00t_n17 False True False
/home/cvlab20/anaconda3/envs/hb_ar False True True
/home/cvlab20/anaconda3/envs/je_cosmos False True True
/home/cvlab20/anaconda3/envs/kubric False False False
/home/cvlab20/anaconda3/envs/lagernvs False False False
/home/cvlab20/anaconda3/envs/lagernvs_eb False False False
/home/cvlab20/anaconda3/envs/mgld-vsr False False False
/home/cvlab20/anaconda3/envs/movies_eb False True False
/home/cvlab20/anaconda3/envs/mvgenmaster_yeji False True False
/home/cvlab20/anaconda3/envs/mvr False False False
/home/cvlab20/anaconda3/envs/neoverse_eb False False False
/home/cvlab20/anaconda3/envs/nopo4d_eb False False False
/home/cvlab20/anaconda3/envs/pho_cosmos False False False
/home/cvlab20/anaconda3/envs/pho_dit4sr False True False
/home/cvlab20/anaconda3/envs/pho_fmri_eeg False True True
/home/cvlab20/anaconda3/envs/pho_mvr False True True
/home/cvlab20/anaconda3/envs/pho_robocasa False False True
/home/cvlab20/anaconda3/envs/pho_tair True False True
/home/cvlab20/anaconda3/envs/pho_unit False True False
/home/cvlab20/anaconda3/envs/re10k False False False
/home/cvlab20/anaconda3/envs/reflex False True True
/home/cvlab20/anaconda3/envs/robocasa_bench False False True
/home/cvlab20/anaconda3/envs/robotwin_bench False False False
/home/cvlab20/anaconda3/envs/robust_vggt False False False
/home/cvlab20/anaconda3/envs/self_forcing False True False
/home/cvlab20/anaconda3/envs/som False False False
/home/cvlab20/anaconda3/envs/synth_distractor_bproc False False False
/home/cvlab20/anaconda3/envs/trackcraft3r False False False
/home/cvlab20/anaconda3/envs/vbench True False False
/home/cvlab20/anaconda3/envs/vggt False False True
/home/cvlab20/anaconda3/envs/vggt4d False False False
/home/cvlab20/anaconda3/envs/vggt_yeji False False True
/home/cvlab20/anaconda3/envs/vggt_yeji_facescape False True True
/home/cvlab20/anaconda3/envs/videophy False False False
/home/cvlab20/anaconda3/envs/vidqual False False True
/home/cvlab20/anaconda3/envs/waft False False False
/mnt/sde/hyunbin/lipforcing/env False True True

exec
/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 python -c \"from safetensors import safe_open; paths=['preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors','preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors'];
for p in paths:
 f=safe_open(p,framework='numpy'); ks=set(f.keys()); print(p, len(ks), sorted(k for k in ks if k.startswith('r_embedder') or k.startswith('loop_fuse') or 'freqs_' in k))\"" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 7ms:
preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors 669 ['feat_rope.freqs_cos', 'feat_rope.freqs_sin', 'r_embedder.mlp.0.bias', 'r_embedder.mlp.0.weight', 'r_embedder.mlp.2.bias', 'r_embedder.mlp.2.weight']
preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors 665 ['feat_rope.freqs_cos', 'feat_rope.freqs_sin']

exec
/bin/bash -lc 'PYTHONDONTWRITEBYTECODE=1 /home/cvlab20/anaconda3/envs/vbench/bin/python -c "import torch,timm; from models.lightningdit import LightningDiT; print(torch.__version__, timm.__version__)"' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc 'PYTHONDONTWRITEBYTECODE=1 /home/cvlab20/anaconda3/envs/pho_tair/bin/python -c "import torch,timm; from models.lightningdit import LightningDiT; print(torch.__version__, timm.__version__)"' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 1482ms:
Traceback (most recent call last):
  File "<string>", line 1, in <module>
  File "/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/site-packages/timm/__init__.py", line 2, in <module>
    from .layers import is_scriptable, is_exportable, set_scriptable, set_exportable
  File "/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/site-packages/timm/layers/__init__.py", line 7, in <module>
    from .classifier import ClassifierHead, create_classifier, NormMlpClassifierHead
  File "/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/site-packages/timm/layers/classifier.py", line 15, in <module>
    from .create_norm import get_norm_layer
  File "/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/site-packages/timm/layers/create_norm.py", line 14, in <module>
    from torchvision.ops.misc import FrozenBatchNorm2d
  File "/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/site-packages/torchvision/__init__.py", line 6, in <module>
    from torchvision import _meta_registrations, datasets, io, models, ops, transforms, utils
  File "/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/site-packages/torchvision/models/__init__.py", line 2, in <module>
    from .convnext import *
  File "/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/site-packages/torchvision/models/convnext.py", line 8, in <module>
    from ..ops.misc import Conv2dNormActivation, Permute
  File "/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/site-packages/torchvision/ops/__init__.py", line 23, in <module>
    from .poolers import MultiScaleRoIAlign
  File "/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/site-packages/torchvision/ops/poolers.py", line 10, in <module>
    from .roi_align import roi_align
  File "/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/site-packages/torchvision/ops/roi_align.py", line 4, in <module>
    import torch._dynamo
  File "/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/site-packages/torch/_dynamo/__init__.py", line 2, in <module>
    from . import allowed_functions, convert_frame, eval_frame, resume_execution
  File "/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/site-packages/torch/_dynamo/allowed_functions.py", line 30, in <module>
    from .utils import hashable, is_safe_constant, NP_SUPPORTED_MODULES
  File "/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/site-packages/torch/_dynamo/utils.py", line 89, in <module>
    import torch.fx.experimental.symbolic_shapes
  File "/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/site-packages/torch/fx/experimental/symbolic_shapes.py", line 38, in <module>
    from torch.utils._sympy.functions import FloorDiv, Mod, IsNonOverlappingAndDenseIndicator
  File "/home/cvlab20/anaconda3/envs/pho_tair/lib/python3.10/site-packages/torch/utils/_sympy/functions.py", line 1, in <module>
    import sympy
ModuleNotFoundError: No module named 'sympy'

 exited 1 in 2470ms:
Traceback (most recent call last):
  File "<string>", line 1, in <module>
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/timm/__init__.py", line 2, in <module>
    from .layers import is_scriptable, is_exportable, set_scriptable, set_exportable
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/timm/layers/__init__.py", line 8, in <module>
    from .classifier import create_classifier, ClassifierHead, NormMlpClassifierHead, ClNormMlpClassifierHead
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/timm/layers/classifier.py", line 15, in <module>
    from .create_norm import get_norm_layer
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/timm/layers/create_norm.py", line 14, in <module>
    from torchvision.ops.misc import FrozenBatchNorm2d
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/torchvision/__init__.py", line 10, in <module>
    from torchvision import _meta_registrations, datasets, io, models, ops, transforms, utils  # usort:skip
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/torchvision/models/__init__.py", line 2, in <module>
    from .convnext import *
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/torchvision/models/convnext.py", line 8, in <module>
    from ..ops.misc import Conv2dNormActivation, Permute
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/torchvision/ops/__init__.py", line 23, in <module>
    from .poolers import MultiScaleRoIAlign
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/torchvision/ops/poolers.py", line 10, in <module>
    from .roi_align import roi_align
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/torchvision/ops/roi_align.py", line 7, in <module>
    from torch._dynamo.utils import is_compile_supported
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/torch/_dynamo/__init__.py", line 3, in <module>
    from . import convert_frame, eval_frame, resume_execution
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/torch/_dynamo/convert_frame.py", line 53, in <module>
    from . import config, exc, trace_rules
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/torch/_dynamo/trace_rules.py", line 46, in <module>
    from .variables import (
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/torch/_dynamo/variables/__init__.py", line 2, in <module>
    from .builtin import BuiltinVariable
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/torch/_dynamo/variables/builtin.py", line 47, in <module>
    from .ctx_manager import EventVariable, StreamVariable
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/torch/_dynamo/variables/ctx_manager.py", line 22, in <module>
    from .functions import (
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/torch/_dynamo/variables/functions.py", line 31, in <module>
    from torch.distributed._composable.fsdp import _fsdp_param_group
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/torch/distributed/_composable/__init__.py", line 3, in <module>
    from .fully_shard import fully_shard
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/torch/distributed/_composable/fully_shard.py", line 10, in <module>
    from torch.distributed.fsdp._common_utils import _FSDPState
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/torch/distributed/fsdp/__init__.py", line 1, in <module>
    from ._flat_param import FlatParameter as FlatParameter
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/torch/distributed/fsdp/_flat_param.py", line 47, in <module>
    from ._fsdp_extensions import (
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/torch/distributed/fsdp/_fsdp_extensions.py", line 6, in <module>
    from torch.distributed._shard.sharded_tensor.api import ShardedTensor
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/torch/distributed/_shard/__init__.py", line 1, in <module>
    from .api import _shard_tensor, load_with_process_group, shard_module, shard_parameter
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/torch/distributed/_shard/api.py", line 9, in <module>
    from torch.distributed._shard.sharded_tensor import ShardedTensor
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/torch/distributed/_shard/sharded_tensor/__init__.py", line 8, in <module>
    from .api import (
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/torch/distributed/_shard/sharded_tensor/api.py", line 31, in <module>
    from .reshard import reshard_local_shard, reshuffle_local_shard
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/torch/distributed/_shard/sharded_tensor/reshard.py", line 14, in <module>
    from torch.distributed.nn.functional import all_to_all, all_to_all_single
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/torch/distributed/nn/__init__.py", line 7, in <module>
    from .api.remote_module import RemoteModule
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/torch/distributed/nn/api/remote_module.py", line 26, in <module>
    from torch.distributed.nn.jit import instantiator
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/site-packages/torch/distributed/nn/jit/instantiator.py", line 20, in <module>
    _TEMP_DIR = tempfile.TemporaryDirectory()
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/tempfile.py", line 835, in __init__
    self.name = mkdtemp(suffix, prefix, dir)
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/tempfile.py", line 373, in mkdtemp
    prefix, suffix, dir, output_type = _sanitize_params(prefix, suffix, dir)
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/tempfile.py", line 126, in _sanitize_params
    dir = gettempdir()
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/tempfile.py", line 315, in gettempdir
    return _os.fsdecode(_gettempdir())
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/tempfile.py", line 308, in _gettempdir
    tempdir = _get_default_tempdir()
  File "/home/cvlab20/anaconda3/envs/vbench/lib/python3.10/tempfile.py", line 223, in _get_default_tempdir
    raise FileNotFoundError(_errno.ENOENT,
FileNotFoundError: [Errno 2] No usable temporary directory found in ['/tmp', '/var/tmp', '/usr/tmp', '/mnt/sde/hyunbin/LoopedVOSR/VOSR']

exec
/bin/bash -lc 'git diff --numstat HEAD -- models/lightningdit.py vosr.py train_vosr_distill.py; git status --porcelain=v2 -- configs/looped tools/make_satext_list.py tests/test_looped.py tests/gpu_zero_fuse_equiv.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
66	25	models/lightningdit.py
145	17	train_vosr_distill.py
48	11	vosr.py
1 .A N... 000000 000000 100644 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 configs/looped/A_c1.yml
1 .A N... 000000 000000 100644 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 configs/looped/A_loop.yml
1 .A N... 000000 000000 100644 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 configs/looped/B_c1.yml
1 .A N... 000000 000000 100644 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 configs/looped/B_loop.yml
1 .A N... 000000 000000 100644 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 configs/looped/C_c1.yml
1 .A N... 000000 000000 100644 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 configs/looped/C_loop.yml
1 .A N... 000000 000000 100644 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 configs/looped/satext_train_dataset.txt
1 .A N... 000000 000000 100644 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 tests/gpu_zero_fuse_equiv.py
1 .A N... 000000 000000 100644 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 tests/test_looped.py
1 .A N... 000000 000000 100644 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 tools/make_satext_list.py
? configs/looped/A_loop_rms.yml

exec
/bin/bash -lc "nl -ba reviews/gate2_train_r2_prompt.md | sed -n '1,120p'; git diff --no-ext-diff HEAD -- tests/gpu_zero_fuse_equiv.py tests/test_looped.py configs/looped | rg -n 'save_full_state|strict_init|resume_event|step_log_terms|check_resume|gpu_zero|FAIL|strict' -C 4" in /mnt/sde/hyunbin/LoopedVOSR
 exited 1 in 0ms:
     1	You are the independent, adversarial code reviewer for the TRAINING side of the "Looped VOSR" experiment, round 2 (confirmation of fixes). You reviewed this code in round 1; the author (a different model family) has responded to your five findings. Verify the fixes against the code on disk. Do not take the author's word for anything.
     2	
     3	Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (upstream = HEAD 516f292, nothing committed on top). Scope: `git -C /mnt/sde/hyunbin/LoopedVOSR/VOSR diff HEAD -- models/lightningdit.py vosr.py train_vosr_distill.py`, plus new files `configs/looped/*`, `tools/make_satext_list.py`, `tests/test_looped.py`, `tests/gpu_zero_fuse_equiv.py`. Specification: /mnt/sde/hyunbin/LoopedVOSR/plan.md sections 5.1, 5.3, 5.4, 11. Your round-1 report: /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_train_r1_out.md (final answer near the end of the file).
     4	Out of scope: `eval_looped.py`, `looped_eval/`, `stage0/`, `tests/test_eval_core.py`.
     5	
     6	Author's response to round 1:
     7	- TR-01 (strict loading broke the unchanged upstream config): replaced by an opt-in key `strict_init` (default false = upstream's permissive load, nothing checked). With `strict_init: true` (set in all seven configs/looped/*.yml) `check_strict_init` requires a looped run to miss exactly `loop_fuse.weight`/`loop_fuse.bias` and a control to miss nothing, RoPE buffers excluded, any unexpected or skipped key raises.
     8	- TR-02 (resume restarts data order / crops, pairing lost): accepted as a documented limitation by the project lead; NOT fixed with a stateful dataloader. Instead every resume appends one line to `<output_dir>/<exp_name>/resume_events.jsonl` and logs a warning, so the analysis can tell which runs lost pairing. Judge only whether the marker is written correctly and cannot be missed; do not re-raise the limitation itself.
     9	- TR-03 (`_resume` naming trap): upstream naming untouched by decision; a guard `check_resume_ckpt` raises when `strict_init` is true and `resume_ckpt` is not None (including ""), telling the user to rerun the identical command for auto-resume.
    10	- TR-04 (step log was rank-0-local): `step_log_terms()` averages over accumulation micro-batches per rank, then `accelerator.reduce(..., reduction="mean")` across ranks on every optimizer step; only the main process writes; built from detached tensors, no RNG draws.
    11	- TR-05 (GPU equivalence script could not fail): now asserts max|diff| == 0 for n_loops in {1,2,4,8}, both forward paths, fp32 and bf16, and the expected missing keys; exits non-zero otherwise.
    12	
    13	Your tasks:
    14	1. For each of TR-01..TR-05: is the fix present, correct, and complete? Quote file:line. Mark each RESOLVED, PARTIAL (say what remains) or NOT RESOLVED.
    15	2. Regressions: did any fix change training behaviour for the pilot configs (model, losses, optimizer construction, n_loops draw, RNG consumption, DDP behaviour, checkpoint contents) or the upstream-default path? In particular: does the cross-rank reduction in the step log add collective calls that could deadlock or desynchronise when ranks disagree on whether an optimizer step happened; can it run on a rank where the logged tensors are missing; does it touch the autograd graph?
    16	3. Anything NEW and material that you can now see (BLOCKER/MAJOR only; no new minors, no style).
    17	
    18	Format: one block per finding id with status and evidence; then "Regressions" and "New issues" (say "none" if none). Finish with a final line that begins with the token `G2T-R2-VERDICT-P8D3:` followed by a space and exactly one word, PASS or FINDINGS. PASS means every round-1 item is RESOLVED (TR-02 judged on the marker only) and there are no new BLOCKER/MAJOR issues.
warning: Not a git repository. Use --no-index to compare two paths outside a working tree
usage: git diff --no-index [<options>] <path> <path>

Diff output format options
    -p, --patch           generate patch
    -s, --no-patch        suppress diff output
    -u                    generate patch
    -U, --unified[=<n>]   generate diffs with <n> lines context
    -W, --function-context
                          generate diffs with <n> lines context
    --raw                 generate the diff in raw format
    --patch-with-raw      synonym for '-p --raw'
    --patch-with-stat     synonym for '-p --stat'
    --numstat             machine friendly --stat
    --shortstat           output only the last line of --stat
    -X, --dirstat[=<param1,param2>...]
                          output the distribution of relative amount of changes for each sub-directory
    --cumulative          synonym for --dirstat=cumulative
    --dirstat-by-file[=<param1,param2>...]
                          synonym for --dirstat=files,param1,param2...
    --check               warn if changes introduce conflict markers or whitespace errors
    --summary             condensed summary such as creations, renames and mode changes
    --name-only           show only names of changed files
    --name-status         show only names and status of changed files
    --stat[=<width>[,<name-width>[,<count>]]]
                          generate diffstat
    --stat-width <width>  generate diffstat with a given width
    --stat-name-width <width>
                          generate diffstat with a given name width
    --stat-graph-width <width>
                          generate diffstat with a given graph width
    --stat-count <count>  generate diffstat with limited lines
    --compact-summary     generate compact summary in diffstat
    --binary              output a binary diff that can be applied
    --full-index          show full pre- and post-image object names on the "index" lines
    --color[=<when>]      show colored diff
    --ws-error-highlight <kind>
                          highlight whitespace errors in the 'context', 'old' or 'new' lines in the diff
    -z                    do not munge pathnames and use NULs as output field terminators in --raw or --numstat
    --abbrev[=<n>]        use <n> digits to display object names
    --src-prefix <prefix>
                          show the given source prefix instead of "a/"
    --dst-prefix <prefix>
                          show the given destination prefix instead of "b/"
    --line-prefix <prefix>
                          prepend an additional prefix to every line of output
    --no-prefix           do not show any source or destination prefix
    --inter-hunk-context <n>
                          show context between diff hunks up to the specified number of lines
    --output-indicator-new <char>
                          specify the character to indicate a new line instead of '+'
    --output-indicator-old <char>
                          specify the character to indicate an old line instead of '-'
    --output-indicator-context <char>
                          specify the character to indicate a context instead of ' '

Diff rename options
    -B, --break-rewrites[=<n>[/<m>]]
                          break complete rewrite changes into pairs of delete and create
    -M, --find-renames[=<n>]
                          detect renames
    -D, --irreversible-delete
                          omit the preimage for deletes
    -C, --find-copies[=<n>]
                          detect copies
    --find-copies-harder  use unmodified files as source to find copies
    --no-renames          disable rename detection
    --rename-empty        use empty blobs as rename source
    --follow              continue listing the history of a file beyond renames
    -l <n>                prevent rename/copy detection if the number of rename/copy targets exceeds given limit

Diff algorithm options
    --minimal             produce the smallest possible diff
    -w, --ignore-all-space
                          ignore whitespace when comparing lines
    -b, --ignore-space-change
                          ignore changes in amount of whitespace
    --ignore-space-at-eol
                          ignore changes in whitespace at EOL
    --ignore-cr-at-eol    ignore carrier-return at the end of line
    --ignore-blank-lines  ignore changes whose lines are all blank
    -I, --ignore-matching-lines <regex>
                          ignore changes whose all lines match <regex>
    --indent-heuristic    heuristic to shift diff hunk boundaries for easy reading
    --patience            generate diff using the "patience diff" algorithm
    --histogram           generate diff using the "histogram diff" algorithm
    --diff-algorithm <algorithm>
                          choose a diff algorithm
    --anchored <text>     generate diff using the "anchored diff" algorithm
    --word-diff[=<mode>]  show word diff, using <mode> to delimit changed words
    --word-diff-regex <regex>
                          use <regex> to decide what a word is
    --color-words[=<regex>]
                          equivalent to --word-diff=color --word-diff-regex=<regex>
    --color-moved[=<mode>]
                          moved lines of code are colored differently
    --color-moved-ws <mode>
                          how white spaces are ignored in --color-moved

Other diff options
    --relative[=<prefix>]
                          when run from subdir, exclude changes outside and show relative paths
    -a, --text            treat all files as text
    -R                    swap two inputs, reverse the diff
    --exit-code           exit with 1 if there were differences, 0 otherwise
    --quiet               disable all output of the program
    --ext-diff            allow an external diff helper to be executed
    --textconv            run external text conversion filters when comparing binary files
    --ignore-submodules[=<when>]
                          ignore changes to submodules in the diff generation
    --submodule[=<format>]
                          specify how differences in submodules are shown
    --ita-invisible-in-index
                          hide 'git add -N' entries from the index
    --ita-visible-in-index
                          treat 'git add -N' entries as real in the index
    -S <string>           look for differences that change the number of occurrences of the specified string
    -G <regex>            look for differences that change the number of occurrences of the specified regex
    --pickaxe-all         show all changes in the changeset with -S or -G
    --pickaxe-regex       treat <string> in -S as extended POSIX regular expression
    -O <file>             control the order in which files appear in the output
    --rotate-to <path>    show the change in the specified path first
    --skip-to <path>      skip the output to the specified path
    --find-object <object-id>
                          look for differences that change the number of occurrences of the specified object
    --diff-filter [(A|C|D|M|R|T|U|X|B)...[*]]
                          select files by diff type
    --output <file>       Output to a specific file


exec
/bin/bash -lc "nl -ba plan.md | sed -n '145,205p'; for f in configs/looped/*.yml; do echo \""'$f"; nl -ba "$f" | sed -n '"'88,125p'; done" in /mnt/sde/hyunbin/LoopedVOSR
 succeeded in 0ms:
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
configs/looped/*.yml
nl: 'configs/looped/*.yml': No such file or directory

exec
/bin/bash -lc "rg -n 'save_full_state|resume_events|strict_init|step_log_terms|check_resume_ckpt' reviews/gate2_train_r1_out.md | tail -100" in /mnt/sde/hyunbin/LoopedVOSR
 succeeded in 0ms:
2025:+                       inloop_eval=True, step_log=None, save_full_state=True,
2610:+                    if args.save_full_state:
3111:   344	                       inloop_eval=True, step_log=None, save_full_state=True,
3687:   918	                    if args.save_full_state:
4324:   116	save_full_state: true
4441:   116	save_full_state: true
4559:   117	save_full_state: true
4676:   116	save_full_state: true
4793:   116	save_full_state: true
4910:   116	save_full_state: true
5027:   116	save_full_state: true
5546: d=yaml.safe_load(open(f)); print(os.path.basename(f), d['loss_set'],d['loop'],d['train_batch_size'],d['gradient_accumulation_steps'],d.get('loop_state_norm','none'),d.get('loop_fuse_lr_mult',1.0),d['save_full_state'],d['output_dir'])
7415:+save_full_state: true
8782:   344	                       inloop_eval=True, step_log=None, save_full_state=True,
9757:   918	                    if args.save_full_state:

exec
/bin/bash -lc 'for f in configs/looped/*.yml; do echo "$f"; nl -ba "$f" | sed -n '"'88,125p'; done" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
configs/looped/A_c1.yml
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
configs/looped/A_loop.yml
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
configs/looped/A_loop_rms.yml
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
   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms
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
   113	loop_state_norm: rms
   114	lambda_recon: 0.5
   115	inloop_eval: false
   116	step_log: step_log.jsonl
   117	save_full_state: true
   118	strict_init: true
configs/looped/B_c1.yml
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
configs/looped/B_loop.yml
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
configs/looped/C_c1.yml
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
configs/looped/C_loop.yml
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

exec
/bin/bash -lc 'du -sh /mnt/sde/hyunbin/LoopedVOSR 2>/dev/null; df -h /mnt/sde /mnt/sdf 2>/dev/null' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 188ms:
21G	/mnt/sde/hyunbin/LoopedVOSR
Filesystem      Size  Used Avail Use% Mounted on
/dev/sdd        7.3T  7.0T  273G  97% /mnt/sde
/dev/sde        3.6T  3.1T  587G  84% /mnt/sdf

exec
/bin/bash -lc 'git rev-parse --short HEAD && git rev-parse HEAD && git diff --check HEAD -- models/lightningdit.py vosr.py train_vosr_distill.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
516f292
516f292b99cf23c76fdc33351e86dc4f97711fe8

exec
/bin/bash -lc "nl -ba train_vosr_distill.py | sed -n '343,392p'; nl -ba train_vosr_distill.py | sed -n '740,779p'; nl -ba train_vosr_distill.py | sed -n '864,955p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
   343	LOOPED_DEFAULTS = dict(loss_set='B', loop=False, loop_max_depth=4, lambda_recon=0.5,
   344	                       inloop_eval=True, step_log=None, save_full_state=True,
   345	                       loop_state_norm='none', loop_fuse_lr_mult=1.0, strict_init=False)
   346	
   347	ROPE_BUFFERS = {'feat_rope.freqs_cos', 'feat_rope.freqs_sin'}  # skipped by the loader on purpose
   348	
   349	
   350	def check_strict_init(missing_keys, unexpected_keys, skipped_keys, loop):
   351	    """strict_init: a looped student misses exactly loop_fuse.*, a control misses nothing
   352	    (rope buffers excluded); no unexpected or skipped keys in either case."""
   353	    missing = set(missing_keys) - ROPE_BUFFERS
   354	    expected = {'loop_fuse.weight', 'loop_fuse.bias'} if loop else set()
   355	    if missing != expected or unexpected_keys or skipped_keys:
   356	        raise ValueError(f"strict_init: pretrained load mismatch: missing={sorted(missing)} expected={sorted(expected)} "
   357	                         f"unexpected={list(unexpected_keys)} skipped={list(skipped_keys)}")
   358	
   359	
   360	def check_resume_ckpt(args):
   361	    """Our configs (strict_init) must auto-resume: upstream appends '_resume' to exp_name whenever
   362	    resume_ckpt is not None, which silently moves the output directory."""
   363	    if args.strict_init and getattr(args, 'resume_ckpt', None) is not None:
   364	        raise ValueError("resume_ckpt is set (adds '_resume' to the output dir). To resume, leave resume_ckpt "
   365	                         "unset and rerun the identical command: the latest checkpoint is found automatically.")
   366	
   367	
   368	def resume_event(step, resume_path, num_processes, local_batch_size, args):
   369	    return {"resumed_from_step": int(step), "resume_path": str(resume_path), "unix_time": time.time(),
   370	            "time": time.strftime('%Y-%m-%d %H:%M:%S %Z'), "num_processes": int(num_processes),
   371	            "local_batch_size": int(local_batch_size), "train_batch_size": args.train_batch_size,
   372	            "gradient_accumulation_steps": args.gradient_accumulation_steps,
   373	            "global_batch_per_optimizer_step": int(local_batch_size) * int(num_processes) * args.gradient_accumulation_steps}
   374	
   375	
   376	def step_log_terms(step_terms, reduce_mean):
   377	    """Mean of each logged term over this process's accumulation micro-batches, then over processes
   378	    (reduce_mean: one collective on a stacked, detached tensor; called on every rank)."""
   379	    keys = list(step_terms[0])
   380	    local = torch.stack([torch.stack([d[k].detach().float() for d in step_terms]).mean() for k in keys])
   381	    return dict(zip(keys, reduce_mean(local).tolist()))
   382	
   383	
   384	def optimizer_params(model, lr, loop_fuse_lr_mult=1.0):
   385	    """Parameters for the optimizer: model.parameters() exactly as upstream when the multiplier is 1,
   386	    else two groups with loop_fuse.* at lr * loop_fuse_lr_mult."""
   387	    if loop_fuse_lr_mult == 1.0:
   388	        return model.parameters()
   389	    fuse = [p for n, p in model.named_parameters() if n.startswith('loop_fuse.')]
   390	    assert fuse, "loop_fuse_lr_mult != 1 requires loop: true"
   391	    rest = [p for n, p in model.named_parameters() if not n.startswith('loop_fuse.')]
   392	    return [{'params': rest}, {'params': fuse, 'lr': lr * loop_fuse_lr_mult}]
   740	    if resume_path:
   741	        global_step = current_step
   742	        if accelerator.is_main_process:
   743	            logger.info(f"Loading state from {resume_path}")
   744	        accelerator.load_state(resume_path)
   745	        if accelerator.is_main_process:
   746	            # Resume restarts the shuffled DataLoader / worker crop streams: the run is no longer
   747	            # sample-paired with its partner from this step on. Record it for the analysis.
   748	            with open(os.path.join(args.output_dir, "resume_events.jsonl"), "a") as f:
   749	                f.write(json.dumps(resume_event(current_step, resume_path, accelerator.num_processes, local_batch_size, args)) + "\n")
   750	            logger.warning(f"RESUMED at step {current_step}: data order/crops restart, so loop/control pairing is lost "
   751	                           f"from here (logged to resume_events.jsonl)")
   752	    elif args.pretrained_ckpt:
   753	        pretrained_path = args.pretrained_ckpt
   754	        if accelerator.is_main_process:
   755	            print(f'=======> Loading pretrained weights from {pretrained_path}')
   756	        
   757	        from safetensors.torch import load_file
   758	
   759	        if pretrained_path.endswith(".safetensors"):
   760	            state_dict = load_file(pretrained_path)
   761	        else:
   762	            state_dict = torch.load(pretrained_path, map_location="cpu")
   763	
   764	        unwrapped_model = accelerator.unwrap_model(model)
   765	        load_msg, skipped_keys = load_model_weights_with_interpolation(accelerator, unwrapped_model, state_dict, model_name="Main Model")
   766	        if args.strict_init:  # off by default: upstream configs load ms weights into the student (r_embedder missing)
   767	            check_strict_init(load_msg.missing_keys, load_msg.unexpected_keys, skipped_keys, args.loop)
   768	
   769	        if args.use_ema:
   770	            if accelerator.is_main_process:
   771	                print("=======> Re-initializing EMA from loaded model weights")
   772	            ema.load_state_dict(unwrapped_model.state_dict())
   773	
   774	        global_step = 0
   775	        if accelerator.is_main_process:
   776	            print("=======> Optimizer and Scheduler reset. Global step set to 0.")
   777	    else:
   778	        global_step = 0
   779	        
   864	    gc.disable()
   865	    step_terms, step_t0 = [], time.time()
   866	    
   867	    while global_step < args.max_train_steps:
   868	        epoch += 1
   869	        
   870	        if epoch > 1:
   871	            gc.collect()
   872	            torch.cuda.empty_cache()
   873	            
   874	        for batch in train_dataloader:
   875	
   876	            hq = batch["hq"].to(accelerator.device, non_blocking=True)
   877	            with torch.no_grad():
   878	                _, lq = degradation.degrade_process(hq, resize_bak=True)
   879	                hq, lq = hq*2-1, lq*2-1
   880	
   881	            with torch.no_grad():
   882	                with accelerator.autocast():
   883	                    raw_image = (0.5*lq + 0.5)*255 
   884	                    raw_image_ = preprocess_raw_image(raw_image, args)
   885	                    features, x_norm = unwrapped_venc.forward_with_features(raw_image_)
   886	                    z = [v for k, v in features.items() if k.startswith('layer_')]
   887	                    z[-1] = x_norm
   888	                    z = [z[i] for i in args.layer_dinov2b_list]
   889	                    
   890	            with accelerator.accumulate(model):
   891	                if global_step >= args.max_train_steps:
   892	                    break
   893	                    
   894	                hq_pix = hq  # ground-truth pixels in [-1, 1] (loss sets A/C)
   895	                n_loops = sample_n_loops(args.seed or 0, global_step, args.loop_max_depth) if args.loop else 1
   896	                with torch.no_grad():
   897	                    combined = torch.cat([lq, hq], dim=0)
   898	                    if args.ae_type == 'qwen':
   899	                        combined_latent = (unwrapped_model_ae.encode(combined).latent_dist.sample() - latents_mean) * latents_std
   900	                    elif args.ae_type == 'sd2':
   901	                        combined_latent = unwrapped_model_ae.encode(combined.to(unwrapped_model_ae.dtype)).latent_dist.sample() * unwrapped_model_ae.config.scaling_factor
   902	                    lq, hq = combined_latent.chunk(2, dim=0)
   903	                
   904	                terms = {}
   905	                with accelerator.autocast():
   906	                    if args.loss_set == 'A':
   907	                        loss, terms = vosr.loss_recon_onestep(model, lq, z, hq_pix, decode_fn, lpips_loss_fn, n_loops=n_loops)
   908	                        loss_backward = loss
   909	                    elif args.loss_set == 'C':
   910	                        assert args.distill_type == 'rcgm'
   911	                        loss, loss_backward, terms = vosr.loss_set_c(model, lq, hq, z, model_tea, hq_pix, decode_fn, lpips_loss_fn,
   912	                                                                     n_loops=n_loops, lambda_recon=args.lambda_recon)
   913	                    elif args.distill_type == 'shortcut':
   914	                        assert not args.loop, "looping is implemented for the rcgm loss only"
   915	                        loss, loss_backward = vosr.loss_fm_distill_shortcut_improved(model, lq, hq, z, model_tea=model_tea)
   916	                    elif args.distill_type == 'rcgm':
   917	                        loss, loss_backward, terms = vosr.loss_fm_distill_rcgm_improved(model, lq, hq, z, model_tea=model_tea,
   918	                                                                                         n_loops=n_loops, return_terms=True)
   919	                    else:
   920	                        raise ValueError(f"Invalid distill type: {args.distill_type}")
   921	                if args.step_log:
   922	                    step_terms.append({"loss": loss.detach(), **terms})
   923	
   924	                # Backward and optimize
   925	                accelerator.backward(loss_backward)
   926	                
   927	                if accelerator.sync_gradients and args.max_grad_norm > 0:
   928	                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
   929	                
   930	                optimizer.step()
   931	                optimizer.zero_grad(set_to_none=True)
   932	
   933	                if accelerator.sync_gradients:
   934	                    update_ema(ema, accelerator.unwrap_model(model), args.ema_decay)
   935	                    # update_ema(ema, model)
   936	                
   937	            # Checks if the accelerator has performed an optimization step behind the scenes
   938	            if accelerator.sync_gradients:
   939	                lr_scheduler.step()              
   940	                progress_bar.update(1)
   941	                if args.step_log:  # every rank joins the reduction; the main process writes
   942	                    terms_mean = step_log_terms(step_terms, lambda t: accelerator.reduce(t, reduction="mean"))
   943	                if args.step_log and accelerator.is_main_process:
   944	                    rec = {"step": global_step, "n_loops": n_loops, **terms_mean}
   945	                    now = time.time()
   946	                    rec["sec_per_step"] = now - step_t0
   947	                    rec["max_mem_alloc_gb"] = torch.cuda.max_memory_allocated() / 2**30
   948	                    with open(args.step_log, "a") as f:
   949	                        f.write(json.dumps(rec) + "\n")
   950	                    step_t0 = now
   951	                step_terms = []
   952	                global_step += 1
   953	                if global_step % args.checkpointing_steps == 0 and global_step > 0:
   954	                    accelerator.wait_for_everyone()
   955	                    gc.collect()

exec
/bin/bash -lc "nl -ba tests/gpu_zero_fuse_equiv.py | sed -n '16,52p'; nl -ba tests/test_looped.py | sed -n '433,530p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
    16	def build(loop_fuse):
    17	    m = LightningDiT(input_size=args.resolution // 8, patch_size=args.patch_size, in_channels=8, out_channels=4,
    18	                     hidden_size=args.dim, depth=args.depth, num_heads=args.num_heads, mlp_ratio=args.mlp_ratio,
    19	                     z_dims=args.enc_dim, encdim_ratio=args.encdim_ratio, auxiliary_time_cond=True,
    20	                     use_qknorm=args.use_qknorm, use_swiglu=args.use_swiglu, use_rope=args.use_rope,
    21	                     use_rmsnorm=args.use_rmsnorm, wo_shift=args.wo_shift,
    22	                     num_fused_layers=len(args.layer_dinov2b_list), loop_fuse=loop_fuse)
    23	    msg = m.load_state_dict(sd, strict=False)
    24	    print(f'loop_fuse={loop_fuse}: missing={msg.missing_keys} unexpected={msg.unexpected_keys}')
    25	    expected = ['loop_fuse.bias', 'loop_fuse.weight'] if loop_fuse else []
    26	    if sorted(msg.missing_keys) != expected or msg.unexpected_keys:
    27	        sys.exit(f'FAIL load keys: missing={msg.missing_keys} unexpected={msg.unexpected_keys}')
    28	    return m.cuda().eval()
    29	
    30	
    31	m0, m1 = build(False), build(True)
    32	g = torch.Generator(device='cuda').manual_seed(0)
    33	B = 2
    34	x = torch.randn(B, 8, 64, 64, device='cuda', generator=g)
    35	z = [torch.randn(B, 1024, 768, device='cuda', generator=g)]
    36	t = torch.ones(B, device='cuda')
    37	r = torch.zeros(B, device='cuda')
    38	failures = []
    39	with torch.no_grad():
    40	    for dtype_name, ctx in [('fp32', torch.autocast('cuda', enabled=False)),
    41	                            ('bf16-autocast', torch.autocast('cuda', dtype=torch.bfloat16))]:
    42	        with ctx:
    43	            ref = m0(x, t, r, z).float()
    44	            ref_flex = m0.forward_flexible(x, t, r, z).float()
    45	            for n in (1, 2, 4, 8):
    46	                d = (m1(x, t, r, z, n_loops=n).float() - ref).abs().max().item()
    47	                df = (m1.forward_flexible(x, t, r, z, n_loops=n).float() - ref_flex).abs().max().item()
    48	                print(f'{dtype_name} n_loops={n}: max|diff| forward={d:.3e} forward_flexible={df:.3e} (|ref| max {ref.abs().max().item():.3f})')
    49	                failures += [f'{dtype_name} n_loops={n} {name} max|diff|={v:.3e}' for name, v in (('forward', d), ('forward_flexible', df)) if v != 0]
    50	if failures:
    51	    sys.exit('FAIL zero-fuse equivalence (exact equality expected):\n' + '\n'.join(failures))
    52	print('PASS: zero-fuse equivalence exact for every n_loops, both forward paths, fp32 and bf16')
   433	# ---------------- review round 1: strict_init, resume guard/event, reduced step log ----------------
   434	
   435	def _train_mod():
   436	    import train_vosr_distill
   437	    return train_vosr_distill
   438	
   439	
   440	def test_strict_init_both_ways():
   441	    T = _train_mod()
   442	    rope = ["feat_rope.freqs_cos", "feat_rope.freqs_sin"]
   443	    fuse = ["loop_fuse.weight", "loop_fuse.bias"]
   444	    T.check_strict_init(rope + fuse, [], [], loop=True)          # looped: exactly loop_fuse.* missing
   445	    T.check_strict_init(rope, [], [], loop=False)                # control: nothing missing
   446	    rembed = ["r_embedder.mlp.0.weight", "r_embedder.mlp.0.bias", "r_embedder.mlp.2.weight", "r_embedder.mlp.2.bias"]
   447	    for missing, unexpected, skipped, loop in [
   448	            (rope, [], [], True),                    # looped but loop_fuse came from the checkpoint
   449	            (rope + fuse, [], [], False),            # control missing loop_fuse
   450	            (rope + rembed, [], [], False),          # upstream config: ms weights into the student
   451	            (rope + fuse + rembed, [], [], True),
   452	            (rope, ["x"], [], False), (rope, [], ["teacher_only.w"], False)]:
   453	        with pytest.raises(ValueError):
   454	            T.check_strict_init(missing, unexpected, skipped, loop)
   455	    # default (strict_init false) is upstream's permissive load: the check is not called at all
   456	    assert T.LOOPED_DEFAULTS["strict_init"] is False
   457	
   458	
   459	def test_strict_init_against_real_state_dicts():
   460	    T = _train_mod()
   461	    m0, _ = _models()
   462	    sd = m0.state_dict()
   463	    for loop in (False, True):
   464	        target = LightningDiT(**KW, loop_fuse=loop)
   465	        msg = target.load_state_dict({k: v for k, v in sd.items() if "rope" not in k}, strict=False)
   466	        T.check_strict_init(msg.missing_keys, msg.unexpected_keys, [], loop)
   467	
   468	
   469	def test_resume_guard():
   470	    T = _train_mod()
   471	    ns = SimpleNamespace
   472	    T.check_resume_ckpt(ns(strict_init=True, resume_ckpt=None))           # our configs: auto-resume
   473	    T.check_resume_ckpt(ns(strict_init=False, resume_ckpt="x/ckpt"))      # upstream behaviour untouched
   474	    T.check_resume_ckpt(ns(strict_init=False, resume_ckpt=""))
   475	    for v in ("", "/some/checkpoint-00002500"):
   476	        with pytest.raises(ValueError, match="rerun the identical command"):
   477	            T.check_resume_ckpt(ns(strict_init=True, resume_ckpt=v))
   478	
   479	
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
   511	
   512	        def reduce_mean(t):
   513	            t = t.clone()
   514	            dist.all_reduce(t)
   515	            return t / world
   516	        q.put((rank, T.step_log_terms(terms, reduce_mean)))
   517	    finally:
   518	        dist.destroy_process_group()
   519	
   520	
   521	def test_step_log_terms_reduced_across_ranks():
   522	    import torch.multiprocessing as mp
   523	    ctx = mp.get_context("spawn")
   524	    q = ctx.Queue()
   525	    procs = [ctx.Process(target=_reduce_worker, args=(r, 2, 29513, q)) for r in range(2)]
   526	    [p.start() for p in procs]
   527	    [p.join(180) for p in procs]
   528	    res = dict(q.get(timeout=10) for _ in procs)
   529	    # global mean of local means: ((0+1) + (1+1)) / 2 = 1.5 ; u: (0 + 10) / 2 = 5
   530	    assert res[0] == res[1] == {"loss": 1.5, "u": 5.0}

exec
/bin/bash -lc "nl -ba configs/looped/A_c1.yml | sed -n '108,120p'; nl -ba configs/looped/A_loop.yml | sed -n '108,120p'; nl -ba configs/looped/A_loop_rms.yml | sed -n '108,121p'; nl -ba configs/looped/B_c1.yml | sed -n '108,120p'; nl -ba configs/looped/B_loop.yml | sed -n '108,120p'; nl -ba configs/looped/C_c1.yml | sed -n '108,120p'; nl -ba configs/looped/C_loop.yml | sed -n '108,120p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 12ms:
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
   108	
   109	# ---- Looped VOSR keys ----
   110	loss_set: A
   111	loop: true
   112	loop_max_depth: 4
   113	loop_state_norm: rms
   114	lambda_recon: 0.5
   115	inloop_eval: false
   116	step_log: step_log.jsonl
   117	save_full_state: true
   118	strict_init: true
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

exec
/bin/bash -lc "sed -n '3600,3715p' reviews/gate2_train_r1_out.md" in /mnt/sde/hyunbin/LoopedVOSR
 succeeded in 0ms:
   832	            
   833	        for batch in train_dataloader:
   834	
   835	            hq = batch["hq"].to(accelerator.device, non_blocking=True)
   836	            with torch.no_grad():
   837	                _, lq = degradation.degrade_process(hq, resize_bak=True)
   838	                hq, lq = hq*2-1, lq*2-1
   839	
   840	            with torch.no_grad():
   841	                with accelerator.autocast():
   842	                    raw_image = (0.5*lq + 0.5)*255 
   843	                    raw_image_ = preprocess_raw_image(raw_image, args)
   844	                    features, x_norm = unwrapped_venc.forward_with_features(raw_image_)
   845	                    z = [v for k, v in features.items() if k.startswith('layer_')]
   846	                    z[-1] = x_norm
   847	                    z = [z[i] for i in args.layer_dinov2b_list]
   848	                    
   849	            with accelerator.accumulate(model):
   850	                if global_step >= args.max_train_steps:
   851	                    break
   852	                    
   853	                hq_pix = hq  # ground-truth pixels in [-1, 1] (loss sets A/C)
   854	                n_loops = sample_n_loops(args.seed or 0, global_step, args.loop_max_depth) if args.loop else 1
   855	                with torch.no_grad():
   856	                    combined = torch.cat([lq, hq], dim=0)
   857	                    if args.ae_type == 'qwen':
   858	                        combined_latent = (unwrapped_model_ae.encode(combined).latent_dist.sample() - latents_mean) * latents_std
   859	                    elif args.ae_type == 'sd2':
   860	                        combined_latent = unwrapped_model_ae.encode(combined.to(unwrapped_model_ae.dtype)).latent_dist.sample() * unwrapped_model_ae.config.scaling_factor
   861	                    lq, hq = combined_latent.chunk(2, dim=0)
   862	                
   863	                terms = {}
   864	                with accelerator.autocast():
   865	                    if args.loss_set == 'A':
   866	                        loss, terms = vosr.loss_recon_onestep(model, lq, z, hq_pix, decode_fn, lpips_loss_fn, n_loops=n_loops)
   867	                        loss_backward = loss
   868	                    elif args.loss_set == 'C':
   869	                        assert args.distill_type == 'rcgm'
   870	                        loss, loss_backward, terms = vosr.loss_set_c(model, lq, hq, z, model_tea, hq_pix, decode_fn, lpips_loss_fn,
   871	                                                                     n_loops=n_loops, lambda_recon=args.lambda_recon)
   872	                    elif args.distill_type == 'shortcut':
   873	                        assert not args.loop, "looping is implemented for the rcgm loss only"
   874	                        loss, loss_backward = vosr.loss_fm_distill_shortcut_improved(model, lq, hq, z, model_tea=model_tea)
   875	                    elif args.distill_type == 'rcgm':
   876	                        loss, loss_backward, terms = vosr.loss_fm_distill_rcgm_improved(model, lq, hq, z, model_tea=model_tea,
   877	                                                                                         n_loops=n_loops, return_terms=True)
   878	                    else:
   879	                        raise ValueError(f"Invalid distill type: {args.distill_type}")
   880	                if args.step_log:
   881	                    step_terms.append({"loss": loss.detach(), **terms})
   882	
   883	                # Backward and optimize
   884	                accelerator.backward(loss_backward)
   885	                
   886	                if accelerator.sync_gradients and args.max_grad_norm > 0:
   887	                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
   888	                
   889	                optimizer.step()
   890	                optimizer.zero_grad(set_to_none=True)
   891	
   892	                if accelerator.sync_gradients:
   893	                    update_ema(ema, accelerator.unwrap_model(model), args.ema_decay)
   894	                    # update_ema(ema, model)
   895	                
   896	            # Checks if the accelerator has performed an optimization step behind the scenes
   897	            if accelerator.sync_gradients:
   898	                lr_scheduler.step()              
   899	                progress_bar.update(1)
   900	                if args.step_log and accelerator.is_main_process:
   900	                if args.step_log and accelerator.is_main_process:
   901	                    rec = {"step": global_step, "n_loops": n_loops}
   902	                    for k in step_terms[0]:  # mean over accumulation micro-batches (this process)
   903	                        rec[k] = torch.stack([d[k].float() for d in step_terms]).mean().item()
   904	                    now = time.time()
   905	                    rec["sec_per_step"] = now - step_t0
   906	                    rec["max_mem_alloc_gb"] = torch.cuda.max_memory_allocated() / 2**30
   907	                    with open(args.step_log, "a") as f:
   908	                        f.write(json.dumps(rec) + "\n")
   909	                    step_t0 = now
   910	                step_terms = []
   911	                global_step += 1
   912	                if global_step % args.checkpointing_steps == 0 and global_step > 0:
   913	                    accelerator.wait_for_everyone()
   914	                    gc.collect()
   915	                    torch.cuda.empty_cache()
   916	                    ckpt_dir = f"{checkpoint_dir}/checkpoint-{global_step:08d}"
   917	                    
   918	                    if args.save_full_state:
   919	                        accelerator.save_state(ckpt_dir)
   920	                    
   921	                    if accelerator.is_main_process:
   922	                        import threading
   923	                        
   924	                        unwrapped_model = accelerator.unwrap_model(model)
   925	                        model_state_cpu = {k: v.cpu().clone() for k, v in unwrapped_model.state_dict().items()}
   926	                        ema_state_cpu = {k: v.cpu().clone() for k, v in ema.state_dict().items()} if args.use_ema else None
   927	                        
   928	                        def save_clean_weights(model_state, ema_state, save_dir):
   929	                            os.makedirs(save_dir, exist_ok=True)
   930	                            clean_model_dir = f"{save_dir}/clean_weights"
   931	                            os.makedirs(clean_model_dir, exist_ok=True)
   932	                            
   933	                            save_file(model_state, f"{clean_model_dir}/model.safetensors")
   934	                            if ema_state is not None:
   935	                                save_file(ema_state, f"{clean_model_dir}/ema_model.safetensors")
   936	                        
   937	                        save_thread = threading.Thread(
   938	                            target=save_clean_weights, 
   939	                            args=(model_state_cpu, ema_state_cpu, ckpt_dir),
   940	                            daemon=False  # avoid thread killed mid-write on process exit
   941	                        )
   942	                        save_thread.start()
   943	                        
   944	                    accelerator.wait_for_everyone()
   945	                    torch.cuda.empty_cache()
   946	                if args.inloop_eval and global_step % args.inference_steps == 1 and global_step > 0:

codex
All five response mechanisms match their claimed live paths. The scoped files also parse cleanly and have no diff-check errors; I inspected the released checkpoint headers directly (the one-step checkpoint contains the auxiliary-time keys and RoPE buffers, while the multi-step checkpoint lacks the four auxiliary-time keys). No new BLOCKER/MAJOR issue has surfaced.
exec
/bin/bash -lc "PYTHONDONTWRITEBYTECODE=1 python -c \"import glob,yaml,os; fs=sorted(glob.glob('configs/looped/*.yml')); assert len(fs)==7; rows=[]
for f in fs:
 d=yaml.safe_load(open(f)); assert d['strict_init'] is True; assert d['resume_ckpt'] is None; assert d['step_log']; rows.append((os.path.basename(f),d['strict_init'],d['resume_ckpt'],d['step_log']))
print(rows)\"" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
[('A_c1.yml', True, None, 'step_log.jsonl'), ('A_loop.yml', True, None, 'step_log.jsonl'), ('A_loop_rms.yml', True, None, 'step_log.jsonl'), ('B_c1.yml', True, None, 'step_log.jsonl'), ('B_loop.yml', True, None, 'step_log.jsonl'), ('C_c1.yml', True, None, 'step_log.jsonl'), ('C_loop.yml', True, None, 'step_log.jsonl')]

codex
### TR-01 — RESOLVED

`strict_init` defaults to false, preserving permissive upstream loading ([train_vosr_distill.py:343](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:343), [train_vosr_distill.py:82](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:82)). When enabled, `check_strict_init` excludes RoPE buffers, requires exactly `loop_fuse.{weight,bias}` for looped models and no missing keys for controls, and rejects unexpected/skipped keys ([train_vosr_distill.py:347](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:347), [train_vosr_distill.py:350](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:350)). The check is conditional at the actual pretrained-load site ([train_vosr_distill.py:765](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:765)).

All seven YAMLs enable it: the six primary configs at line 117 and RMS at line 118, e.g. [A_c1.yml:117](/mnt/sde/hyunbin/LoopedVOSR/VOSR/configs/looped/A_c1.yml:117), [B_loop.yml:117](/mnt/sde/hyunbin/LoopedVOSR/VOSR/configs/looped/B_loop.yml:117), [C_loop.yml:117](/mnt/sde/hyunbin/LoopedVOSR/VOSR/configs/looped/C_loop.yml:117), and [A_loop_rms.yml:118](/mnt/sde/hyunbin/LoopedVOSR/VOSR/configs/looped/A_loop_rms.yml:118). Direct inspection of the released checkpoint headers confirms the one-step checkpoint satisfies these expectations.

### TR-02 — RESOLVED

Judged on the requested marker only. After a successful `accelerator.load_state`, the main process synchronously appends one newline-terminated JSON record to `resume_events.jsonl` and logs the pairing-loss warning ([train_vosr_distill.py:740](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:740), [train_vosr_distill.py:748](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:748), [train_vosr_distill.py:750](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:750)). The record includes step, path, time, process count, and effective batch information ([train_vosr_distill.py:368](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:368)).

The write occurs before the training loop ([train_vosr_distill.py:867](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:867)); a write failure is uncaught and therefore prevents a successful continuation without a marker.

### TR-03 — RESOLVED

`check_resume_ckpt` rejects every non-`None` value under `strict_init`, including `""`, with the required auto-resume instruction ([train_vosr_distill.py:360](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:360)). It is called before `_resume` naming is evaluated ([train_vosr_distill.py:409](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:409), [train_vosr_distill.py:427](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:427)).

All seven configs parse `resume_ckpt: ~` as `None`, so an identical rerun retains the original experiment directory and reaches automatic latest-checkpoint discovery ([train_vosr_distill.py:138](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:138)). With `strict_init: false`, upstream explicit-resume behavior remains unchanged.

### TR-04 — RESOLVED

`step_log_terms` first averages each detached float term across local accumulation micro-batches and then reduces one stacked vector across ranks ([train_vosr_distill.py:376](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:376)). Every rank appends terms before backward ([train_vosr_distill.py:921](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:921)) and joins the reduction at every `sync_gradients` boundary; only the main process writes ([train_vosr_distill.py:938](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:938)).

The loss is explicitly detached, the helper detaches every term again, and the loss-specific term dictionaries are also detached ([vosr.py:278](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:278), [vosr.py:299](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:299), [vosr.py:308](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:308)). It neither retains nor modifies the autograd graph and draws no RNG.

### TR-05 — RESOLVED

The script now rejects incorrect missing/unexpected keys ([gpu_zero_fuse_equiv.py:23](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/gpu_zero_fuse_equiv.py:23)). It checks `forward` and `forward_flexible`, under fp32 and bf16 autocast, for loop counts 1, 2, 4, and 8 ([gpu_zero_fuse_equiv.py:39](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/gpu_zero_fuse_equiv.py:39)). Any nonzero maximum difference produces `SystemExit` with a nonzero exit status ([gpu_zero_fuse_equiv.py:49](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/gpu_zero_fuse_equiv.py:49)).

### Regressions

No numerical or checkpoint-state regression found.

The pilot configurations gain one extra all-reduce and host synchronization per optimizer boundary because step logging is enabled. Participation is controlled by the same `accelerator.sync_gradients` condition on every rank, not by whether an optimizer update was skipped. The prepared, drop-last dataloader supplies equal iteration counts, and no rank-conditional branch surrounds the reduction. Every participating rank has at least the detached `loss` entry, with additional keys determined solely by the shared loss-set configuration. Thus the new collective does not introduce an in-scope deadlock or missing-tensor path.

The fixes do not change the model, loss calculations, optimizer construction, loop-count draw, RNG state, or checkpoint contents. The resume marker is separate metadata. On the upstream-default path, `strict_init` is false and `step_log` is `None`, so neither validation nor the added collective runs.

The scoped files pass AST parsing and `git diff --check`. The full CPU test file could not collect in the current interpreter because `fairscale` is absent; the GPU script was reviewed but not launched.

### New issues

None.

G2T-R2-VERDICT-P8D3: PASS
tokens used
110,518
### TR-01 — RESOLVED

`strict_init` defaults to false, preserving permissive upstream loading ([train_vosr_distill.py:343](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:343), [train_vosr_distill.py:82](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:82)). When enabled, `check_strict_init` excludes RoPE buffers, requires exactly `loop_fuse.{weight,bias}` for looped models and no missing keys for controls, and rejects unexpected/skipped keys ([train_vosr_distill.py:347](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:347), [train_vosr_distill.py:350](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:350)). The check is conditional at the actual pretrained-load site ([train_vosr_distill.py:765](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:765)).

All seven YAMLs enable it: the six primary configs at line 117 and RMS at line 118, e.g. [A_c1.yml:117](/mnt/sde/hyunbin/LoopedVOSR/VOSR/configs/looped/A_c1.yml:117), [B_loop.yml:117](/mnt/sde/hyunbin/LoopedVOSR/VOSR/configs/looped/B_loop.yml:117), [C_loop.yml:117](/mnt/sde/hyunbin/LoopedVOSR/VOSR/configs/looped/C_loop.yml:117), and [A_loop_rms.yml:118](/mnt/sde/hyunbin/LoopedVOSR/VOSR/configs/looped/A_loop_rms.yml:118). Direct inspection of the released checkpoint headers confirms the one-step checkpoint satisfies these expectations.

### TR-02 — RESOLVED

Judged on the requested marker only. After a successful `accelerator.load_state`, the main process synchronously appends one newline-terminated JSON record to `resume_events.jsonl` and logs the pairing-loss warning ([train_vosr_distill.py:740](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:740), [train_vosr_distill.py:748](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:748), [train_vosr_distill.py:750](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:750)). The record includes step, path, time, process count, and effective batch information ([train_vosr_distill.py:368](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:368)).

The write occurs before the training loop ([train_vosr_distill.py:867](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:867)); a write failure is uncaught and therefore prevents a successful continuation without a marker.

### TR-03 — RESOLVED

`check_resume_ckpt` rejects every non-`None` value under `strict_init`, including `""`, with the required auto-resume instruction ([train_vosr_distill.py:360](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:360)). It is called before `_resume` naming is evaluated ([train_vosr_distill.py:409](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:409), [train_vosr_distill.py:427](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:427)).

All seven configs parse `resume_ckpt: ~` as `None`, so an identical rerun retains the original experiment directory and reaches automatic latest-checkpoint discovery ([train_vosr_distill.py:138](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:138)). With `strict_init: false`, upstream explicit-resume behavior remains unchanged.

### TR-04 — RESOLVED

`step_log_terms` first averages each detached float term across local accumulation micro-batches and then reduces one stacked vector across ranks ([train_vosr_distill.py:376](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:376)). Every rank appends terms before backward ([train_vosr_distill.py:921](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:921)) and joins the reduction at every `sync_gradients` boundary; only the main process writes ([train_vosr_distill.py:938](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:938)).

The loss is explicitly detached, the helper detaches every term again, and the loss-specific term dictionaries are also detached ([vosr.py:278](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:278), [vosr.py:299](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:299), [vosr.py:308](/mnt/sde/hyunbin/LoopedVOSR/VOSR/vosr.py:308)). It neither retains nor modifies the autograd graph and draws no RNG.

### TR-05 — RESOLVED

The script now rejects incorrect missing/unexpected keys ([gpu_zero_fuse_equiv.py:23](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/gpu_zero_fuse_equiv.py:23)). It checks `forward` and `forward_flexible`, under fp32 and bf16 autocast, for loop counts 1, 2, 4, and 8 ([gpu_zero_fuse_equiv.py:39](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/gpu_zero_fuse_equiv.py:39)). Any nonzero maximum difference produces `SystemExit` with a nonzero exit status ([gpu_zero_fuse_equiv.py:49](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/gpu_zero_fuse_equiv.py:49)).

### Regressions

No numerical or checkpoint-state regression found.

The pilot configurations gain one extra all-reduce and host synchronization per optimizer boundary because step logging is enabled. Participation is controlled by the same `accelerator.sync_gradients` condition on every rank, not by whether an optimizer update was skipped. The prepared, drop-last dataloader supplies equal iteration counts, and no rank-conditional branch surrounds the reduction. Every participating rank has at least the detached `loss` entry, with additional keys determined solely by the shared loss-set configuration. Thus the new collective does not introduce an in-scope deadlock or missing-tensor path.

The fixes do not change the model, loss calculations, optimizer construction, loop-count draw, RNG state, or checkpoint contents. The resume marker is separate metadata. On the upstream-default path, `strict_init` is false and `step_log` is `None`, so neither validation nor the added collective runs.

The scoped files pass AST parsing and `git diff --check`. The full CPU test file could not collect in the current interpreter because `fairscale` is absent; the GPU script was reviewed but not launched.

### New issues

None.

G2T-R2-VERDICT-P8D3: PASS
