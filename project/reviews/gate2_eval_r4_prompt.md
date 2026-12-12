You are the independent, adversarial code reviewer for the EVALUATION side of the "Looped VOSR" experiment, round 4 (confirmation of the two items left open in round 3). Verify against the code on disk; do not take the author's word for anything.

Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (upstream = HEAD 516f292, nothing committed on top). Scope (new files): `eval_looped.py`, `looped_eval/*.py`, `stage0/*.py`, `tests/test_eval_core.py`. Your earlier reports: /mnt/sde/hyunbin/LoopedVOSR/reviews/gate2_eval_r1_out.md, gate2_eval_r2_out.md, gate2_eval_r3_out.md (final answers near the end of each). After round 3: EV-02, EV-03, EV-04, EV-05 RESOLVED; EV-01 PARTIAL (version-1 manifest path dropped `save_images` and returned done); EV-06 PARTIAL plus new EV-R3-01 (a local named `passes` in `stage0/assert_equivalence.py` main shadowed the helper, so every normal run crashed).

Author's response:
- EV-R3-01 / EV-06: the local in `stage0/assert_equivalence.py` main is renamed to `per_pass`. Two new tests drive `main()` end to end on a tiny CPU LightningDiT with mocked checkpoint/pipeline loading: a PASS case (identical weights: exit 0, written JSON has pass = true, n_images = 2, all diffs 0 for loops 1/2/4) and a FAIL case (one block weight perturbed: exit 1, pass = false, every diff > 0).
- EV-01: a version-1 manifest now exits with a message naming the unit and the reason unless `--accept_legacy` is passed; with the flag the comparable keys (including batch_size taken from the summary) are still compared and must match. Version 2 is unchanged.
- Added parametrised `--help` smoke tests for `eval_looped.py` and every `stage0/*.py` script. 31 tests pass.

Your tasks:
1. EV-01, EV-06 and EV-R3-01: is each now fixed, correctly and completely? Quote file:line. Mark each RESOLVED, PARTIAL (say exactly what remains) or NOT RESOLVED. Check in particular that the end-to-end tests really execute the verdict path of `main()` (not a mocked-out verdict), and that no other script in scope has the same kind of name-shadowing or never-executed-main defect that would crash or mis-report on first real use (read each `main` for obvious runtime errors: undefined names, wrong argument names, shadowed helpers).
2. Regressions from this round only (pixels, metric values, resume behaviour).
3. New BLOCKER/MAJOR issues only. No new minors or style points; do not re-open items already RESOLVED unless this round broke them.

Format: one block per item with status and evidence; then "Regressions" and "New issues" (say "none" if none). Finish with a final line that begins with the token `G2E-R4-VERDICT-Q9L2:` followed by a space and exactly one word, PASS or FINDINGS. PASS means EV-01, EV-06 and EV-R3-01 are RESOLVED and there are no new BLOCKER/MAJOR issues.
