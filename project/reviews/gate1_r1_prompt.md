You are doing a LIGHT SANITY PASS on an experiment plan. This is not an adversarial design review.

Read:
- /mnt/sde/hyunbin/LoopedVOSR/plan.md  (section 11 overrides earlier sections where they conflict)
- the upstream code in /mnt/sde/hyunbin/LoopedVOSR/VOSR at commit 516f292. Implementers may have uncommitted edits in progress in that working tree; ignore them and judge the plan against upstream using `git -C /mnt/sde/hyunbin/LoopedVOSR/VOSR show HEAD:<path>`.
- dataset locations named in section 11.1 (you may list directories to confirm they exist and count files).

Report ONLY these three classes of problem:
1. Existence-class errors: anything the plan names (functions, files, flags, config keys, dataset paths, checkpoint names, library calls) that does not exist, or that behaves differently from what the plan states about it.
2. Internal contradictions inside the plan.
3. Requirements that cannot be implemented as stated.

Do NOT propose design improvements, alternative experiments, extra controls, or statistical refinements. Do not review literature claims in section 3. Checkpoints are still downloading, so absence of files under VOSR/preset/ckpts is not a finding.

Format: at most 10 findings, most severe first. For each: an id (F1, F2, ...), the plan section it concerns, the evidence as file:line or a command result, and one sentence on the consequence. If there are none, say so.

Finish with a final line that begins with the token `G1R1-VERDICT-K7Q2:` followed by a space and exactly one word, PASS or FINDINGS.
