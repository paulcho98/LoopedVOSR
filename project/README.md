# Looped VOSR

An experiment on top of [VOSR](https://github.com/cswry/VOSR) (Apache-2.0): does re-applying a one-step
restoration transformer's block stack several times in one forward pass, with the previous pass fed
back, improve restoration quality, and under which training loss?

This repository is VOSR at upstream commit `516f292` (tag `upstream-base`) plus the changes for that
experiment. `git diff upstream-base` shows everything that was added or changed.

## Where things are

| Path | What |
|---|---|
| `project/HANDOFF.md` | Current state, standing rules and the next steps. Start here. |
| `project/plan.md` | The experiment plan and running log. Section 11 holds decisions, measurements, review logs and the runbook; it overrides the earlier sections where they conflict. |
| `project/reviews/` | Cross-family code review prompts and outputs for every round, and diff snapshots of reviewed states. |
| `project/scripts/` | Operational scripts for the shared GPU server: releasing GPUs, pruning checkpoints, the evaluation queues of the first try-runs. |
| `models/lightningdit.py`, `vosr.py`, `train_vosr_distill.py` | Upstream files modified for the loop, the loss sets and the training options. Defaults reproduce upstream behaviour. |
| `configs/looped/` | Run configs. Paths in them point at one specific server. |
| `eval_looped.py`, `looped_eval/` | Evaluation with fixed per-image noise, in-memory metrics and per-unit manifests. |
| `stage0/` | No-training diagnostics on the released model. |
| `tests/` | CPU unit tests (`test_looped.py`, `test_eval_core.py`) and GPU check scripts (`gpu_*.py`). |
| `tools/make_satext_list.py` | Builds the training image list. |

## Tests

From the repository root, with the pinned requirements installed:

```bash
CUDA_VISIBLE_DEVICES="" TORCHDYNAMO_DISABLE=1 OMP_NUM_THREADS=8 PYTHONPATH=. python -m pytest -q -p no:cacheprovider tests/test_looped.py tests/test_eval_core.py
```

The GPU checks in `tests/gpu_*.py` must pass on a GPU before any looped training run.

## Not in the repository

Model weights, datasets, the Python environment, run outputs and evaluation outputs. `project/plan.md`
records where they live on the server the experiment runs on.
