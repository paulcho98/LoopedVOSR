# Sourced by the pilot scripts. Environment of HANDOFF.md "Next steps", with one change:
# TMPDIR is on /mnt/sdf, because lipforcing asked (2026-12-12) that nothing more be added to /mnt/sde.
cd /mnt/sde/hyunbin/LoopedVOSR/VOSR || exit 1
RUNS=/mnt/sdf/hyunbin/LoopedVOSR/runs
EVAL=/mnt/sdf/hyunbin/LoopedVOSR/eval
LOGS=/mnt/sdf/hyunbin/LoopedVOSR/logs
mkdir -p /mnt/sdf/hyunbin/LoopedVOSR/.tmp "$LOGS"
export PYTHONPATH=. TMPDIR=/mnt/sdf/hyunbin/LoopedVOSR/.tmp HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
       TORCH_HOME=$PWD/preset/ckpts/torch_cache HF_HOME=/mnt/sde/hyunbin/LoopedVOSR/.hf_cache \
       WANDB_MODE=disabled PYTHONUNBUFFERED=1
PY=/mnt/sde/hyunbin/LoopedVOSR/env/bin
kst() { TZ=Asia/Seoul date '+%m-%d %H:%M:%S'; }
run_dir() {  # run_dir <run-name>: the inner ldit_distill_* folder that holds args.json
  local d; d=$(ls -d "$RUNS/$1"/ldit_distill_*/ 2>/dev/null | head -1); echo "${d%/}"
}
require_watcher() {  # borrowed-GPU rule: a GPU job starts only while yield_watch.sh is alive
  local hb=$LOGS/yield_watch.heartbeat
  [ -e "$hb" ] && [ $(( $(date +%s) - $(stat -c %Y "$hb") )) -le 30 ] && return 0
  echo "yield_watch.sh is not running (no fresh $hb); start it before any GPU job"; exit 3
}
