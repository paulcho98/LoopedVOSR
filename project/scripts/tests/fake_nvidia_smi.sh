#!/usr/bin/env bash
# Test stand-in for nvidia-smi (pass it as NVSMI). Prints the synthetic rows in $FAKE_SMI_DIR:
# gpus.csv ("<index>, <uuid>") and apps.csv ("<uuid>, <pid>"); fails while $FAKE_SMI_DIR/fail exists.
[ -e "$FAKE_SMI_DIR/fail" ] && { echo "fake nvidia-smi failure" >&2; exit 9; }
case "$*" in
  *--query-gpu=index,uuid*) cat "$FAKE_SMI_DIR/gpus.csv" ;;
  *--query-gpu=*)           awk -F', ' '{print $1 ", 0 MiB"}' "$FAKE_SMI_DIR/gpus.csv" ;;
  *--query-compute-apps=*)  cat "$FAKE_SMI_DIR/apps.csv" ;;
  *) echo "fake nvidia-smi: unsupported arguments: $*" >&2; exit 2 ;;
esac
