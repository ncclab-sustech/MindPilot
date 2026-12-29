#!/bin/bash
# All stages on one machine, one worker per GPU. Finished work is skipped, so rerun after a failure.
#   bash rerun_v4/run_all.sh MODE    (smoke, pilot, main, ... see README.md)
# Optional: PYTHON=python3  GPUS="0 3" (nvidia-smi numbers; default: all)  LOG_DIR=...  MINDPILOT_RERUN_PATHS=/path/to/paths.json
set -euo pipefail

MODE="${1:?usage: run_all.sh MODE, one of the modes in config.json}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
read -r -a GPUS <<<"${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' ')}"
LOG_DIR="${LOG_DIR:-$HERE/logs/$MODE}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
mkdir -p "$LOG_DIR"
cd "$HERE"

parallel_stage() {  # one process per GPU; stops the script if any of them fails
  local stage="$1" pids=() failed=0
  echo "$(date '+%F %T') $stage on GPUs ${GPUS[*]}, logs: $LOG_DIR/$stage-*.log"
  for shard in "${!GPUS[@]}"; do
    CUDA_VISIBLE_DEVICES="${GPUS[$shard]}" "$PYTHON" run.py "$stage" --mode "$MODE" \
      --shard "$shard/${#GPUS[@]}" >"$LOG_DIR/$stage-$shard.log" 2>&1 &
    pids+=("$!")
  done
  for index in "${!pids[@]}"; do
    if ! wait "${pids[$index]}"; then
      echo "$stage failed on GPU ${GPUS[$index]}:" >&2
      tail -n 20 "$LOG_DIR/$stage-$index.log" >&2
      failed=1
    fi
  done
  return "$failed"
}

"$PYTHON" run.py check --mode "$MODE"
CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PYTHON" run.py images --mode "$MODE" 2>&1 | tee "$LOG_DIR/images.log"
for stage in eeg basis encoder atms pool loop; do parallel_stage "$stage"; done
"$PYTHON" run.py summarize --mode "$MODE" | tee "$LOG_DIR/summarize.log"
