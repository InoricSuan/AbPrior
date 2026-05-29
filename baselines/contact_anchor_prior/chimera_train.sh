#!/bin/bash
# Train/evaluate the contact-anchor prior across CHIMERA splits.
#
# Usage:
#   GPU=0 bash chimera_train.sh
#   GPU=0 SPLITS="epitope_group" CDRS="H3" MAX_EPOCH=1 bash chimera_train.sh
#   ARCHITECTURE=egnn GPU=5 SPLITS="epitope_group" CDRS="H1 H2 H3 L1 L2 L3" bash chimera_train.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

SPLITS=(${SPLITS:-epitope_group antigen_fold temporal})
CDRS=(${CDRS:-H3})
GPU=${GPU:-0}
ARCHITECTURE=${ARCHITECTURE:-deepsets}
MAX_EPOCH=${MAX_EPOCH:-30}
BATCH_SIZE=${BATCH_SIZE:-32}
NUM_WORKERS=${NUM_WORKERS:-4}

LOGDIR="${SCRIPT_DIR}/_logs"
mkdir -p "$LOGDIR"

echo "=== contact_anchor_prior CHIMERA-Bench Training ==="
echo "GPU=${GPU}, ARCHITECTURE=${ARCHITECTURE}, SPLITS=${SPLITS[*]}, CDRS=${CDRS[*]}, MAX_EPOCH=${MAX_EPOCH}, BATCH_SIZE=${BATCH_SIZE}"
echo "Logs: ${LOGDIR}/"

FAILED=0
TOTAL=0
for split in "${SPLITS[@]}"; do
  for cdr in "${CDRS[@]}"; do
    TOTAL=$((TOTAL + 1))
    label="contact_anchor_prior_${ARCHITECTURE}_${split}_${cdr}"
    logfile="${LOGDIR}/${label}.log"
    echo "[$(date +%H:%M:%S)] Training split=${split} cdr=${cdr}"
    if python chimera_trainer.py \
        --split "$split" \
        --cdr "$cdr" \
        --architecture "$ARCHITECTURE" \
        --gpu "$GPU" \
        --max_epoch "$MAX_EPOCH" \
        --batch_size "$BATCH_SIZE" \
        --num_workers "$NUM_WORKERS" \
        > "$logfile" 2>&1; then
      echo "[$(date +%H:%M:%S)] DONE ${label}"
    else
      echo "[$(date +%H:%M:%S)] FAIL ${label} (see ${logfile})"
      FAILED=$((FAILED + 1))
    fi
  done
done

echo "complete: total=${TOTAL} failed=${FAILED}"
exit "$FAILED"
