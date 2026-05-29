#!/usr/bin/env bash
set -euo pipefail

cd /home/wch/workspace/chimera-bench

export CHIMERA_DATA_ROOT="${CHIMERA_DATA_ROOT:-/data/wch/data/chimera-bench}"

PYTHON_BIN="${PYTHON_BIN:-/home/wch/.local/share/mamba/envs/probayes/bin/python}"
GPU="${GPU:-5}"
SPLIT="${SPLIT:-epitope_group}"
CDR="${CDR:-all}"
BATCH_SIZE="${BATCH_SIZE:-32}"
MAX_EPOCH="${MAX_EPOCH:-30}"
NUM_WORKERS="${NUM_WORKERS:-4}"
LOG_DIR="${LOG_DIR:-baselines/contact_anchor_prior/_logs}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
RUN_TAG="${RUN_TAG:-backbone4}"

mkdir -p "$LOG_DIR"

run_train() {
  local arch="$1"
  local ts
  local log_path
  ts="$(date +%Y%m%d_%H%M%S)"
  log_path="$LOG_DIR/contact_anchor_prior_${arch}_${RUN_TAG}_${SPLIT}_${CDR}_gpu${GPU}_${ts}.log"
  echo "[$(date --iso-8601=seconds)] starting architecture=${arch} split=${SPLIT} cdr=${CDR} gpu=${GPU}"
  echo "log=${log_path}"
  "$PYTHON_BIN" baselines/contact_anchor_prior/chimera_trainer.py \
    --data-root "$CHIMERA_DATA_ROOT" \
    --split "$SPLIT" \
    --cdr "$CDR" \
    --architecture "$arch" \
    --gpu "$GPU" \
    --batch_size "$BATCH_SIZE" \
    --max_epoch "$MAX_EPOCH" \
    --num_workers "$NUM_WORKERS" \
    --no-wandb \
    $EXTRA_ARGS 2>&1 | tee "$log_path"
  echo "[$(date --iso-8601=seconds)] finished architecture=${arch}"
}

run_train egnn
run_train deepsets
