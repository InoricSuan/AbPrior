#!/usr/bin/env bash
# Run a queue of CHIMERA-Bench baselines on one physical GPU.
#
# This wrapper keeps the baseline configs and training scripts unchanged. It
# only sets the environment, runs each baseline preprocess step, then executes
# the baseline's own chimera_train.sh with CUDA_VISIBLE_DEVICES restricted to a
# single GPU.
set -u

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <physical_gpu_id> <baseline> [baseline ...]" >&2
    exit 2
fi

PHYSICAL_GPU="$1"
shift
BASELINES=("$@")

REPO="${REPO:-/home/wch/workspace/chimera-bench}"
DATA_ROOT="${CHIMERA_DATA_ROOT:-/data/wch/data/chimera-bench}"
PYTHON_BIN="${PYTHON:-/home/wch/.local/share/mamba/envs/probayes/bin/python}"
RUN_ROOT="${RUN_ROOT:-${DATA_ROOT}/baseline_runs/$(date +%Y%m%d_%H%M%S)_gpu${PHYSICAL_GPU}}"
SPLITS_TO_EVAL="${SPLITS_TO_EVAL:-epitope_group antigen_fold temporal}"
EVAL_AFTER="${EVAL_AFTER:-1}"

mkdir -p "${RUN_ROOT}/logs"
STATUS_FILE="${RUN_ROOT}/status.tsv"

if [[ ! -f "${STATUS_FILE}" ]]; then
    printf "timestamp\tgpu\tbaseline\tstage\tstatus\texit_code\tlog\n" > "${STATUS_FILE}"
fi

log_status() {
    local baseline="$1"
    local stage="$2"
    local status="$3"
    local code="$4"
    local logfile="$5"
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
        "$(date -Is)" "${PHYSICAL_GPU}" "${baseline}" "${stage}" "${status}" "${code}" "${logfile}" \
        >> "${STATUS_FILE}"
}

export CHIMERA_DATA_ROOT="${DATA_ROOT}"
export CUDA_VISIBLE_DEVICES="${PHYSICAL_GPU}"
export GPU="${TRAIN_GPU:-0}"
export PYTHONUNBUFFERED=1
export WANDB_MODE="${WANDB_MODE:-disabled}"
export WANDB_SILENT="${WANDB_SILENT:-true}"
export PATH="$(dirname "${PYTHON_BIN}"):${PATH}"

echo "CHIMERA baseline queue"
echo "  repo: ${REPO}"
echo "  data_root: ${CHIMERA_DATA_ROOT}"
echo "  physical_gpu: ${PHYSICAL_GPU} -> trainer gpu index: ${GPU}"
echo "  run_root: ${RUN_ROOT}"
echo "  baselines: ${BASELINES[*]}"
echo "  eval_after: ${EVAL_AFTER}"

for baseline in "${BASELINES[@]}"; do
    BASELINE_DIR="${REPO}/baselines/${baseline}"
    LOGFILE="${RUN_ROOT}/logs/${baseline}.log"

    if [[ ! -d "${BASELINE_DIR}" ]]; then
        echo "Missing baseline directory: ${BASELINE_DIR}" | tee -a "${LOGFILE}"
        log_status "${baseline}" "setup" "missing_dir" 2 "${LOGFILE}"
        continue
    fi

    log_status "${baseline}" "queue" "started" 0 "${LOGFILE}"
    echo "[$(date -Is)] START ${baseline} on physical GPU ${PHYSICAL_GPU}" | tee -a "${LOGFILE}"

    (
        set -e
        cd "${BASELINE_DIR}"
        echo "PWD=$(pwd)"
        echo "Python=$("${PYTHON_BIN}" -c 'import sys; print(sys.executable)')"
        echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
        echo "CHIMERA_DATA_ROOT=${CHIMERA_DATA_ROOT}"

        echo
        echo "[$(date -Is)] preprocess.py"
        "${PYTHON_BIN}" preprocess.py

        echo
        echo "[$(date -Is)] chimera_train.sh"
        bash chimera_train.sh

        if [[ "${EVAL_AFTER}" == "1" ]]; then
            echo
            echo "[$(date -Is)] explicit aggregate evaluation"
            for split in ${SPLITS_TO_EVAL}; do
                echo "[$(date -Is)] evaluate split=${split}"
                "${PYTHON_BIN}" chimera_evaluate.py --aggregate --split "${split}" \
                    --output "${RUN_ROOT}/logs/${baseline}_${split}_eval_metrics.csv" || true
            done
        fi
    ) >> "${LOGFILE}" 2>&1
    RC=$?

    if [[ ${RC} -eq 0 ]]; then
        log_status "${baseline}" "queue" "finished" "${RC}" "${LOGFILE}"
        echo "[$(date -Is)] DONE ${baseline}" | tee -a "${LOGFILE}"
    else
        log_status "${baseline}" "queue" "failed" "${RC}" "${LOGFILE}"
        echo "[$(date -Is)] FAIL ${baseline} rc=${RC}" | tee -a "${LOGFILE}"
    fi
done

echo "Queue finished: ${RUN_ROOT}"
