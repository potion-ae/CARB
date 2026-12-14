#!/usr/bin/env bash
#
# inference_context.sh - context-concatenated, timestamp-sliced ASR inference.
#
# For each answer it prepends the question (context) audio, transcribes the
# concatenation with word timestamps, slices out just the answer region, and
# scores it against the answer-only baseline (see inference_context.py).
#
# Context falls back to a fixed speaker (CONTEXT_SPEAKER) for answers whose own
# speaker never recorded the matching context. CONTEXT_SPEAKER is REQUIRED.
#
# Only timestamp-capable models are supported: whisper + parakeet variants.
#
# Python deps (same env as inference.sh):
#   pip install nemo_toolkit['asr'] torch transformers librosa soundfile pandas openai-whisper jiwer
#
# Usage:
#   CONTEXT_SPEAKER=0002 ./inference_context.sh
#   CONTEXT_SPEAKER=0002 MODELS="whisper" SPLITS="test" ./inference_context.sh
#   CONTEXT_SPEAKER=0002 NUM_PROCESSES=2 ./inference_context.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="$(cd "${SCRIPT_DIR}/../data" && pwd)"

# Config (overridable via env)
MODELS="${MODELS:-whisper nvidia_parakeet_rnnt_1.1b nvidia_parakeet_ctc_1.1b nvidia_parakeet_tdt_1.1b nvidia_parakeet_tdt_0.6b}"
SPLITS="${SPLITS:-test}"
NUM_PROCESSES="${NUM_PROCESSES:-4}"
CONTEXT_SPEAKER="${CONTEXT_SPEAKER:-}"
GAP_SEC="${GAP_SEC:-0.0}"
BOUNDARY_TOLERANCE="${BOUNDARY_TOLERANCE:-0.0}"
LIMIT="${LIMIT:-0}"

PYTHON="${PYTHON:-python}"

if [[ -z "${CONTEXT_SPEAKER}" ]]; then
    echo "ERROR: CONTEXT_SPEAKER is required (fallback context speaker id, e.g. 0002)." >&2
    echo "       Usage: CONTEXT_SPEAKER=0002 ./inference_context.sh" >&2
    exit 1
fi

# Outputs
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/../asr_results}"
LOG_DIR="${LOG_DIR:-${OUT_DIR}/logs}"
mkdir -p "${OUT_DIR}" "${LOG_DIR}"

echo "============================================================"
echo "CARB context-concat ASR inference"
echo "============================================================"
echo "Data dir         : ${DATA_DIR}"
echo "Models           : ${MODELS}"
echo "Splits           : ${SPLITS}"
echo "Context speaker  : ${CONTEXT_SPEAKER}"
echo "Gap (s)          : ${GAP_SEC}"
echo "Boundary tol (s) : ${BOUNDARY_TOLERANCE}"
echo "Limit            : ${LIMIT}"
echo "Concurrency      : ${NUM_PROCESSES}"
echo "Output dir       : ${OUT_DIR}"
echo "Log dir          : ${LOG_DIR}"
echo

# Runs a single (model, split) inference job. Exported for use by xargs workers.
run_job() {
    local model="$1"
    local split="$2"
    echo ">>> start ${model} / ${split}"
    "${PYTHON}" "${SCRIPT_DIR}/inference_context.py" \
        --data-dir "${DATA_DIR}" \
        --model "${model}" \
        --split "${split}" \
        --context-speaker "${CONTEXT_SPEAKER}" \
        --output-dir "${OUT_DIR}" \
        --gap-sec "${GAP_SEC}" \
        --boundary-tolerance "${BOUNDARY_TOLERANCE}" \
        --limit "${LIMIT}" \
        > "${LOG_DIR}/inference_context_${model}_${split}.log" 2>&1
    echo ">>> done  ${model} / ${split} (log: ${LOG_DIR}/inference_context_${model}_${split}.log)"
}
export -f run_job
export PYTHON SCRIPT_DIR DATA_DIR OUT_DIR LOG_DIR CONTEXT_SPEAKER GAP_SEC BOUNDARY_TOLERANCE LIMIT

# Build the (model, split) job list.
JOBS=()
for model in ${MODELS}; do
    for split in ${SPLITS}; do
        JOBS+=("${model} ${split}")
    done
done

echo "Queued ${#JOBS[@]} jobs; running up to ${NUM_PROCESSES} at a time..."
echo

printf '%s\n' "${JOBS[@]}" | xargs -P "${NUM_PROCESSES}" -L1 bash -c 'run_job "$@"' _

echo
echo "All inference jobs finished. Results in ${OUT_DIR}"
