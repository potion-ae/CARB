#!/usr/bin/env bash
#
# inference.sh - run ASR inference for every model across the dev and test splits.
#
# Audio is expected at ${DATA_DIR}/audio/{split}/{speaker}/*.wav (the layout
# produced by scripts/prepare_data.py). One job == one (model, split) combination; up to
# NUM_PROCESSES jobs run concurrently so you can size parallelism to your GPU.
#
# Python deps:
#   pip install nemo_toolkit['asr']
#   pip install torch
#   pip install transformers
#   pip install librosa
#   pip install soundfile
#   pip install pandas
#   pip install openai-whisper
#   pip install hf_transfer
#
# Usage:
#   ./inference.sh                 # all models x {dev,test}, NUM_PROCESSES=4
#   NUM_PROCESSES=8 ./inference.sh # raise concurrency
#   MODELS="nvidia_parakeet_tdt_0.6b" SPLITS="test" ./inference.sh  # subset

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="$(cd "${SCRIPT_DIR}/../data" && pwd)"

# Config (overridable via env)
MODELS="${MODELS:-nvidia_parakeet_rnnt_1.1b nvidia_parakeet_ctc_1.1b nvidia_parakeet_tdt_1.1b nvidia_parakeet_tdt_0.6b nvidia_canary wav2vec2 wav2vec2_self whisper}"
SPLITS="${SPLITS:-dev test}"
NUM_PROCESSES="${NUM_PROCESSES:-4}"

PYTHON="${PYTHON:-python}"

# Outputs
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/../asr_results}"
LOG_DIR="${LOG_DIR:-${OUT_DIR}/logs}"
mkdir -p "${OUT_DIR}" "${LOG_DIR}"

echo "============================================================"
echo "CARB ASR inference"
echo "============================================================"
echo "Data dir       : ${DATA_DIR}"
echo "Models         : ${MODELS}"
echo "Splits         : ${SPLITS}"
echo "Concurrency    : ${NUM_PROCESSES}"
echo "Output dir     : ${OUT_DIR}"
echo "Log dir        : ${LOG_DIR}"
echo

# Runs a single (model, split) inference job. Exported for use by xargs workers.
run_job() {
    local model="$1"
    local split="$2"
    echo ">>> start ${model} / ${split}"
    "${PYTHON}" "${SCRIPT_DIR}/inference.py" \
        --data-dir "${DATA_DIR}/audio/${split}" \
        --output-results "${OUT_DIR}/output_inference_${model}_${split}.json" \
        --model "${model}" \
        > "${LOG_DIR}/inference_${model}_${split}.log" 2>&1
    echo ">>> done  ${model} / ${split} (log: ${LOG_DIR}/inference_${model}_${split}.log)"
}
export -f run_job
export PYTHON SCRIPT_DIR DATA_DIR OUT_DIR LOG_DIR

# Build the (model, split) job list.
JOBS=()
for model in ${MODELS}; do
    for split in ${SPLITS}; do
        JOBS+=("${model} ${split}")
    done
done

echo "Queued ${#JOBS[@]} jobs; running up to ${NUM_PROCESSES} at a time..."
echo

# Run the pool, capped at NUM_PROCESSES concurrent jobs.
printf '%s\n' "${JOBS[@]}" | xargs -P "${NUM_PROCESSES}" -L1 bash -c 'run_job "$@"' _

echo
echo "All inference jobs finished. Results in ${OUT_DIR}"
