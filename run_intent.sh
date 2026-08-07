#!/usr/bin/env bash
set -euo pipefail

# Intent experiments use the domain-adapted checkpoints described in Section 5.4.
# A shared INTENT_MODEL_PATH can be used, or each dataset-specific variable can
# point at its own PROTAUG checkpoint.
SPLIT="${SPLIT:-01}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
SEEDS="${SEEDS:-13 21 42 87 100}"

BANKING77_MODEL_PATH="${BANKING77_MODEL_PATH:-${INTENT_MODEL_PATH:-}}"
CLINC150_MODEL_PATH="${CLINC150_MODEL_PATH:-${INTENT_MODEL_PATH:-}}"
HWU64_MODEL_PATH="${HWU64_MODEL_PATH:-${INTENT_MODEL_PATH:-}}"
LIU57_MODEL_PATH="${LIU57_MODEL_PATH:-${INTENT_MODEL_PATH:-}}"

if [[ -z "${BANKING77_MODEL_PATH}" || -z "${CLINC150_MODEL_PATH}" || \
      -z "${HWU64_MODEL_PATH}" || -z "${LIU57_MODEL_PATH}" ]]; then
    echo "Set INTENT_MODEL_PATH or all four dataset-specific *_MODEL_PATH variables." >&2
    exit 2
fi

run_dataset() {
    local dataset="$1"
    local data_directory="$2"
    local model_path="$3"

    for shot in 1 5; do
        for seed in ${SEEDS}; do
            python src_org/main.py \
                --dataset "${dataset}" \
                --data-file "${data_directory}/few_shot/${SPLIT}" \
                --model-name-or-path "${model_path}" \
                --output-dir "results/${dataset}/${shot}-shot/split-${SPLIT}/seed-${seed}" \
                --num-shot "${shot}" \
                --num-query 5 \
                --num-anchors 5 \
                --cuda-device "${CUDA_DEVICE}" \
                --seed "${seed}"
        done
    done
}

run_dataset Banking77 data/BANKING77 "${BANKING77_MODEL_PATH}"
run_dataset Clinc150 data/OOS "${CLINC150_MODEL_PATH}"
run_dataset Hwu64 data/HWU64 "${HWU64_MODEL_PATH}"
run_dataset Liu57 data/Liu "${LIU57_MODEL_PATH}"
