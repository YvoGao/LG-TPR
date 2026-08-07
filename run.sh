#!/usr/bin/env bash
set -euo pipefail

# Topic/review experiments from Section 5 of the LG-TPR paper.
# Override these values without editing the script, for example:
# MODEL_PATH=/models/bert-base-uncased SPLIT=01 CUDA_DEVICE=1 bash run.sh
MODEL_PATH="${MODEL_PATH:-google-bert/bert-base-uncased}"
SPLIT="${SPLIT:-01}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
SEEDS="${SEEDS:-13 21 42 87 100}"

run_dataset() {
    local dataset="$1"
    local data_directory="$2"
    local num_query="$3"

    for shot in 1 5; do
        for seed in ${SEEDS}; do
            python src_org/main.py \
                --dataset "${dataset}" \
                --data-file "${data_directory}/few_shot/${SPLIT}" \
                --model-name-or-path "${MODEL_PATH}" \
                --output-dir "results/${dataset}/${shot}-shot/split-${SPLIT}/seed-${seed}" \
                --num-shot "${shot}" \
                --num-query "${num_query}" \
                --num-anchors 10 \
                --cuda-device "${CUDA_DEVICE}" \
                --seed "${seed}"
        done
    done
}

run_dataset HuffPost data/HuffPost 25
run_dataset Amazon data/Amazon 25
run_dataset 20News data/20News 25

# The bundled Reuters split has 20 examples per class. Keeping support/query
# disjoint therefore permits at most 15 queries in the 5-shot setting.
run_dataset Reuters data/Reuters 15
