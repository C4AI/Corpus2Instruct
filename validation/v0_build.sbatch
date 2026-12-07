#!/usr/bin/env bash
# V0 — images, CPU suite and model weights. No GPU.
#
# T1  the test suite passes inside the CPU image
# T2  the CUDA image builds on the official vLLM base; the build itself imports
#     vllm.v1.engine.async_llm, so a vLLM API change fails here, not mid-run
#     and weights for the generator and both judges land in the NVMe cache, so
#     the GPU jobs do not spend their allocation downloading
#
# Redo only part of it after a transient failure, e.g. a PyPI timeout:
#   sbatch --export=ALL,SFT_V0_STEPS=cpu validation/v0_build.sbatch
# Steps: cpu, cuda, weights (default: all three, separated by "+" or spaces).
#
# NAO usar '#!/bin/bash -l'.
#SBATCH --job-name=sft-v0-build
#SBATCH --partition=dgx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/validation/%x_%j.out
#SBATCH --error=logs/validation/%x_%j.err
set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR:?submit from the project directory}"
cd "${PROJECT_DIR}"
source config.env
source scripts/slurm_common.sh
source validation/lib.sh
require_vars PROJECT_NAME SFT_IMAGE_CPU SFT_IMAGE_CUDA SFT_MODEL_CACHE

SCRATCH_DIR="${SFT_SCRATCH_ROOT}/validation_${SLURM_JOB_ID}"
mkdir -p "${SCRATCH_DIR}" "${SFT_MODEL_CACHE}" "${RESULTS_DIR}"
trap 'kill_job_containers' EXIT
STEPS=" $(tr '+,' '  ' <<< "${SFT_V0_STEPS:-cpu cuda weights}") "
has_step() { [[ "${STEPS}" == *" $1 "* ]]; }
echo "[V0] $(date '+%F %T') on $(hostname) | steps:${STEPS}"

# --- T1: CPU image, fresh, then the suite ------------------------------------
if ! has_step cpu; then
    echo "[V0] skipping the CPU image"
elif docker build --progress=plain -t "${SFT_IMAGE_CPU}" -f docker/Dockerfile.cpu . > "${RESULTS_DIR}/v0_build_cpu.log" 2>&1; then
    # The code is baked into the image: nothing is mounted from NFS. The suite
    # writes caches to its working directory, so it runs from a writable copy.
    if docker run --rm --name "$(container_name t1)" --user "$(id -u):$(id -g)" -e HOME=/tmp \
            --label "project=${PROJECT_NAME}" --label "role=t1" --label "slurm_job=${SLURM_JOB_ID}" \
            --entrypoint /bin/bash "${SFT_IMAGE_CPU}" \
            -lc "cp -a /workspace /tmp/checkout && cd /tmp/checkout && python -m pytest --no-header -p no:warnings -p no:cacheprovider" \
            > "${RESULTS_DIR}/t1_pytest.log" 2>&1; then
        record T1 pass "{\"summary\": \"$(tail -1 "${RESULTS_DIR}/t1_pytest.log" | tr -d '"')\"}"
    else
        record T1 fail "{\"summary\": \"$(tail -1 "${RESULTS_DIR}/t1_pytest.log" | tr -d '"')\"}"
    fi
else
    record T1 fail '{"summary": "CPU image did not build; see v0_build_cpu.log"}'
fi

# --- T2: CUDA image ----------------------------------------------------------
CUDA_OK=0
if ! has_step cuda; then
    # Not rebuilt here: what the GPU jobs need is an image that exists.
    docker image inspect "${SFT_IMAGE_CUDA}" &>/dev/null && CUDA_OK=1
elif docker build --progress=plain -t "${SFT_IMAGE_CUDA}" -f docker/Dockerfile.cuda . > "${RESULTS_DIR}/v0_build_cuda.log" 2>&1; then
    CUDA_OK=1
    VLLM_LINE="$(grep -oE 'vllm [0-9.]+[^ ]* \| AsyncLLM import ok' "${RESULTS_DIR}/v0_build_cuda.log" | tail -1 || true)"
    record T2 pass "{\"import_check\": \"${VLLM_LINE}\"}"
else
    record T2 fail "{\"tail\": \"$(tail -5 "${RESULTS_DIR}/v0_build_cuda.log" | tr -d '"\\' | tr '\n' ' ')\"}"
fi

# --- Weights into the NVMe cache ---------------------------------------------
# Read the token without echoing it; only HF_TOKEN reaches the container.
# shellcheck source=/dev/null
[[ -f "${HOME}/.secrets/tokens" ]] && source "${HOME}/.secrets/tokens"
MODELS=()
has_step weights && MODELS=(
    "${SFT_MODEL:-google/gemma-4-31B-it-qat-w4a16-ct}"
    "rubricreward/mR3-Qwen3-14B-tgt-prompt-en-thinking"
    "${SFT_V2_JUDGE_B:-mistralai/Mistral-Small-3.2-24B-Instruct-2506}"
)
for MODEL in "${MODELS[@]}"; do
    START=$(date +%s)
    # Mistral repos carry the weights twice (consolidated for --load-format
    # mistral, sharded for transformers); V2 serves the first, so skip ~48 GB.
    IGNORE="None"
    [[ "${MODEL,,}" == mistralai/* ]] && IGNORE="['model-*.safetensors', 'model.safetensors.index.json']"
    if docker run --rm --name "$(container_name weights "${MODEL##*/}")" --user "$(id -u):$(id -g)" \
            -e HOME=/tmp -e HF_HOME=/cache/huggingface -e HF_TOKEN \
            --label "project=${PROJECT_NAME}" --label "role=weights" --label "slurm_job=${SLURM_JOB_ID}" \
            -v "${SFT_MODEL_CACHE}:/cache" --entrypoint python "${SFT_IMAGE_CPU}" \
            -c "from huggingface_hub import snapshot_download; print(snapshot_download('${MODEL}', ignore_patterns=${IGNORE}))" \
            >> "${RESULTS_DIR}/v0_weights.log" 2>&1; then
        record "weights:${MODEL}" pass "{\"seconds\": $(( $(date +%s) - START ))}"
    else
        record "weights:${MODEL}" fail '{"hint": "gated model or network; see v0_weights.log"}'
    fi
done
du -sh "${SFT_MODEL_CACHE}" 2>/dev/null | tee -a "${RESULTS_DIR}/v0_weights.log"

rm -rf "${SCRATCH_DIR}" 2>/dev/null || true
echo "[V0] done $(date '+%F %T')"
# Without the CUDA image every GPU job would spend its allocation failing the
# same build. Failing here cancels them through their afterok dependency.
(( CUDA_OK )) || { echo "[V0] CUDA image failed; GPU jobs will be cancelled"; exit 1; }
