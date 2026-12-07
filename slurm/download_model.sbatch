#!/usr/bin/env bash
# Download a model into the NVMe model cache before any GPU job needs it.
#
#   sbatch slurm/download_model.sbatch Qwen/Qwen3.5-397B-A17B-FP8 [REVISION]
#
# Without this job vLLM downloads on first use, inside the generation job,
# with every GPU of the replica allocated and idle for the whole transfer
# (about 400 GB for the 397B). CPU only. Idempotent: hf download skips the
# files already complete, so a resubmit resumes.
#
# Runs in the CUDA image: its OpenSSL 3.0 is not affected by the cluster's
# PMTU black hole, which stalls TLS in images with OpenSSL >= 3.5.
#
# NAO usar '#!/bin/bash -l'.
#SBATCH --job-name=sft-download
#SBATCH --partition=dgx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR:?submit from the project directory}"
cd "${PROJECT_DIR}"
source "${PROJECT_DIR}/config.env"
source "${PROJECT_DIR}/scripts/slurm_common.sh"
require_vars PROJECT_NAME SFT_MODEL_CACHE SFT_IMAGE_CUDA

MODEL="${1:?usage: sbatch slurm/download_model.sbatch MODEL_ID [REVISION]}"
REVISION="${2:-main}"

echo "[DOWNLOAD] ${MODEL}@${REVISION} -> ${SFT_MODEL_CACHE}/huggingface | job ${SLURM_JOB_ID} | $(date '+%F %T')"
mkdir -p "${PROJECT_DIR}/logs" "${SFT_MODEL_CACHE}/huggingface"
check_disk_space "${SFT_MODEL_CACHE}" "${SFT_DOWNLOAD_MIN_FREE_GB:-600}"

(
    flock 8
    lazy_build "${SFT_IMAGE_CUDA}" "${PROJECT_DIR}/docker/Dockerfile.cuda" "${PROJECT_DIR}"
) 8>"${SCRATCH_BASE}/.${PROJECT_NAME}-build.lock"

ENV_ARGS=(-e HOME=/tmp -e HF_HOME=/cache/huggingface -e HF_XET_HIGH_PERFORMANCE=1)
if [[ -f "${HOME}/.secrets/tokens" ]]; then
    # shellcheck source=/dev/null
    set +x; source "${HOME}/.secrets/tokens"
fi
[[ -n "${HF_TOKEN:-}" ]] && ENV_ARGS+=(-e HF_TOKEN)

docker run --rm --init --name "$(container_name download)" \
    --user "$(id -u):$(id -g)" \
    --cpus "${SLURM_CPUS_PER_TASK:-8}" \
    --label "project=${PROJECT_NAME}" --label "role=download" --label "slurm_job=${SLURM_JOB_ID}" \
    "${ENV_ARGS[@]}" \
    -v "${SFT_MODEL_CACHE}:/cache" \
    --entrypoint hf "${SFT_IMAGE_CUDA}" \
    download "${MODEL}" --revision "${REVISION}" --max-workers "${SLURM_CPUS_PER_TASK:-8}"

echo "[DOWNLOAD] done $(date '+%F %T'): $(du -sh "${SFT_MODEL_CACHE}/huggingface/hub/models--${MODEL//\//--}" | cut -f1)"
