#!/usr/bin/env bash
# Publish a finished run's exports to the Hugging Face Hub as Parquet.
#
#   sbatch slurm/publish_hf.sbatch RUN_NAME HF_REPO CARD_MD
#   sbatch slurm/publish_hf.sbatch cutia-qwen235b-think-v1 \
#       br-llm-data/cutia-sft-qwen235b-think-v1 docs/cards/cutia-sft-qwen235b-think-v1.md
#
# The repository is public and gated in manual mode (br-llm-data policy); the
# gating is read back from the Hub before any file is sent. The upload is
# resumable: resubmitting continues it.
#
# Runs in the CUDA image: its OpenSSL 3.0 is not hit by the cluster's PMTU black
# hole, which stalls the TLS handshake of OpenSSL >= 3.5 (python:3.12-slim).
#
# NAO usar '#!/bin/bash -l'.
#SBATCH --job-name=sft-publish-hf
#SBATCH --partition=dgx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR:?submit from the project directory}"
cd "${PROJECT_DIR}"
source "${PROJECT_DIR}/config.env"
source "${PROJECT_DIR}/scripts/slurm_common.sh"
require_vars PROJECT_NAME SCRATCH_BASE SFT_NFS_RUN_ROOT SFT_SCRATCH_ROOT SFT_IMAGE_CUDA

RUN_NAME="${1:?usage: sbatch slurm/publish_hf.sbatch RUN_NAME HF_REPO CARD_MD}"
HF_REPO="${2:?usage: sbatch slurm/publish_hf.sbatch RUN_NAME HF_REPO CARD_MD}"
CARD="${3:?usage: sbatch slurm/publish_hf.sbatch RUN_NAME HF_REPO CARD_MD}"
[[ "${CARD}" = /* ]] || CARD="${PROJECT_DIR}/${CARD}"
NFS_RUN_DIR="${SFT_NFS_RUN_ROOT}/${RUN_NAME}"
SCRATCH_DIR="${SFT_SCRATCH_ROOT}/publish_${SLURM_JOB_ID}"

for f in "${NFS_RUN_DIR}/exports/generation_info.json" "${NFS_RUN_DIR}/report.json" "${CARD}"; do
    [[ -f "${f}" ]] || { echo "[ERRO] missing ${f}"; exit 1; }
done
if [[ -f "${HOME}/.secrets/tokens" ]]; then
    set +x; source "${HOME}/.secrets/tokens"
fi
[[ -n "${HF_TOKEN:-}" ]] || { echo "[ERRO] HF_TOKEN not set (~/.secrets/tokens)"; exit 1; }

mkdir -p "${PROJECT_DIR}/logs" "${SCRATCH_DIR}/run/exports" "${SCRATCH_DIR}/hub" "${SCRATCH_DIR}/code"
trap 'cleanup_scratch "${SCRATCH_DIR}" alpine:latest' EXIT
echo "============================================================"
echo " ${PROJECT_NAME} publish | job ${SLURM_JOB_ID} | ${RUN_NAME} -> ${HF_REPO} | $(date '+%F %T')"
echo "============================================================"
cleanup_orphan_scratches alpine:latest "publish_*"
check_disk_space "${SCRATCH_BASE}" 120

echo "[STAGE-IN] exports, report and card"
rsync -a "${NFS_RUN_DIR}/exports/" "${SCRATCH_DIR}/run/exports/"
rsync -a "${NFS_RUN_DIR}/report.json" "${SCRATCH_DIR}/run/"
rsync -a "${PROJECT_DIR}/tools/publish_hf.py" "${SCRATCH_DIR}/code/"
rsync -a "${CARD}" "${SCRATCH_DIR}/hub/README.md"

run() {
    docker run --rm --name "$(container_name publish "$1")" \
        --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_TOKEN -e HF_HOME=/tmp/hf \
        -e HF_HUB_DISABLE_PROGRESS_BARS=1 -e HF_XET_HIGH_PERFORMANCE=1 \
        --label "project=${PROJECT_NAME}" --label "role=publish" --label "slurm_job=${SLURM_JOB_ID}" \
        -v "${SCRATCH_DIR}:/work" --entrypoint python3 \
        "${SFT_IMAGE_CUDA}" /work/code/publish_hf.py "${@:2}"
}
run convert convert /work/run /work/hub
run upload upload /work/hub "${HF_REPO}" --workers "${SLURM_CPUS_PER_TASK:-8}"
echo "[PUBLISH] done $(date '+%F %T')"
