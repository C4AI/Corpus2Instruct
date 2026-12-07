#!/usr/bin/env bash
# Export a run that is already on NFS: stage its database to NVMe, regenerate
# the exports there and copy only the exports back.
#
#   sbatch slurm/export.sbatch RUN_NAME
#
# Why: finalize.sbatch exports from the generation scratch, which it removes
# once the copy is verified. A run that finished partial (exhausted slots)
# skips that export under SFT_FINALIZE_EXPORT=auto; this job exports it later
# without a generation array.
#
# run.db is never copied back: the NFS copy stays the canonical one, and the
# export only reads it. The exports directory on NFS is replaced as a whole, so
# no stale split from an earlier export survives.
#
# NAO usar '#!/bin/bash -l'.
#SBATCH --job-name=sft-export
#SBATCH --partition=dgx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR:?submit from the project directory}"
cd "${PROJECT_DIR}"
source "${PROJECT_DIR}/config.env"
source "${PROJECT_DIR}/scripts/slurm_common.sh"
require_vars PROJECT_NAME SCRATCH_BASE SFT_NFS_RUN_ROOT SFT_SCRATCH_ROOT SFT_IMAGE_CPU

RUN_NAME="${1:?usage: sbatch slurm/export.sbatch RUN_NAME}"
NFS_RUN_DIR="${SFT_NFS_RUN_ROOT}/${RUN_NAME}"
SCRATCH_DIR="${SFT_SCRATCH_ROOT}/export_${SLURM_JOB_ID}"
SCRATCH_RUN_DIR="${SCRATCH_DIR}/${RUN_NAME}"

if [[ ! -f "${NFS_RUN_DIR}/run.db" ]]; then
    echo "[ERRO] no run.db at ${NFS_RUN_DIR}"
    exit 1
fi
if [[ -e "${NFS_RUN_DIR}/run.db-wal" ]]; then
    echo "[ERRO] ${NFS_RUN_DIR}/run.db-wal exists: the NFS copy was not finalized. Run finalize first."
    exit 1
fi

mkdir -p "${PROJECT_DIR}/logs" "${SCRATCH_RUN_DIR}"
echo "============================================================"
echo " ${PROJECT_NAME} export | job ${SLURM_JOB_ID} | run: ${RUN_NAME} | $(date '+%F %T')"
echo "============================================================"

cleanup_orphan_scratches alpine:latest "export_*"
(
    flock 8
    lazy_build "${SFT_IMAGE_CPU}" "${PROJECT_DIR}/docker/Dockerfile.cpu" "${PROJECT_DIR}"
) 8>"${SCRATCH_BASE}/.${PROJECT_NAME}-build.lock"
check_disk_space "${SCRATCH_BASE}" 50

# Stage-in: the database and the small files the exporter reads. Checkpoints
# and old exports stay on NFS.
echo "[STAGE-IN] ${NFS_RUN_DIR} -> ${SCRATCH_RUN_DIR}"
rsync -a --exclude 'exports/' --exclude 'checkpoints/' --exclude 'corpus-selected/' \
    --exclude '*.lock' --exclude 'run.db-wal' --exclude 'run.db-shm' \
    "${NFS_RUN_DIR}/" "${SCRATCH_RUN_DIR}/"

STATUS=0
docker run --rm --name "$(container_name export)" \
    --user "$(id -u):$(id -g)" -e HOME=/tmp \
    --label "project=${PROJECT_NAME}" --label "role=export" --label "slurm_job=${SLURM_JOB_ID}" \
    -v "${SCRATCH_DIR}:/scratch" \
    "${SFT_IMAGE_CPU}" export "/scratch/${RUN_NAME}" || STATUS=$?

# Stage-out: only a complete export replaces the one on NFS.
if [[ "${STATUS}" -eq 0 && -d "${SCRATCH_RUN_DIR}/exports" ]]; then
    echo "[STAGE-OUT] ${SCRATCH_RUN_DIR}/exports -> ${NFS_RUN_DIR}/exports"
    mkdir -p "${NFS_RUN_DIR}/exports"
    rsync -a --delete "${SCRATCH_RUN_DIR}/exports/" "${NFS_RUN_DIR}/exports/"
    echo "[STAGE-OUT] $(find "${NFS_RUN_DIR}/exports" -type f | wc -l) files, $(du -sh "${NFS_RUN_DIR}/exports" | cut -f1)"
else
    echo "[ERRO] export failed (exit ${STATUS}); the exports on NFS were left untouched"
fi

cleanup_scratch "${SCRATCH_DIR}" alpine:latest
echo "[EXPORT] done $(date '+%F %T')"
exit "${STATUS}"
