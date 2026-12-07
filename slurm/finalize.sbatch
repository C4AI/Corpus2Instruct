#!/usr/bin/env bash
# Stage a generation array back to NFS, once, after every replica has stopped.
#
# Submitted by slurm/submit_generate.sh with --dependency=afterany on the array,
# so it runs whether the replicas finished, failed or hit the time limit: the
# stage-out must happen even after a partial failure.
#
# Order matters: stop stragglers, checkpoint the WAL into the main database file,
# verify integrity, export, and only then copy. The scratch is removed only
# after a verified copy, and marked so no cleanup can take it earlier.
#
# The export runs only once the run is completed (SFT_FINALIZE_EXPORT=auto). A
# run that ends partial, with exhausted slots, is exported later from NFS by
# slurm/export.sbatch.
#
# NAO usar '#!/bin/bash -l'.
#SBATCH --job-name=sft-finalize
#SBATCH --partition=dgx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR:?submit from the project directory}"
cd "${PROJECT_DIR}"
source "${PROJECT_DIR}/config.env"
source "${PROJECT_DIR}/scripts/slurm_common.sh"
require_vars PROJECT_NAME SFT_NFS_RUN_ROOT SFT_SCRATCH_ROOT SFT_IMAGE_CPU

RUN_NAME="${1:?usage: finalize.sbatch RUN_NAME ARRAY_JOB_ID}"
ARRAY_ID="${2:?usage: finalize.sbatch RUN_NAME ARRAY_JOB_ID}"
NFS_RUN_DIR="${SFT_NFS_RUN_ROOT}/${RUN_NAME}"
SCRATCH_DIR="${SFT_SCRATCH_ROOT}/generate_${ARRAY_ID}"
SCRATCH_RUN_DIR="${SCRATCH_DIR}/${RUN_NAME}"

echo "[FINALIZE] run ${RUN_NAME} | array ${ARRAY_ID} | $(date '+%F %T')"
if [[ ! -d "${SCRATCH_RUN_DIR}" ]]; then
    echo "[FINALIZE] nothing staged at ${SCRATCH_RUN_DIR}; the array never started. Nothing to do."
    exit 0
fi

# 1. No replica may still be writing. A container can outlive its Slurm task.
STRAGGLERS="$(docker ps -q --filter "label=slurm_array_job=${ARRAY_ID}")"
if [[ -n "${STRAGGLERS}" ]]; then
    echo "[FINALIZE] stopping $(wc -w <<< "${STRAGGLERS}") straggler container(s)"
    xargs -r docker kill --signal=TERM <<< "${STRAGGLERS}" || true
    sleep 30
    docker ps -q --filter "label=slurm_array_job=${ARRAY_ID}" | xargs -r docker kill || true
fi

(
    flock 8
    lazy_build "${SFT_IMAGE_CPU}" "${PROJECT_DIR}/docker/Dockerfile.cpu" "${PROJECT_DIR}"
) 8>"${SCRATCH_BASE}/.${PROJECT_NAME}-build.lock"

# 2. Fold the WAL into run.db and verify it. Copying run.db without its WAL
#    loses every write since the last automatic checkpoint. Inside the CPU
#    image, as every Python in this cluster: the host's python3 is not ours to
#    depend on. --user keeps the checkpointed files owned by the host user.
docker run --rm -i --name "$(container_name checkpoint)" \
    --user "$(id -u):$(id -g)" -e HOME=/tmp \
    --label "project=${PROJECT_NAME}" --label "role=checkpoint" --label "slurm_job=${SLURM_JOB_ID}" \
    -v "${SCRATCH_DIR}:/scratch" \
    --entrypoint python3 \
    "${SFT_IMAGE_CPU}" - "/scratch/${RUN_NAME}/run.db" <<'PY'
import sqlite3, sys
connection = sqlite3.connect(sys.argv[1], timeout=120)
busy, log, checkpointed = connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
if busy:
    sys.exit("[FINALIZE] run.db is still busy; a writer is alive. Refusing to copy.")
result = connection.execute("PRAGMA integrity_check").fetchone()[0]
connection.close()
if result != "ok":
    sys.exit(f"[FINALIZE] integrity_check failed: {result}")
print(f"[FINALIZE] WAL checkpointed ({checkpointed} frames), integrity ok")
PY

# 3. Export while the data is on fast local disk. A failed export is reported,
#    not fatal: the run itself is intact and can be exported later.
#    SFT_FINALIZE_EXPORT: 1 always, 0 never, auto (default) only once every
#    replica reported its slice completed. Between blocks of a long run the
#    export only rewrites files the next block makes stale, with the GPUs
#    waiting: the CutIA finalize 14285 took 19 minutes with 2.4M pairs.
EXPORT_MODE="${SFT_FINALIZE_EXPORT:-auto}"
if [[ "${EXPORT_MODE}" == "auto" ]]; then
    EXPORT_MODE=1
    for PROGRESS_FILE in "${SCRATCH_RUN_DIR}"/progress*.json; do
        if [[ ! -f "${PROGRESS_FILE}" ]] || ! grep -q '^  "status": "completed"' "${PROGRESS_FILE}"; then
            EXPORT_MODE=0
        fi
    done
fi
if [[ "${EXPORT_MODE}" == "1" ]]; then
    docker run --rm --name "$(container_name export)" \
        --user "$(id -u):$(id -g)" -e HOME=/tmp \
        --label "project=${PROJECT_NAME}" --label "role=export" --label "slurm_job=${SLURM_JOB_ID}" \
        -v "${SCRATCH_DIR}:/scratch" \
        "${SFT_IMAGE_CPU}" export "/scratch/${RUN_NAME}" \
      || echo "[FINALIZE] export failed; run 'corpus2instruct export' on the NFS copy to retry"
else
    echo "[FINALIZE] run not completed; export skipped (SFT_FINALIZE_EXPORT=1 forces it)"
fi

# 4. Copy back and verify the copy before touching the scratch.
mkdir -p "${NFS_RUN_DIR}"
echo "[STAGE-OUT] ${SCRATCH_RUN_DIR} -> ${NFS_RUN_DIR}"
rsync -a --exclude '*.lock' --exclude 'run.db-wal' --exclude 'run.db-shm' \
    "${SCRATCH_RUN_DIR}/" "${NFS_RUN_DIR}/"
LOCAL_SUM="$(sha256sum "${SCRATCH_RUN_DIR}/run.db" | cut -d' ' -f1)"
NFS_SUM="$(sha256sum "${NFS_RUN_DIR}/run.db" | cut -d' ' -f1)"
if [[ "${LOCAL_SUM}" != "${NFS_SUM}" ]]; then
    echo "[ERRO] run.db differs after the copy; the scratch is kept at ${SCRATCH_DIR}"
    exit 1
fi
touch "${SCRATCH_DIR}/.finalized"
echo "[STAGE-OUT] verified (sha256 ${LOCAL_SUM:0:12})"

# 5. Remove the scratch only now, unless asked to keep it for inspection.
if [[ "${SFT_KEEP_SCRATCH:-0}" == "1" ]]; then
    echo "[CLEANUP] SFT_KEEP_SCRATCH=1; leaving ${SCRATCH_DIR}"
else
    cleanup_scratch "${SCRATCH_DIR}" alpine:latest
fi
echo "[FINALIZE] done $(date '+%F %T')"
