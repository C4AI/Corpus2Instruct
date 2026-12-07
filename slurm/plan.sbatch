#!/usr/bin/env bash
# Plan a run on the compute node, in the CPU image, and stage it to NFS.
#
#   sbatch slurm/plan.sbatch CONFIG_JSON RUN_NAME
#   sbatch slurm/plan.sbatch configs/producao.json producao-20261130
#
# Then: slurm/submit_generate.sh RUN_NAME
#
# Why a job and not `sftd plan` on the login node: the CPU image there is old
# and cannot be rebuilt (network), and planning a large corpus reads it whole.
#
# Paths. CONFIG_JSON is relative to the project directory (or absolute). The
# config and its local corpus (`source.params.path`, file or directory,
# relative to the project or absolute) are staged to NVMe and appear inside the
# container at their host paths, read-only; the working directory is the
# project, so relative paths resolve as on the host. Hugging Face sources depend
# on outbound TLS from this image, which the cluster's PMTU black hole can stall
# (see README); prefer a local file.
#
# The run directory is written to NVMe and copied to ${SFT_NFS_RUN_ROOT}/RUN_NAME
# at the end, also after a failure, so a partial plan can be inspected. The
# plan is relocatable: `run --plan` resolves everything from plan.json's folder.
#
# NAO usar '#!/bin/bash -l' (FAILED 1:0 mesmo com exit 0 neste cluster).
#SBATCH --job-name=sft-plan
#SBATCH --partition=dgx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR:?submit from the project directory}"
cd "${PROJECT_DIR}"
source "${PROJECT_DIR}/config.env"
source "${PROJECT_DIR}/scripts/slurm_common.sh"
load_handoff
require_vars PROJECT_NAME SCRATCH_BASE SFT_NFS_RUN_ROOT SFT_SCRATCH_ROOT SFT_MODEL_CACHE SFT_IMAGE_CPU

CONFIG="${1:?usage: sbatch slurm/plan.sbatch CONFIG_JSON RUN_NAME}"
RUN_NAME="${2:?usage: sbatch slurm/plan.sbatch CONFIG_JSON RUN_NAME}"
[[ "${CONFIG}" = /* ]] || CONFIG="${PROJECT_DIR}/${CONFIG}"
if [[ ! -f "${CONFIG}" ]]; then
    echo "[ERRO] config not found: ${CONFIG}"
    exit 1
fi

NFS_RUN_DIR="${SFT_NFS_RUN_ROOT}/${RUN_NAME}"
SCRATCH_DIR="${SFT_SCRATCH_ROOT}/plan_${SLURM_JOB_ID}"
SCRATCH_RUN_DIR="${SCRATCH_DIR}/${RUN_NAME}"

# Idempotence: a plan is the frozen corpus of a run. Never plan over one; a
# run that already generated would lose the link between its slots and its
# snapshot.
if [[ -f "${NFS_RUN_DIR}/plan.json" ]]; then
    echo "[SKIP] ${NFS_RUN_DIR}/plan.json already exists. Pick another RUN_NAME or remove that run."
    exit 0
fi

# The run directory itself is the planner's to create: it refuses one that exists.
mkdir -p "${PROJECT_DIR}/logs" "${NFS_RUN_DIR}" "$(dirname "${SCRATCH_RUN_DIR}")" "${SFT_MODEL_CACHE}"

echo "============================================================"
echo " ${PROJECT_NAME} plan | job ${SLURM_JOB_ID} | run: ${RUN_NAME}"
echo " config: ${CONFIG} | $(date '+%F %T')"
echo "============================================================"

# Orphaned plan scratches only. generate_* scratches are left alone: an
# unfinalized one holds the only copy of a run.db (finalize.sbatch).
cleanup_orphan_scratches alpine:latest "plan_*"

(
    flock 8
    lazy_build "${SFT_IMAGE_CPU}" "${PROJECT_DIR}/docker/Dockerfile.cpu" "${PROJECT_DIR}"
) 8>"${SCRATCH_BASE}/.${PROJECT_NAME}-build.lock"
check_disk_space "${SCRATCH_BASE}" 50

# --- Stage-in -----------------------------------------------------------------
# The Docker daemon runs as root and NFS squashes root: it cannot even create a
# bind mount of a path under /home (job 14040). So nothing from NFS is mounted.
# The config and a local corpus are copied to NVMe under STAGE, mirroring their
# absolute paths, and STAGE's copy of the project is mounted at the project's
# own path: relative paths in the config resolve exactly as on the host.
STAGE="${SCRATCH_DIR}/stage"
# The source path, read by the image's Python from stdin (the host's python3 is
# not ours to depend on, and the container cannot open the NFS file itself).
SOURCE_PATH="$(docker run --rm -i --user "$(id -u):$(id -g)" --entrypoint python3 \
    --label "project=${PROJECT_NAME}" --label "role=plan-config" --label "slurm_job=${SLURM_JOB_ID}" \
    "${SFT_IMAGE_CPU}" -c '
import json, sys
config = json.load(sys.stdin)
source = config.get("source") or {}
print((source.get("params") or {}).get("path") or "" if source.get("plugin", "local") == "local" else "")
' < "${CONFIG}")"

stage_in() {
    local _src="$1"
    mkdir -p "${STAGE}$(dirname "${_src}")"
    if [[ -d "${_src}" ]]; then
        rsync -a "${_src}/" "${STAGE}${_src}/"
    else
        rsync -a "${_src}" "${STAGE}${_src}"
    fi
}

echo "[STAGE-IN] config ${CONFIG}"
mkdir -p "${STAGE}${PROJECT_DIR}"
stage_in "${CONFIG}"
MOUNTS=(-v "${STAGE}${PROJECT_DIR}:${PROJECT_DIR}:ro" -v "${SCRATCH_DIR}:/scratch" -v "${SFT_MODEL_CACHE}:/cache")
if [[ -n "${SOURCE_PATH}" ]]; then
    [[ "${SOURCE_PATH}" = /* ]] || SOURCE_PATH="${PROJECT_DIR}/${SOURCE_PATH}"
    if [[ ! -e "${SOURCE_PATH}" ]]; then
        echo "[ERRO] corpus not found: ${SOURCE_PATH}"
        exit 1
    fi
    echo "[STAGE-IN] corpus ${SOURCE_PATH} ($(du -sh "${SOURCE_PATH}" | cut -f1))"
    stage_in "${SOURCE_PATH}"
    if [[ "${SOURCE_PATH}" != "${PROJECT_DIR}"/* ]]; then
        SOURCE_PARENT="$(dirname "${SOURCE_PATH}")"
        MOUNTS+=(-v "${STAGE}${SOURCE_PARENT}:${SOURCE_PARENT}:ro")
    fi
else
    echo "[STAGE-IN] non-local source: nothing to copy"
fi

ENV_ARGS=(-e HOME=/tmp -e HF_HOME=/cache/huggingface -e SFT_CACHE_DIR=/cache)
if [[ -f "${HOME}/.secrets/tokens" ]]; then
    # shellcheck source=/dev/null
    set +x; source "${HOME}/.secrets/tokens"
fi
[[ -n "${HF_TOKEN:-}" ]] && ENV_ARGS+=(-e HF_TOKEN)

CONTAINER="$(container_name plan)"
on_term() {
    echo "[TERM] stopping ${CONTAINER}"
    docker kill "${CONTAINER}" 2>/dev/null || true
}
trap on_term TERM INT

STATUS=0
docker run --rm --init --name "${CONTAINER}" \
    --user "$(id -u):$(id -g)" \
    --cpus "${SLURM_CPUS_PER_TASK:-8}" \
    --label "project=${PROJECT_NAME}" --label "role=plan" --label "slurm_job=${SLURM_JOB_ID}" \
    "${ENV_ARGS[@]}" "${MOUNTS[@]}" \
    -w "${PROJECT_DIR}" \
    "${SFT_IMAGE_CPU}" \
    plan --config "${CONFIG}" --run-dir "/scratch/${RUN_NAME}" || STATUS=$?

# Stage-out always, also after a failure: a partial plan is evidence.
# --delete is safe here and only here: the check above proved there is no
# plan.json in NFS_RUN_DIR, so it holds at most a previous failed attempt, whose
# leftover snapshot shards must not mix with this one.
if [[ -d "${SCRATCH_RUN_DIR}" ]]; then
    echo "[STAGE-OUT] ${SCRATCH_RUN_DIR} -> ${NFS_RUN_DIR}"
    rsync -a --delete --exclude '*.lock' "${SCRATCH_RUN_DIR}/" "${NFS_RUN_DIR}/" \
        || STATUS=$(( STATUS ? STATUS : 1 ))
else
    echo "[STAGE-OUT] the planner created no run directory; nothing to copy"
fi
cleanup_scratch "${SCRATCH_DIR}" alpine:latest

if [[ "${STATUS}" -ne 0 ]]; then
    echo "[ERRO] plan failed with status ${STATUS}; partial output at ${NFS_RUN_DIR}"
    exit "${STATUS}"
fi
if [[ ! -f "${NFS_RUN_DIR}/plan.json" ]]; then
    echo "[ERRO] the planner exited 0 but wrote no plan.json"
    exit 1
fi
echo "[PLAN] done $(date '+%F %T'): ${NFS_RUN_DIR}/plan.json"
echo "[PLAN] next: slurm/submit_generate.sh ${RUN_NAME}"
