#!/usr/bin/env bash
# One array task per engine replica. SLURM_ARRAY_TASK_ID is the shard index, so
# the CLI needs no scheduler-specific flags.
#
# Do not submit this directly: slurm/submit_generate.sh submits this array
# and the finalize job with the right dependencies and the GPU quota.
#
# Staging model. The run directory is copied from NFS to node-local NVMe ONCE
# per array, under a lock, and every task works on that single copy: run.db is
# one SQLite database that all shards write to. Tasks never copy back; the
# finalize job does, after every task has stopped, from a checkpointed database.
# Copying a live WAL database, or re-staging over it while siblings write, is
# how a run gets silently corrupted.
#
# NAO usar '#!/bin/bash -l' (FAILED 1:0 mesmo com exit 0 neste cluster).
#SBATCH --job-name=sft-generate
#SBATCH --partition=dgx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --signal=B:TERM@300
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR:?submit from the project directory}"
cd "${PROJECT_DIR}"
source "${PROJECT_DIR}/config.env"
source "${PROJECT_DIR}/scripts/slurm_common.sh"
require_vars PROJECT_NAME SFT_NFS_RUN_ROOT SFT_SCRATCH_ROOT SFT_MODEL_CACHE SFT_IMAGE_CUDA

RUN_NAME="${1:?usage: sbatch ... generate.sbatch RUN_NAME}"
ARRAY_ID="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID}}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
TASK_COUNT="${SLURM_ARRAY_TASK_COUNT:-1}"

# Physical GPU indices granted to THIS task. Slurm's cgroup isolation does not
# reach the Docker daemon (measured in nemo-extractor job 9981): `--gpus all`
# would hand the container every GPU on the node, other users' included.
GPUS="${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-}}"
if [[ -z "${GPUS}" ]]; then
    echo "[ERRO] No GPU allocated to this task. Submit with --gres=gpu:N."
    exit 1
fi

NFS_RUN_DIR="${SFT_NFS_RUN_ROOT}/${RUN_NAME}"
SCRATCH_DIR="${SFT_SCRATCH_ROOT}/generate_${ARRAY_ID}"
SCRATCH_RUN_DIR="${SCRATCH_DIR}/${RUN_NAME}"
if [[ ! -f "${NFS_RUN_DIR}/plan.json" ]]; then
    echo "[ERRO] ${NFS_RUN_DIR}/plan.json not found; run 'corpus2instruct plan' first."
    exit 1
fi

mkdir -p "${PROJECT_DIR}/logs" "${SCRATCH_DIR}" "${SFT_MODEL_CACHE}"
chmod 711 "${SCRATCH_BASE}" 2>/dev/null || true

echo "============================================================"
echo " ${PROJECT_NAME} generate | array ${ARRAY_ID} task ${TASK_ID}/${TASK_COUNT}"
echo " GPUs fisicas: ${GPUS} | run: ${RUN_NAME} | $(date '+%F %T')"
echo "============================================================"

# --- Image (built once per node, under a lock) ------------------------------
(
    flock 8
    lazy_build "${SFT_IMAGE_CUDA}" "${PROJECT_DIR}/docker/Dockerfile.cuda" "${PROJECT_DIR}"
) 8>"${SCRATCH_BASE}/.${PROJECT_NAME}-build.lock"

# --- Stage-in, once per array ------------------------------------------------
# The first task to take the lock copies the run; the rest find the marker and
# skip. Re-staging over a database that a sibling is already writing would roll
# its progress back.
(
    flock 9
    if [[ ! -f "${SCRATCH_DIR}/.staged" ]]; then
        check_disk_space "${SCRATCH_BASE}" 50
        echo "[STAGE-IN] ${NFS_RUN_DIR} -> ${SCRATCH_RUN_DIR}"
        # rsync creates only the last path component; a run name with a slash
        # (validation/t13-slurm) failed here with code 11 in job 10964.
        mkdir -p "${SCRATCH_RUN_DIR}"
        rsync -a "${NFS_RUN_DIR}/" "${SCRATCH_RUN_DIR}/"
        touch "${SCRATCH_DIR}/.staged"
    else
        echo "[STAGE-IN] already staged by a sibling task"
    fi
) 9>"${SCRATCH_DIR}/.stage.lock"

# --- Run the replica ---------------------------------------------------------
CONTAINER="$(container_name generate)"
RUN_PID=""

on_term() {
    # Interruption is a resumable state, not a failure: stop the replica so it
    # records what it finished, and exit 0 so afterok chains keep working.
    echo "[TERM] stopping ${CONTAINER} gracefully"
    docker kill --signal=TERM "${CONTAINER}" 2>/dev/null || true
    # Slurm sends SIGKILL to this script KillWait (30 s) after the TERM, and a
    # killed docker client leaves its container running. A replica still
    # loading the model ignores TERM for minutes: jobs 14215 kept 8 GPUs busy
    # after their scancel and the next block failed at startup. Give the
    # replica SFT_TERM_GRACE_SECONDS, then force it; in-flight work is
    # reconciled on resume and missing checkpoint rows are rewritten.
    local waited=0
    while (( waited < ${SFT_TERM_GRACE_SECONDS:-20} )) \
          && [[ "$(docker inspect -f '{{.State.Running}}' "${CONTAINER}" 2>/dev/null)" == "true" ]]; do
        sleep 1
        waited=$(( waited + 1 ))
    done
    if [[ "$(docker inspect -f '{{.State.Running}}' "${CONTAINER}" 2>/dev/null)" == "true" ]]; then
        echo "[TERM] ${CONTAINER} still running after ${waited}s; killing it"
        docker kill "${CONTAINER}" 2>/dev/null || true
    fi
    [[ -n "${RUN_PID}" ]] && wait "${RUN_PID}" 2>/dev/null || true
    exit 0
}
trap on_term TERM INT

# HF_TOKEN for gated checkpoints, read without echoing it.
if [[ -f "${HOME}/.secrets/tokens" ]]; then
    # shellcheck source=/dev/null
    set +x; source "${HOME}/.secrets/tokens"
fi
# VLLM_CACHE_ROOT on the persistent cache: torch.compile artifacts survive the
# container, so a restart with the same engine layout skips the compilation.
ENV_ARGS=(-e HOME=/tmp -e HF_HOME=/cache/huggingface -e SFT_CACHE_DIR=/cache
          -e VLLM_CACHE_ROOT=/cache/vllm
          -e SFT_SHARD_INDEX="${TASK_ID}" -e SFT_SHARD_COUNT="${TASK_COUNT}")
[[ -n "${HF_TOKEN:-}" ]] && ENV_ARGS+=(-e HF_TOKEN)
for VAR in SFT_TP_SIZE SFT_MAX_NUM_SEQS SFT_GPU_MEMORY_UTILIZATION SFT_KV_CACHE_DTYPE SFT_MODEL_WEIGHT_GIB \
           SFT_SCHEDULER_BATCH_SIZE SFT_DP_SIZE SFT_EXPERT_PARALLEL SFT_MAX_NUM_BATCHED_TOKENS \
           SFT_ASYNC_SCHEDULING SFT_ALL2ALL_BACKEND SFT_ENGINE_STATS_INTERVAL SFT_LAZY_PREPARATION \
           SFT_SPECULATIVE_CONFIG SFT_MAX_CUDAGRAPH_CAPTURE_SIZE SFT_SCHEDULING_POLICY; do
    # Value spelled out: config.env is sourced, not exported, so a bare
    # "-e VAR" would hand the container nothing.
    [[ -n "${!VAR:-}" ]] && ENV_ARGS+=(-e "${VAR}=${!VAR}")
done

# Nested quotes are required with more than one GPU: Docker splits --gpus on
# commas otherwise (nemo-extractor jobs 10891/10892). No --runtime nvidia next
# to --gpus device=, the daemon rejects the pair.
# --init: tini forwards SIGTERM to the replica; as PID 1 without a handler it
# would be ignored until the handlers are installed, i.e. during model load.
docker run --rm --init --name "${CONTAINER}" \
    --gpus "\"device=${GPUS}\"" --ipc=host \
    --user "$(id -u):$(id -g)" \
    --cpus "${SLURM_CPUS_PER_TASK:-16}" \
    --label "project=${PROJECT_NAME}" --label "role=generate" \
    --label "slurm_job=${SLURM_JOB_ID}" --label "slurm_array_job=${ARRAY_ID}" \
    "${ENV_ARGS[@]}" \
    -v "${SCRATCH_DIR}:/scratch" \
    -v "${SFT_MODEL_CACHE}:/cache" \
    "${SFT_IMAGE_CUDA}" \
    run --plan "/scratch/${RUN_NAME}/plan.json" &
RUN_PID=$!
STATUS=0
wait "${RUN_PID}" || STATUS=$?

echo "replica ${TASK_ID}/${TASK_COUNT} finished with status ${STATUS} at $(date '+%F %T')"
# 4 means slots were exhausted: the shard ran to the end and a rerun can retry
# them. Reported, not treated as a job failure.
[[ "${STATUS}" -eq 4 ]] && exit 0
exit "${STATUS}"
