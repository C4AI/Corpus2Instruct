#!/usr/bin/env bash
# Shared helpers for the GPU validation battery (validation/v*.sbatch).
# Source after config.env and scripts/slurm_common.sh.
#
# Conventions, all of them learned on this cluster:
#   - containers get GPUs by physical index from SLURM_JOB_GPUS, never --gpus all;
#   - containers run as the host user, so nothing they write is root-owned;
#   - containers never mount NFS (root_squash): runs are staged to NVMe by the
#     host, and results are written to NFS by the host.

VALIDATION_ROOT="${SFT_NFS_RUN_ROOT}/validation"
RESULTS_DIR="${VALIDATION_ROOT}/results"
RESULTS_FILE="${RESULTS_DIR}/results.jsonl"

# physical_gpus -> array GPU_IDS with this job's physical indices.
physical_gpus() {
    local raw="${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-}}"
    if [[ -z "${raw}" ]]; then
        echo "[ERRO] no GPU allocated; submit with --gres=gpu:N" >&2
        return 1
    fi
    IFS=',' read -r -a GPU_IDS <<< "${raw}"
}

# record TEST STATUS DETAIL_JSON -- append one result line, written by the host.
record() {
    local test="$1" status="$2" detail="${3:-}"
    [[ -n "${detail}" ]] || detail='{}'
    mkdir -p "${RESULTS_DIR}"
    python3 - "${test}" "${status}" "${detail}" "${SLURM_JOB_ID:-local}" >> "${RESULTS_FILE}" <<'PY'
import json, sys, time
test, status, detail, job = sys.argv[1:5]
try:
    payload = json.loads(detail)
except json.JSONDecodeError:
    payload = {"raw": detail}
print(json.dumps({"test": test, "status": status, "job": job,
                  "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "detail": payload}, ensure_ascii=False))
PY
    echo "[RESULT] ${test}: ${status}"
}

# stage_in NAME... -- copy validation runs from NFS to this job's scratch.
stage_in() {
    local name
    for name in "$@"; do
        mkdir -p "${SCRATCH_DIR}/${name}"
        rsync -a "${VALIDATION_ROOT}/${name}/" "${SCRATCH_DIR}/${name}/"
    done
}

# checkpoint_db PATH -- fold the WAL into run.db so a copy is complete.
checkpoint_db() {
    python3 - "$1" <<'PY'
import sqlite3, sys
connection = sqlite3.connect(sys.argv[1], timeout=120)
connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
connection.close()
PY
}

# stage_out NAME... -- checkpoint and copy runs back to NFS.
stage_out() {
    local name
    for name in "$@"; do
        [[ -d "${SCRATCH_DIR}/${name}" ]] || continue
        [[ -f "${SCRATCH_DIR}/${name}/run.db" ]] && checkpoint_db "${SCRATCH_DIR}/${name}/run.db" || true
        rsync -a --exclude '*.lock' --exclude 'run.db-wal' --exclude 'run.db-shm' \
            "${SCRATCH_DIR}/${name}/" "${VALIDATION_ROOT}/${name}/"
    done
}

# sft ROLE GPU_LIST [docker options...] -- IMAGE_ARGS...
# Runs the CUDA image on the given physical GPUs, as the host user, with the
# job scratch at /scratch and the model cache at /cache.
sft() {
    local role="$1" gpus="$2"; shift 2
    local options=()
    while [[ $# -gt 0 && "$1" != "--" ]]; do options+=("$1"); shift; done
    [[ "${1:-}" == "--" ]] && shift
    local gpu_args=()
    [[ -n "${gpus}" ]] && gpu_args=(--gpus "\"device=${gpus}\"")
    # --init: tini is PID 1 and forwards signals. A process running as PID 1
    # without a handler ignores SIGTERM, so a graceful stop would never land.
    docker run --rm --init --name "$(container_name "${role}")" \
        "${gpu_args[@]}" --ipc=host \
        --user "$(id -u):$(id -g)" \
        --label "project=${PROJECT_NAME}" --label "role=${role}" --label "slurm_job=${SLURM_JOB_ID}" \
        -e HOME=/tmp -e HF_HOME=/cache/huggingface -e SFT_CACHE_DIR=/cache -e HF_TOKEN \
        -v "${SCRATCH_DIR}:/scratch" -v "${SFT_MODEL_CACHE}:/cache" \
        "${options[@]}" \
        "${SFT_IMAGE_CUDA}" "$@"
}

# kill_job_containers -- make sure nothing this job started outlives it.
kill_job_containers() {
    docker ps -q --filter "label=slurm_job=${SLURM_JOB_ID}" | xargs -r docker kill >/dev/null 2>&1 || true
}
