#!/usr/bin/env bash
# Submit a sharded generation run on Slurm: replicas as an array, then one
# finalize job that stages the run back to NFS.
#
#   slurm/submit_generate.sh RUN_NAME
#   slurm/submit_generate.sh RUN_NAME --replicas 8 --gpus-per-replica 1
#   slurm/submit_generate.sh RUN_NAME --after 10934        # wait for another job to end
#   slurm/submit_generate.sh RUN_NAME --after-ok 10935     # ... and only if it succeeded
#
# The plan must already exist at ${SFT_NFS_RUN_ROOT}/RUN_NAME (corpus2instruct plan).
# At most SFT_MAX_GPUS GPUs are in use at any moment: the array is throttled to
# SFT_MAX_GPUS / gpus-per-replica concurrent tasks, whatever --replicas says.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_DIR}"
source "${PROJECT_DIR}/config.env"

usage() {
    sed -n '2,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit "${1:-2}"
}

[[ $# -ge 1 ]] || usage
RUN_NAME="$1"; shift
[[ "${RUN_NAME}" == -* ]] && usage

GPUS_PER_REPLICA="${SFT_GPUS_PER_REPLICA:-1}"
MAX_GPUS="${SFT_MAX_GPUS:-8}"
REPLICAS=""
AFTER=""
AFTER_OK=""
TIME="${SFT_GENERATE_TIME:-2-00:00:00}"
CPUS="${SFT_CPUS_PER_REPLICA:-16}"
MEM="${SFT_MEM_PER_REPLICA:-128G}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --replicas) REPLICAS="$2"; shift 2 ;;
        --gpus-per-replica) GPUS_PER_REPLICA="$2"; shift 2 ;;
        --after) AFTER="$2"; shift 2 ;;
        --after-ok) AFTER_OK="$2"; shift 2 ;;
        --time) TIME="$2"; shift 2 ;;
        --cpus) CPUS="$2"; shift 2 ;;
        --mem) MEM="$2"; shift 2 ;;
        -h|--help) usage 0 ;;
        *) echo "unknown option: $1" >&2; usage ;;
    esac
done

if [[ ! -f "${SFT_NFS_RUN_ROOT}/${RUN_NAME}/plan.json" ]]; then
    echo "no plan at ${SFT_NFS_RUN_ROOT}/${RUN_NAME}; run 'corpus2instruct plan --run-dir ...' first" >&2
    exit 1
fi

THROTTLE=$(( MAX_GPUS / GPUS_PER_REPLICA ))
if (( THROTTLE < 1 )); then
    echo "a replica needs ${GPUS_PER_REPLICA} GPUs but the quota is ${MAX_GPUS}" >&2
    exit 1
fi
REPLICAS="${REPLICAS:-${THROTTLE}}"

# The GPU type is optional so the same script works on clusters that name
# their gres differently.
GRES="gpu:${GPUS_PER_REPLICA}"
[[ -n "${SFT_GRES_TYPE:-}" ]] && GRES="gpu:${SFT_GRES_TYPE}:${GPUS_PER_REPLICA}"

DEPENDENCIES=()
[[ -n "${AFTER}" ]] && DEPENDENCIES+=("afterany:${AFTER}")
# afterok: a failed prerequisite (an image build, say) cancels the run instead
# of letting it start on what the prerequisite was meant to replace.
[[ -n "${AFTER_OK}" ]] && DEPENDENCIES+=("afterok:${AFTER_OK}")
DEPENDENCY=()
(( ${#DEPENDENCIES[@]} )) && DEPENDENCY=(--dependency="$(IFS=,; echo "${DEPENDENCIES[*]}")")

mkdir -p "${PROJECT_DIR}/logs"

ARRAY_ID=$(sbatch --parsable \
    "${DEPENDENCY[@]}" \
    --kill-on-invalid-dep=yes \
    --array="0-$(( REPLICAS - 1 ))%${THROTTLE}" \
    --gres="${GRES}" \
    --cpus-per-task="${CPUS}" \
    --mem="${MEM}" \
    --time="${TIME}" \
    slurm/generate.sbatch "${RUN_NAME}")

FINALIZE_ID=$(sbatch --parsable \
    --dependency="afterany:${ARRAY_ID}" \
    --kill-on-invalid-dep=yes \
    slurm/finalize.sbatch "${RUN_NAME}" "${ARRAY_ID}")

echo "run:       ${RUN_NAME}"
echo "replicas:  ${REPLICAS} x ${GPUS_PER_REPLICA} GPU(s), at most ${THROTTLE} at once"
[[ -n "${AFTER}" ]] && echo "waits for: ${AFTER}"
[[ -n "${AFTER_OK}" ]] && echo "needs ok:  ${AFTER_OK}"
echo "array:     ${ARRAY_ID}"
echo "finalize:  ${FINALIZE_ID}"
echo "follow:    squeue -j ${ARRAY_ID},${FINALIZE_ID}"
