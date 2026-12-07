#!/usr/bin/env bash
# Run one engine replica per GPU over a shared plan, without a scheduler.
#
# The replica count and the GPU assignment come from `corpus2instruct hardware`,
# which sizes them from the host and the checkpoint. The same sharding is what
# a Slurm array produces, so a workstation and the cluster run one code path.
#
#   scripts/run_replicas.sh runs/my-run
#   REPLICAS=2 scripts/run_replicas.sh runs/my-run
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[[ -f "${PROJECT_DIR}/config.env" ]] && source "${PROJECT_DIR}/config.env"

RUN_DIR="${1:-${SFT_RUN_DIR:-}}"
if [[ -z "${RUN_DIR}" ]]; then
    echo "usage: $(basename "$0") RUN_DIR" >&2
    exit 2
fi
if [[ ! -f "${RUN_DIR}/plan.json" ]]; then
    echo "no plan.json in ${RUN_DIR}; run 'corpus2instruct plan' first" >&2
    exit 2
fi

SFT_BIN="${SFT_BIN:-corpus2instruct}"
MODEL="${SFT_MODEL:-google/gemma-4-31B-it-qat-w4a16-ct}"
CACHE_DIR="${SFT_CACHE_DIR:-${PROJECT_DIR}/.cache/sft-dataset-creator}"
TASKS_PER_DOCUMENT="${SFT_TASKS_PER_DOCUMENT:-25}"
LOG_DIR="${SFT_LOG_DIR:-${RUN_DIR}/logs}"
mkdir -p "${LOG_DIR}"

# SFT_REPLICA_DEVICES pins the layout by hand, one replica per "|" group:
#   SFT_REPLICA_DEVICES="0,1|2,3"   two replicas of two GPUs
#   SFT_REPLICA_DEVICES="0|1|2"     three replicas, GPU 3 left for another job
# Anything else is derived by the planner.
if [[ -n "${SFT_REPLICA_DEVICES:-}" ]]; then
    IFS='|' read -r -a ASSIGNMENTS <<< "${SFT_REPLICA_DEVICES}"
    echo "using SFT_REPLICA_DEVICES: ${SFT_REPLICA_DEVICES}"
else
    # Ask the planner what this host can do. --json keeps the contract stable.
    PLAN_JSON="$(mktemp)"
    trap 'rm -f "${PLAN_JSON}"' EXIT
    HARDWARE_ARGS=(--model "${MODEL}" --cache-dir "${CACHE_DIR}" --tasks-per-document "${TASKS_PER_DOCUMENT}" --json)
    [[ -n "${SFT_CONTEXT_TOKENS:-}" ]] && HARDWARE_ARGS+=(--context-tokens "${SFT_CONTEXT_TOKENS}")
    [[ -n "${REPLICAS:-}" ]] && HARDWARE_ARGS+=(--replicas "${REPLICAS}")
    [[ -n "${SFT_TP_SIZE:-}" ]] && HARDWARE_ARGS+=(--tensor-parallel-size "${SFT_TP_SIZE}")

    if ! "${SFT_BIN}" hardware "${HARDWARE_ARGS[@]}" > "${PLAN_JSON}"; then
        cat "${PLAN_JSON}" >&2
        echo "hardware planning failed; nothing was launched." >&2
        echo "Set SFT_REPLICA_DEVICES to pin the layout, or run on a host with GPUs." >&2
        exit 1
    fi

    mapfile -t ASSIGNMENTS < <(python3 -c '
import json, sys
plan = json.load(open(sys.argv[1]))
for devices in plan["deployment"]["assignments"]:
    print(",".join(str(index) for index in devices))
' "${PLAN_JSON}")
fi

REPLICA_COUNT="${#ASSIGNMENTS[@]}"
echo "launching ${REPLICA_COUNT} replica(s) over ${RUN_DIR}"

PIDS=()
for ((SHARD = 0; SHARD < REPLICA_COUNT; SHARD++)); do
    LOG="${LOG_DIR}/replica-$(printf '%03d' "${SHARD}").log"
    echo "  replica ${SHARD}: CUDA_VISIBLE_DEVICES=${ASSIGNMENTS[${SHARD}]} -> ${LOG}"
    CUDA_VISIBLE_DEVICES="${ASSIGNMENTS[${SHARD}]}" \
    SFT_SHARD_INDEX="${SHARD}" \
    SFT_SHARD_COUNT="${REPLICA_COUNT}" \
        "${SFT_BIN}" run --plan "${RUN_DIR}/plan.json" > "${LOG}" 2>&1 &
    PIDS+=($!)
done

# Forward a stop to every replica so Ctrl-C or a shutdown leaves resumable state.
stop_all() {
    echo "stopping replicas..."
    for PID in "${PIDS[@]}"; do kill -TERM "${PID}" 2>/dev/null || true; done
}
trap stop_all TERM INT

# Exit codes carry meaning: 0 finished the shard, 4 left work that a rerun can
# still pick up, anything else is a fault worth reading the log for.
PARTIAL=0
FAILURES=0
for SHARD in "${!PIDS[@]}"; do
    LOG="${LOG_DIR}/replica-$(printf '%03d' "${SHARD}").log"
    STATUS=0
    # A trap firing during `wait` returns >128 while the replica is still
    # shutting down; wait again for its real exit code.
    while true; do
        STATUS=0
        wait "${PIDS[${SHARD}]}" || STATUS=$?
        if (( STATUS > 128 )) && kill -0 "${PIDS[${SHARD}]}" 2>/dev/null; then
            continue
        fi
        break
    done
    case "${STATUS}" in
        0) ;;
        4)
            echo "replica ${SHARD}: finished with slots still exhausted (see ${LOG})"
            PARTIAL=$((PARTIAL + 1))
            ;;
        *)
            echo "replica ${SHARD}: failed with status ${STATUS} (see ${LOG})" >&2
            FAILURES=$((FAILURES + 1))
            ;;
    esac
done

if ((FAILURES > 0)); then
    echo "${FAILURES} of ${REPLICA_COUNT} replica(s) failed" >&2
    exit 1
fi
if ((PARTIAL > 0)); then
    echo "${PARTIAL} of ${REPLICA_COUNT} replica(s) ended partial; rerun to retry the exhausted slots"
    exit 4
fi
echo "all replicas finished; export with: ${SFT_BIN} export ${RUN_DIR}"
