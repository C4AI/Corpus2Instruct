#!/usr/bin/env bash
# V2 — judges over HTTP, on the examples T8 produced. Two GPUs.
#
# T10 mR3 served by vLLM with the qwen3 reasoning parser, scored through the
#     openai_compatible backend: concurrency must actually exceed 1
# T11 a review sample: both judges' scores next to the text, for a human to
#     check whether mR3's per-criterion calibration carries over to our rubric
# T12 a second judge from a third family (Mistral: neither the Gemma generator
#     nor mR3's Qwen), one criterion per call, and its agreement with mR3.
#     Round 3's Granite 3.3 8B and round 4's Mistral scoring all criteria in
#     one call both gave ~5 to everything: agreement with a constant judge
#     measures nothing.
# T12:joint the same judge with all criteria in one call, on a copy of the run:
#     the comparison behind the per-criterion default, recorded as info
# T14 sensitivity: accepted examples made worse in one known way each
#     (validation/probe.py); does each judge lower that criterion?
#
# NAO usar '#!/bin/bash -l'.
#SBATCH --job-name=sft-v2-judge
#SBATCH --partition=dgx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --signal=B:TERM@300
#SBATCH --output=logs/validation/%x_%j.out
#SBATCH --error=logs/validation/%x_%j.err
set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR:?submit from the project directory}"
cd "${PROJECT_DIR}"
source config.env
source scripts/slurm_common.sh
source validation/lib.sh
require_vars PROJECT_NAME SFT_IMAGE_CUDA SFT_MODEL_CACHE SFT_SCRATCH_ROOT

physical_gpus
if (( ${#GPU_IDS[@]} < 2 )); then
    echo "[ERRO] V2 needs 2 GPUs, got ${#GPU_IDS[@]}"; exit 1
fi
SCRATCH_DIR="${SFT_SCRATCH_ROOT}/validation_${SLURM_JOB_ID}"
mkdir -p "${SCRATCH_DIR}" "${RESULTS_DIR}"
# shellcheck source=/dev/null
[[ -f "${HOME}/.secrets/tokens" ]] && source "${HOME}/.secrets/tokens"

SERVER_IMAGE="${SFT_VLLM_SERVER_IMAGE:-vllm/vllm-openai:v0.29.0}"
JUDGE_A="rubricreward/mR3-Qwen3-14B-tgt-prompt-en-thinking"
JUDGE_B="${SFT_V2_JUDGE_B:-mistralai/Mistral-Small-3.2-24B-Instruct-2506}"
PORT_A=$(( 18000 + (SLURM_JOB_ID % 1000) ))
PORT_B=$(( PORT_A + 1000 ))
LIMIT="${SFT_V2_LIMIT:-300}"
SERVER_A="$(container_name judge-server mr3)"
SERVER_B="$(container_name judge-server second)"

finish() {
    docker logs "${SERVER_A}" > "${RESULTS_DIR}/t10_server_mr3.log" 2>&1 || true
    docker logs "${SERVER_B}" > "${RESULTS_DIR}/t12_server_second.log" 2>&1 || true
    kill_job_containers
    stage_out t8-replicas
}
trap 'finish; exit 0' TERM INT
trap finish EXIT

# run.db exists as soon as the plan does; what matters is whether T8 accepted
# anything for the judges to score.
T8_ACCEPTED="$(python3 -c "import sqlite3,sys; print(sqlite3.connect('file:${VALIDATION_ROOT}/t8-replicas/run.db?mode=ro', uri=True).execute(\"SELECT COUNT(*) FROM slots WHERE status='accepted'\").fetchone()[0])" 2>/dev/null || echo 0)"
if [[ "${T8_ACCEPTED}" -eq 0 ]]; then
    for TEST in T10 T12 T14:mr3 T14:second; do
        record "${TEST}" skip '{"reason": "T8 accepted no examples; nothing to score"}'
    done
    exit 0
fi
lazy_build "${SFT_IMAGE_CUDA}" docker/Dockerfile.cuda "${PROJECT_DIR}"
lazy_pull "${SERVER_IMAGE}"
stage_in t8-replicas

serve() {
    local name="$1" gpu="$2" port="$3" model="$4"; shift 4
    # As the host user, like every other container here: the model cache is
    # shared, and a root-owned file in it would break the next non-root reader.
    docker run -d --init --name "${name}" \
        --gpus "\"device=${gpu}\"" --ipc=host \
        --user "$(id -u):$(id -g)" \
        --label "project=${PROJECT_NAME}" --label "role=judge-server" --label "slurm_job=${SLURM_JOB_ID}" \
        -e HOME=/tmp -e HF_HOME=/cache/huggingface -e HF_TOKEN \
        -v "${SFT_MODEL_CACHE}:/cache" \
        -p "${port}:8000" \
        "${SERVER_IMAGE}" --model "${model}" "$@" >/dev/null
}
wait_healthy() {
    local name="$1" port="$2"
    for _ in $(seq 1 360); do
        curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1 && return 0
        docker ps -q --filter "name=${name}" | grep -q . || return 1
        sleep 5
    done
    return 1
}

serve "${SERVER_A}" "${GPU_IDS[0]}" "${PORT_A}" "${JUDGE_A}" \
    --max-model-len 32768 --reasoning-parser qwen3 --gpu-memory-utilization 0.90
# Mistral ships its own tokenizer (tekken) and config format and no HF
# tokenizer.json; its model card serves it this way. Other ids get defaults.
JUDGE_B_ARGS=(--max-model-len 16384 --gpu-memory-utilization 0.90)
[[ "${JUDGE_B,,}" == mistralai/* ]] && JUDGE_B_ARGS+=(--tokenizer-mode mistral --config-format mistral --load-format mistral)
serve "${SERVER_B}" "${GPU_IDS[1]}" "${PORT_B}" "${JUDGE_B}" "${JUDGE_B_ARGS[@]}"
for PAIR in "${SERVER_A}:${PORT_A}" "${SERVER_B}:${PORT_B}"; do
    if ! wait_healthy "${PAIR%%:*}" "${PAIR##*:}"; then
        docker logs --tail 60 "${PAIR%%:*}" > "${RESULTS_DIR}/v2_server_failure_${PAIR%%:*}.log" 2>&1 || true
        record T10 fail "{\"reason\": \"judge server ${PAIR%%:*} did not become healthy\"}"
        exit 1
    fi
done

# The /v1 suffix is required: without it the client posts to the wrong path
# and every request returns 404 (nemo-extractor job 10899).
score_with() {
    local role="$1" port="$2" model="$3" log="$4" run="$5"; shift 5
    local start status=0
    start=$(date +%s)
    sft "${role}" "" --network host -- \
        score "/scratch/${run}" --judge-plugin openai_compatible \
        --judge-base-url "http://127.0.0.1:${port}/v1" --judge-model "${model}" \
        --limit "${LIMIT}" --cache-dir /cache "$@" > "${RESULTS_DIR}/${log}" 2>&1 || status=$?
    echo "$(( $(date +%s) - start )) ${status}"
}
# agreement RUN OUTPUT -- mR3 against the second judge, as JSON.
agreement() {
    sft t12-agree "" -- judge-agreement "/scratch/$1" \
        --judge-a "openai_compatible:${JUDGE_A}" --judge-b "openai_compatible:${JUDGE_B}" --json \
        > "$2" 2>> "${RESULTS_DIR}/t12_agreement.err" || true
    cp "$2" "${RESULTS_DIR}/" 2>/dev/null || true
}
scored_in() { grep -oE 'Scored [0-9]+' "${RESULTS_DIR}/$1" | grep -oE '[0-9]+' | tail -1 || true; }

# --- T10: mR3 ----------------------------------------------------------------
read -r SECONDS_A STATUS_A <<< "$(score_with t10 "${PORT_A}" "${JUDGE_A}" t10_score_mr3.log t8-replicas --concurrency 32)"
docker logs "${SERVER_A}" > "${RESULTS_DIR}/t10_server_mr3.log" 2>&1 || true
# Evidence that requests really overlapped: vLLM logs its running queue.
PEAK_RUNNING="$(grep -oE 'Running: [0-9]+ reqs' "${RESULTS_DIR}/t10_server_mr3.log" | grep -oE '[0-9]+' | sort -n | tail -1 || true)"
SCORED_A="$(scored_in t10_score_mr3.log)"
MALFORMED_A="$(grep -oE '[0-9]+ malformed' "${RESULTS_DIR}/t10_score_mr3.log" | grep -oE '[0-9]+' | tail -1 || true)"
T10_DETAIL="{\"seconds\": ${SECONDS_A}, \"exit\": ${STATUS_A}, \"scored\": ${SCORED_A:-0}, \"malformed\": ${MALFORMED_A:-0}, \"peak_running_requests\": ${PEAK_RUNNING:-0}}"
if [[ "${STATUS_A}" == 0 && "${PEAK_RUNNING:-0}" -gt 1 && "${SCORED_A:-0}" -gt 0 ]]; then
    record T10 pass "${T10_DETAIL}"
else
    record T10 fail "${T10_DETAIL}"
fi

# --- T12: second judge, one criterion per call --------------------------------
read -r SECONDS_B STATUS_B <<< "$(score_with t12 "${PORT_B}" "${JUDGE_B}" t12_score_second.log t8-replicas --concurrency 32 --judge-format criterion)"
agreement t8-replicas "${SCRATCH_DIR}/t12_agreement.json"
# Enough overlap, and neither judge flat: agreement with a constant judge is
# not a measurement. The agreement report goes into the record either way.
T12_VERDICT="$(python3 validation/checks.py agreement "${SCRATCH_DIR}/t12_agreement.json" >/dev/null 2>&1 && echo pass || echo fail)"
T12_DETAIL="$(python3 validation/checks.py agreement "${SCRATCH_DIR}/t12_agreement.json" \
    --extra "second_exit=${STATUS_B}" "second_scored=$(scored_in t12_score_second.log)" "seconds=${SECONDS_B}" 2>/dev/null)" || true
[[ -n "${T12_DETAIL}" ]] || T12_DETAIL="{\"second_exit\": ${STATUS_B}}"
record T12 "${T12_VERDICT}" "${T12_DETAIL}"

# --- T12:joint: the same judge, all criteria in one call ----------------------
# A copy of the run keeps both layouts' scores apart; --rescore replaces the
# per-criterion scores the copy inherited.
checkpoint_db "${SCRATCH_DIR}/t8-replicas/run.db" || true
rsync -a --exclude checkpoints --exclude logs --exclude 'run.db-*' --exclude '*.lock' \
    "${SCRATCH_DIR}/t8-replicas/" "${SCRATCH_DIR}/t8-joint/"
score_with t12-joint "${PORT_B}" "${JUDGE_B}" t12_score_joint.log t8-joint --concurrency 32 --judge-format rubric --rescore >/dev/null
agreement t8-joint "${SCRATCH_DIR}/t12_agreement_joint.json"
record T12:joint info "$(cat "${SCRATCH_DIR}/t12_agreement_joint.json" 2>/dev/null || echo '{}')"

# --- T14: do the judges notice an example made worse? -------------------------
# Agreement over accepted examples cannot tell a lenient judge from a right
# one: those examples are mostly good. Perturbed copies have a known defect.
PROBES="${SCRATCH_DIR}/probes"
PROBE_MIN_DETECTION="${SFT_V2_PROBE_MIN_DETECTION:-0.7}"
checkpoint_db "${SCRATCH_DIR}/t8-joint/run.db" || true
probe_compare() {  # RUN JUDGE [SUFFIX]
    local out
    out="$(python3 validation/probe.py compare "${SCRATCH_DIR}/$1" "${PROBES}" --judge "openai_compatible:$2" --suffix="${3:-}" 2>/dev/null)" || true
    [[ -n "${out}" ]] || out='{}'
    echo "${out}"
}
probe_verdict() {  # JSON -> pass, fail or skip; probe.py says which probes count
    python3 validation/probe.py verdict "$1" --min "${PROBE_MIN_DETECTION}" 2>/dev/null || echo fail
}
if PROBE_MADE="$(python3 validation/probe.py make "${SCRATCH_DIR}/t8-replicas" "${PROBES}" --sample "${SFT_V2_PROBE_SAMPLE:-60}" 2>&1)"; then
    for KIND in accents swap crosstask hidden; do
        cp -a "${PROBES}/probe-${KIND}" "${PROBES}/probe-${KIND}-joint"
        score_with t14-mr3 "${PORT_A}" "${JUDGE_A}" "t14_${KIND}_mr3.log" "probes/probe-${KIND}" --concurrency 32 >/dev/null
        score_with t14-second "${PORT_B}" "${JUDGE_B}" "t14_${KIND}_second.log" "probes/probe-${KIND}" --concurrency 32 --judge-format criterion >/dev/null
        score_with t14-joint "${PORT_B}" "${JUDGE_B}" "t14_${KIND}_joint.log" "probes/probe-${KIND}-joint" --concurrency 32 --judge-format rubric >/dev/null
    done
    MR3_PROBE="$(probe_compare t8-replicas "${JUDGE_A}")"
    SECOND_PROBE="$(probe_compare t8-replicas "${JUDGE_B}")"
    JOINT_PROBE="$(probe_compare t8-joint "${JUDGE_B}" -joint)"
    record T14:mr3 "$(probe_verdict "${MR3_PROBE}")" "${MR3_PROBE}"
    record T14:second "$(probe_verdict "${SECOND_PROBE}")" "${SECOND_PROBE}"
    record T14:joint info "${JOINT_PROBE}"
    # Per-example scores are small enough to keep; the probe run copies are not.
    python3 validation/probe.py dump "${PROBES}" > "${RESULTS_DIR}/t14_scores.jsonl" || true
else
    record T14:mr3 fail "$(python3 -c 'import json,sys; print(json.dumps({"reason": "probe make failed", "output": sys.argv[1][-400:]}))' "${PROBE_MADE}")"
fi
rm -rf "${PROBES}" "${SCRATCH_DIR}/t8-joint"

# --- T11: a sample for a human to read ---------------------------------------
# Spread over documents and tasks, and rendered as Markdown for the reader.
checkpoint_db "${SCRATCH_DIR}/t8-replicas/run.db" || true
python3 validation/t11_sample.py "${SCRATCH_DIR}/t8-replicas" "${RESULTS_DIR}/t11_review_sample" || true
record T11 manual "{\"sample\": \"results/t11_review_sample.md\", \"instruction\": \"read and judge whether the mR3 scores match your own reading\"}"

echo "[V2] done $(date '+%F %T')"
