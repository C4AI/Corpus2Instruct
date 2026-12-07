#!/usr/bin/env bash
# V1 — generation on real GPUs. Four GPUs, the project quota.
#
# T3  hardware detection: GPU count, CUDA_VISIBLE_DEVICES filtering, topology
# T5  smoke: one article, 25 tasks, engine derived at run time
# T6  throughput: the same plan at batch 1 and at the derived batch, side by
#     side on separate GPUs — the claim the redesign rests on
# T7  revision feedback: retries carry the diagnosis, after the document
# T8  replicas planned automatically by scripts/run_replicas.sh, whole corpus
# T9  interrupt and resume: SIGTERM mid-run, rerun, no duplicates
# T15 answer balance in T8: labelled tasks spread over their answers, choice
#     tasks over their positions (rounds 3-4: 100% "Implicação")
# T16 coverage in T8: how often examples of a document cite the same passage
#
# NAO usar '#!/bin/bash -l'.
#SBATCH --job-name=sft-v1-gpu
#SBATCH --partition=dgx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH --time=12:00:00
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
if (( ${#GPU_IDS[@]} < 4 )); then
    echo "[ERRO] V1 needs 4 GPUs, got ${#GPU_IDS[@]}"; exit 1
fi
ALL_GPUS="$(IFS=,; echo "${GPU_IDS[*]}")"
SCRATCH_DIR="${SFT_SCRATCH_ROOT}/validation_${SLURM_JOB_ID}"
mkdir -p "${SCRATCH_DIR}" "${RESULTS_DIR}"
chmod 711 "${SCRATCH_BASE}" 2>/dev/null || true
# shellcheck source=/dev/null
[[ -f "${HOME}/.secrets/tokens" ]] && source "${HOME}/.secrets/tokens"

RUNS=(t5-smoke t6a-batch1 t6b-derived t8-replicas t9-resume)
finish() {
    kill_job_containers
    stage_out "${RUNS[@]}"
}
trap 'finish; exit 0' TERM INT
trap finish EXIT

echo "[V1] $(date '+%F %T') | GPUs fisicas ${ALL_GPUS}"
lazy_build "${SFT_IMAGE_CUDA}" docker/Dockerfile.cuda "${PROJECT_DIR}"
stage_in "${RUNS[@]}"

# --- T3: hardware ------------------------------------------------------------
nvidia-smi topo -m > "${RESULTS_DIR}/t3_topo.txt" 2>&1 || true
nvidia-smi -L > "${RESULTS_DIR}/t3_gpus.txt" 2>&1 || true
sft t3 "${ALL_GPUS}" -- hardware --json > "${SCRATCH_DIR}/t3_all.json" 2>/dev/null || true
sft t3 "${ALL_GPUS}" -e CUDA_VISIBLE_DEVICES=1,3 -- hardware --json > "${SCRATCH_DIR}/t3_filtered.json" 2>/dev/null || true
sft t3 "${GPU_IDS[0]}" -- hardware --json > "${SCRATCH_DIR}/t3_one.json" 2>/dev/null || true
cp "${SCRATCH_DIR}"/t3_*.json "${RESULTS_DIR}/" 2>/dev/null || true
for CASE in "all:4" "filtered:2" "one:1"; do
    NAME="${CASE%%:*}"; WANT="${CASE##*:}"
    if DETAIL="$(python3 validation/checks.py hardware "${SCRATCH_DIR}/t3_${NAME}.json" "${WANT}" 2>&1)"; then
        record "T3:${NAME}" pass "${DETAIL}"
    else
        record "T3:${NAME}" fail "${DETAIL}"
    fi
done

# --- T5 and T6, in parallel on separate GPUs ---------------------------------
# Each arm alone on its GPU: the comparison is per GPU, so no arm steals from
# another. T6a pins batch 1 through the environment, as an operator would.
sft t5 "${GPU_IDS[0]}" -- run --plan /scratch/t5-smoke/plan.json > "${RESULTS_DIR}/t5.log" 2>&1 &
PID_T5=$!
sft t6a "${GPU_IDS[1]}" -e SFT_MAX_NUM_SEQS=1 -- run --plan /scratch/t6a-batch1/plan.json > "${RESULTS_DIR}/t6a.log" 2>&1 &
PID_T6A=$!
sft t6b "${GPU_IDS[2]}" -- run --plan /scratch/t6b-derived/plan.json > "${RESULTS_DIR}/t6b.log" 2>&1 &
PID_T6B=$!
STATUS_T5=0; wait "${PID_T5}" || STATUS_T5=$?
STATUS_T6A=0; wait "${PID_T6A}" || STATUS_T6A=$?
STATUS_T6B=0; wait "${PID_T6B}" || STATUS_T6B=$?
stage_out t5-smoke t6a-batch1 t6b-derived

check_summary() {
    local test="$1" run="$2" exit_code="$3" detail
    if detail="$(python3 validation/checks.py summary "${VALIDATION_ROOT}/${run}" 2>&1)" && [[ "${exit_code}" =~ ^(0|4)$ ]]; then
        record "${test}" pass "${detail}"
    else
        # Nested braces inside ${var:-...} leave a stray "}" when var is set.
        [[ -n "${detail}" ]] || detail="{\"exit\": ${exit_code}}"
        record "${test}" fail "${detail}"
    fi
}
check_summary T5 t5-smoke "${STATUS_T5}"
check_summary T6a t6a-batch1 "${STATUS_T6A}"
check_summary T6b t6b-derived "${STATUS_T6B}"
if DETAIL="$(python3 validation/checks.py throughput "${VALIDATION_ROOT}/t6a-batch1" "${VALIDATION_ROOT}/t6b-derived" 2>&1)"; then
    record T6 pass "${DETAIL}"
else
    record T6 fail "${DETAIL}"
fi
# T7 is read off the T5 run, which keeps request bodies.
# checks.py exits 1 when the summary fails, which is legitimate here; a
# "|| echo" fallback would then append a second JSON document to the first.
T7="$(python3 validation/checks.py summary "${VALIDATION_ROOT}/t5-smoke" 2>/dev/null \
      | python3 -c 'import json,sys; print(json.dumps(json.load(sys.stdin)["revision_feedback"]))' 2>/dev/null)" || true
[[ -n "${T7}" ]] || T7='{}'

# No retry that could carry a diagnosis means nothing was tested: skip, not pass.
T7_VERDICT="$(python3 -c "import json,sys; r=json.loads(sys.argv[1])
if not r.get('expected_diagnosis'): print('skip')
elif r['missing_diagnosis']==0 and r['diagnosis_last']==r['carrying_diagnosis']: print('pass')
else: print('fail')" "${T7}" 2>/dev/null || echo fail)"
record T7 "${T7_VERDICT}" "${T7}"

# --- T8: replicas planned automatically --------------------------------------
# One container holds all four GPUs; run_replicas.sh asks `hardware` for the
# layout and launches one process per replica, as on a workstation.
STATUS_T8=0
sft t8 "${ALL_GPUS}" -e SFT_CONTEXT_TOKENS=98304 --entrypoint /bin/bash -- \
    -lc "cd /workspace && exec scripts/run_replicas.sh /scratch/t8-replicas" > "${RESULTS_DIR}/t8.log" 2>&1 || STATUS_T8=$?
cp -r "${SCRATCH_DIR}/t8-replicas/logs" "${RESULTS_DIR}/t8-replica-logs" 2>/dev/null || true
stage_out t8-replicas
REPLICAS="$(python3 -c "import json; print(json.load(open('${SCRATCH_DIR}/t3_all.json'))['deployment']['replicas'])" 2>/dev/null || echo 4)"
if DETAIL="$(python3 validation/checks.py integrity "${VALIDATION_ROOT}/t8-replicas" "${REPLICAS}" 2>&1)" && [[ "${STATUS_T8}" =~ ^(0|4)$ ]]; then
    record T8:integrity pass "${DETAIL}"
else
    [[ -n "${DETAIL}" ]] || DETAIL="{\"exit\": ${STATUS_T8}}"
    record T8:integrity fail "${DETAIL}"
fi
check_summary T8:summary t8-replicas "${STATUS_T8}"
if DETAIL="$(python3 validation/checks.py balance "${VALIDATION_ROOT}/t8-replicas" 2>&1)"; then
    record T15 pass "${DETAIL}"
else
    record T15 fail "${DETAIL}"
fi
# T16: how much the examples of a document repeat each other's citations,
# against rounds 5-7 (47% repeated, 65% of citations in the first half).
record T16 info "$(python3 validation/checks.py coverage "${VALIDATION_ROOT}/t8-replicas" 2>/dev/null || echo '{}')"

# --- T9: interrupt and resume ------------------------------------------------
# Long enough to load the model and be mid-generation, then SIGTERM the
# launcher, which forwards it to every replica.
T9_CONTAINER="$(container_name t9)"
sft t9 "${ALL_GPUS}" --entrypoint /bin/bash -- \
    -lc "cd /workspace && exec scripts/run_replicas.sh /scratch/t9-resume" > "${RESULTS_DIR}/t9_first.log" 2>&1 &
PID_T9=$!
sleep "${T9_INTERRUPT_AFTER:-600}"
docker kill --signal=TERM "${T9_CONTAINER}" >/dev/null 2>&1 || true
STATUS_T9_FIRST=0; wait "${PID_T9}" || STATUS_T9_FIRST=$?
checkpoint_db "${SCRATCH_DIR}/t9-resume/run.db" || true
BEFORE="$(python3 -c "import sqlite3; c=sqlite3.connect('${SCRATCH_DIR}/t9-resume/run.db'); print(c.execute(\"SELECT COUNT(*) FROM slots WHERE status IN ('accepted','skipped')\").fetchone()[0])")"
TOTAL_T9="$(python3 -c "import sqlite3; print(sqlite3.connect('${SCRATCH_DIR}/t9-resume/run.db').execute('SELECT COUNT(*) FROM slots').fetchone()[0])")"
# If every slot was already terminal the interruption landed too late to test
# anything; that is inconclusive, not a pass.
T9_MID_RUN=$([[ "${BEFORE:-0}" -lt "${TOTAL_T9:-0}" ]] && echo true || echo false)
STATUS_T9=0
sft t9 "${ALL_GPUS}" --entrypoint /bin/bash -- \
    -lc "cd /workspace && exec scripts/run_replicas.sh /scratch/t9-resume" > "${RESULTS_DIR}/t9_resume.log" 2>&1 || STATUS_T9=$?
stage_out t9-resume
if DETAIL="$(python3 validation/checks.py integrity "${VALIDATION_ROOT}/t9-resume" "${REPLICAS}" 2>&1)" \
        && [[ "${STATUS_T9}" =~ ^(0|4)$ ]]; then
    record T9 "$([[ "${T9_MID_RUN}" == true ]] && echo pass || echo inconclusive)" \
        "{\"terminal_before_resume\": ${BEFORE:-0}, \"slots\": ${TOTAL_T9:-0}, \"interrupted_mid_run\": ${T9_MID_RUN}, \"first_exit\": ${STATUS_T9_FIRST}, \"integrity\": ${DETAIL}}"
else
    record T9 fail "{\"terminal_before_resume\": ${BEFORE:-0}, \"first_exit\": ${STATUS_T9_FIRST}, \"resume_exit\": ${STATUS_T9}, \"integrity\": ${DETAIL:-null}}"
fi

echo "[V1] done $(date '+%F %T')"
