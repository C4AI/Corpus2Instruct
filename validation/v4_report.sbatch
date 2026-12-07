#!/usr/bin/env bash
# V4 — check the Slurm-path run (T13) and render the report. CPU only.
#
# Runs after everything else with afterany, so it reports failures too. Host
# python3 only: it must work even if every image failed to build.
#
# NAO usar '#!/bin/bash -l'.
#SBATCH --job-name=sft-v4-report
#SBATCH --partition=dgx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/validation/%x_%j.out
#SBATCH --error=logs/validation/%x_%j.err
set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR:?submit from the project directory}"
cd "${PROJECT_DIR}"
source config.env
source validation/lib.sh
mkdir -p "${RESULTS_DIR}"

# --- T13: the run submit_generate.sh produced --------------------------------
T13_RUN="${VALIDATION_ROOT}/t13-slurm"
FINALIZE_LOG="$(ls -t logs/sft-finalize_*.out 2>/dev/null | head -1 || true)"
VERIFIED=false
[[ -n "${FINALIZE_LOG}" ]] && grep -q "\[STAGE-OUT\] verified" "${FINALIZE_LOG}" && VERIFIED=true
if [[ -f "${T13_RUN}/run.db" ]] && DETAIL="$(python3 validation/checks.py integrity "${T13_RUN}" "${T13_SHARDS:-4}" 2>&1)" \
        && [[ "${VERIFIED}" == true ]]; then
    record T13 pass "{\"finalize_verified\": true, \"integrity\": ${DETAIL}}"
else
    [[ -n "${DETAIL:-}" ]] || DETAIL=null
    record T13 fail "{\"finalize_verified\": ${VERIFIED}, \"finalize_log\": \"${FINALIZE_LOG}\", \"integrity\": ${DETAIL}}"
fi

python3 validation/report.py "${RESULTS_DIR}" > /dev/null
echo "[V4] report at ${RESULTS_DIR}/REPORT.md"
