#!/usr/bin/env bash
# Queue the whole GPU validation battery as one dependency chain.
#
#   validation/submit_battery.sh                # start as soon as resources allow
#   validation/submit_battery.sh --after 10954  # GPU jobs wait for another job
#
# --after gates only the GPU jobs. V0 needs no GPU, so it starts at once and a
# broken image surfaces in minutes instead of after someone else's run ends.
#
# Chain, never more than SFT_MAX_GPUS GPUs at once:
#   V0 build (CPU) -> V1 generation (4 GPUs) -> V2 judges (2 GPUs)
#     -> T13 array via slurm/submit_generate.sh (4 x 1 GPU) -> finalize
#     -> V4 report (CPU, after everything, whatever happened)
# Plans must exist under runs/validation/ (see validation/README.md).
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_DIR}"
source config.env

AFTER=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --after) AFTER="$2"; shift 2 ;;
        -h|--help) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

for RUN in t5-smoke t6a-batch1 t6b-derived t8-replicas t9-resume t13-slurm; do
    [[ -f "runs/validation/${RUN}/plan.json" ]] || { echo "missing plan runs/validation/${RUN}" >&2; exit 1; }
done
mkdir -p logs/validation runs/validation/results

GRES_TYPE="${SFT_GRES_TYPE:+${SFT_GRES_TYPE}:}"
# Comma-separated dependency types must all hold: the image built, and the
# gating job (if any) has ended.


V0=$(sbatch --parsable validation/v0_build.sbatch)
GPU_GATE="afterok:${V0}${AFTER:+,afterany:${AFTER}}"
V1=$(sbatch --parsable --dependency="${GPU_GATE}" --kill-on-invalid-dep=yes \
    --gres="gpu:${GRES_TYPE}4" validation/v1_gpu.sbatch)
V2=$(sbatch --parsable --dependency="afterany:${V1}" \
    --gres="gpu:${GRES_TYPE}2" validation/v2_judge.sbatch)

T13_OUT="$(slurm/submit_generate.sh validation/t13-slurm --after "${V2}" --replicas 4 --time 04:00:00)"
ARRAY=$(awk '/^array:/ {print $2}' <<< "${T13_OUT}")
FINALIZE=$(awk '/^finalize:/ {print $2}' <<< "${T13_OUT}")

V4=$(sbatch --parsable --dependency="afterany:${V0}:${V1}:${V2}:${ARRAY}:${FINALIZE}" validation/v4_report.sbatch)

cat <<SUMMARY
validation battery queued (V0 now${AFTER:+; GPU jobs after job ${AFTER}})
  V0 build       ${V0}
  V1 generation  ${V1}   (4 GPUs)
  V2 judges      ${V2}   (2 GPUs)
  T13 array      ${ARRAY}   (4 x 1 GPU)
  T13 finalize   ${FINALIZE}
  V4 report      ${V4}
follow:  squeue -j ${V0},${V1},${V2},${ARRAY},${FINALIZE},${V4}
report:  runs/validation/results/REPORT.md
cancel:  scancel ${V0} ${V1} ${V2} ${ARRAY} ${FINALIZE} ${V4}
SUMMARY
