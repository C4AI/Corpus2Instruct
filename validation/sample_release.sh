#!/usr/bin/env bash
# Wikipedia (200, >=2000 chars) and BDTD (40) samples of the CPT release for the
# small vs large document test of 26/11/2026. Run from the project dir:
#   srun -p dgx -n 1 -c 8 --mem=32G -t 00:15:00 bash validation/sample_release.sh
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT=/output/${USER}/corpus2instruct/samples_$SLURM_JOB_ID
mkdir -p "$OUT"
run() {
  docker run --rm -i --user "$(id -u):$(id -g)" -e HOME=/tmp \
    --name "corpus2instruct-sample-${SLURM_JOB_ID}-$1" \
    --label project=corpus2instruct --label role=sample --label slurm_job=$SLURM_JOB_ID \
    -v /output/${USER}/cpt-corpus/release/v1.1-final/kept:/kept:ro -v "$OUT":/out \
    --entrypoint python3 corpus2instruct:cpu - "${@:2}" < "$PROJECT_DIR/validation/sample_release.py"
}
run wiki --kept /kept --source wikipedia_ptbr_2026 --count 200 --min-chars 2000 --seed 42 --output /out/wiki-200.jsonl
run bdtd --kept /kept --source bdtd --count 40 --seed 42 --output /out/bdtd-40.jsonl
rsync -av "$OUT"/ "$PROJECT_DIR/runs/samples/"
rm -rf "$OUT"
