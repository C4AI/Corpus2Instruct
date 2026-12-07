#!/usr/bin/env bash
# Rebuild an image after a code change. lazy_build (generate/plan/finalize)
# only builds a missing image, so without this job a node keeps running the
# code it first built.
#
#   sbatch slurm/build_image.sbatch          # CUDA image (default)
#   sbatch slurm/build_image.sbatch cpu      # CPU image; stalls on the cluster's
#                                            # PMTU black hole while it persists
#
# The current image is kept as ${IMAGE}-prev-YYYYMMDD before the build, so a
# bad build is one `docker tag` away from rollback. After the build, the job
# imports the package from the NEW image and prints the source tree's git
# state, so the log says which code the image carries.
#
# NAO usar '#!/bin/bash -l'.
#SBATCH --job-name=sft-build
#SBATCH --partition=dgx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR:?submit from the project directory}"
cd "${PROJECT_DIR}"
source "${PROJECT_DIR}/config.env"
source "${PROJECT_DIR}/scripts/slurm_common.sh"
require_vars PROJECT_NAME SCRATCH_BASE SFT_IMAGE_CPU SFT_IMAGE_CUDA

KIND="${1:-cuda}"
case "${KIND}" in
    cuda) IMAGE="${SFT_IMAGE_CUDA}"; DOCKERFILE=docker/Dockerfile.cuda ;;
    cpu)  IMAGE="${SFT_IMAGE_CPU}";  DOCKERFILE=docker/Dockerfile.cpu ;;
    *) echo "[ERRO] usage: build_image.sbatch [cuda|cpu]"; exit 2 ;;
esac
mkdir -p "${PROJECT_DIR}/logs"

echo "[BUILD] ${IMAGE} from ${DOCKERFILE} | job ${SLURM_JOB_ID} | $(date '+%F %T')"
echo "[BUILD] source: $(git -C "${PROJECT_DIR}" rev-parse --short HEAD 2>/dev/null || echo '?')" \
     "+ $(git -C "${PROJECT_DIR}" status --porcelain 2>/dev/null | wc -l) uncommitted path(s)"

# The same lock as lazy_build: no generate/plan/finalize may build or start
# from a half-tagged image meanwhile.
(
    flock 8
    if docker image inspect "${IMAGE}" &>/dev/null; then
        BACKUP="${IMAGE}-prev-$(date +%Y%m%d)"
        docker tag "${IMAGE}" "${BACKUP}"
        echo "[BUILD] previous image kept as ${BACKUP}"
    fi
    docker build --progress=plain -t "${IMAGE}" -f "${DOCKERFILE}" "${PROJECT_DIR}"
) 8>"${SCRATCH_BASE}/.${PROJECT_NAME}-build.lock"

# Prove the new image runs the current code: the assigned-pairs mode (upstream,
# 29/11/2026) and its DGX sizing are the markers. Extend the check when a
# later change must be confirmed in the image.
docker run --rm --name "$(container_name build-check)" \
    --label "project=${PROJECT_NAME}" --label "role=build-check" --label "slurm_job=${SLURM_JOB_ID}" \
    --user "$(id -u):$(id -g)" -e HOME=/tmp --entrypoint python3 "${IMAGE}" -c '
import corpus2instruct.assigned.planner
import corpus2instruct.engine as engine
assert hasattr(engine, "Shard"), "image lacks replica sharding"
assert hasattr(engine, "ASSIGNED_CONCURRENCY_TARGET"), "image carries code from before the assigned-pairs port"
import corpus2instruct.progress as progress
assert hasattr(progress, "DATABASE_REFRESH_COST_FACTOR"), "image lacks the throttled progress figures (02/12/2026)"
assert hasattr(engine, "_runtime_scheduler_batch_size"), "image lacks SFT_SCHEDULER_BATCH_SIZE (02/12/2026)"
import inspect, corpus2instruct.state as state
assert "idx_attempts_request_id" in inspect.getsource(state), "image lacks the attempts(request_id) index (02/12/2026)"
import corpus2instruct.assigned.contracts as contracts
assert "reasoning_style" in inspect.getsource(contracts), "image carries code from before Corpus2Instruct 0.4.0 (reasoning_style think)"
print("[BUILD] check ok: 0.4.0 package, assigned pairs, replica sharding and the 02/12 main-thread fixes present")
'
echo "[BUILD] done $(date '+%F %T')"
