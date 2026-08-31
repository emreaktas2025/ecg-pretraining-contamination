#!/usr/bin/env bash
#SBATCH --job-name=baseline2-xresnet
#SBATCH --partition=h100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
# Generous: 5 seeds x 7 datasets x 30 epochs of a 101-layer net over 207,606
# records. At batch 128 this should land near 3h, but the per-step cost on
# this architecture has never been measured on this hardware, so the walltime
# is set from the pessimistic end rather than the estimate.
#SBATCH --time=24:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR=/scratch/maktas2/uv-cache
export HF_HOME=/scratch/maktas2/hf-cache
export TMPDIR=/scratch/maktas2/tmp
: "${ECGCONTAM_DATA:?set ECGCONTAM_DATA}"
: "${ECGCONTAM_RESULTS:?set ECGCONTAM_RESULTS}"
echo "data=$ECGCONTAM_DATA results=$ECGCONTAM_RESULTS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# Batch 128, not the original 32: a 101-layer net at batch 32 badly
# under-occupies an H100. The reference arm's batch size is untouched -- this
# flag only ever applies to the second comparator.
echo "=========== E2 under the SECOND comparator (xresnet1d101/strong) ==========="
uv run python scripts/run_probes.py \
    --arch xresnet1d101 --recipe strong --batch-size 128 \
    --out probes_xresnet1d101.json

echo "=========== DONE ==========="
