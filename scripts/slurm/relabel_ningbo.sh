#!/usr/bin/env bash
#SBATCH --job-name=relabel-ningbo
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
# No GPU: --labels-only never loads a checkpoint. It re-derives labels through
# the same dataset loader and rewrites labels.npy/patient_ids.npy in place,
# refusing if the reloaded row count disagrees with the embeddings already on
# disk.
#
# Ningbo only. data/dx_mapping_scored.csv puts all 213 complete-LBBB (733534002)
# records in ningbo and zero in every other source, so ningbo is the only
# dataset whose labels the fix changes -- from 35 LBBB positives to ~248.
#
# EVERY downstream artifact reads these arrays, so this job must finish before
# probes/placebo/identity/controls are re-run. Submit those with
# --dependency=afterok:<this job id>.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR=/scratch/maktas2/uv-cache
export HF_HOME=/scratch/maktas2/hf-cache
export TMPDIR=/scratch/maktas2/tmp
: "${ECGCONTAM_DATA:?set ECGCONTAM_DATA}"
: "${ECGCONTAM_RESULTS:?set ECGCONTAM_RESULTS}"
echo "data=$ECGCONTAM_DATA results=$ECGCONTAM_RESULTS"

for ri in "" "--random-init"; do
    for m in ecg_fm hubert_ecg; do
        echo "=========== labels: $m ningbo ${ri:-(pretrained)} ==========="
        uv run python scripts/extract_embeddings.py \
            --model "$m" --dataset ningbo --labels-only $ri
    done
done

echo "=========== DONE: ningbo labels rewritten for all four tags ==========="
