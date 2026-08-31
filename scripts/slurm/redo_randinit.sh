#!/usr/bin/env bash
# Re-extract ONLY ecg_fm's random-init embeddings, after the R29 fix took the
# control's re-randomisation coverage from 94.72% to 100%. E2 and E3 do not use
# the random-init encoder, so only E4 changes.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR=/scratch/maktas2/uv-cache HF_HOME=/scratch/maktas2/hf-cache TMPDIR=/scratch/maktas2/tmp
: "${ECGCONTAM_DATA:?}"; : "${ECGCONTAM_RESULTS:?}"
DATASETS=(chapman code15 cpsc cpsc_extra georgia ningbo ptbxl)
D=${DATASETS[$SLURM_ARRAY_TASK_ID]}
echo "task $SLURM_ARRAY_TASK_ID -> ecg_fm/$D (random-init only)"
uv run python scripts/extract_embeddings.py --model ecg_fm --dataset "$D" --random-init
