#!/usr/bin/env bash
# E8 amended (A1) assembly: both arms, from cache, no GPU.
#
# --out is mandatory here and the driver enforces it: a clipped run is a
# non-pre-committed recipe, so run_finetune.py refuses to let it write
# finetune.json. That refusal is the guard that keeps the original artifact --
# whose divergence is part of E8's finding -- from being overwritten by its own
# amendment.
set -euo pipefail
cd /scratch/maktas2/ml4h-contamination
module load python3/3.11.0
export PATH="$HOME/.local/bin:$PATH"
: "${ECGCONTAM_DATA:?set ECGCONTAM_DATA}"
: "${ECGCONTAM_RESULTS:?set ECGCONTAM_RESULTS}"
export UV_CACHE_DIR="$ECGCONTAM_DATA/.cache/uv"
export HF_HOME="$ECGCONTAM_DATA/.cache/huggingface"
export TMPDIR="$ECGCONTAM_DATA/.cache/tmp"

echo "=========== A1 ASSEMBLY: REAL ARM ==========="
uv run python scripts/run_finetune.py --model ecg_fm --ft-clip 1.0 \
    --device cpu --out finetune_a1.json

echo "=========== A1 ASSEMBLY: PLACEBO ==========="
uv run python scripts/run_finetune.py --model ecg_fm \
    --fm-tag ecg_fm_randinit --baseline-tag ecg_fm --ft-clip 1.0 \
    --device cpu --out finetune_a1_placebo.json

echo "=========== A1 ASSEMBLY DONE ==========="
