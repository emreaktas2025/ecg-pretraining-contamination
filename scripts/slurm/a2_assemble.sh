#!/usr/bin/env bash
# E8 amended (A2) assembly: both arms, from cache, no GPU.
# --out is mandatory and the driver enforces it -- a non-pre-committed recipe
# may not take finetune.json's name.
set -euo pipefail
cd /scratch/maktas2/ml4h-contamination
module load python3/3.11.0
export PATH="$HOME/.local/bin:$PATH"
: "${ECGCONTAM_DATA:?set ECGCONTAM_DATA}"
: "${ECGCONTAM_RESULTS:?set ECGCONTAM_RESULTS}"
export UV_CACHE_DIR="$ECGCONTAM_DATA/.cache/uv"
export HF_HOME="$ECGCONTAM_DATA/.cache/huggingface"
export TMPDIR="$ECGCONTAM_DATA/.cache/tmp"

A2=(--ft-clip 1.0 --ft-lr 5e-4 --ft-encoder-div 20)

echo "=========== A2 ASSEMBLY: REAL ARM ==========="
uv run python scripts/run_finetune.py --model ecg_fm "${A2[@]}" \
    --device cpu --out finetune_a2.json

echo "=========== A2 ASSEMBLY: PLACEBO ==========="
uv run python scripts/run_finetune.py --model ecg_fm \
    --fm-tag ecg_fm_randinit --baseline-tag ecg_fm "${A2[@]}" \
    --device cpu --out finetune_a2_placebo.json

echo "=========== A2 ASSEMBLY DONE ==========="
