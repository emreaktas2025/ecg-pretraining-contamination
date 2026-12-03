#!/usr/bin/env bash
# Amendment A2's gate (docs/PREREGISTRATION.md): head LR 5e-4, encoder divisor 20 so
# the encoder peak is 2.5e-5, clipping at 1.0 RETAINED because it fixed ningbo.
# One fold, both arms, same two coded criteria as A1 faced.
set -euo pipefail
cd /scratch/maktas2/ml4h-contamination
module load python3/3.11.0
export PATH="$HOME/.local/bin:$PATH"
: "${ECGCONTAM_DATA:?set ECGCONTAM_DATA}"
: "${ECGCONTAM_RESULTS:?set ECGCONTAM_RESULTS}"
export UV_CACHE_DIR="$ECGCONTAM_DATA/.cache/uv"
export HF_HOME="$ECGCONTAM_DATA/.cache/huggingface"
export TMPDIR="$ECGCONTAM_DATA/.cache/tmp"
mkdir -p "$UV_CACHE_DIR" "$HF_HOME" "$TMPDIR"
nvidia-smi --query-gpu=name --format=csv,noheader

if ! uv run python -c "import fairseq_signals" 2>/dev/null; then
    echo "FATAL: fairseq_signals is not importable; repair with" >&2
    echo "  srun -p interactive -c 8 --mem=32G -t 02:00:00 bash scripts/slurm/setup_ecgfm.sh" >&2
    exit 1
fi

A2=(--clip 1.0 --lr 5e-4 --encoder-div 20)

echo "=========== A2 GATE: REAL ARM ==========="
uv run python scripts/diag_finetune_collapse.py --datasets ningbo code15 \
    "${A2[@]}" --out a2_gate.json

echo "=========== A2 GATE: PLACEBO ARM ==========="
uv run python scripts/diag_finetune_collapse.py --datasets ningbo code15 \
    "${A2[@]}" --random-init --out a2_gate_placebo.json

echo "=========== A2 GATE DONE ==========="
