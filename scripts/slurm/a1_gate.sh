#!/usr/bin/env bash
# Amendment A1's gate (docs/PREREGISTRATION.md). One fold, BOTH arms, clipping at 1.0.
# gate_a1 decides pass/fail mechanically from the loss curve -- not by eye.
#
# ningbo as well as code15: its placebo diverged too and it is ~3x cheaper, so a
# wall-clock kill or a preemption still leaves evidence on the cheaper case.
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

echo "=========== A1 GATE: REAL ARM ==========="
uv run python scripts/diag_finetune_collapse.py --datasets ningbo code15 \
    --clip 1.0 --out a1_gate.json

echo "=========== A1 GATE: PLACEBO ARM ==========="
uv run python scripts/diag_finetune_collapse.py --datasets ningbo code15 \
    --clip 1.0 --random-init --out a1_gate_placebo.json

echo "=========== A1 GATE DONE ==========="
