#!/usr/bin/env bash
#SBATCH --job-name=e13-determinism
#SBATCH --partition=preempt
#SBATCH --qos=preempt
#SBATCH --gres=gpu:H100:1
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=10:00:00
#
# E13 -- the fine-tuned arm's own nondeterminism, and the tolerance A2's
# +0.0142 must be read against (docs/PREREGISTRATION.md).
#
# BOTH ARMS, which is more than the pre-registration's literal text asked for.
# It committed three refits of code15 and cpsc_extra; it did not say which arm.
# The quantity being defended is a DIFFERENCE between two arms, so measuring
# only one would leave the difference's tolerance to an assumption -- at best
# the single-arm spread, at worst the sum of two. Measured directly instead.
#
# code15 FIRST in both arms: it carries estimand weight 1.0 where every
# in-corpus dataset carries 1/6, so if a preemption stops this job early, the
# dataset that decides the tolerance is the one already done.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
module load python3/3.11.0
export PATH="$HOME/.local/bin:$PATH"
: "${ECGCONTAM_DATA:?set ECGCONTAM_DATA}"
: "${ECGCONTAM_RESULTS:?set ECGCONTAM_RESULTS}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ECGCONTAM_DATA/.cache/uv}"
export HF_HOME="${HF_HOME:-$ECGCONTAM_DATA/.cache/huggingface}"
export TMPDIR="${TMPDIR:-$ECGCONTAM_DATA/.cache/tmp}"
mkdir -p "$UV_CACHE_DIR" "$HF_HOME" "$TMPDIR"
nvidia-smi --query-gpu=name --format=csv,noheader || true

if ! uv run python -c "import fairseq_signals" 2>/dev/null; then
    echo "FATAL: fairseq_signals is not importable; repair with" >&2
    echo "  srun -p interactive -c 8 --mem=32G -t 02:00:00 bash scripts/slurm/setup_ecgfm.sh" >&2
    exit 1
fi

echo "=========== E13 REAL ARM: 3 refits, A2 recipe ==========="
uv run python scripts/diag_finetune_determinism.py \
    --datasets code15 cpsc_extra --repeats 3 \
    --out finetune_determinism.json

echo "=========== E13 PLACEBO ARM: 3 refits, A2 recipe ==========="
uv run python scripts/diag_finetune_determinism.py \
    --datasets code15 cpsc_extra --repeats 3 --random-init \
    --out finetune_determinism_placebo.json

echo "=========== E13 DONE ==========="
