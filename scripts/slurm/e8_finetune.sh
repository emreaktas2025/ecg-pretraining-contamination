#!/usr/bin/env bash
#SBATCH --job-name=e8-finetune
#SBATCH --partition=preempt
#SBATCH --qos=preempt
#SBATCH --gres=gpu:H100:1
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=20:00:00
#
# E8 -- the fine-tuning arm. The last experiment, and the expensive one.
#
# ONE DATASET PER JOB, selected by ECGCONTAM_E8_DATASET. Submit seven times per
# arm. The reason is E12's lesson: that job assumed twelve arms would fit in
# six hours because every arm was a cache hit, and the bootstrap turned out to
# cost far more than the fitting. Here the fitting genuinely dominates -- five
# folds of end-to-end fine-tuning on one GPU -- and a single job covering seven
# datasets and both arms would be seventy fine-tuning runs behind one wall
# clock, with no way to extend it (SLURM refuses a user request to raise the
# TimeLimit of a running job; verified on 1916901).
#
# PREEMPTION IS CHEAP AT THE DATASET BOUNDARY AND EXPENSIVE INSIDE ONE. The
# prediction cache is keyed per (arm, tag, dataset), so a requeued job re-reads
# every completed dataset in seconds. It does NOT checkpoint mid-dataset, so a
# preemption during ptbxl's five folds loses those folds. One dataset per job
# keeps the most that can be lost to one dataset.
#
# REAL ARM FIRST, THEN PLACEBO, in that order, because a wall-clock kill
# between them leaves a complete real arm rather than a placebo with no
# partner -- and tests/test_arm_pairing.py can see an unpartnered real arm.
#
# THE COMPARATOR IS NOT TRAINED HERE. PLAN.md section 6 pre-commits it as
# xresnet1d101/strong/128, which E2 already cached, so the fine-tuned arm is
# scored against literally the same comparator predictions the probe arm was.
# If a comparator entry is missing the driver will train it, which is why this
# job asks for a GPU it would otherwise barely need beyond the fine-tuning.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
export PATH="$HOME/.local/bin:$PATH"
: "${ECGCONTAM_DATA:?set ECGCONTAM_DATA}"
: "${ECGCONTAM_RESULTS:?set ECGCONTAM_RESULTS}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ECGCONTAM_DATA/.cache/uv}"
export HF_HOME="${HF_HOME:-$ECGCONTAM_DATA/.cache/huggingface}"
export TMPDIR="${TMPDIR:-$ECGCONTAM_DATA/.cache/tmp}"
mkdir -p "$UV_CACHE_DIR" "$HF_HOME" "$TMPDIR"

DS="${ECGCONTAM_E8_DATASET:?set ECGCONTAM_E8_DATASET to one dataset name}"
MODEL="${ECGCONTAM_E8_MODEL:-ecg_fm}"
STATUS="$ECGCONTAM_RESULTS/e8_status.txt"
mkdir -p "$(dirname "$STATUS")"
echo "ds=$DS model=$MODEL start $(date -Is) job=${SLURM_JOB_ID:-none}" >> "$STATUS"
nvidia-smi --query-gpu=name --format=csv,noheader || true

# --cache-only: these jobs FILL THE CACHE and write no artifact. The estimand
# is a mean over datasets and cannot be computed from one, so a per-dataset run
# that tried to assemble it would raise on an empty held-out arm -- after
# paying for five folds of fine-tuning. The final assembly pass over all seven
# datasets is cheap and runs once they are all cached.
echo "=========== E8 REAL ARM: $MODEL fine-tuned, $DS ==========="
uv run python scripts/run_finetune.py \
    --model "$MODEL" --datasets "$DS" --cache-only
echo "ds=$DS real done $(date -Is)" >> "$STATUS"

echo "=========== E8 PLACEBO: random-init $MODEL, identical recipe ==========="
uv run python scripts/run_finetune.py \
    --model "$MODEL" --fm-tag "${MODEL}_randinit" --baseline-tag "$MODEL" \
    --datasets "$DS" --cache-only
echo "ds=$DS placebo done $(date -Is)" >> "$STATUS"

echo "=========== DONE ==========="
