#!/usr/bin/env bash
#SBATCH --job-name=e14-budget
#SBATCH --partition=preempt
#SBATCH --qos=preempt
#SBATCH --gres=gpu:H100:1
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#
# E14 -- the estimand at ONE equal absolute budget, both arms, all seven
# datasets, cache-only (docs/PREREGISTRATION.md). Budget selected by
# ECGCONTAM_E14_BUDGET; submit once per budget in {100, 300, 1000}.
#
# ONE JOB PER BUDGET, not per dataset, because a budgeted fit is cheap: the FM
# arm trains at most FT_MIN_STEPS=870 optimiser steps regardless of dataset
# size. What does NOT shrink with the budget is inference -- every record still
# gets an out-of-fold prediction -- which is the lesson label_budget_sweep.sh
# learned by being priced at 5x under.
#
# THE COMPARATOR IS NOT RETRAINED. --min-steps 1000 with xresnet1d101/strong/128
# is exactly what E2's probe sweep ran at these same three budgets, so the
# comparator side comes from cache. Change any of those four and this job starts
# training a second comparator without saying so.
#
# TWO FLOORS, ON PURPOSE. --ft-min-steps 870 is the FM arm's, derived from the
# smallest full-label arm under THIS recipe; --min-steps 1000 is the
# comparator's, derived from its own. They are different numbers because they
# describe different models.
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

N="${ECGCONTAM_E14_BUDGET:?set ECGCONTAM_E14_BUDGET to 100, 300 or 1000}"
STATUS="$ECGCONTAM_RESULTS/e14_status.txt"
mkdir -p "$(dirname "$STATUS")"

if ! uv run python -c "import fairseq_signals" 2>/dev/null; then
    echo "FATAL: fairseq_signals is not importable; repair with" >&2
    echo "  srun -p interactive -c 8 --mem=32G -t 02:00:00 bash scripts/slurm/setup_ecgfm.sh" >&2
    echo "budget=$N PREFLIGHT FAILED $(date -Is)" >> "$STATUS"
    exit 1
fi

# A2's recipe, unchanged, plus the budget. A2 is what trains stably; running the
# budget sweep under the recipe that diverged would measure the divergence again.
A2=(--ft-clip 1.0 --ft-lr 5e-4 --ft-encoder-div 20)
BUDGET=(--label-patients "$N" --ft-min-steps 870 --min-steps 1000)

echo "budget=$N start $(date -Is) job=${SLURM_JOB_ID:-none}" >> "$STATUS"

for DS in ptbxl cpsc cpsc_extra chapman ningbo georgia code15; do
    echo "=========== E14 n=$N REAL: $DS ==========="
    uv run python scripts/run_finetune.py --model ecg_fm --datasets "$DS" \
        "${A2[@]}" "${BUDGET[@]}" --cache-only
    echo "budget=$N ds=$DS real done $(date -Is)" >> "$STATUS"

    echo "=========== E14 n=$N PLACEBO: $DS ==========="
    uv run python scripts/run_finetune.py --model ecg_fm \
        --fm-tag ecg_fm_randinit --baseline-tag ecg_fm --datasets "$DS" \
        "${A2[@]}" "${BUDGET[@]}" --cache-only
    echo "budget=$N ds=$DS placebo done $(date -Is)" >> "$STATUS"
done

echo "=========== E14 n=$N CACHE COMPLETE ==========="
