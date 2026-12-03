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
# THE COMPARATOR IS NOT TRAINED HERE. docs/PREREGISTRATION.md pre-commits it as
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

# ONE ARM PER JOB IS AN ESCAPE HATCH, NOT THE DEFAULT. Both arms in one job is
# right for six of the seven datasets and keeps the pairing inside one unit of
# scheduling. CODE-15% is the exception: 102,385 patients against CPSC's ~6,900
# means ~10 h per arm at EPOCHS=10, and both arms would sit exactly on this
# job's 20 h wall -- on a preemptible partition that restarts the dataset from
# zero, since the cache is per (arm, tag, dataset) and nothing checkpoints
# mid-dataset.
#
# SPLIT WITH A DEPENDENCY, NEVER CONCURRENTLY. Run the placebo as
# afterok:<real job>, which preserves the ordering the whole-job version gets
# for free: a failure can leave a real arm with no placebo, which
# tests/test_arm_pairing.py can see, but never a placebo with no real arm,
# which reads like a control nobody ran an experiment for.
ARM="${ECGCONTAM_E8_ARM:-both}"
case "$ARM" in
    both|real|placebo) ;;
    *) echo "ECGCONTAM_E8_ARM must be both, real or placebo (got '$ARM')" >&2
       exit 1 ;;
esac
# AMENDMENT A1 (docs/PREREGISTRATION.md), off unless asked for. Empty means the
# pre-committed recipe, which is what results/e8/finetune.json was produced
# under and must stay reproducible from cache; ECGCONTAM_E8_CLIP=1.0 selects the
# amended arm, which lands in DIFFERENT cache keys because the clip setting
# joins the key when it is not None. The two runs therefore coexist rather than
# one overwriting the other -- the original's divergence is part of the finding.
# A2 needs three of these where A1 needed one, so they are built generically.
# All empty means the pre-committed recipe and the same cache keys as the run
# that produced results/e8/finetune.json.
CLIP="${ECGCONTAM_E8_CLIP:-}"
LR="${ECGCONTAM_E8_LR:-}"
EDIV="${ECGCONTAM_E8_ENCODER_DIV:-}"
RECIPE_ARGS=()
RECIPE_TAG="unamended"
if [[ -n "$CLIP" ]]; then
    RECIPE_ARGS+=(--ft-clip "$CLIP")
    RECIPE_TAG="a1_clip$CLIP"
fi
if [[ -n "$LR" ]]; then
    RECIPE_ARGS+=(--ft-lr "$LR")
    RECIPE_TAG="${RECIPE_TAG}_lr$LR"
fi
if [[ -n "$EDIV" ]]; then
    RECIPE_ARGS+=(--ft-encoder-div "$EDIV")
    RECIPE_TAG="a2_clip${CLIP}_lr${LR}_ediv${EDIV}"
fi

STATUS="$ECGCONTAM_RESULTS/e8_status.txt"
mkdir -p "$(dirname "$STATUS")"
echo "ds=$DS model=$MODEL recipe=$RECIPE_TAG start $(date -Is) job=${SLURM_JOB_ID:-none}" >> "$STATUS"
nvidia-smi --query-gpu=name --format=csv,noheader || true

# PREFLIGHT: fairseq_signals, before the GPU is touched. It is a cluster-only
# editable install and is NOT a declared dependency -- it cannot be, since pip
# cannot build it off the cluster -- so `uv run` treats it as extraneous and
# prunes it whenever it re-syncs the venv against a changed lockfile. That is
# not hypothetical: a pyproject edit on 2026-09-15 removed it silently, and
# job 1930036 discovered it on 2026-09-17 by failing 35 s into an H100
# allocation. Seven jobs submitted that day would have failed seven times.
#
# The checkpoint load is deep inside the first fold, so without this the error
# arrives AFTER the scheduler has handed out a GPU and the cache lookups have
# run. Fail here instead, with the fix in the message.
if ! uv run python -c "import fairseq_signals" 2>/dev/null; then
    echo "FATAL: fairseq_signals is not importable in this venv." >&2
    echo "  ECG-FM cannot load without it. Repair it in an allocation:" >&2
    echo "    srun -p interactive -c 8 --mem=32G -t 02:00:00 \\" >&2
    echo "      bash scripts/slurm/setup_ecgfm.sh" >&2
    echo "ds=$DS PREFLIGHT FAILED (fairseq_signals) $(date -Is)" >> "$STATUS"
    exit 1
fi

# --cache-only: these jobs FILL THE CACHE and write no artifact. The estimand
# is a mean over datasets and cannot be computed from one, so a per-dataset run
# that tried to assemble it would raise on an empty held-out arm -- after
# paying for five folds of fine-tuning. The final assembly pass over all seven
# datasets is cheap and runs once they are all cached.
if [[ "$ARM" == "both" || "$ARM" == "real" ]]; then
    echo "=========== E8 REAL ARM: $MODEL fine-tuned, $DS ==========="
    uv run python scripts/run_finetune.py \
        --model "$MODEL" --datasets "$DS" "${RECIPE_ARGS[@]}" --cache-only
    echo "ds=$DS recipe=$RECIPE_TAG real done $(date -Is)" >> "$STATUS"
fi

if [[ "$ARM" == "both" || "$ARM" == "placebo" ]]; then
    echo "=========== E8 PLACEBO: random-init $MODEL, identical recipe ==========="
    uv run python scripts/run_finetune.py \
        --model "$MODEL" --fm-tag "${MODEL}_randinit" --baseline-tag "$MODEL" \
        --datasets "$DS" "${RECIPE_ARGS[@]}" --cache-only
    echo "ds=$DS recipe=$RECIPE_TAG placebo done $(date -Is)" >> "$STATUS"
fi

echo "=========== DONE ($ARM, $RECIPE_TAG) ==========="
