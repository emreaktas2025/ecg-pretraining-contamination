#!/usr/bin/env bash
#SBATCH --job-name=e12-arm
#SBATCH --partition=preempt
#SBATCH --qos=preempt
#SBATCH --gres=gpu:H100:1
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=10:00:00
#
# E12, one (model, comparator) pair per job.
#
# WHY SPLIT. e12_corrected_ci.sh ran all twelve arms in one 6h job on the
# assumption that every arm is a prediction-cache hit and therefore cheap. The
# cache part was right -- that job trained nothing -- but the BOOTSTRAP is the
# cost, not the fitting: b=2,000 replicates over seven datasets re-scores about
# 420,000 AUROCs and takes ~25 minutes per arm. run_probes.py is far worse than
# that, because it computes the estimand CI plus one leave-one-dataset-out CI
# per in-corpus dataset: seven bootstraps, not one, so ~3 hours for a single
# real arm.
#
# Twelve arms at that rate is roughly nine hours and the job had six. Rather
# than drop the leave-one-out intervals to fit -- they are in the committed
# artifacts and the paper cites them -- each pair gets its own job and they run
# in parallel.
#
# ECGCONTAM_E12_ARM selects the pair. Each writes different filenames, so two
# of these can never race for an output.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
export PATH="$HOME/.local/bin:$PATH"
: "${ECGCONTAM_DATA:?set ECGCONTAM_DATA}"
: "${ECGCONTAM_RESULTS:?set ECGCONTAM_RESULTS}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ECGCONTAM_DATA/.cache/uv}"
export HF_HOME="${HF_HOME:-$ECGCONTAM_DATA/.cache/huggingface}"
export TMPDIR="${TMPDIR:-$ECGCONTAM_DATA/.cache/tmp}"
mkdir -p "$UV_CACHE_DIR" "$HF_HOME" "$TMPDIR"
ARM="${ECGCONTAM_E12_ARM:?set ECGCONTAM_E12_ARM to code15-reference|code15-strong|st_mem-strong}"
STATUS="$ECGCONTAM_RESULTS/e12_status.txt"
echo "arm=$ARM start $(date -Is) job=${SLURM_JOB_ID:-none}" >> "$STATUS"

# Real arm first in every case: if the clock runs out mid-pair what exists on
# disk is an uncontrolled arm rather than nothing, and an uncontrolled arm is
# visible to tests/test_arm_pairing.py. The reverse order would leave a placebo
# with no partner, which nothing looks for.
case "$ARM" in
  code15-reference)
    # NOTE: code15's reference-comparator baseline is the one prediction-cache
    # entry that is MISSING (diagnose_cancellation.py found it), so this arm
    # trains it on the largest dataset in the study. That is why this job gets
    # the full ten hours while the others would fit in less.
    uv run python scripts/run_probes.py --only-model ecg_fm
    uv run python scripts/run_placebo.py --fm-tag ecg_fm_randinit --out placebo.json
    ;;
  code15-strong)
    uv run python scripts/run_probes.py \
        --only-model ecg_fm \
        --arch xresnet1d101 --recipe strong --batch-size 128 \
        --out probes_xresnet1d101.json
    uv run python scripts/run_placebo.py \
        --fm-tag ecg_fm_randinit \
        --arch xresnet1d101 --recipe strong --batch-size 128 \
        --out placebo_xresnet1d101.json
    ;;
  st_mem-strong)
    uv run python scripts/run_probes.py \
        --only-model st_mem \
        --arch xresnet1d101 --recipe strong --batch-size 128 \
        --out probes_st_mem_xresnet1d101.json
    uv run python scripts/run_placebo.py \
        --fm-tag st_mem_randinit --baseline-tag st_mem --model st_mem \
        --arch xresnet1d101 --recipe strong --batch-size 128 \
        --out placebo_st_mem_xresnet1d101.json
    ;;
  *)
    echo "ECGCONTAM_E12_ARM=$ARM is not one of code15-reference," \
         "code15-strong, st_mem-strong" >&2
    exit 2
    ;;
esac
echo "arm=$ARM done $(date -Is)" >> "$STATUS"
echo "=========== DONE ==========="
