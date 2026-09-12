#!/usr/bin/env bash
#SBATCH --job-name=label-fraction
#SBATCH --partition=h100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=24:00:00
# Does the estimand say anything, or is it ceiling-limited?
#
# SUPERSEDED by label_budget_sweep.sh. This script budgets by FRACTION, which
# hands the held-out arm (CODE-15%, 102,385 patients) up to 29x the labels of
# the in-corpus datasets it is subtracted from; the resulting gaps swing from
# -0.037 to +0.081 across budgets with nothing about contamination changing.
# Its three completed pairs are kept as a secondary analysis and are only ever
# read as real-vs-placebo differences, never as levels.
#
# THE PROBLEM. At full labels the strong comparator reaches 0.98-0.99 macro
# AUROC on six of seven datasets, and the foundation model's advantage over it
# is near zero wherever the comparator has no headroom left:
#
#   dataset      baseline   headroom   advantage
#   ningbo         0.9936     0.0064     +0.0001
#   chapman        0.9902     0.0098     -0.0048
#   code15         0.9902     0.0098     -0.0018
#   ptbxl          0.9849     0.0151     -0.0019
#   cpsc           0.9842     0.0158     -0.0063
#   georgia        0.9666     0.0334     +0.0042
#   cpsc_extra     0.8833     0.1167     +0.0374
#
# The one dataset with real headroom is the one dataset with a real advantage.
# That is a DESCRIPTION of seven points, not a fitted relationship: Pearson over
# them is +0.98 but Spearman is +0.39, and dropping cpsc_extra takes Pearson to
# +0.59 and Spearman to +0.03. The apparent correlation is one point, and an
# earlier version of this header reported the +0.98 as if it were a finding.
#
# A difference-of-advantages estimand cannot detect contamination where neither
# arm can move, so +0.0066 may be "no effect" or may be "no room to measure" --
# and those are different papers. A reviewer who plots these seven points sees
# it immediately.
#
# THE FIX. Restrict the label budget. This is the standard SSL evaluation
# protocol precisely because a pretrained representation is supposed to
# separate from a supervised baseline when labels are scarce, and a supervised
# CNN trained on 1% of patients cannot saturate. If contamination inflates
# in-corpus performance, the low-label regime is where it shows.
#
# BOTH ARMS GET THE SAME BUDGET. Restricting the probe while leaving the
# baseline at full data would manufacture an advantage that has nothing to do
# with pretraining -- the mirror image of the comparator failure that produced
# the +0.0737 artifact. --label-fraction applies to the probe and the baseline
# together.
#
# AND EACH FRACTION GETS ITS PLACEBO. A low-label result without its own
# random-init control repeats exactly the error the placebo was introduced to
# catch. The pairs are what get read, never a real arm alone.
#
# Subsampling is by PATIENT and nested across fractions at a fixed seed, so 1%
# is a subset of 5% is a subset of 10%: without nesting each point draws a
# different population and the curve confounds sample identity with sample size.
#
# Cost: training on a fraction of the data is CHEAPER than the full arm, so all
# eight runs together cost well under the 6h15m a single full-label arm took.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR=/scratch/maktas2/uv-cache
export HF_HOME=/scratch/maktas2/hf-cache
export TMPDIR=/scratch/maktas2/tmp
: "${ECGCONTAM_DATA:?set ECGCONTAM_DATA}"
: "${ECGCONTAM_RESULTS:?set ECGCONTAM_RESULTS}"
echo "data=$ECGCONTAM_DATA results=$ECGCONTAM_RESULTS"
nvidia-smi --query-gpu=name --format=csv,noheader || true

# Ascending, so the cheapest and most informative point lands first: if the job
# is ever cut short, 1% is the fraction the argument most depends on.
for F in 0.01 0.05 0.10 0.25; do
    TAG=$(echo "$F" | sed 's/0\.//')
    echo "=========== REAL ARM, label fraction $F ==========="
# --only-model ecg_fm pins this script to the artifact it is credited with.
# Every committed result it produced contains exactly one model. run_probes.py
# with no --only-model fits every mapped, eligible, RUNNABLE model, and that
# set grew when ST-MEM entered models/registry.MODELS -- so re-running this
# today would quietly add a second model's arm to the same file, with no
# placebo anywhere for it. A real arm without its own random-init control is
# the error this study exists to name, and it must not arrive as a side effect
# of a registry entry.
    uv run python scripts/run_probes.py \
        --only-model ecg_fm \
        --arch xresnet1d101 --recipe strong --batch-size 128 \
        --label-fraction "$F" \
        --out "probes_xresnet1d101_lf${TAG}.json"

    echo "=========== PLACEBO, label fraction $F ==========="
    uv run python scripts/run_placebo.py \
        --fm-tag ecg_fm_randinit \
        --arch xresnet1d101 --recipe strong --batch-size 128 \
        --label-fraction "$F" \
        --out "placebo_xresnet1d101_lf${TAG}.json"
done

echo "=========== DONE ==========="
