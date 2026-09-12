#!/usr/bin/env bash
#SBATCH --job-name=label-budget
#SBATCH --partition=h100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=12:00:00
# THE PRIMARY LOW-BUDGET EXPERIMENT. Every dataset trains on the SAME NUMBER of
# labelled patients.
#
# WHY THE EXPERIMENT EXISTS. At full labels the strong comparator reaches
# 0.98-0.99 macro-AUROC on six of seven datasets. A difference-of-advantages
# estimand cannot detect contamination where neither arm can move, so the
# pre-registered null (+0.0066 real vs +0.0056 placebo) may be "no effect" or
# may be "no room to measure one" -- and those are different papers. Restricting
# the supervised budget is the standard SSL protocol for exactly this reason: a
# pretrained representation is supposed to separate from a supervised baseline
# when labels are scarce, and a supervised CNN on a few hundred patients cannot
# saturate. If contamination inflates in-corpus performance, this is where it
# shows.
#
# WHY A PATIENT COUNT AND NOT A FRACTION. The first attempt at this swept
# --label-fraction. That was wrong, and the run proves it: the estimand is
# in-corpus minus held-out, the held-out arm is CODE-15% at 102,385 patients,
# and the smallest in-corpus dataset is CPSC-Extra at 3,453.
#
#   dataset      patients    1% =
#   cpsc_extra      3,453      35
#   cpsc            6,877      69
#   ptbxl          18,869     189
#   chapman        10,247     102
#   georgia        10,341     103
#   ningbo         34,889     349
#   code15        102,385   1,024   <- the entire held-out arm
#
# So at 1% the subtracted side trained on up to 29x more labels than the
# in-corpus side. The run returned -0.0367 [-0.0501, -0.0233] with all six
# leave-one-out values negative, which is precisely what a 29x label advantage
# on the held-out arm predicts with no contamination story at all. That number
# is uninterpretable as evidence and is not reported as a finding.
#
# --label-patients removes it: every dataset gets the same absolute budget, and
# a budget a dataset cannot meet raises rather than silently capping (which
# would restore the confound while the artifact still claimed one budget). See
# ecgcontam/sampling.py and tests/test_label_budget.py.
#
# WHY --min-steps 1000. `epochs` fixes passes over the data, so shrinking the
# data shrinks the optimiser steps. At 100 patients and batch 128 the
# comparator would get roughly one step per epoch -- ~30 steps for a 101-layer
# network -- while the probe arm, a logistic regression on frozen embeddings,
# converges regardless. Every low-budget point would then show a large
# "foundation-model advantage" that is an untrained comparator: the exact
# failure that produced this study's retracted +0.0737 headline. 1,000 steps is
# the optimiser-step count of the SMALLEST full-label arm (cpsc_extra: ~27
# steps/epoch x 30), so a low-budget comparator is trained at least as hard as
# the weakest comparator in the reference result. The one-cycle schedule is
# built from the realised step count, so it still anneals to zero.
#
# WHY THIS LADDER. 2,000 is the largest equal budget every dataset can meet:
# CPSC-Extra has 3,453 patients and the probe fits on 4/5 of them (~2,762) and
# the baseline on 80% (~2,762). 100 is small enough that a supervised CNN is
# genuinely label-starved. The points are roughly log-spaced so the curve has
# resolution where the arms are expected to separate.
#
# BUDGETS ARE NESTED at a fixed seed: 100 patients is a subset of 300 is a
# subset of 1,000. Without nesting each point draws a different population and a
# change between points confounds sample identity with sample size.
#
# EVERY BUDGET GETS ITS MATCHED PLACEBO. A low-budget real arm read without its
# own random-init control repeats exactly the error the placebo was introduced
# to catch. The pairs are what get read, never a real arm alone.
#
# THE FULL-LABEL POINT IS NOT ON THIS CURVE. At full labels each dataset uses
# all of its own patients, which is the maximally UNEQUAL budget. It is plotted
# as a separate reference, not as a fifth point.
#
# SUBMIT WITH (the guards below are deliberate -- a job that inherits nothing
# and silently writes to the wrong tree is worse than one that refuses):
#
#   sbatch --export=ALL,ECGCONTAM_DATA=/scratch/$USER/ecgcontam,\
#          ECGCONTAM_RESULTS=/scratch/$USER/ecgcontam/results \
#          -o /scratch/$USER/ecgcontam/results/logs/labelbudget_%j.out \
#          scripts/slurm/label_budget_sweep.sh
#
# A plain `sbatch` from a non-interactive ssh does NOT carry these through and
# the job exits in under a second.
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

MIN_STEPS=1000

# WHY --no-loo-ci HERE. Timings from the superseded fractional sweep: each real
# arm took 5h17m-5h53m while its placebo, running the SAME fits, took 57m-1h42m.
# The ~4.3h difference is not training -- a restricted budget shrinks only the
# TRAINING set, while the probe s prediction over all records, the holdout
# inference and every bootstrap are budget-independent. It is the six extra
# 2,000-replicate leave-one-dataset-out bootstraps that run_probes.py computes
# and run_placebo.py does not. --no-loo-ci keeps the leave-one-out POINT
# estimates and drops only their intervals, which we already have at full labels
# for the headline estimand; the budget curve s claim needs only Delta and
# Delta_placebo with their own CIs. Without this the eight arms need ~40h against
# a 12h wall and the sweep delivers one point.
#
# THE LADDER IS THREE POINTS, NOT FOUR. 2000 was dropped: it is the closest to
# the full-label regime we have already measured, and the least informative end
# of the curve. Three budgets plus the full-label reference is a curve; running
# out of wall time at the fourth is not.
#
# Ascending, so the cheapest and most informative point lands first: if the job
# is ever cut short, the small budgets are the ones the argument depends on.
for N in 100 300 1000; do
    echo "=========== REAL ARM, $N patients/dataset ==========="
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
        --label-patients "$N" --min-steps "$MIN_STEPS" --no-loo-ci \
        --out "probes_xresnet1d101_n${N}.json"

    echo "=========== PLACEBO, $N patients/dataset ==========="
    uv run python scripts/run_placebo.py \
        --fm-tag ecg_fm_randinit \
        --arch xresnet1d101 --recipe strong --batch-size 128 \
        --label-patients "$N" --min-steps "$MIN_STEPS" \
        --out "placebo_xresnet1d101_n${N}.json"

    # A small status file the login node can read with a single `cat`, so
    # monitoring does not need a grep across growing logs (CLAUDE.md, tier 1).
    echo "$N done $(date -Is)" >> "$ECGCONTAM_RESULTS/e2/label_budget.status"
done

echo "=========== DONE ==========="
