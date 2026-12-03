#!/usr/bin/env bash
#SBATCH --job-name=e9-recipe
# DO NOT write `--partition=h100,gpu` here: BlueHive rejects every
# multi-partition submission with "Invalid qos specification" (see
# e6_st_mem.sh, which records the --test-only evidence).
#SBATCH --partition=h100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
# 96G, not the 200G this asked for until 2026-09-09. MEASURED, not guessed:
# the memory-dominant step in run_probes.py is compute_baseline_predictions
# doing `np.load(prepared_signals)` and then `signals[train_idx]`, a fancy-index
# copy of the 80% train split, one dataset at a time. On the largest dataset:
#
#   ecg_fm/code15   file 14.40 GB   peak RSS after the split copy  25.36 GB
#   st_mem/code15   file 12.96 GB   peak RSS after the split copy  22.83 GB
#
# Everything else is small -- the embeddings are 368 MB, the cached per-dataset
# predictions a few tens of MB -- so with torch, the CUDA host context and
# sklearn the realistic peak is ~32 GB and 96G is a 3x margin. The old 200G
# came from job 1824213 (f3-probe-b112, 158 GB), a differently shaped job with
# 56 CPUs; that number was never re-derived for this one.
#
# THIS IS NOT COSMETIC. `sbatch --test-only` on 2026-09-09, same partition,
# same GPU, same 8 CPUs:  200G -> starts 09-15T08:38;  128G -> 09-14T02:56;
# 96G -> 09-13T10:25, and below 96G nothing further is gained. Over-requesting
# memory bought a three-day queue and nothing else.
#SBATCH --mem=96G
# Deliberately short. SmallResNet1d is a 5-layer stack, not a 101-layer one --
# the reference arm at this architecture took 2:04 -- and on 2026-09-09 the
# h100 queue was three days deep for a 20h job while a 4h one backfilled into
# the next day. A cheap experiment that asks for a day of wall-clock waits like
# an expensive one.
# 12h, not the 6h this asked for. That estimate came from `e4-redo` (2:04) and
# was simply wrong: job 1880318 (batch 32) hit the wall at 6:00:18 still inside
# the real arm. The strong recipe does not change the epoch count, but batch 32
# on the smallest architecture is 4x the optimiser steps of batch 128, and this
# job runs a real arm AND its placebo. The b128 arm reached the same point in
# 2:15, so 12h covers the slower of the two with the margin a TIMEOUT deserves
# -- nothing in run_probes.py checkpointed when that estimate was made, and a
# wall-clock kill threw the whole run away.
#SBATCH --time=12:00:00
# E9 -- which half of the comparator killed the +0.0737?
#
# THE CONFOUND THIS RESOLVES. The paper's strong comparator changes TWO things
# at once against the reference comparator, and says so:
#
#   reference   SmallResNet1d   original recipe   batch 32
#   strong      xresnet1d101    strong recipe     batch 128
#
# "original recipe" is batches walked in a fixed order every epoch, unweighted
# BCEWithLogitsLoss and a flat learning rate; "strong" is shuffled batches, a
# one-cycle schedule and per-class pos_weight. Architecture, recipe and batch
# size move together, so the paper currently claims only that the second
# comparator is stronger -- not which change made it so. A reviewer is entitled
# to ask, because the entire headline turns on the comparator: one comparator
# earlier, the same pipeline reported Delta = +0.0737 with a CI excluding zero.
#
# WHY TWO BATCH SIZES AND NOT ONE. The original plan specifies E9 as one run of
# SmallResNet1d under the strong recipe. One run does isolate the recipe
# (against the reference arm, only the recipe differs) but leaves batch size
# confounded with architecture on the other side, so the path from weak to
# strong would still have a two-variable step in it. Two runs of a cheap
# architecture close it completely -- each step below changes exactly one thing:
#
#   probes.json                  small  / original / 32
#     -> probes_small_strong_b32.json   RECIPE alone
#     -> probes_small_strong_b128.json  BATCH SIZE alone
#     -> probes_xresnet1d101.json       ARCHITECTURE alone
#
# The two new arms are the two middle rows. The first and last already exist as
# committed artifacts and are not recomputed.
#
# ONE BATCH SIZE PER JOB, so each stays short enough to backfill. Submit twice:
#
#   for BS in 32 128; do
#     sbatch --export=ALL,ECGCONTAM_BATCH=$BS,\
#            ECGCONTAM_DATA=/scratch/$USER/ecgcontam,\
#            ECGCONTAM_RESULTS=/scratch/$USER/ecgcontam/results \
#            -o /scratch/$USER/ecgcontam/results/logs/e9_b${BS}_%j.out \
#            scripts/slurm/e9_recipe_only.sh
#   done
#
# THE PLACEBO IS NOT OPTIONAL. It runs in the same job at identical settings,
# and tests/test_arm_pairing.py fails the build if a real arm anywhere in
# scripts/slurm/ has no placebo at the same comparator. A comparator experiment
# without its own random-init control is exactly the error that produced the
# +0.0737 in the first place: the placebo reproduced 97% of it.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR=/scratch/maktas2/uv-cache
export HF_HOME=/scratch/maktas2/hf-cache
export TMPDIR=/scratch/maktas2/tmp
: "${ECGCONTAM_DATA:?set ECGCONTAM_DATA}"
: "${ECGCONTAM_RESULTS:?set ECGCONTAM_RESULTS}"
# 32 is the reference arm's batch size, so the default makes the RECIPE-only
# step the one that runs if nobody passes anything.
BS="${ECGCONTAM_BATCH:-32}"
case "$BS" in
    32|128) ;;
    *) echo "ECGCONTAM_BATCH=$BS is neither 32 (the reference arm's) nor 128" \
            "(the strong arm's). A third value would add a step to the" \
            "decomposition that neither endpoint uses." >&2; exit 2 ;;
esac
echo "batch size $BS"
nvidia-smi --query-gpu=name --format=csv,noheader || true

STATUS="$ECGCONTAM_RESULTS/e2/e9_recipe_b${BS}.status"
mkdir -p "$(dirname "$STATUS")"
echo "started $(date -Is) batch=$BS" > "$STATUS"

echo "=========== E9 REAL ARM: SmallResNet1d, STRONG recipe ==========="
uv run python scripts/run_probes.py \
    --arch small --recipe strong --batch-size "$BS" \
    --out "probes_small_strong_b${BS}.json"
echo "real done $(date -Is)" >> "$STATUS"

echo "=========== E9 PLACEBO: random-init, identical settings ==========="
# TWO placebos, one per model, because the real arm above is TWO real arms.
# run_probes.py with no --only-model fits every mapped, eligible, runnable
# model, so this job produces an ecg_fm arm AND an st_mem arm -- and the first
# version of this script paired only the first. tests/test_arm_pairing.py let
# that through: an unnarrowed probes call was treated as satisfied by any one
# placebo, which is a hole rather than a rule. It is now the rule, and it
# fails on this script without both invocations below.
#
# ST-MEM's arm here is a third comparator for that model (it is already run at
# xresnet1d101/strong/128 in E6), and a third comparator's arm is exactly as
# unreadable without a control as a first one.
#
# The real arms and the ecg_fm placebo come back from the prediction cache on a
# re-run -- they were computed by jobs 1887290 and 1890416 at these settings --
# so the only new compute here is the ST-MEM placebo.
uv run python scripts/run_placebo.py \
    --fm-tag ecg_fm_randinit \
    --baseline-tag ecg_fm \
    --model ecg_fm \
    --arch small --recipe strong --batch-size "$BS" \
    --out "placebo_small_strong_b${BS}.json"
echo "placebo ecg_fm done $(date -Is)" >> "$STATUS"

uv run python scripts/run_placebo.py \
    --fm-tag st_mem_randinit \
    --baseline-tag st_mem \
    --model st_mem \
    --arch small --recipe strong --batch-size "$BS" \
    --out "placebo_st_mem_small_strong_b${BS}.json"
echo "placebo st_mem done $(date -Is)" >> "$STATUS"

echo "=========== DONE ==========="
echo "complete $(date -Is)" >> "$STATUS"
