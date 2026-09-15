#!/usr/bin/env bash
#SBATCH --job-name=determinism-diag
# Deliberately small and short so it backfills ahead of the queue rather than
# behind it: two datasets, not seven, and no code15. On 2026-09-09 the h100
# partition's every GPU was held for 1-5 more days and a 20h job's estimated
# start was three days out; a 4h/64G job fits gaps that a 20h/200G one cannot.
# DO NOT write `--partition=h100,gpu` here. BlueHive rejects every
# multi-partition submission with "Invalid qos specification", with or
# without an explicit --qos, because h100 and gpu each carry their own
# partition QOS and the job cannot hold both. Verified 2026-09-09 with
# `sbatch --test-only`: `-p h100`, `-p gpu`, `-p h100 --qos=h100` and
# `-p gpu --qos=gpu` all validate; every `-p h100,gpu` form fails. To use
# the A100s instead, change this line to `--partition=gpu --qos=gpu` --
# nothing here is H100-specific, the comparator trains in plain fp32 with
# no autocast, bf16, flash-attention or torch.compile anywhere in src/ or
# scripts/, so an A100 costs wall-clock and nothing else. On 2026-09-09 it
# was not worth it: --test-only put a fresh h100 job at 2026-09-13T01:25
# and the same job on gpu at 2026-09-14T03:33.
#SBATCH --partition=h100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
# Settles whether the supervised comparator is bit-reproducible.
#
# THE QUESTION. placebo_diag.sh claims `run_placebo.py --fm-tag ecg_fm` is
# "identical to run_probes.py by construction" and that its output "is the  retracted-ok: quoted to say why this diagnostic exists
# licence for reading the real placebo". The two artifacts disagree:
# probes.json gap 0.07374205408489719, placebo_selfcheck.json 0.07403278289526517.
# The whole 2.9e-04 is chapman's supervised baseline -- six of seven datasets
# reproduce to the last digit in both arms, and chapman's probe arm does too.
# chapman's inputs on /scratch are untouched since 2026-08-29 01:17, so the
# inputs are not it.
#
# WHY IT IS NOT ENOUGH THAT THE CONCLUSION SURVIVES. It does: 2.9e-04 against
# a placebo that reproduces 97% of a +0.0737 gap changes nothing. But the
# claim on the script is an IDENTITY claim, and it is false as written. This
# study's subject is other people's undocumented evaluation practice. It does
# not get to keep a false claim because the number it protects is small.
#
# WHY THE CONTROL DATASET IS NOT OPTIONAL. Running chapman alone would show it
# fails to reproduce, which is equally consistent with nothing in the pipeline
# reproducing and six datasets having matched by accident. ptbxl agreed
# between the two artifacts; if ptbxl also fails to reproduce here, the six
# matches need an explanation before any ledger number is trusted.
#
# SUBMIT WITH:
#   sbatch --export=ALL,ECGCONTAM_DATA=/scratch/$USER/ecgcontam,\
#          ECGCONTAM_RESULTS=/scratch/$USER/ecgcontam/results \
#          -o /scratch/$USER/ecgcontam/results/logs/determ_%j.out \
#          scripts/slurm/determinism_diag.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR=/scratch/maktas2/uv-cache
export HF_HOME=/scratch/maktas2/hf-cache
export TMPDIR=/scratch/maktas2/tmp
: "${ECGCONTAM_DATA:?set ECGCONTAM_DATA}"
: "${ECGCONTAM_RESULTS:?set ECGCONTAM_RESULTS}"
nvidia-smi --query-gpu=name --format=csv,noheader || true

# --arch/--recipe left at the script defaults ON PURPOSE: probes.json and
# placebo_selfcheck.json were both produced by the ORIGINAL small untuned CNN,
# so the diagnosis has to run at those settings. Running it at xresnet1d101
# would measure a different model's determinism and answer a question nobody
# asked.
# THREE passes, not two. Run 1880300 answered the yes/no question decisively:
# chapman is NOT bit-reproducible (all 61,500 finite predictions differ, mean
# absolute difference 1.80, max 29.19) while ptbxl reproduces exactly, which is
# the shape-dependent cuDNN signature the hypothesis predicted and which the
# control was there to distinguish from a pipeline that never reproduces.
#
# What that run could not give is the number the GATE needs. The estimand does
# not consume predictions, it consumes macro-AUROCs, and those two move by very
# different amounts -- the same chapman fits that disagreed in every prediction
# produced macro-AUROCs 0.0017 apart. So this pass scores each fit as well, and
# three passes give a spread rather than a difference of two points.
if [ "${ECGCONTAM_DETERMINISM_ARM:-both}" != "forced" ]; then
    echo "=========== BASELINE ARM (cuDNN determinism NOT requested) ==========="
    # --out determinism_diag_replication.json, NOT determinism_diag.json.
    # The original run is the one the paper's +/-0.0011 tolerance is derived
    # from; overwriting it would leave that number with no artifact behind it
    # and would silently replace a committed measurement with a rerun on
    # different hardware. Both are kept, and the paper reports that they
    # disagree by a factor of two.
    uv run python scripts/diagnose_determinism.py \
        --model ecg_fm \
        --datasets ${ECGCONTAM_DETERMINISM_DATASETS:-chapman ptbxl} \
        --passes 3 \
        ${ECGCONTAM_DETERMINISM_COMPARATOR:-} \
        --out "${ECGCONTAM_DETERMINISM_BASELINE_OUT:-determinism_diag_replication.json}"
fi

# THE DISCRIMINATING ARM, added after the paper was caught asserting a cause
# this diagnostic never tested. The run above establishes THAT chapman is
# bit-irreproducible and ptbxl is exact. It says nothing about why, and the
# dataset-specific signature is consistent with the cuDNN kernel-selection
# hypothesis without discriminating it from anything else.
#
# This arm is identical except that cuDNN determinism is forced. Read it as:
#
#   chapman becomes bit-identical  -> the cause IS cuDNN kernel selection,
#                                     and the paper may say so.
#   chapman stays irreproducible   -> it is not, our candidate is dead, and
#                                     the cause is still unknown. A
#                                     use_deterministic_algorithms warning in
#                                     the log names the op, which is the next
#                                     thread to pull.
#
# Either way the +/-0.0011 tolerance is untouched: it comes from the measured
# spread, not from the explanation. This decides a sentence in the paper, not
# a number.
#
# ECGCONTAM_DETERMINISM_COMPARATOR selects which comparator is measured. The
# +/-0.0011 tolerance the paper quotes was measured at the REFERENCE comparator
# (SmallResNet1d / original / batch 32) on chapman, and chapman was the only
# dataset of seven that was not bit-reproducible there. But the paper's
# headline numbers come from the STRONG comparator, and comparing the committed
# strong-comparator artifacts against values recomputed from one shared
# comparator fit shows EVERY dataset moving, not just chapman -- up to 0.0094
# on cpsc_extra, a mean of -0.0018 over the six in-corpus datasets. That is the
# signature of a comparator that is nondeterministic on more datasets than the
# reference one, and it means the tolerance was measured on the wrong arm.
#
# RUN BOTH ARMS IN ONE JOB unless you have a reason not to. The first attempt
# ran them as separate submissions and landed on different hardware -- the
# baseline on an H100 80GB HBM3, the forced arm on an H100 NVL. cuDNN picks
# kernels per device as well as per shape, so "chapman became reproducible"
# was confounded with "chapman moved to a different GPU", and attributing it
# to the flag would have been the same error this experiment exists to
# correct. One job, one node, one GPU: the only thing that differs between
# the arms is the flag.
#
# ECGCONTAM_DETERMINISM_ARM=forced or =baseline runs a single arm, which is
# for re-running one of them on hardware already known.
if [ "${ECGCONTAM_DETERMINISM_ARM:-both}" != "baseline" ]; then
    echo "=========== FORCED-DETERMINISTIC ARM ==========="
    uv run python scripts/diagnose_determinism.py \
        --model ecg_fm \
        --datasets chapman ptbxl \
        --passes 3 \
        --deterministic \
        --out determinism_diag_forced.json
fi

echo "=========== DONE ==========="
