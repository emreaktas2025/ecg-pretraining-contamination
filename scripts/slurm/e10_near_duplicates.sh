#!/usr/bin/env bash
#SBATCH --job-name=e10-neardup
# CPU ONLY. This is a fingerprint pass plus a chunked matrix product; putting
# it in the GPU queue would park it behind E6 for two days to compute something
# BLAS does in under a minute.
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
# The original plan budgets E10 at ~2 days of CPU, on the assumption of an approximate
# nearest-neighbour index over 208,000 records. It does not need one. Every
# cross-dataset pair is ~1.4e10 comparisons at 768 dimensions, which is ~1e13
# FLOPs -- under a minute of BLAS on 8 cores -- so the search is EXHAUSTIVE and
# exact, and the run is dominated by reading 20 GB of prepared signals off
# GPFS. Three hours is the I/O, not the arithmetic.
#SBATCH --time=03:00:00
# E10 -- does the contamination map's dataset granularity hide record-level
# overlap?
#
# WHAT IS UNMEASURED. Table 1 is a claim about DATASETS. It says nothing about
# whether the same tracing, or the same patient, appears in two pooled sources
# under different identifiers. If it does, a dataset marked "verified absent"
# can still share records with one that is in the corpus, and the held-out arm
# is not as clean as the map says. That would take the paper's central claim
# from DOCUMENTED overlap to MEASURED overlap -- or, if the held-out arm is
# implicated, weaken it. Right now it is unknown, which is the worst of three
# states for a paper whose subject is other people's undocumented practice.
#
# THE THRESHOLD IS CALIBRATED, NOT PICKED. PTB-XL is the only source here with
# real patient identifiers (21,799 records over 18,869 patients), so it is the
# only place a labelled positive exists: same patient, different record. The
# operating threshold is the 99.9th percentile of the DIFFERENT-patient
# similarity distribution inside PTB-XL. If the same-patient and
# different-patient distributions turn out to overlap, this fingerprint cannot
# see patient-level redistribution at all, and the cross-dataset null means
# much less -- which is reported either way rather than quietly assumed away.
#
# WHAT A NULL HERE WOULD AND WOULD NOT MEAN. The fingerprint is not time-shift
# invariant: prepare() centre-crops, so the same tracing redistributed at a
# different length or alignment gives a different window and a low similarity.
# A null is evidence against ALIGNED duplication, not against duplication.
# Saying so is the difference between a limitation and an overclaim.
#
# RESUMABLE. Fingerprints and per-pair results are separate files, skipped when
# present, so a preemption or a wall-clock kill resumes at the next pair.
#
# SUBMIT WITH:
#   sbatch --export=ALL,ECGCONTAM_DATA=/scratch/$USER/ecgcontam,\
#          ECGCONTAM_RESULTS=/scratch/$USER/ecgcontam/results \
#          -o /scratch/$USER/ecgcontam/results/logs/e10_%j.out \
#          scripts/slurm/e10_near_duplicates.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR=/scratch/maktas2/uv-cache
export TMPDIR=/scratch/maktas2/tmp
: "${ECGCONTAM_DATA:?set ECGCONTAM_DATA}"
: "${ECGCONTAM_RESULTS:?set ECGCONTAM_RESULTS}"

# ecg_fm's prepared signals supply the fingerprints. This is a property of the
# DATA -- prepare() is deterministic, so two records that are near-duplicates
# raw are near-duplicates after it -- but the crop and rate come from one
# model's spec, so they are recorded in the artifact. ecg_fm is the right
# choice of the three: at 500 Hz in and 500 Hz out its prepare() does no
# resampling at all, so the fingerprint is the raw centre 5 seconds and nothing
# else.
uv run python scripts/run_near_duplicates.py \
    --model ecg_fm \
    --datasets ptbxl cpsc cpsc_extra chapman ningbo georgia code15 \
    --calibrate-on ptbxl \
    --out near_duplicates.json

echo "=========== DONE ==========="
