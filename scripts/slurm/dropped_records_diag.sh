#!/usr/bin/env bash
#SBATCH --job-name=dropped-records
# CPU ONLY -- this reads raw WFDB signals and does no fitting, so it must not
# sit in the h100 queue behind real compute. `standard` is the general CPU
# partition; on 2026-09-09 it started jobs in minutes while every GPU on the
# cluster was held for days.
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
# Establishes the per-encoder record-drop counts the paper reports, and checks
# the crop-window account of why they differ.
#
# THE PAPER BUG THIS FIXES. The data-handling paragraph reports "nineteen
# records (three in Georgia, sixteen in Ningbo)". That is ECG-FM's figure.
# ST-MEM drops 83 from the same raw files. A study whose subject is other
# people's evaluation reporting cannot report one encoder's number as the
# study's.
#
# WHY THE COUNTS DIFFER, from preprocess.py's three lines: prepare() resamples
# and THEN centre-crops, so the crop window decides whether a corrupted region
# survives. On a 10 s Challenge record, ecg_fm and hubert_ecg both keep the
# centre 5 s (raw samples [1250, 3750)) and st_mem keeps the centre 9 s
# ([250, 4750)). The two 5-second encoders should therefore drop identical
# sets, nested strictly inside the 9-second encoder's.
#
# THE SCRIPT CHECKS THAT PREDICTION AGAINST THE EXTRACTED COUNTS AND EXITS
# NON-ZERO IF IT FAILS -- including if the scan reaches no affected record at
# all. An earlier version of this hypothesis was reported as tested and
# rejected when the scan had in fact examined none of the affected records:
# it walked the first 4,000 stems in sorted order and every affected Ningbo
# id is JS10765 or later. Vacuous, not negative. Hence --limit is documented
# as smoke-test-only and an empty scan is a failure here, not a pass.
#
# SUBMIT WITH:
#   sbatch --export=ALL,ECGCONTAM_DATA=/scratch/$USER/ecgcontam,\
#          ECGCONTAM_RESULTS=/scratch/$USER/ecgcontam/results \
#          -o /scratch/$USER/ecgcontam/results/logs/dropped_%j.out \
#          scripts/slurm/dropped_records_diag.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR=/scratch/maktas2/uv-cache
export TMPDIR=/scratch/maktas2/tmp
: "${ECGCONTAM_DATA:?set ECGCONTAM_DATA}"
: "${ECGCONTAM_RESULTS:?set ECGCONTAM_RESULTS}"

# All six Challenge datasets, not just the two known to be affected: "the
# other four are clean" is a claim the paper makes implicitly by not
# mentioning them, and it costs one pass over data already on disk to stop
# making it on faith.
uv run python scripts/diagnose_dropped_records.py \
    --datasets ptbxl cpsc cpsc_extra chapman ningbo georgia \
    --models ecg_fm hubert_ecg st_mem \
    --out dropped_records.json

echo "=========== DONE ==========="
