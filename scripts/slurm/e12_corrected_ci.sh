#!/usr/bin/env bash
#SBATCH --job-name=e12-corrected-ci
#SBATCH --partition=preempt
#SBATCH --qos=preempt
# TYPED gres. Capitalised type names (gpu:H100:1) are required; the lowercase
# forms fail with "Requested node configuration is not available". Typing it
# keeps the hardware identical to the h100 partition, so preempt costs queue
# risk and not slower silicon.
#SBATCH --gres=gpu:H100:1
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#
# E12: an interval for the placebo-corrected estimand.
#
# WHY THIS JOB EXISTS. Every gap in this study is reported with a patient-level
# bootstrap interval. The quantity the paper's argument actually turns on --
# Delta - Delta_placebo, which is comparator-free by construction -- was
# reported as a bare point estimate everywhere it appeared: +0.0022 on
# CODE-15%, +0.0376 on SPH, -0.045 on ST-MEM. Nothing in the paper could
# answer "is +0.0376 distinguishable from +0.0022?".
#
# It is computable with no new model fits, because a real arm and its placebo
# bootstrap the SAME patient draws (the draws depend on the seed, the replicate
# count and the datasets' patient arrays, and on nothing about the encoder). So
# the two can be differenced replicate by replicate. What was missing is only
# that the replicates were never written down.
#
# WHY A GPU AT ALL. Every arm below should be a prediction-cache hit, in which
# case this is bootstrap arithmetic and no GPU is touched. The GPU is
# insurance: if any cache entry is missing, the driver trains its comparator
# rather than failing, and a CPU-only allocation would turn a cheap re-run into
# a very long one.
#
# WHY THE COMMITTED ARTIFACTS ARE REWRITTEN RATHER THAN COPIED. keep_replicates
# is observationally inert -- tests/test_stats.py pins that the interval,
# point, and covers_zero are identical with it on -- and the prediction cache
# guarantees the same predictions go in. So every number in these files must
# come back unchanged, and tests/test_retracted_claims.py will fail loudly if
# one does not. That is the check; a copy would not have one.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
export PATH="$HOME/.local/bin:$PATH"
: "${ECGCONTAM_DATA:?set ECGCONTAM_DATA}"
: "${ECGCONTAM_RESULTS:?set ECGCONTAM_RESULTS}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ECGCONTAM_DATA/.cache/uv}"
export HF_HOME="${HF_HOME:-$ECGCONTAM_DATA/.cache/huggingface}"
export TMPDIR="${TMPDIR:-$ECGCONTAM_DATA/.cache/tmp}"
mkdir -p "$UV_CACHE_DIR" "$HF_HOME" "$TMPDIR"
STATUS="$ECGCONTAM_RESULTS/e12_status.txt"
mkdir -p "$(dirname "$STATUS")"
echo "start $(date -Is) job=${SLURM_JOB_ID:-none}" >> "$STATUS"

# Order matters on a preemptible job: within each pair, real then placebo, so
# an interrupted run leaves a complete pair rather than an uncontrolled arm.
# Between pairs, SPH first -- it is the pair carrying the number that is not
# null, and the one a re-queue should not have to wait for.

echo "=========== SPH: reference comparator, real + placebo ==========="
# NOT --skip-identity here, unlike every other arm below. replication.json is
# the ONLY artifact carrying the seven sph|* pairwise identity rows -- E3 ran
# before SPH was extractable -- and results/e11/matched_shift_sph.json is built
# by merging them in. Skipping them would rewrite this file without them and
# silently break the distance control on SPH. The recompute is the price of
# rewriting the file at all.
uv run python scripts/run_sph_replication.py \
    --out replication.json
uv run python scripts/run_sph_replication.py \
    --fm-tag ecg_fm_randinit --baseline-tag ecg_fm \
    --skip-identity --skip-controls --out replication_placebo.json
echo "sph reference done $(date -Is)" >> "$STATUS"

echo "=========== SPH: strong comparator, real + placebo ==========="
uv run python scripts/run_sph_replication.py \
    --arch xresnet1d101 --recipe strong --batch-size 128 \
    --skip-identity --skip-controls --out replication_xresnet1d101.json
uv run python scripts/run_sph_replication.py \
    --fm-tag ecg_fm_randinit --baseline-tag ecg_fm \
    --arch xresnet1d101 --recipe strong --batch-size 128 \
    --skip-identity --skip-controls --out replication_placebo_xresnet1d101.json
echo "sph strong done $(date -Is)" >> "$STATUS"

# THE WIDENED ARM -- a SECONDARY sensitivity estimand, held out = {code15, sph}.
#
# CORRECTED before this ran: an earlier version of this comment said the arm
# exists for the WIDTH of its interval, because a one-dataset arm lets the
# bootstrap see no between-dataset variability. That is wrong. The bootstrap
# resamples patients WITHIN each dataset and never resamples the datasets, so a
# longer arm buys no between-corpus variability either -- averaging two dataset
# advantages is if anything LESS variable than taking one. No patient-level
# interval, at any arm length, says how the estimand moves under a different
# held-out corpus.
#
# What it actually is: the full held-out column as the E1 map now stands.
# held_out_datasets("ecg_fm") is code15 AND sph; the primary estimand uses only
# code15 because sph was not an option when it was pre-registered. Its centre
# averages two corpora that disagree by a factor of seventeen, weighting them
# equally for no reason beyond convenience, so it is not an estimate of
# anything and the driver's provenance block says so. The primary estimand is
# untouched: results/e2 is not written here.
echo "=========== WIDENED ARM: held out = code15 + sph ==========="
uv run python scripts/run_sph_replication.py \
    --held-out code15 sph \
    --arch xresnet1d101 --recipe strong --batch-size 128 \
    --skip-identity --skip-controls --out replication_widened.json
uv run python scripts/run_sph_replication.py \
    --held-out code15 sph \
    --fm-tag ecg_fm_randinit --baseline-tag ecg_fm \
    --arch xresnet1d101 --recipe strong --batch-size 128 \
    --skip-identity --skip-controls --out replication_widened_placebo.json
echo "widened done $(date -Is)" >> "$STATUS"

# --only-model pins each run to the artifact it is credited with. run_probes.py
# with no --only-model fits every mapped, eligible, runnable model, and that
# set grew when ST-MEM entered models/registry.MODELS -- re-running without the
# flag would quietly add a second model's arm to a file whose placebo covers
# only the first.
echo "=========== CODE-15%: strong comparator, real + placebo ==========="
uv run python scripts/run_probes.py \
    --only-model ecg_fm \
    --arch xresnet1d101 --recipe strong --batch-size 128 \
    --out probes_xresnet1d101.json
uv run python scripts/run_placebo.py \
    --fm-tag ecg_fm_randinit \
    --arch xresnet1d101 --recipe strong --batch-size 128 \
    --out placebo_xresnet1d101.json
echo "code15 strong done $(date -Is)" >> "$STATUS"

echo "=========== CODE-15%: reference comparator, real + placebo ==========="
uv run python scripts/run_probes.py --only-model ecg_fm
uv run python scripts/run_placebo.py --fm-tag ecg_fm_randinit --out placebo.json
echo "code15 reference done $(date -Is)" >> "$STATUS"

echo "=========== ST-MEM: strong comparator, real + placebo ==========="
uv run python scripts/run_probes.py \
    --only-model st_mem \
    --arch xresnet1d101 --recipe strong --batch-size 128 \
    --out probes_st_mem_xresnet1d101.json
uv run python scripts/run_placebo.py \
    --fm-tag st_mem_randinit --baseline-tag st_mem --model st_mem \
    --arch xresnet1d101 --recipe strong --batch-size 128 \
    --out placebo_st_mem_xresnet1d101.json
echo "st_mem done $(date -Is)" >> "$STATUS"

echo "=========== PAIRED INTERVALS ==========="
uv run python scripts/run_corrected_ci.py \
    --extra "sph widened / strong comparator:sph/replication_widened.json:sph/replication_widened_placebo.json"
echo "corrected ci done $(date -Is)" >> "$STATUS"

echo "=========== DONE ==========="
