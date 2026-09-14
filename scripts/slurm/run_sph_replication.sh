#!/usr/bin/env bash
#SBATCH --job-name=e7-sph
# DO NOT write `--partition=h100,gpu`: BlueHive rejects every multi-partition
# submission with "Invalid qos specification" (see e6_st_mem.sh for the
# --test-only evidence).
#SBATCH --partition=h100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
# 96G, from the same measurement as E6 and E9: the memory-dominant step is
# np.load of the prepared signals plus the 80% train-split copy, and ecg_fm's
# largest array (code15, 14.40 GB) peaks at 25.36 GB RSS. SPH's own array is
# 3.09 GB. The old 200G came from a differently shaped job and cost three days
# of queue for headroom nothing touches.
#SBATCH --mem=96G
# Four arms, but only TWO comparator trainings. A real arm and its placebo hold
# the comparator identical by construction -- that is what makes the placebo a
# control -- so since the prediction cache was split by arm (2026-09-14) the
# placebo reuses its partner's comparator entry and pays only for the probe, a
# logistic regression on frozen embeddings. Each pair therefore costs about
# what a single arm used to.
#
# 10h, not 20. Halving the work halves the request, and on a queue where a
# fresh job of ANY shape estimates 2026-10-09 the only thing that moves a job
# earlier is fitting a backfill gap -- the running jobs here have 2:45 and
# 10:09 left. A 20h job fits neither.
#SBATCH --time=10:00:00
# SPH post-hoc replication: embeddings (pretrained + random-init) -> staging
# verification -> the replication driver, in one job so a partial run is
# diagnosable from a single log.
#
# Runs ONLY the sph dataset: every other dataset's embeddings already exist
# from the primary pipeline and are reused untouched. Nothing here writes
# results/e2, results/e3 or results/e4 -- the pre-registered primary estimand
# is not recomputed, and scripts/run_sph_replication.py writes exclusively to
# <results>/sph/ (see that script's docstring and tests/test_sph.py).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
export PATH="$HOME/.local/bin:$PATH"
: "${ECGCONTAM_DATA:?set ECGCONTAM_DATA}"
: "${ECGCONTAM_RESULTS:?set ECGCONTAM_RESULTS}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ECGCONTAM_DATA/.cache/uv}"
export HF_HOME="${HF_HOME:-$ECGCONTAM_DATA/.cache/huggingface}"
export TMPDIR="${TMPDIR:-$ECGCONTAM_DATA/.cache/tmp}"
mkdir -p "$UV_CACHE_DIR" "$HF_HOME" "$TMPDIR"
echo "data=$ECGCONTAM_DATA results=$ECGCONTAM_RESULTS"
nvidia-smi --query-gpu=name --format=csv,noheader || true

echo "=================== staging check: sph ====================="
uv run python scripts/verify_staging.py --dataset sph

echo "=================== embeddings: sph ========================"
# Both models, both weight states -- the replication needs the pretrained
# embeddings for the gap and identity arms, and the random-init ones for the
# E4-parity controls. --save-prepared only on the pretrained pass (the
# prepared signals do not depend on the weights); see embed.sbatch.
#
# SKIPPED WHEN ALREADY EXTRACTED. These four passes cost GPU time to reproduce
# files that are already on /scratch, and a job that re-derives its inputs
# every run is a job whose expensive half you pay for a crash in the cheap
# half. Delete the directory to force a re-extraction -- the artifact is the
# gate, not the act of recomputing it.
for M in ecg_fm hubert_ecg; do
    # The PRETRAINED pass owes two artifacts, not one: the embeddings and the
    # prepared signals the comparator trains on. Skip only when BOTH are
    # present -- the embeddings on /scratch came from the fork this work was
    # merged from and its prepared signals did not come with them, so
    # "embeddings exist" is not the same question as "this pass has run".
    if [ -s "$ECGCONTAM_RESULTS/embeddings/$M/sph/embeddings.npy" ] \
       && [ -s "$ECGCONTAM_RESULTS/prepared/$M/sph/signals.npy" ]; then
        echo "$M/sph: embeddings and prepared signals present, skipping"
    else
        uv run python scripts/extract_embeddings.py --model "$M" \
            --dataset sph --save-prepared
    fi

    if [ -s "$ECGCONTAM_RESULTS/embeddings/${M}_randinit/sph/embeddings.npy" ]; then
        echo "${M}_randinit/sph: embeddings present, skipping"
    else
        uv run python scripts/extract_embeddings.py --model "$M" \
            --dataset sph --random-init
    fi
done

echo "=================== SPH post-hoc replication ==============="
# FOUR ARMS: both comparators, each with its matched placebo.
#
# BOTH COMPARATORS, because the freeze was against SELECTING one after seeing
# the data, not against reporting more than one. This driver used to hardcode
# the reference comparator and call it a stop rule -- but that comparator is
# the one whose headline the project retracted, which E9 shows carries 96% of
# the spurious +0.0737 and which collapses to 0.6052 macro-AUROC on Ningbo.
# Reporting both discards nothing, so there is nothing to select.
#
# EACH WITH A PLACEBO, because a replication gap read without its own
# random-init control is the error this whole study exists to name. The driver
# had no placebo path at all until 2026-09-13 and
# tests/test_arm_pairing.py did not know it produced an arm.
#
# ORDER MATTERS AND IS DELIBERATE: reference real, reference placebo, strong
# real, strong placebo. If the wall clock runs out mid-way, what exists on disk
# is a complete pair rather than two uncontrolled arms.
#
# The E3/E4 parity rows (identity, control battery) attach to the REAL
# reference arm only -- they describe the pretrained embeddings and are
# properties of the data, not of the comparator, so recomputing them per arm
# would emit three more copies of the same rows.
uv run python scripts/run_sph_replication.py \
    --out replication.json

uv run python scripts/run_sph_replication.py \
    --fm-tag ecg_fm_randinit --baseline-tag ecg_fm \
    --skip-identity --skip-controls \
    --out replication_placebo.json

uv run python scripts/run_sph_replication.py \
    --arch xresnet1d101 --recipe strong --batch-size 128 \
    --skip-identity --skip-controls \
    --out replication_xresnet1d101.json

uv run python scripts/run_sph_replication.py \
    --fm-tag ecg_fm_randinit --baseline-tag ecg_fm \
    --arch xresnet1d101 --recipe strong --batch-size 128 \
    --skip-identity --skip-controls \
    --out replication_placebo_xresnet1d101.json

echo "=================== DONE ==================================="
