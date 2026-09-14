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
# Four arms -- two comparators, each with its placebo -- over seven datasets.
# The reference-comparator arms are ~4h apiece by analogy with rerun_original;
# the two strong arms are the expensive ones. The prediction cache means a
# TIMEOUT no longer throws away completed fits, but it still throws away the
# arm in flight.
#SBATCH --time=20:00:00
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
for M in ecg_fm hubert_ecg; do
    uv run python scripts/extract_embeddings.py --model "$M" --dataset sph --save-prepared
    uv run python scripts/extract_embeddings.py --model "$M" --dataset sph --random-init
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
