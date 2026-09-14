#!/usr/bin/env bash
#SBATCH --job-name=e7-sph
# DO NOT write `--partition=h100,gpu`: BlueHive rejects every multi-partition
# submission with "Invalid qos specification" (see e6_st_mem.sh for the
# --test-only evidence).
#SBATCH --partition=h100
#
# THE PREEMPT ROUTE, which is usually faster and is now cheap. On 2026-09-14
# `sbatch --test-only` put a fresh 6h/96G/1-GPU job at 2026-09-23 on h100,
# 2026-09-27 on gpu, and 2026-09-15 on preempt -- and a TYPED request keeps the
# hardware identical, so there is no slow-GPU risk:
#
#   sbatch -p preempt --qos=preempt --gres=gpu:H100:1 --requeue \
#          --export=ALL,ECGCONTAM_SPH_COMPARATOR=reference,... \
#          scripts/slurm/run_sph_replication.sh
#
# Type names are CAPITALISED (gpu:H100:1, gpu:A100:1, gpu:L40S:1); the
# lowercase forms fail with "Requested node configuration is not available".
#
# Preemption used to mean losing the whole run. Since the prediction cache was
# split by arm it costs only the arm in flight: a requeued job re-reads every
# completed comparator and probe from <results>/cache/predictions in seconds
# and resumes. That is what makes preempt a reasonable default here rather than
# a gamble, and it is why --requeue belongs in the command above.
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
# 96G, from the same measurement as E6 and E9: the memory-dominant step is
# np.load of the prepared signals plus the 80% train-split copy, and ecg_fm's
# largest array (code15, 14.40 GB) peaks at 25.36 GB RSS. SPH's own array is
# 3.09 GB. The old 200G came from a differently shaped job and cost three days
# of queue for headroom nothing touches.
#SBATCH --mem=96G
# ONE comparator per submission, so 6h rather than the 10h the four-arm version
# asked for. A pair is one comparator training plus two probe fits: since the
# prediction cache was split by arm, the placebo reuses its partner's
# comparator entry and pays only for the probe, a logistic regression on frozen
# embeddings. The strong comparator is the longer of the two (baseline2-xresnet
# took 6:15 over seven datasets) and sets this limit; the reference pair
# finishes well inside it.
#SBATCH --time=06:00:00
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
# ONE COMPARATOR PER JOB, selected by ECGCONTAM_SPH_COMPARATOR. Submit twice.
#
# Both comparators must be reported, but they need not share a job, and on this
# cluster they should not: a fresh job of any shape estimated 2026-10-09 while
# a 10h one sat at 2026-09-15, and the only thing that has ever moved a job
# here is fitting a backfill gap. Two ~5h jobs fit gaps a 10h job cannot, they
# are independent, and a wall-clock kill in one no longer costs the other.
#
# WITHIN a job the order is real then placebo, deliberately: if the clock runs
# out mid-way what exists on disk is a complete pair rather than an
# uncontrolled arm. The pair is also cheaper than it looks -- since the
# prediction cache was split by arm, the placebo reuses its partner's
# comparator entry and pays only for the probe.
#
# The E3/E4 parity rows (identity, control battery) attach to the REAL
# reference arm only: they describe the pretrained embeddings and are
# properties of the data, not of the comparator, so emitting them per arm would
# write three more copies of the same rows.
CMP="${ECGCONTAM_SPH_COMPARATOR:-reference}"
case "$CMP" in
    reference)
        echo "--- comparator: SmallResNet1d / original / 32 (reference) ---"
        uv run python scripts/run_sph_replication.py \
            --out replication.json
        uv run python scripts/run_sph_replication.py \
            --fm-tag ecg_fm_randinit --baseline-tag ecg_fm \
            --skip-identity --skip-controls \
            --out replication_placebo.json
        ;;
    strong)
        echo "--- comparator: xresnet1d101 / strong / 128 ---"
        uv run python scripts/run_sph_replication.py \
            --arch xresnet1d101 --recipe strong --batch-size 128 \
            --skip-identity --skip-controls \
            --out replication_xresnet1d101.json
        uv run python scripts/run_sph_replication.py \
            --fm-tag ecg_fm_randinit --baseline-tag ecg_fm \
            --arch xresnet1d101 --recipe strong --batch-size 128 \
            --skip-identity --skip-controls \
            --out replication_placebo_xresnet1d101.json
        ;;
    *)
        echo "ECGCONTAM_SPH_COMPARATOR=$CMP is neither 'reference' nor" \
             "'strong'. Both are reported and there is no third." >&2
        exit 2
        ;;
esac

echo "=================== DONE ==================================="
