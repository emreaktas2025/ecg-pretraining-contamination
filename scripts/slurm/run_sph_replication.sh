#!/usr/bin/env bash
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
uv run python scripts/run_sph_replication.py

echo "=================== DONE ==================================="
