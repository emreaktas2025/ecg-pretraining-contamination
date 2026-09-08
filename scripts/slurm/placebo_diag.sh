#!/usr/bin/env bash
#SBATCH --job-name=placebo-diag
#SBATCH --partition=h100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=08:00:00
# Two independent questions, one allocation, because both retrain the same
# 5-seed baseline over all 7 datasets and that is the expensive half. Running
# them as separate jobs would pay for it twice.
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

echo "=========== SELF-CHECK: placebo harness reproduces the real run ==========="
# --fm-tag ecg_fm makes run_placebo.py identical to run_probes.py by
# construction. If this does NOT print +0.0737 the harness is wrong and the
# placebo number below means nothing, so it runs FIRST and its output is the
# licence for reading the real placebo.
uv run python scripts/run_placebo.py --fm-tag ecg_fm --out placebo_selfcheck.json

echo "=========== PLACEBO: random-init encoder through the real estimand ==========="
uv run python scripts/run_placebo.py --fm-tag ecg_fm_randinit --out placebo.json

echo "=========== DIAGNOSIS: why the baseline collapses on ningbo ==========="
uv run python scripts/diagnose_baseline.py

echo "=========== DONE ==========="
