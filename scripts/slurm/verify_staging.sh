#!/usr/bin/env bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
export ECGCONTAM_DATA="${ECGCONTAM_DATA:-/scratch/maktas2/ecgcontam}"
export UV_CACHE_DIR=/scratch/maktas2/uv-cache
export HF_HOME=/scratch/maktas2/hf-cache
export TMPDIR=/scratch/maktas2/tmp
module load python3/3.11.0
export PATH="$HOME/.local/bin:$PATH"
uv run python scripts/verify_staging.py
