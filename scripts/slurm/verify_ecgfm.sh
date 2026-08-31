#!/usr/bin/env bash
set -euo pipefail
export UV_CACHE_DIR=/scratch/maktas2/uv-cache
export HF_HOME=/scratch/maktas2/hf-cache
export TMPDIR=/scratch/maktas2/tmp
module load python3/3.11.0
export PATH="$HOME/.local/bin:$PATH"
cd /scratch/maktas2/ml4h-contamination
uv run python scripts/verify_ecgfm.py
