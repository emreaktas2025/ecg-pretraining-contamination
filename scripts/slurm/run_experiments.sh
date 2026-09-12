#!/usr/bin/env bash
# E2 (probes) -> E3 (identity) -> E4 (controls) -> figures, in the documented order.
# Each stage's outputs feed the next, so this runs them sequentially in ONE job
# rather than as a dependency chain: a partial run is easier to diagnose from a
# single log than from four.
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

echo "=================== E2: probes + baseline ==================="
# --only-model ecg_fm pins this script to the artifact it is credited with.
# Every committed result it produced contains exactly one model. run_probes.py
# with no --only-model fits every mapped, eligible, RUNNABLE model, and that
# set grew when ST-MEM entered models/registry.MODELS -- so re-running this
# today would quietly add a second model's arm to the same file, with no
# placebo anywhere for it. A real arm without its own random-init control is
# the error this study exists to name, and it must not arrive as a side effect
# of a registry entry.
uv run python scripts/run_probes.py \
    --only-model ecg_fm
echo "=================== E3: dataset identity ==================="
uv run python scripts/run_identity.py
echo "=================== E4: negative controls =================="
uv run python scripts/run_controls.py
echo "=================== figures ================================"
uv run python scripts/make_figures.py
echo "=================== DONE ==================================="
