#!/usr/bin/env bash
#SBATCH --job-name=rerun-e3e4-cpu
#SBATCH --partition=interactive
#SBATCH --nodes=1
# 24 cores, NOT 32: section 9 of the original plan records that requesting 32 on
# `interactive` parks the job as QOSMaxCpuPerUserLimit with no error message.
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=08:00:00
# E3, E4 and the figures, on CPU.
#
# These three steps touch no GPU: run_identity.py and run_controls.py contain
# no torch import at all -- they are sklearn probes over embeddings that were
# extracted hours ago, and make_figures.py is matplotlib. They were originally
# bundled into rerun_original.sh's h100 allocation purely because they came
# after the probes in pipeline order.
#
# That bundling is expensive here, because the h100 QOS caps this account at
# ONE node (section 9 of the original plan, confirmed live as QOSMaxNodePerUserLimit). While
# rerun_original.sh holds that node to run sklearn, rerun_strong.sh -- which
# carries the placebo cell that decides the paper's claim -- cannot start.
#
# Splitting them off the h100 frees the GPU for the work that needs one.
#
# On `interactive`, not `standard`: standard was congested enough that slurm
# estimated this job would not start until 2026-09-03, three days out and past
# any use to a 2026-09-08 freeze. E3+E4 are about two hours of sklearn, and
# interactive had a fully idle node.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR=/scratch/maktas2/uv-cache
export HF_HOME=/scratch/maktas2/hf-cache
export TMPDIR=/scratch/maktas2/tmp
: "${ECGCONTAM_DATA:?set ECGCONTAM_DATA}"
: "${ECGCONTAM_RESULTS:?set ECGCONTAM_RESULTS}"
echo "data=$ECGCONTAM_DATA results=$ECGCONTAM_RESULTS"

echo "=========== E3: identity probes ==========="
uv run python scripts/run_identity.py

echo "=========== E4: negative controls ==========="
uv run python scripts/run_controls.py

# Draws whatever gap cells exist; the strong-comparator placebo may still be
# running, in which case figure 3 labels that cell "not run".
echo "=========== figures ==========="
uv run python scripts/make_figures.py

echo "=========== DONE ==========="
