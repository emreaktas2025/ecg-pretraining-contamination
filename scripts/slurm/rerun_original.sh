#!/usr/bin/env bash
#SBATCH --job-name=rerun-original
#SBATCH --partition=h100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
# The ORIGINAL comparator arm, re-run on the corrected ningbo labels, plus the
# two experiments that read labels directly (E3 identity, E4 controls) and the
# figures.
#
# Runs in parallel with rerun_strong.sh -- they share no output file. Both
# depend on relabel_ningbo.sh.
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

# Informational, never fatal: reports what fraction of ECG-FM's parameters the
# random-init control actually re-draws. The paper has to state this number and
# nothing had ever measured it against the real checkpoint. A non-100% result
# does not invalidate the runs below -- it changes what the paper may claim
# about the control -- so it is recorded and the job continues.
echo "=========== random-init coverage on the real checkpoint ==========="
uv run python scripts/verify_ecgfm.py || echo "WARNING: verify_ecgfm.py exited non-zero (see above)"

echo "=========== E2: original comparator (+ leave-one-out CIs) ==========="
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

echo "=========== SELF-CHECK: placebo harness reproduces the real run ==========="
uv run python scripts/run_placebo.py --fm-tag ecg_fm --out placebo_selfcheck.json

echo "=========== PLACEBO: random-init encoder, original comparator ==========="
uv run python scripts/run_placebo.py --fm-tag ecg_fm_randinit --out placebo.json

echo "=========== E3: identity probes ==========="
uv run python scripts/run_identity.py

echo "=========== E4: negative controls ==========="
uv run python scripts/run_controls.py

echo "=========== figures ==========="
uv run python scripts/make_figures.py

echo "=========== DONE ==========="
