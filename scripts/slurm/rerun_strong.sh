#!/usr/bin/env bash
#SBATCH --job-name=rerun-strong
#SBATCH --partition=h100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=24:00:00
# The STRONG comparator arm: xresnet1d101 + the fixed training recipe, on the
# corrected ningbo labels.
#
# The second command here is the cell the project has never had. E4 already
# shows pretraining beats random weights on the probe, and probes_xresnet1d101
# already shows the gap falls to +0.0068 once the comparator stops collapsing
# on ningbo. What decides whether that residual +0.0068 is contamination is
# whether an UNTRAINED encoder reproduces it against the SAME strong
# comparator:
#
#   placebo_strong ~= +0.0068  -> the residual is not contamination either, and
#                                 the paper reports the pre-registered null and
#                                 leads with E1 + E3 (docs/PREREGISTRATION.md).
#   placebo_strong ~= 0        -> +0.0068 is a real, small, honestly-measured
#                                 contamination effect.
#
# Both commands retrain a 101-layer net over 5 seeds x 7 datasets, which is why
# this is 24h and separate from rerun_original.sh.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR=/scratch/maktas2/uv-cache
export HF_HOME=/scratch/maktas2/hf-cache
export TMPDIR=/scratch/maktas2/tmp
: "${ECGCONTAM_DATA:?set ECGCONTAM_DATA}"
: "${ECGCONTAM_RESULTS:?set ECGCONTAM_RESULTS}"
echo "data=$ECGCONTAM_DATA results=$ECGCONTAM_RESULTS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# Batch 128, not the original 32: a 101-layer net at batch 32 badly
# under-occupies an H100. Identical on both arms, so the placebo differs from
# the real run in exactly one thing -- which embeddings it reads.
# ORDER IS DELIBERATE: the placebo runs FIRST.
#
# Measured on this hardware, one xresnet1d101 arm took 6h15m (job 1790131),
# and this job runs two of them plus six extra leave-one-out bootstraps. That
# is comfortably inside the 24h wall on the estimate but not on the pessimistic
# end, and there is no checkpointing -- hitting the wall loses whatever had not
# finished.
#
# So the irreplaceable thing goes first. probes_xresnet1d101.json already
# exists from job 1790131 (+0.0068); re-running it on the corrected ningbo
# labels improves a number we have. The strong-comparator placebo has never
# been run at all, and it is what decides whether that +0.0068 is contamination
# or the same artifact at smaller scale. If only one of these two completes, it
# must be this one.
echo "=========== PLACEBO: random-init encoder, STRONG comparator ==========="
echo "=========== (the cell that decides what the paper claims) ==========="
uv run python scripts/run_placebo.py \
    --fm-tag ecg_fm_randinit \
    --arch xresnet1d101 --recipe strong --batch-size 128 \
    --out placebo_xresnet1d101.json

echo "=========== E2: strong comparator (+ leave-one-out CIs) ==========="
# --only-model ecg_fm pins this script to the artifact it is credited with.
# Every committed result it produced contains exactly one model. run_probes.py
# with no --only-model fits every mapped, eligible, RUNNABLE model, and that
# set grew when ST-MEM entered models/registry.MODELS -- so re-running this
# today would quietly add a second model's arm to the same file, with no
# placebo anywhere for it. A real arm without its own random-init control is
# the error this study exists to name, and it must not arrive as a side effect
# of a registry entry.
uv run python scripts/run_probes.py \
    --only-model ecg_fm \
    --arch xresnet1d101 --recipe strong --batch-size 128 \
    --out probes_xresnet1d101.json

echo "=========== DONE ==========="
