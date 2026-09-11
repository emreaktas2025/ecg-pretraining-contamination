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
# --fm-tag ecg_fm makes this driver compute the REAL arm through the placebo
# code path. If it does not come back, the harness is wrong and no placebo
# number from this job means anything, so it runs FIRST and its result is the
# licence for reading everything after it.
#
# IT IS NOT AN IDENTITY, AND THIS SCRIPT USED TO SAY IT WAS. The old comment
# claimed the self-check is "identical to run_probes.py by construction". The  retracted-ok: quoted in the sentence that withdraws it
# two committed artifacts disagree -- probes.json 0.07374205408489719 against
# placebo_selfcheck.json 0.07403278289526517 -- and the cause is not the
# harness. Six of seven datasets and both probe arms are bit-identical; the
# entire 2.9e-04 is chapman's supervised comparator, which is NOT
# deterministic. Measured over three passes in one process (job 1887291):
# chapman's macro-AUROC came back 0.965889 / 0.959279 / 0.963701 while ptbxl
# returned the same number three times. cuDNN picks a nondeterministic
# convolution kernel for some shapes and not others.
#
# So the check is now a THRESHOLD, and an enforced one: --self-check-against
# exits non-zero if the gap misses the real arm's by more than 0.0011016, the
# spread that the comparator's own measured nondeterminism accounts for
# (chapman's 0.006610 divided by the six in-corpus datasets the gap averages).
# The observed 2.9e-04 sits well inside it -- the harness was always fine, the
# claim was not. Do not widen the tolerance to make a failure pass; it is
# derived from a measurement and re-derivable by rerunning
# scripts/slurm/determinism_diag.sh.
uv run python scripts/run_placebo.py --fm-tag ecg_fm \
    --self-check-against probes.json \
    --out placebo_selfcheck.json

echo "=========== PLACEBO: random-init encoder through the real estimand ==========="
uv run python scripts/run_placebo.py --fm-tag ecg_fm_randinit --out placebo.json

echo "=========== DIAGNOSIS: why the baseline collapses on ningbo ==========="
uv run python scripts/diagnose_baseline.py

echo "=========== DONE ==========="
