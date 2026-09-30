#!/usr/bin/env bash
#SBATCH --job-name=e14-assemble
#SBATCH --partition=interactive
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#
# E14 -- assemble one budget's estimand and its placebo from cache. No GPU: the
# finetune cache key has no device in it, so this reads what the sweep wrote and
# spends its time in the patient-level bootstrap.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
module load python3/3.11.0
export PATH="$HOME/.local/bin:$PATH"
: "${ECGCONTAM_DATA:?set ECGCONTAM_DATA}"
: "${ECGCONTAM_RESULTS:?set ECGCONTAM_RESULTS}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ECGCONTAM_DATA/.cache/uv}"
export HF_HOME="${HF_HOME:-$ECGCONTAM_DATA/.cache/huggingface}"
export TMPDIR="${TMPDIR:-$ECGCONTAM_DATA/.cache/tmp}"

N="${ECGCONTAM_E14_BUDGET:?set ECGCONTAM_E14_BUDGET to 100, 300 or 1000}"
A2=(--ft-clip 1.0 --ft-lr 5e-4 --ft-encoder-div 20)
BUDGET=(--label-patients "$N" --ft-min-steps 870 --min-steps 1000)

echo "=========== E14 n=$N ASSEMBLY: REAL ==========="
uv run python scripts/run_finetune.py --model ecg_fm "${A2[@]}" "${BUDGET[@]}" \
    --device cpu --out "finetune_a2_n${N}.json"

echo "=========== E14 n=$N ASSEMBLY: PLACEBO ==========="
uv run python scripts/run_finetune.py --model ecg_fm \
    --fm-tag ecg_fm_randinit --baseline-tag ecg_fm "${A2[@]}" "${BUDGET[@]}" \
    --device cpu --out "finetune_a2_n${N}_placebo.json"

echo "=========== E14 n=$N ASSEMBLY DONE ==========="
