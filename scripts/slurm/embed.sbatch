#!/bin/bash
#SBATCH --job-name=ecgcontam-embed
#SBATCH --partition=h100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/<lab>/ecgcontam/logs/embed_%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

# Controller Ruling R2: the (model, dataset) pairs -- and therefore the valid
# --array range -- come from the registry itself, never a literal list baked
# into this file. Submit via scripts/slurm/submit_embed.sh, which sizes
# --array to match this exact query, so the array can never silently
# desynchronise from ecgcontam.models.registry.MODELS x
# ecgcontam.datasets.registry.DATASETS.
PAIRS=()
while IFS= read -r line; do
    PAIRS+=("$line")
done < <(uv run python -c "
from ecgcontam.models.registry import MODELS
from ecgcontam.datasets.registry import DATASETS
for m in sorted(MODELS):
    for d in sorted(DATASETS):
        print(m, d)
")

N=${#PAIRS[@]}

if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    echo "error: SLURM_ARRAY_TASK_ID is unset -- run this via submit_embed.sh (sbatch --array=...), not a bare sbatch" >&2
    exit 1
fi

if [ "$SLURM_ARRAY_TASK_ID" -lt 0 ] || [ "$SLURM_ARRAY_TASK_ID" -ge "$N" ]; then
    echo "error: SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID is out of range for" \
         "$N registry pairs (valid range: 0-$((N - 1))). The --array size" \
         "passed at submission has desynchronised from MODELS x DATASETS --" \
         "resubmit via submit_embed.sh, which recomputes it from the" \
         "registry, rather than reusing a stale --array value." >&2
    exit 1
fi

PAIR="${PAIRS[$SLURM_ARRAY_TASK_ID]}"
M=${PAIR% *}
D=${PAIR#* }
echo "task $SLURM_ARRAY_TASK_ID / $((N - 1)) -> model=$M dataset=$D"
uv run python scripts/extract_embeddings.py --model "$M" --dataset "$D"
