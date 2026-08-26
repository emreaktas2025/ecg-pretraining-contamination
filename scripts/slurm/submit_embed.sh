#!/bin/bash
# Submits scripts/slurm/embed.sbatch with --array sized to the CURRENT
# registry (MODELS x DATASETS), so the array can never silently desynchronise
# from the registry it indexes (Controller Ruling R2). Extra arguments are
# forwarded to `sbatch`.
set -euo pipefail
cd "$(dirname "$0")/../.."

N=$(uv run python -c "
from ecgcontam.models.registry import MODELS
from ecgcontam.datasets.registry import DATASETS
print(len(MODELS) * len(DATASETS))
")

if [ "$N" -lt 1 ]; then
    echo "error: registry produced $N (model, dataset) pairs -- nothing to submit" >&2
    exit 1
fi

echo "submitting embed.sbatch with --array=0-$((N - 1)) ($N model x dataset pairs)"
sbatch --array="0-$((N - 1))" scripts/slurm/embed.sbatch "$@"
