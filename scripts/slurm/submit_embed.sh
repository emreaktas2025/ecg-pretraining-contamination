#!/bin/bash
# Submits scripts/slurm/embed.sbatch with --array sized to the CURRENT
# registry (MODELS x DATASETS), so the array can never silently desynchronise
# from the registry it indexes (Controller Ruling R2).
#
# Extra arguments (e.g. `-o/--output`, `--mem`, `--time`, `--export`) are
# forwarded to `sbatch` itself -- NOT to the job script -- so they must be
# placed BEFORE the script path on sbatch's own command line; anything after
# the script path is passed to embed.sbatch as its own argv instead and
# never reaches sbatch's option parser. They're placed after the --array and
# --output defaults this script sets and before `embed.sbatch`, so a
# user-supplied `-o`/`--output`/etc. here overrides this script's default
# (sbatch keeps the last value given for a repeated option).
set -euo pipefail
cd "$(dirname "$0")/../.."

# Controller Ruling R24 (see embed.sbatch and
# ecgcontam.datasets.registry): there is no cluster-wide directory writable
# by every account. Required here too, not just inside embed.sbatch,
# because #SBATCH directives (including --output) are parsed by `sbatch`
# itself at SUBMISSION time, before any line of embed.sbatch's own shell
# runs -- embed.sbatch cannot compute a /scratch-rooted default log path at
# job start, so this script supplies one at submit time instead.
if [ -z "${ECGCONTAM_RESULTS:-}" ]; then
    echo "error: ECGCONTAM_RESULTS is unset. embed.sbatch writes its" \
         "embeddings/prepared signals there, and this script uses it to" \
         "compute a default --output log path -- there is no safe" \
         "cluster-wide default; set it before submitting, e.g." \
         "export ECGCONTAM_RESULTS=/scratch/\$USER/ecgcontam/results" >&2
    exit 1
fi
case "$ECGCONTAM_RESULTS" in
    "$HOME"|"$HOME"/*)
        echo "error: ECGCONTAM_RESULTS=$ECGCONTAM_RESULTS is under \$HOME;" \
             "spec section 9 requires all data under /scratch" >&2
        exit 1
        ;;
esac

LOG_DIR="$ECGCONTAM_RESULTS/logs"
mkdir -p "$LOG_DIR"

N=$(uv run python -c "
from ecgcontam.models.registry import MODELS
from ecgcontam.datasets.registry import DATASETS
print(len(MODELS) * len(DATASETS))
")

if [ "$N" -lt 1 ]; then
    echo "error: registry produced $N (model, dataset) pairs -- nothing to submit" >&2
    exit 1
fi

# Report the DEFAULT and the override separately. Forwarded "$@" lands after
# this script's own --array, and sbatch keeps the last value, so a caller
# passing --array=14,17,18,19 gets those four -- but an unconditional
# "submitting with --array=0-N" line reads as though all N+1 were queued, which
# is how someone talks themselves into believing they just burned a GPU-day
# re-running pairs that already existed. Verified against `scontrol show job`.
if printf '%s\n' "$@" | grep -q -- '--array'; then
    echo "submitting embed.sbatch; default --array=0-$((N - 1)) ($N pairs) is" \
         "OVERRIDDEN by a --array passed on the command line (sbatch keeps the" \
         "last value). Confirm with: scontrol show job <id> | grep ArrayTaskId"
else
    echo "submitting embed.sbatch with --array=0-$((N - 1)) ($N model x dataset pairs)"
fi
echo "default logs: $LOG_DIR/embed_%A_%a.out (override with -o/--output)"
sbatch --array="0-$((N - 1))" --output="$LOG_DIR/embed_%A_%a.out" "$@" \
    scripts/slurm/embed.sbatch
