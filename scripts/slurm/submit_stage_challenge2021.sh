#!/bin/bash
# Submits scripts/slurm/stage_challenge2021.sh as a SLURM job array, one
# array task per Challenge 2021 v1.0.3 source, so the six sequential
# recursive wgets (measured at roughly 7h -- bottlenecked on per-request
# latency across ~88,000 records, not bandwidth) run in parallel instead,
# for roughly a 6x wall-clock improvement.
#
# Mirrors submit_embed.sh's convention: --array is SIZED FROM A REGISTRY --
# here, lib_challenge2021.sh's challenge_source_pairs(), the exact same
# function stage_challenge2021.sh's own default SOURCES loop reads -- never
# a hardcoded index range, so the array submitted here and the source list
# it indexes can never silently desynchronise (Controller Ruling R2, the
# same guarantee submit_embed.sh gives embed.sbatch). Each array task then
# maps its own SLURM_ARRAY_TASK_ID back to exactly one source via
# lib_challenge2021.sh's source_key_for_index (see stage_challenge2021.sh),
# which fails loudly on an out-of-range index rather than silently staging
# nothing.
#
# Per-source completion markers ($dest_dir/.staging_complete) mean parallel
# array tasks touch entirely disjoint destination directories and cannot
# race one another. Six concurrent recursive wgets against physionet.org is
# a reasonable, polite level of concurrency for this data volume -- this
# script does not run more tasks in parallel than there are sources, and
# does not add retry/wait delays beyond what stage_challenge2021.sh's wget
# invocation already does.
#
# ECGCONTAM_DATA must already be exported in this shell (stage_challenge2021.sh
# requires it, identically to a non-array run). Any extra arguments given to
# this script are forwarded to `sbatch` as-is (e.g. --partition, --time,
# --output), exactly like submit_embed.sh forwards its own extra arguments.
set -euo pipefail
cd "$(dirname "$0")/../.."
# shellcheck source=scripts/slurm/lib_challenge2021.sh
source "scripts/slurm/lib_challenge2021.sh"

SOURCES=()
while IFS= read -r pair; do
    SOURCES+=("$pair")
done < <(challenge_source_pairs)

N=${#SOURCES[@]}

if [ "$N" -lt 1 ]; then
    echo "error: challenge_source_pairs produced $N sources -- nothing to submit" >&2
    exit 1
fi

echo "submitting stage_challenge2021.sh with --array=0-$((N - 1)) ($N Challenge 2021 sources, one array task each)"
sbatch --array="0-$((N - 1))" scripts/slurm/stage_challenge2021.sh "$@"
