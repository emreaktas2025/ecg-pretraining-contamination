#!/bin/bash
# Orchestrates the two-stage, per-GROUP-parallel PhysioNet Challenge 2021
# v1.0.3 staging pipeline. Refactored from per-SOURCE parallelism (one
# SLURM array task per source, six tasks) because a single source
# (ningbo, ~34,905 records) was measured live as a ~9h tail behind
# cpsc_extra (~3,453 records, done in under an hour) -- see the staging
# report. Each source's training/ directory is itself organised into
# PhysioNet group subdirectories (g1/, g2/, ...), roughly 1,000 records
# apiece; staging one array task per (source, group) instead spreads
# ningbo's ~35 groups across the SAME array as everyone else's groups, so
# no single source dominates the wall time.
#
# STAGE 1: stage_challenge2021.sh, one SLURM array task per (source,
#   group) -- fetches and verifies exactly that group, writes a per-group
#   marker on success only.
# STAGE 2: finalize_challenge2021.sh, a single job submitted with
#   `--dependency=afterok:<stage 1 array job id>` so it runs only if EVERY
#   group task succeeded -- re-verifies each whole source, writes the
#   per-source `.staging_complete` marker, and copies in PTB-XL's native
#   ptbxl_database.csv exactly once.
#
# GROUP DISCOVERY (design decision required by this task): the group list
# is DERIVED here, not hardcoded, via one cheap HTTP directory-listing GET
# per source (lib_challenge2021.sh's discover_groups/build_group_manifest)
# -- NOT a dataset download. A hardcoded count (e.g. "ningbo has 35
# groups") would silently drift the moment PhysioNet added or reorganised
# a group: a stale "35" would stage a PARTIAL ningbo that still passes
# every per-group .hea/.mat check, because each of the 35 groups it does
# schedule would still verify cleanly -- the 36th group would simply never
# be scheduled, with no error anywhere. Deriving the list every submission
# makes that failure mode structurally impossible; discover_groups instead
# fails LOUDLY if a listing can't be fetched or parses to zero groups (see
# its own docstring), rather than silently proceeding with a wrong count.
# The resulting manifest is written to disk (below) so stage 1's ~90 array
# tasks and stage 2's finalise job all read the exact same group set
# rather than re-deriving it (or disagreeing about it) 91 more times.
#
# CONCURRENCY CAP (NOT optional -- do not remove): stage 1's --array uses
# SLURM's `%CAP` syntax to run at most CAP tasks concurrently. Running all
# ~90 recursive wgets against physionet.org at once would be an abusive
# level of concurrency against someone else's server for a data volume
# that does not need it (a single wget stream was measured at ~63
# records/min; the actual bottleneck is per-request HTTP round-trip
# latency, not this project's own bandwidth). Defaults to 12; override via
# CHALLENGE2021_ARRAY_CAP if a specific run genuinely needs a different
# value, but do not delete the cap itself.
#
# ECGCONTAM_DATA must already be exported in this shell -- both
# stage_challenge2021.sh and finalize_challenge2021.sh require it
# (identically to before this refactor), and this script also uses it to
# decide where to write the group manifest. Any extra arguments given to
# this script are forwarded to BOTH sbatch calls as-is (e.g. --partition,
# --time, --output).
set -euo pipefail
cd "$(dirname "$0")/../.."
# shellcheck source=scripts/slurm/lib_challenge2021.sh
source "scripts/slurm/lib_challenge2021.sh"

if [ -z "${ECGCONTAM_DATA:-}" ]; then
    echo "error: ECGCONTAM_DATA is unset. stage_challenge2021.sh and" \
         "finalize_challenge2021.sh both require it, and this script" \
         "needs it to know where to write the group manifest both stages" \
         "read; set it before running this script, e.g." \
         "export ECGCONTAM_DATA=/scratch/\$USER/ecgcontam" >&2
    exit 1
fi

CAP="${CHALLENGE2021_ARRAY_CAP:-12}"
if ! [[ "$CAP" =~ ^[0-9]+$ ]] || [ "$CAP" -lt 1 ]; then
    echo "error: CHALLENGE2021_ARRAY_CAP=$CAP is not a positive integer" >&2
    exit 1
fi

SOURCES=()
while IFS= read -r pair; do
    SOURCES+=("$pair")
done < <(challenge_source_pairs)

if [ "${#SOURCES[@]}" -lt 1 ]; then
    echo "error: challenge_source_pairs produced 0 sources -- nothing to submit" >&2
    exit 1
fi

echo "discovering Challenge 2021 groups (one directory listing per source, live from PhysioNet) ..."
if ! MANIFEST_TEXT=$(build_group_manifest "$CHALLENGE2021_BASE_URL" "${SOURCES[@]}"); then
    echo "error: group discovery failed -- see above; not submitting" \
         "anything (a partial manifest is never written)" >&2
    exit 1
fi

MANIFEST="${CHALLENGE2021_GROUP_MANIFEST:-$ECGCONTAM_DATA/challenge2021/.manifest_groups.tsv}"
mkdir -p "$(dirname "$MANIFEST")"
printf '%s\n' "$MANIFEST_TEXT" > "$MANIFEST"

N=$(wc -l < "$MANIFEST" | tr -d ' ')
if [ "$N" -lt 1 ]; then
    echo "error: group manifest at $MANIFEST has 0 entries -- nothing to submit" >&2
    exit 1
fi

echo "discovered $N (source, group) tasks across ${#SOURCES[@]} sources:"
for pair in "${SOURCES[@]}"; do
    dst="${pair##*:}"
    n_groups=$(grep -c ":$dst:" "$MANIFEST" || true)
    echo "  $dst: $n_groups groups"
done
echo "manifest written to $MANIFEST"

echo "submitting stage_challenge2021.sh with --array=0-$((N - 1))%$CAP" \
     "($N group tasks, at most $CAP concurrent -- see this script's own" \
     "header comment for why the cap exists)"
STAGE1_JOB_ID=$(sbatch --parsable --array="0-$((N - 1))%$CAP" \
    --export="ALL,CHALLENGE2021_GROUP_MANIFEST=$MANIFEST" \
    scripts/slurm/stage_challenge2021.sh "$@")

echo "submitting finalize_challenge2021.sh with --dependency=afterok:$STAGE1_JOB_ID"
STAGE2_JOB_ID=$(sbatch --parsable --dependency="afterok:$STAGE1_JOB_ID" \
    --export="ALL,CHALLENGE2021_GROUP_MANIFEST=$MANIFEST" \
    scripts/slurm/finalize_challenge2021.sh "$@")

echo
echo "stage 1 (per-group fetch array, $N tasks, cap %$CAP): job $STAGE1_JOB_ID"
echo "stage 2 (per-source finalise, depends on stage 1): job $STAGE2_JOB_ID"
