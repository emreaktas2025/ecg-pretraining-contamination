#!/bin/bash
# Per-(source, group) fetch task for the PhysioNet Challenge 2021 v1.0.3
# `training/` data this study uses -- see ecgcontam.datasets.registry.DATASETS.
# Refactored from per-SOURCE to per-GROUP parallelism: each source's
# training/ directory is itself organised into PhysioNet group
# subdirectories (g1/, g2/, ...), roughly 1,000 records apiece. A single
# task per SOURCE made ningbo (~34,905 records, ~35 groups) a ~9h tail
# behind cpsc_extra (~3,453 records, ~4 groups, done in under an hour) --
# see the staging report. This script now fetches and verifies exactly ONE
# group, so a SLURM array of ~90 tasks (one per group, across all six
# sources) spreads ningbo's groups across the same array as everyone
# else's, instead of ningbo alone dominating the wall time.
#
# This is STAGE 1 of a two-stage pipeline (see submit_stage_challenge2021.sh,
# which orchestrates both): stage 1 fetches and per-group-verifies; stage 2
# (finalize_challenge2021.sh) runs once ALL group tasks for ALL sources have
# succeeded (`--dependency=afterok:<this array's job id>`), re-verifies each
# whole source, writes the per-source `.staging_complete` marker, and copies
# in PTB-XL's native ptbxl_database.csv exactly once. This script does NOT
# do either of those -- see lib_challenge2021.sh's verify_and_mark (shared
# by both stages, so the two can't drift) and group_markers_present.
#
# NOT on the physionet-open S3 mirror (measured directly: KeyCount 0 for this
# version), so this fetches by recursive wget straight from physionet.org
# instead of `aws s3 sync`.
#
# Idempotent / resumable (this runs on the `preempt` partition, which can
# kill the job mid-download):
#   - `wget -r -c -N` resumes a partial recursive mirror on rerun rather than
#     restarting it, and skips files already complete and up to date. This
#     is unchanged by the per-group refactor and, crucially, still works
#     when the wget invocation is scoped to a single group's URL: chapman
#     already has ~8,100 files staged on this cluster from an earlier
#     sequential run, spread across its group subdirectories, and a rerun
#     of any chapman group task must skip those files (via -c -N's
#     per-file resume) rather than refetch them -- scoping the URL to one
#     group only narrows what wget CRAWLS, it does not change how wget
#     decides whether an individual file is already complete;
#   - a per-group marker (`.group_complete`, inside the group's own
#     subdirectory) is written ONLY after that group's .hea/.mat file
#     counts have been checked to match one-to-one -- a real invariant of
#     this distribution (one header + one signal file per record) -- and
#     after no stray HTML mirror fragment is found under it, via
#     lib_challenge2021.sh's verify_and_mark. A run killed mid-transfer
#     leaves NO marker, so the next run of that same group keeps fetching
#     (via wget's own resume) rather than looking falsely complete.
set -euo pipefail
# Repo root. Under sbatch/srun, SLURM COPIES this script to a spool path
# (e.g. /var/spool/slurm/job<ID>/slurm_script) and runs it FROM THERE, so $0
# no longer points anywhere near the repo -- `dirname "$0"/../..` then
# resolves to something like /var/spool, actively cd-ing AWAY from the
# correct directory that SLURM already set as cwd by default.
# SLURM_SUBMIT_DIR (set by both sbatch and srun to the submission directory)
# is authoritative when present; dirname "$0" is only a fallback for running
# this script directly. This script's own paths all happen to be absolute
# today, so a wrong cd hasn't broken it yet -- but the bug is the same one
# that killed stage_code15.sh's relative `source`, and any future relative
# path here would hit it too.
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
# shellcheck source=scripts/slurm/lib_challenge2021.sh
source "scripts/slurm/lib_challenge2021.sh"

if [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "error: SLURM_JOB_ID is unset -- run this on a compute node via" \
         "sbatch/srun, not directly on a login node" >&2
    exit 1
fi

# Controller Ruling R24: there is no cluster-wide directory that is correct
# for every account -- the old default (/scratch/<lab>/ecgcontam) does
# not exist and is not writable by this project's account (verified live).
# ECGCONTAM_DATA is therefore REQUIRED, not defaulted, and is the SAME
# variable ecgcontam.datasets.registry.data_root() reads (and the SAME
# variable stage_code15.sh and finalize_challenge2021.sh read) -- so
# staging and loading cannot silently diverge onto two different
# directories again.
if [ -z "${ECGCONTAM_DATA:-}" ]; then
    echo "error: ECGCONTAM_DATA is unset. This is where every staged" \
         "dataset lives -- ecgcontam.datasets.registry.DATASETS reads the" \
         "SAME variable when the real pipeline later loads what this" \
         "script stages. There is no safe cluster-wide default (it's" \
         "per-account scratch space); set it before running this script," \
         "e.g. export ECGCONTAM_DATA=/scratch/\$USER/ecgcontam" >&2
    exit 1
fi

# Route everything off $HOME. $HOME on this cluster is already at 21.17 GB of
# a 25 GB hard limit; a single accidental write there breaks other work.
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ECGCONTAM_DATA/.cache/uv}"
export HF_HOME="${HF_HOME:-$ECGCONTAM_DATA/.cache/huggingface}"
export TMPDIR="${TMPDIR:-$ECGCONTAM_DATA/.cache/tmp}"
mkdir -p "$UV_CACHE_DIR" "$HF_HOME" "$TMPDIR"

# Matches ecgcontam.datasets.registry's data_root() / "challenge2021/<name>"
# EXACTLY -- this is where load_challenge's callers (extract_embeddings.py,
# scripts/verify_staging.py) expect to find each source. Each group's files
# land at $DEST_ROOT/<registry_key>/<group>/ (wget's own recursion produces
# this layout naturally -- see the --cut-dirs comment below), i.e. exactly
# where they'd have landed under the old whole-source recursive fetch;
# load_challenge already reads recursively (`spec.root.rglob("*.hea")`), so
# this refactor changes nothing on the reading side.
DEST_ROOT="${CHALLENGE2021_ROOT:-$ECGCONTAM_DATA/challenge2021}"
case "$DEST_ROOT" in
    "$HOME"|"$HOME"/*)
        echo "error: CHALLENGE2021_ROOT=$DEST_ROOT is under \$HOME; all" \
             "staged data must live under /scratch, never \$HOME" >&2
        exit 1
        ;;
esac
mkdir -p "$DEST_ROOT"

FORCE="${FORCE_RESTAGE:-0}"

# The manifest is the flat "src_dir:registry_key:group" list
# submit_stage_challenge2021.sh built (one line per array task, via a live
# PhysioNet directory listing per source -- see lib_challenge2021.sh's
# discover_groups/build_group_manifest) and sized this job's --array from.
# Both this script and finalize_challenge2021.sh read the SAME file so the
# group set used to fetch and the group set used to gate finalisation can
# never disagree; CHALLENGE2021_GROUP_MANIFEST is exported by the submitter
# alongside the sbatch call so this is not re-derived (and no extra network
# request made) by every one of the ~90 array tasks.
MANIFEST="${CHALLENGE2021_GROUP_MANIFEST:-$ECGCONTAM_DATA/challenge2021/.manifest_groups.tsv}"
if [ ! -f "$MANIFEST" ]; then
    echo "error: group manifest not found at $MANIFEST. This script" \
         "expects submit_stage_challenge2021.sh to have already written" \
         "it (from a live PhysioNet directory listing) before submitting" \
         "this array -- run that script rather than sbatch-ing this one" \
         "directly, or set CHALLENGE2021_GROUP_ENTRY for a one-off manual" \
         "rerun of a single group (see below)." >&2
    exit 1
fi
ENTRIES=()
while IFS= read -r line; do
    [ -n "$line" ] && ENTRIES+=("$line")
done < "$MANIFEST"
if [ "${#ENTRIES[@]}" -eq 0 ]; then
    echo "error: group manifest at $MANIFEST is empty -- nothing to" \
         "stage; regenerate it via submit_stage_challenge2021.sh" >&2
    exit 1
fi

# Two ways into this script select the ONE (source, group) it stages:
#
#   - SLURM_ARRAY_TASK_ID, set automatically by
#     submit_stage_challenge2021.sh (sbatch --array=0-89%CAP): this array
#     task stages exactly the entry at that index in the manifest, via
#     group_for_index.
#   - CHALLENGE2021_GROUP_ENTRY, set by hand for an ad hoc single-group
#     rerun without an array job -- a "src_dir:registry_key:group" triple,
#     e.g. "ningbo:ningbo:g14", copied straight out of the manifest file.
#
# Exactly one of the two must be set; this script no longer has a "stage
# everything sequentially" default mode (that was stage_challenge2021.sh's
# behaviour before this refactor) -- that capability now lives in running
# the full array via submit_stage_challenge2021.sh, one task per group.
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ] && [ -n "${CHALLENGE2021_GROUP_ENTRY:-}" ]; then
    echo "error: both SLURM_ARRAY_TASK_ID ($SLURM_ARRAY_TASK_ID) and" \
         "CHALLENGE2021_GROUP_ENTRY ($CHALLENGE2021_GROUP_ENTRY) are set" \
         "-- ambiguous which (source, group) this task should stage;" \
         "unset one of the two" >&2
    exit 1
fi
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    if ! ENTRY=$(group_for_index "$SLURM_ARRAY_TASK_ID" "${ENTRIES[@]}"); then
        exit 1
    fi
elif [ -n "${CHALLENGE2021_GROUP_ENTRY:-}" ]; then
    ENTRY="$CHALLENGE2021_GROUP_ENTRY"
else
    echo "error: neither SLURM_ARRAY_TASK_ID nor CHALLENGE2021_GROUP_ENTRY" \
         "is set -- this script stages exactly one (source, group) per" \
         "invocation and has no 'stage everything' default. Submit the" \
         "full job array via submit_stage_challenge2021.sh, or set" \
         "CHALLENGE2021_GROUP_ENTRY=\"src_dir:registry_key:group\" (copy" \
         "a line from $MANIFEST) for a one-off manual rerun of a single" \
         "group." >&2
    exit 1
fi

SRC="${ENTRY%%:*}"
_REST="${ENTRY#*:}"
DST="${_REST%%:*}"
GROUP="${_REST##*:}"

DEST_DIR="$DEST_ROOT/$DST"
GROUP_DIR="$DEST_DIR/$GROUP"
MARKER="$GROUP_DIR/.group_complete"
mkdir -p "$GROUP_DIR"

echo "== Challenge 2021 v1.0.3 staging: [$DST/$GROUP] -> $GROUP_DIR =="

if [ -f "$MARKER" ] && [ "$FORCE" != "1" ]; then
    echo "[$DST/$GROUP] marker present, skipping fetch (set FORCE_RESTAGE=1 to redo)"
else
    echo "[$DST/$GROUP] fetching $CHALLENGE2021_BASE_URL/$SRC/$GROUP/ ..."
    # -r recursive, -c/-N resume+timestamp (idempotent reruns skip files
    # already complete and current -- this is what lets a rerun skip
    # chapman's ~8,100 already-staged files instead of refetching them),
    # -np stay under this group, -nH drop the host directory, --cut-dirs=5
    # drops the files/challenge-2021/1.0.3/training/<src>/ prefix (the URL
    # itself carries one more path component, <group>/, than the old
    # whole-source fetch did, but --cut-dirs still only strips the fixed
    # 5-component prefix up through <src> -- the <group>/ segment is left
    # intact, so files land at $DEST_DIR/$GROUP/... exactly as they would
    # have under the old whole-source recursive fetch). --no-hsts keeps
    # wget's HSTS cache off $HOME (it otherwise writes ~/.wget-hsts
    # unconditionally); $HOME is already at 21.17/25 GB.
    wget -r -c -N -np -nH --cut-dirs=5 -R "index.html*" -e robots=off \
         --no-hsts -P "$DEST_DIR" "$CHALLENGE2021_BASE_URL/$SRC/$GROUP/"
fi

# A sibling project on this cluster was bitten by a copy that turned out to
# be a wget directory-listing mirror rather than real data -- see
# lib_challenge2021.sh's module comment. `-R "index.html*"` above stops
# most of these, but a preempted job can still leave a partial
# `index.html.tmp` fragment behind, so verify_and_mark checks for real
# (not just relying on the wget flag) and, like every other check here,
# blocks the marker rather than merely warning.
if ! verify_and_mark "$GROUP_DIR" "$MARKER" "$DST/$GROUP"; then
    echo "error: [$DST/$GROUP] group failed verification -- rerun this" \
         "same (source, group) task; it is not a complete group copy" >&2
    exit 1
fi

hea_count=$(find "$GROUP_DIR" -name "*.hea" | wc -l | tr -d ' ')
size=$(du -sh "$GROUP_DIR" | cut -f1)
echo "[$DST/$GROUP] OK: $hea_count records, $size"
