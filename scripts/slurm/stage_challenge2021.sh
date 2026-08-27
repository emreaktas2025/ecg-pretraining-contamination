#!/bin/bash
# Stages six of the eight PhysioNet Challenge 2021 v1.0.3 `training/` sources
# this study uses -- see ecgcontam.datasets.registry.DATASETS. The Challenge's
# own directory names differ from this project's registry keys, and two of
# the eight upstream sources (`ptb`, `st_petersburg_incart`) are deliberately
# excluded (not among this study's six in-corpus datasets -- ECG-FM excluded
# them for sampling-rate reasons). See the SOURCES mapping below.
#
# NOT on the physionet-open S3 mirror (measured directly: KeyCount 0 for this
# version), so this fetches by recursive wget straight from physionet.org
# instead of `aws s3 sync`.
#
# Idempotent / resumable (this runs on the `preempt` partition, which can
# kill the job mid-download):
#   - `wget -r -c -N` resumes a partial recursive mirror on rerun rather than
#     restarting it, and skips files already complete and up to date;
#   - a per-source marker (`.staging_complete`) is written ONLY after the
#     .hea/.mat file counts have been checked to match one-to-one -- a real
#     invariant of this distribution (one header + one signal file per
#     record) -- so a run killed mid-transfer leaves NO marker, and the next
#     run keeps fetching (via wget's own resume) rather than looking falsely
#     complete;
#   - PTB-XL's native `ptbxl_database.csv` (needed for real patient ids,
#     Controller Ruling R9 -- NOT shipped with the Challenge redistribution)
#     is copied in from a documented, overridable path, never re-downloaded.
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
# variable stage_code15.sh reads) -- so staging and loading cannot silently
# diverge onto two different directories again.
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
# scripts/verify_staging.py) expect to find each source.
DEST_ROOT="${CHALLENGE2021_ROOT:-$ECGCONTAM_DATA/challenge2021}"
case "$DEST_ROOT" in
    "$HOME"|"$HOME"/*)
        echo "error: CHALLENGE2021_ROOT=$DEST_ROOT is under \$HOME; all" \
             "staged data must live under /scratch, never \$HOME" >&2
        exit 1
        ;;
esac
mkdir -p "$DEST_ROOT"

BASE_URL="https://physionet.org/files/challenge-2021/1.0.3/training"
FORCE="${FORCE_RESTAGE:-0}"

# Challenge directory name -> this project's registry key. The canonical
# list lives in challenge_source_pairs() (lib_challenge2021.sh) -- the SAME
# function submit_stage_challenge2021.sh queries to size its --array, so
# this script's default (sequential, all-six) loop and the parallel array
# submitter can never silently desynchronise. `ptb` and
# `st_petersburg_incart` are deliberately NOT in that list (measured facts,
# see the staging report): do not add them without updating
# ecgcontam.datasets.registry.DATASETS and ecgcontam.corpora first.
SOURCES=()
while IFS= read -r pair; do
    SOURCES+=("$pair")
done < <(challenge_source_pairs)

# Parallel staging via a SLURM job array. Per-source completion markers
# ($dest_dir/.staging_complete) mean parallel tasks touch entirely disjoint
# destination directories and cannot race one another. Two ways into this
# script select a SUBSET of SOURCES instead of all six:
#
#   - SLURM_ARRAY_TASK_ID, set automatically by
#     submit_stage_challenge2021.sh (sbatch --array=0-5): each array task
#     stages exactly the ONE source at that index in
#     challenge_source_pairs()'s order.
#   - ECGCONTAM_CHALLENGE_SOURCES, set by hand for an ad-hoc partial rerun
#     without an array job (e.g. "cpsc georgia" or "cpsc,georgia") --
#     space- and/or comma-separated registry keys from: chapman cpsc
#     cpsc_extra georgia ningbo ptbxl.
#
# Leave both unset and every source is staged, sequentially, exactly as
# before -- required so a plain `sbatch stage_challenge2021.sh` (no array,
# no filter) keeps working unchanged.
SOURCE_FILTER="${ECGCONTAM_CHALLENGE_SOURCES:-}"
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    if [ -n "$SOURCE_FILTER" ]; then
        echo "error: both SLURM_ARRAY_TASK_ID ($SLURM_ARRAY_TASK_ID) and" \
             "ECGCONTAM_CHALLENGE_SOURCES ($SOURCE_FILTER) are set --" \
             "ambiguous which source(s) this task should stage; unset" \
             "one of the two" >&2
        exit 1
    fi
    if ! SOURCE_FILTER=$(source_key_for_index "$SLURM_ARRAY_TASK_ID" "${SOURCES[@]}"); then
        exit 1
    fi
fi

if ! SELECTED_TEXT=$(filter_sources "$SOURCE_FILTER" "${SOURCES[@]}"); then
    exit 1
fi
SELECTED_SOURCES=()
while IFS= read -r pair; do
    [ -n "$pair" ] && SELECTED_SOURCES+=("$pair")
done <<< "$SELECTED_TEXT"

if [ "${#SELECTED_SOURCES[@]}" -eq 0 ]; then
    echo "error: no sources selected to stage -- this should be" \
         "unreachable (filter_sources already validated the filter)" >&2
    exit 1
fi

# PTB-XL's native ptbxl_database.csv is NOT part of the Challenge
# redistribution -- extract_embeddings.py needs it (patient_id +
# filename_hr columns) to map PTB-XL records to REAL patient ids (Controller
# Ruling R9); without it, load_challenge refuses to run for ptbxl at all.
# Documented, overridable: a copy already exists on this cluster from
# another project's staging.
PTBXL_NATIVE_CSV="${PTBXL_NATIVE_CSV:-/scratch/maktas2/ecgtds/data/ptbxl/ptbxl_database.csv}"

echo "== Challenge 2021 v1.0.3 staging: ${#SELECTED_SOURCES[@]}/${#SOURCES[@]} sources -> $DEST_ROOT =="

SUMMARY=()
for pair in "${SELECTED_SOURCES[@]}"; do
    src="${pair%%:*}"
    dst="${pair##*:}"
    dest_dir="$DEST_ROOT/$dst"
    marker="$dest_dir/.staging_complete"
    mkdir -p "$dest_dir"

    if [ -f "$marker" ] && [ "$FORCE" != "1" ]; then
        echo "[$dst] marker present, skipping fetch (set FORCE_RESTAGE=1 to redo)"
    else
        echo "[$dst] fetching $BASE_URL/$src/ ..."
        # -r recursive, -c/-N resume+timestamp (idempotent reruns skip files
        # already complete and current), -np stay under this source, -nH
        # drop the host directory, --cut-dirs=5 drops the
        # files/challenge-2021/1.0.3/training/<src>/ prefix so content lands
        # directly under $dest_dir (5 path components before <src>'s own
        # subtree: files, challenge-2021, 1.0.3, training, <src>). --no-hsts
        # keeps wget's HSTS cache off $HOME (it otherwise writes
        # ~/.wget-hsts unconditionally); $HOME is already at 21.17/25 GB.
        wget -r -c -N -np -nH --cut-dirs=5 -R "index.html*" -e robots=off \
             --no-hsts -P "$dest_dir" "$BASE_URL/$src/"
    fi

    hea_count=$(find "$dest_dir" -name "*.hea" | wc -l | tr -d ' ')
    mat_count=$(find "$dest_dir" -name "*.mat" | wc -l | tr -d ' ')
    if [ "$hea_count" -eq 0 ]; then
        echo "error: [$dst] 0 .hea files found under $dest_dir -- fetch" \
             "failed or is still incomplete; rerun this script (wget -c" \
             "will resume the partial mirror)" >&2
        exit 1
    fi
    if [ "$hea_count" -ne "$mat_count" ]; then
        echo "error: [$dst] .hea count ($hea_count) != .mat count" \
             "($mat_count) under $dest_dir -- a partial/interrupted" \
             "transfer, not a complete dataset; rerun this script, wget -c" \
             "will resume it" >&2
        exit 1
    fi

    if [ "$dst" = "ptbxl" ]; then
        if [ ! -f "$PTBXL_NATIVE_CSV" ]; then
            echo "error: PTB-XL native metadata not found at" \
                 "PTBXL_NATIVE_CSV=$PTBXL_NATIVE_CSV. extract_embeddings.py" \
                 "needs ptbxl_database.csv (patient_id + filename_hr" \
                 "columns) to map PTB-XL WFDB records to real patient ids" \
                 "(Controller Ruling R9) -- this file ships with PTB-XL" \
                 "proper, NOT the Challenge redistribution just fetched." \
                 "Point PTBXL_NATIVE_CSV at an existing copy on this" \
                 "cluster, or stage PTB-XL's ptbxl_database.csv yourself" \
                 "before rerunning." >&2
            exit 1
        fi
        cp -f "$PTBXL_NATIVE_CSV" "$dest_dir/ptbxl_database.csv"
        echo "[$dst] copied native metadata from $PTBXL_NATIVE_CSV"
    fi

    # A sibling project on this cluster was bitten by a copy that turned out
    # to be a wget directory-listing mirror rather than real data -- see
    # lib_challenge2021.sh's module comment. `-R "index.html*"` above stops
    # most of these, but a preempted job can still leave a partial
    # `index.html.tmp` fragment behind, so this is checked for real (not
    # just relied on the wget flag) and, like every other check in this
    # loop, must block the marker rather than merely warn.
    if ! verify_no_html_mirror "$dest_dir"; then
        echo "error: [$dst] staged source failed verification -- rerun" \
             "this script after removing the stray .html file(s) under" \
             "$dest_dir; it is not a complete dataset copy" >&2
        exit 1
    fi

    touch "$marker"
    size=$(du -sh "$dest_dir" | cut -f1)
    echo "[$dst] OK: $hea_count records, $size"
    SUMMARY+=("$dst|$dest_dir|$hea_count records|$size")
done

echo
echo "== Challenge 2021 staging summary =="
printf "%-14s %-55s %14s %8s\n" "dataset" "path" "records" "size"
for row in "${SUMMARY[@]}"; do
    IFS='|' read -r dst path records size <<< "$row"
    printf "%-14s %-55s %14s %8s\n" "$dst" "$path" "$records" "$size"
done
echo "total: $DEST_ROOT ($(du -sh "$DEST_ROOT" | cut -f1))"
echo
echo "Next: ECGCONTAM_DATA=$ECGCONTAM_DATA uv run python scripts/verify_staging.py \\"
echo "        --dataset ptbxl --dataset cpsc --dataset cpsc_extra --dataset chapman \\"
echo "        --dataset ningbo --dataset georgia"
