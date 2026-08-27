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
cd "$(dirname "$0")/../.."   # repo root

if [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "error: SLURM_JOB_ID is unset -- run this on a compute node via" \
         "sbatch/srun, not directly on a login node" >&2
    exit 1
fi

# Route everything off $HOME. $HOME on this cluster is already at 21.17 GB of
# a 25 GB hard limit; a single accidental write there breaks other work.
SCRATCH_ROOT="${ECGCONTAM_SCRATCH:-/scratch/<lab>/ecgcontam}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$SCRATCH_ROOT/.cache/uv}"
export HF_HOME="${HF_HOME:-$SCRATCH_ROOT/.cache/huggingface}"
export TMPDIR="${TMPDIR:-$SCRATCH_ROOT/.cache/tmp}"
mkdir -p "$UV_CACHE_DIR" "$HF_HOME" "$TMPDIR"

# Matches ecgcontam.datasets.registry.SCRATCH / "challenge2021/<name>"
# EXACTLY -- this is where load_challenge's callers (extract_embeddings.py,
# scripts/verify_staging.py) expect to find each source.
DEST_ROOT="${CHALLENGE2021_ROOT:-$SCRATCH_ROOT/challenge2021}"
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

# Challenge directory name -> this project's registry key (measured facts,
# see the staging report). `ptb` and `st_petersburg_incart` are deliberately
# NOT in this list -- do not add them without updating
# ecgcontam.datasets.registry.DATASETS and ecgcontam.corpora first.
SOURCES=(
    "chapman_shaoxing:chapman"
    "cpsc_2018:cpsc"
    "cpsc_2018_extra:cpsc_extra"
    "georgia:georgia"
    "ningbo:ningbo"
    "ptb-xl:ptbxl"
)

# PTB-XL's native ptbxl_database.csv is NOT part of the Challenge
# redistribution -- extract_embeddings.py needs it (patient_id +
# filename_hr columns) to map PTB-XL records to REAL patient ids (Controller
# Ruling R9); without it, load_challenge refuses to run for ptbxl at all.
# Documented, overridable: a copy already exists on this cluster from
# another project's staging.
PTBXL_NATIVE_CSV="${PTBXL_NATIVE_CSV:-/scratch/maktas2/ecgtds/data/ptbxl/ptbxl_database.csv}"

echo "== Challenge 2021 v1.0.3 staging: ${#SOURCES[@]} sources -> $DEST_ROOT =="

SUMMARY=()
for pair in "${SOURCES[@]}"; do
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
        # subtree: files, challenge-2021, 1.0.3, training, <src>).
        wget -r -c -N -np -nH --cut-dirs=5 -R "index.html*" -e robots=off \
             -P "$dest_dir" "$BASE_URL/$src/"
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
echo "Next: uv run python scripts/verify_staging.py --dataset ptbxl --dataset cpsc \\"
echo "        --dataset cpsc_extra --dataset chapman --dataset ningbo --dataset georgia"
