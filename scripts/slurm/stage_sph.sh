#!/bin/bash
# Stages SPH (Shandong Provincial Hospital 12-lead ECG database) -- the
# POST-HOC replication corpus (see src/ecgcontam/datasets/sph.py; never part
# of the pre-registered primary estimand).
#
# Source: the paper's official Springer Nature Figshare collection 5779802
# (Liu et al., Sci Data 9:272, 2022; CC0-licensed data articles). Three
# artifacts, each with the md5 recorded from the Figshare API on 2026-08-30
# (articles 17912444, 17912441, 17912507):
#   records.tar.gz  2,281,799,680 B  -> records/<ECG_ID>.h5 (25,770 files)
#   metadata.csv          999,219 B  -> record/patient/label attributes
#   code.csv                1,839 B  -> AHA statement-code dictionary
#
# Same idempotent / resumable discipline as stage_code15.sh (markers written
# only after verification; `wget -c` resumes partial downloads), with the
# verify-then-mark control flow in scripts/slurm/lib_sph.sh so pytest can
# drive it directly (tests/test_sph_lib.py). An md5 mismatch is stop rule S1
# of the approving audit: this script stops loudly and must NOT be patched to
# re-fetch from mirrors or skip the check.
set -euo pipefail
# SLURM copies this script to a spool path; SLURM_SUBMIT_DIR is authoritative
# for the repo root when present (see stage_code15.sh for the observed
# failure this avoids).
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
# shellcheck source=scripts/slurm/lib_sph.sh
source "scripts/slurm/lib_sph.sh"

if [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "error: SLURM_JOB_ID is unset -- run this on a compute node via" \
         "sbatch/srun, not directly on a login node" >&2
    exit 1
fi

# ECGCONTAM_DATA is REQUIRED, not defaulted -- the SAME variable
# ecgcontam.datasets.registry.data_root() reads (Controller Ruling R24).
if [ -z "${ECGCONTAM_DATA:-}" ]; then
    echo "error: ECGCONTAM_DATA is unset. Set it to your writable scratch" \
         "root (e.g. export ECGCONTAM_DATA=/scratch/\$USER/ecgcontam)" \
         "before running this script -- the loaders read the SAME variable." >&2
    exit 1
fi

# Keep every write off $HOME (over soft quota; spec section 9).
export TMPDIR="${TMPDIR:-$ECGCONTAM_DATA/.cache/tmp}"
mkdir -p "$TMPDIR"
WGET_HSTS_ARGS=(--no-hsts)

# Matches ecgcontam.datasets.registry's data_root() / "sph" EXACTLY.
DEST_ROOT="${SPH_ROOT:-$ECGCONTAM_DATA/sph}"
case "$DEST_ROOT" in
    "$HOME"|"$HOME"/*)
        echo "error: SPH_ROOT=$DEST_ROOT is under \$HOME; all staged data" \
             "must live under /scratch, never \$HOME" >&2
        exit 1
        ;;
esac
DOWNLOADS_DIR="$DEST_ROOT/downloads"
mkdir -p "$DEST_ROOT" "$DOWNLOADS_DIR"
FORCE="${FORCE_RESTAGE:-0}"
KEEP_TARBALL="${SPH_KEEP_TARBALL:-0}"

EXPECTED_RECORDS=25770

# name url md5 -- pinned from the Figshare API (see header).
ARTIFACTS=(
    "records.tar.gz https://ndownloader.figshare.com/files/32630684 0beef976f54cf0a95fac9f45bb157950"
    "metadata.csv   https://ndownloader.figshare.com/files/34793152 8ef8e8789059a585c89c5302c7891909"
    "code.csv       https://ndownloader.figshare.com/files/32630954 9fafec6cc6e1ef8117e2964116654d05"
)

echo "== SPH staging -> $DEST_ROOT =="

for entry in "${ARTIFACTS[@]}"; do
    read -r name url md5 <<< "$entry"
    target="$DOWNLOADS_DIR/$name"
    marker="$target.verified"
    if sph_needs_fetch "$marker" "$FORCE"; then
        echo "-- fetching $name"
        wget -c "${WGET_HSTS_ARGS[@]}" -O "$target" "$url"
        if ! verify_and_mark_md5 "$target" "$md5" "$marker"; then
            exit 1
        fi
    else
        echo "-- $name already verified, skipping"
    fi
done

# metadata.csv and code.csv live at the dataset root, where load_sph and
# scripts/verify_staging.py expect them.
cp -f "$DOWNLOADS_DIR/metadata.csv" "$DEST_ROOT/metadata.csv"
cp -f "$DOWNLOADS_DIR/code.csv" "$DEST_ROOT/code.csv"

EXTRACT_MARKER="$DEST_ROOT/.records.extracted"
if sph_needs_fetch "$EXTRACT_MARKER" "$FORCE"; then
    echo "-- extracting records.tar.gz"
    # Extraction and layout normalisation live in lib_sph.sh so their control
    # flow is driven directly by pytest (tests/test_sph_lib.py) rather than
    # inferred from this script's text.
    if ! extract_records "$DOWNLOADS_DIR/records.tar.gz" "$DEST_ROOT"; then
        exit 1
    fi
    if ! verify_and_mark_sph_layout "$DEST_ROOT" "$EXPECTED_RECORDS" "$EXTRACT_MARKER"; then
        exit 1
    fi
else
    echo "-- records already extracted and verified, skipping"
fi

if [ "$KEEP_TARBALL" != "1" ]; then
    rm -f "$DOWNLOADS_DIR/records.tar.gz"
fi

echo "== SPH staging complete: $EXPECTED_RECORDS records under $DEST_ROOT =="
echo "next: uv run python scripts/verify_staging.py --dataset sph"
