#!/bin/bash
# Stages CODE-15% (Zenodo record 4916206): `exams.csv` plus a PARAMETERIZED
# PREFIX of shards -- documented default 6 of 18 (~120k of 345,779 exams,
# ~16 GB of 46.3 GB) per Controller Ruling R23. The shard count and the
# exact expected exam count per shard come from scripts/code15_shards.py,
# the single source of truth shared with scripts/verify_staging.py and its
# tests -- do not hardcode shard counts/sizes here independently of it.
#
# Idempotent / resumable (this runs on the `preempt` partition, which can
# kill the job mid-download). Every network artifact this script fetches
# (the full exams.csv AND every shard zip) follows the SAME discipline,
# implemented once in scripts/slurm/lib_code15.sh so it is testable in
# isolation (Controller review Findings 1 and 2 -- see that file's own
# comments for the exact bug/mutation each function closes):
#   - `needs_fetch MARKER FORCE` decides whether to (re)fetch: true iff the
#     artifact's completion MARKER is missing, or FORCE_RESTAGE=1. This is
#     NOT a raw file-existence/size check -- a preemption-truncated
#     download is non-empty (header intact, body cut short), so gating on
#     "is the file non-empty" (the bug Finding 1 caught) accepts it
#     forever. Gating on a marker that is written ONLY after verification
#     passes is what makes a truncated download self-heal on rerun.
#   - `wget -c` resumes a partial file rather than restarting it.
#   - shard-zip integrity is verified with Python's stdlib `zipfile`
#     BEFORE extraction ever touches the destination (`unzip` is not
#     reliably present on every `preempt` node -- job 1779485 failed with
#     "unzip: command not found" on a node where an EARLIER run of this
#     exact script had unzipped successfully on a DIFFERENT node; see
#     scripts/code15_zip_ops.py and lib_code15.sh's
#     test_and_extract_shard_zip).
#   - `verify_and_mark_shard`/`verify_and_mark_exams_csv` run the real
#     content check -- for a shard: h5py open, exam_id/tracings length
#     agreement, no duplicate exam_id, and every exams.csv-referenced
#     exam_id present (NOT an exact HDF5 count match -- the real shards
#     ship a few exam_id entries exams.csv never references, which is
#     harmless; see scripts/verify_code15_shard.py's docstring); for
#     exams.csv: pandas columns/rows/shard coverage -- and touch the
#     completion marker ONLY if that check exits 0 -- verify-then-mark as
#     one function, not two separately-mutable steps.
#   - `exams.csv` is filtered down to just the staged shards' rows (a
#     separate step below, after the full file is verified+marked); the
#     filtered row count is checked against code15_shards.py's exact
#     expected total.
set -euo pipefail
# Repo root, so `uv run` / scripts/ paths resolve. Under sbatch/srun, SLURM
# COPIES this script to a spool path (e.g.
# /var/spool/slurm/job<ID>/slurm_script) and runs it FROM THERE, so $0 no
# longer points anywhere near the repo -- `dirname "$0"/../..` then resolves
# to something like /var/spool, actively cd-ing AWAY from the correct
# directory that SLURM already set as cwd by default. SLURM_SUBMIT_DIR (set
# by both sbatch and srun to the submission directory) is authoritative when
# present; dirname "$0" is only a fallback for running this script directly.
# Observed live: without this, `source "scripts/slurm/lib_code15.sh"` below
# failed with "No such file or directory" because cwd had been moved to
# /var/spool.
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
# shellcheck source=scripts/slurm/lib_code15.sh
source "scripts/slurm/lib_code15.sh"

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
# variable stage_challenge2021.sh reads) -- so staging and loading cannot
# silently diverge onto two different directories again.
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

# Matches ecgcontam.datasets.registry's data_root() / "code15" EXACTLY --
# this is where load_code15's callers expect exams.csv and every
# exams_partN.hdf5.
DEST_ROOT="${CODE15_ROOT:-$ECGCONTAM_DATA/code15}"
case "$DEST_ROOT" in
    "$HOME"|"$HOME"/*)
        echo "error: CODE15_ROOT=$DEST_ROOT is under \$HOME; all staged" \
             "data must live under /scratch, never \$HOME" >&2
        exit 1
        ;;
esac
DOWNLOADS_DIR="$DEST_ROOT/downloads"
mkdir -p "$DEST_ROOT" "$DOWNLOADS_DIR"

N_SHARDS="${CODE15_N_SHARDS:-6}"    # R23 documented default; scripts/code15_shards.py is authoritative
FORCE="${FORCE_RESTAGE:-0}"
KEEP_ZIPS="${CODE15_KEEP_ZIPS:-0}"  # set to 1 to keep zips after successful extraction (debugging)

# --no-hsts / --hsts-file keep wget's HSTS cache off $HOME (it otherwise
# writes ~/.wget-hsts unconditionally) -- $HOME is already at 21.17/25 GB.
WGET_HSTS_ARGS=(--no-hsts)

ZENODO_BASE="https://zenodo.org/records/4916206/files"

echo "== CODE-15% staging: $N_SHARDS/18 shards -> $DEST_ROOT =="

# --- shard manifest, from the single source of truth ------------------------
MANIFEST_FILE=$(mktemp)
uv run python scripts/code15_shards.py --n-shards "$N_SHARDS" > "$MANIFEST_FILE"
EXPECTED_TOTAL=$(uv run python scripts/code15_shards.py --n-shards "$N_SHARDS" --total-only)
EXPECTED_FULL_TOTAL=$(uv run python scripts/code15_shards.py --full-total-only)

HDF5_NAMES=()
ZIP_NAMES=()
EXPECTED_COUNTS=()
while IFS=$'\t' read -r idx hdf5 zip expected; do
    HDF5_NAMES+=("$hdf5")
    ZIP_NAMES+=("$zip")
    EXPECTED_COUNTS+=("$expected")
done < "$MANIFEST_FILE"
rm -f "$MANIFEST_FILE"

# --- exams.csv: full 345,779-row upstream file, verified + marked BEFORE use
#
# Finding 1 (fixed): the old gate here was `[ ! -s "$FULL_CSV" ]`, true only
# while the file is EMPTY -- a job preempted mid-download leaves a non-empty,
# header-intact, body-truncated file that gate accepts FOREVER, and `wget -c`
# is never re-invoked to finish it. `needs_fetch` instead gates on a
# completion marker written ONLY after verify_and_mark_exams_csv's real
# content check (header columns + exact row count + shard coverage) passes,
# so a truncated file has no marker and this block reruns wget -c on the
# very next invocation.
FULL_CSV="$DOWNLOADS_DIR/exams_full.csv"
FULL_CSV_MARKER="$DOWNLOADS_DIR/.exams_full_verified"
if needs_fetch "$FULL_CSV_MARKER" "$FORCE"; then
    echo "[exams.csv] downloading full upstream file (35.5 MB)..."
    wget -c "${WGET_HSTS_ARGS[@]}" -O "$FULL_CSV" "$ZENODO_BASE/exams.csv?download=1"

    echo "[exams.csv] verifying header columns, row count, and shard coverage..."
    if ! verify_and_mark_exams_csv "$FULL_CSV" "$FULL_CSV_MARKER" "$EXPECTED_FULL_TOTAL" "${HDF5_NAMES[@]}"; then
        echo "error: exams.csv failed verification -- rerun this script," \
             "wget -c will resume the download from where it left off" >&2
        exit 1
    fi
    echo "[exams.csv] full upstream file verified and marked complete"
else
    echo "[exams.csv] marker present, skipping fetch (set FORCE_RESTAGE=1 to redo)"
fi

# --- per-shard fetch, integrity test, extraction, verify+mark --------------
for i in "${!HDF5_NAMES[@]}"; do
    hdf5="${HDF5_NAMES[$i]}"
    zip="${ZIP_NAMES[$i]}"
    expected="${EXPECTED_COUNTS[$i]}"
    marker="$DEST_ROOT/.staged_${hdf5}"
    hdf5_path="$DEST_ROOT/$hdf5"

    if ! needs_fetch "$marker" "$FORCE" && [ -f "$hdf5_path" ]; then
        echo "[$hdf5] marker present, skipping fetch (set FORCE_RESTAGE=1 to redo)"
        continue
    fi

    zip_path="$DOWNLOADS_DIR/$zip"
    echo "[$hdf5] fetching $zip (~2.67 GB)..."
    wget -c "${WGET_HSTS_ARGS[@]}" -O "$zip_path" "$ZENODO_BASE/$zip?download=1"

    echo "[$hdf5] testing archive integrity and extracting flat into $DEST_ROOT ..."
    if ! test_and_extract_shard_zip "$zip_path" "$DEST_ROOT"; then
        echo "error: staging $hdf5 from $zip_path failed -- see the" \
             "DATA/ENVIRONMENT diagnosis printed above for the actual" \
             "cause; only re-run with a fresh download if that message" \
             "says the archive itself is the problem" >&2
        exit 1
    fi

    if [ ! -f "$hdf5_path" ]; then
        echo "error: expected $hdf5_path after extracting $zip_path, but" \
             "it is not there -- the zip's member name does not match" \
             "scripts/code15_shards.py's expectation" >&2
        exit 1
    fi

    echo "[$hdf5] verifying every exams.csv-referenced exam_id is present..."
    if ! verify_and_mark_shard "$hdf5_path" "$FULL_CSV" "$hdf5" "$marker"; then
        echo "error: verification failed for $hdf5_path -- rerun this" \
             "script, wget -c will resume the zip download if needed" >&2
        exit 1
    fi

    if [ "$KEEP_ZIPS" != "1" ]; then
        rm -f "$zip_path"
    fi
    echo "[$hdf5] OK ($expected exams)"
done

# --- filter exams.csv down to just the staged shards' rows ------------------
FILTERED_CSV="$DEST_ROOT/exams.csv"
echo "== filtering exams.csv to the $N_SHARDS staged shard(s) =="
uv run python -c "
import sys
import pandas as pd
full_csv, out_csv, expected_total = sys.argv[1], sys.argv[2], int(sys.argv[3])
shards = set(sys.argv[4:])
df = pd.read_csv(full_csv)
filtered = df[df['trace_file'].isin(shards)].copy()
if len(filtered) != expected_total:
    sys.exit(f'error: filtered exams.csv has {len(filtered)} rows, expected exactly {expected_total} for shards {sorted(shards)}')
filtered.to_csv(out_csv, index=False)
print(f'wrote {len(filtered)} rows to {out_csv}')
" "$FULL_CSV" "$FILTERED_CSV" "$EXPECTED_TOTAL" "${HDF5_NAMES[@]}"

echo
echo "== CODE-15% staging summary =="
printf "%-24s %-45s %14s %8s\n" "component" "path" "count" "size"
for hdf5 in "${HDF5_NAMES[@]}"; do
    p="$DEST_ROOT/$hdf5"
    size=$(du -h "$p" 2>/dev/null | cut -f1)
    printf "%-24s %-45s %14s %8s\n" "$hdf5" "$p" "-" "$size"
done
csv_rows=$(( $(wc -l < "$FILTERED_CSV") - 1 ))
csv_size=$(du -h "$FILTERED_CSV" | cut -f1)
printf "%-24s %-45s %11s rows %8s\n" "exams.csv" "$FILTERED_CSV" "$csv_rows" "$csv_size"
echo "total: $DEST_ROOT ($(du -sh "$DEST_ROOT" | cut -f1))"
echo
echo "Next: ECGCONTAM_DATA=$ECGCONTAM_DATA uv run python scripts/verify_staging.py --dataset code15"
