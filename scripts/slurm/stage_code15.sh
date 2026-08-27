#!/bin/bash
# Stages CODE-15% (Zenodo record 4916206): `exams.csv` plus a PARAMETERIZED
# PREFIX of shards -- documented default 6 of 18 (~120k of 345,779 exams,
# ~16 GB of 46.3 GB) per Controller Ruling R23. The shard count and the
# exact expected exam count per shard come from scripts/code15_shards.py,
# the single source of truth shared with scripts/verify_staging.py and its
# tests -- do not hardcode shard counts/sizes here independently of it.
#
# Idempotent / resumable (this runs on the `preempt` partition, which can
# kill the job mid-download):
#   - each shard's zip is fetched with `wget -c`, so a killed job resumes
#     the same partial file next run instead of restarting it;
#   - `unzip -t` verifies archive integrity BEFORE extraction ever touches
#     the destination, so a truncated/corrupt zip is caught explicitly
#     rather than silently extracting a partial file;
#   - a per-shard marker (`.staged_exams_partN.hdf5`) is written ONLY after
#     extraction AND an h5py open-and-shape check both succeed, so a run
#     killed mid-extraction leaves NO marker and the next run retries that
#     shard (from wget -c's resume point) rather than looking falsely
#     complete;
#   - exams.csv is filtered down to just the staged shards' rows, and the
#     filtered row count is checked against code15_shards.py's exact
#     expected total, so a short/corrupt exams.csv download is caught
#     rather than silently accepted.
set -euo pipefail
cd "$(dirname "$0")/../.."   # repo root, so `uv run` / scripts/ paths resolve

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

# Matches ecgcontam.datasets.registry.SCRATCH / "code15" EXACTLY -- this is
# where load_code15's callers expect exams.csv and every exams_partN.hdf5.
DEST_ROOT="${CODE15_ROOT:-$SCRATCH_ROOT/code15}"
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

ZENODO_BASE="https://zenodo.org/records/4916206/files"

echo "== CODE-15% staging: $N_SHARDS/18 shards -> $DEST_ROOT =="

# --- exams.csv: full 345,779-row upstream file, filtered down below --------
FULL_CSV="$DOWNLOADS_DIR/exams_full.csv"
if [ ! -s "$FULL_CSV" ] || [ "$FORCE" = "1" ]; then
    echo "[exams.csv] downloading full upstream file (35.5 MB)..."
    wget -c -O "$FULL_CSV" "$ZENODO_BASE/exams.csv?download=1"
fi
if ! head -n1 "$FULL_CSV" | grep -q "^exam_id,age,is_male,"; then
    echo "error: $FULL_CSV does not start with the expected exams.csv" \
         "header (exam_id,age,is_male,...) -- download is corrupt or" \
         "incomplete; delete it and rerun (wget -c will re-fetch)" >&2
    exit 1
fi

# --- shard manifest, from the single source of truth ------------------------
MANIFEST_FILE=$(mktemp)
uv run python scripts/code15_shards.py --n-shards "$N_SHARDS" > "$MANIFEST_FILE"
EXPECTED_TOTAL=$(uv run python scripts/code15_shards.py --n-shards "$N_SHARDS" --total-only)

HDF5_NAMES=()
while IFS=$'\t' read -r idx hdf5 zip expected; do
    HDF5_NAMES+=("$hdf5")
    marker="$DEST_ROOT/.staged_${hdf5}"
    hdf5_path="$DEST_ROOT/$hdf5"

    if [ -f "$marker" ] && [ -f "$hdf5_path" ] && [ "$FORCE" != "1" ]; then
        echo "[$hdf5] marker present, skipping fetch (set FORCE_RESTAGE=1 to redo)"
        continue
    fi

    zip_path="$DOWNLOADS_DIR/$zip"
    echo "[$hdf5] fetching $zip (~2.67 GB)..."
    wget -c -O "$zip_path" "$ZENODO_BASE/$zip?download=1"

    echo "[$hdf5] testing archive integrity..."
    if ! unzip -tq "$zip_path"; then
        echo "error: $zip_path failed 'unzip -t' (truncated/corrupt) --" \
             "rerun this script, wget -c will resume the download" >&2
        exit 1
    fi

    echo "[$hdf5] extracting flat into $DEST_ROOT ..."
    unzip -oj "$zip_path" -d "$DEST_ROOT" >/dev/null

    if [ ! -f "$hdf5_path" ]; then
        echo "error: expected $hdf5_path after extracting $zip_path, but" \
             "it is not there -- the zip's member name does not match" \
             "scripts/code15_shards.py's expectation" >&2
        exit 1
    fi

    echo "[$hdf5] verifying the extracted file opens and has the expected shape..."
    uv run python -c "
import sys
import h5py
path, expected = sys.argv[1], int(sys.argv[2])
with h5py.File(path, 'r') as fh:
    if 'exam_id' not in fh or 'tracings' not in fh:
        sys.exit(f'error: {path} is missing exam_id/tracings datasets')
    n = fh['exam_id'].shape[0]
    if n != expected:
        sys.exit(f'error: {path} has {n} exams, expected exactly {expected}')
" "$hdf5_path" "$expected"

    touch "$marker"
    if [ "$KEEP_ZIPS" != "1" ]; then
        rm -f "$zip_path"
    fi
    echo "[$hdf5] OK ($expected exams)"
done < "$MANIFEST_FILE"
rm -f "$MANIFEST_FILE"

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
echo "Next: uv run python scripts/verify_staging.py --dataset code15"
