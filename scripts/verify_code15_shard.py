"""Standalone verifier for one extracted CODE-15% shard.

Confirms the file opens with h5py, has both expected datasets, that its
`exam_id` and `tracings` datasets agree in length, that `exam_id` has no
duplicates, and that every `exam_id` `exams.csv` references for this shard
is actually present in the shard's `exam_id` dataset. Exits 0 on success,
exits non-zero with a specific message on stderr otherwise (missing file, a
file that isn't valid HDF5, missing datasets, mismatched dataset lengths,
duplicate exam ids, or a CSV-referenced exam id missing from the shard).

Originally this required the shard's `exam_id` count to EQUAL the number of
`exams.csv` rows referencing it. That invariant is WRONG: live staging (job
1778038) showed `exams_part0.hdf5` genuinely ships 20,001 exam_id entries
against exams.csv's 20,000 referencing rows for that shard -- every CSV
exam_id is present in the HDF5 (0 missing), but the HDF5 carries one extra
exam_id (measured directly on the cluster) that exams.csv simply never
references. Under strict equality every one of the six staged shards fails
this check and staging can never complete.

`load_code15` (src/ecgcontam/datasets/code15.py) builds its batch by
iterating exams.csv rows and looking each exam_id up inside the shard's
`exam_id` dataset -- an HDF5 entry the CSV never mentions is simply never
read, so it is harmless. What actually protects the pipeline is:
  1. every CSV-referenced exam_id for this shard IS present in the HDF5
     (a miss makes `load_code15` raise `KeyError` mid-run);
  2. the HDF5 opens, has both `exam_id` and `tracings`, and they agree in
     length (a mismatch means one or the other is corrupt/truncated);
  3. `exam_id` has no duplicates within the shard (`load_code15` builds a
     `{exam_id: row_index}` lookup -- a duplicate silently collapses to
     whichever index the dict keeps, returning the wrong tracing for that
     exam_id with no error).
Extra HDF5 entries the CSV doesn't reference are reported as an
informational count, not an error.

This used to be an inline `uv run python -c "..."` heredoc inside
scripts/slurm/stage_code15.sh. It is pulled out into its own script, called
by `verify_and_mark_shard` in scripts/slurm/lib_code15.sh, specifically so
this check is one real, importable/callable unit that a test can drive
directly against a deliberately corrupt fixture -- rather than a string
embedded in a shell script, which a reviewer showed survives being silently
disabled (`... || true`) without any existing test noticing (Controller
review Finding 2, staging-report.md).
"""
import sys

import h5py
import numpy as np
import pandas as pd


def verify_shard(path: str, csv_path: str, shard_name: str) -> tuple[int, int]:
    """Raises ValueError for any problem; returns `(n_hdf5_exams, n_extra)`
    iff the shard at `path` opens, has agreeing exam_id/tracings lengths, has
    no duplicate exam_id values, and every exam_id `csv_path` references for
    `shard_name` (its `trace_file` column) is present in the shard.
    `n_extra` counts HDF5 exam_id entries `csv_path` does not reference --
    informational only, never a failure."""
    with h5py.File(path, "r") as fh:
        if "exam_id" not in fh or "tracings" not in fh:
            raise ValueError(f"{path} is missing exam_id/tracings datasets")
        exam_ids = np.asarray(fh["exam_id"])
        n_exam_ids = exam_ids.shape[0]
        n_tracings = fh["tracings"].shape[0]
        if n_exam_ids != n_tracings:
            raise ValueError(
                f"{path} has {n_exam_ids} exam_id entries but {n_tracings} "
                f"tracings -- lengths must agree"
            )
        hdf5_ids = [int(v) for v in exam_ids]

    seen: set[int] = set()
    dupes: set[int] = set()
    for v in hdf5_ids:
        (dupes if v in seen else seen).add(v)
    if dupes:
        raise ValueError(
            f"{path} has duplicate exam_id value(s): {sorted(dupes)} -- "
            f"this makes exam_id->row lookup ambiguous"
        )
    hdf5_id_set = set(hdf5_ids)

    exams = pd.read_csv(csv_path)
    referenced_ids = {int(v) for v in exams.loc[exams["trace_file"] == shard_name, "exam_id"]}

    missing = sorted(referenced_ids - hdf5_id_set)
    if missing:
        shown = missing[:10]
        suffix = "..." if len(missing) > 10 else ""
        raise ValueError(
            f"{path} is missing {len(missing)} exam_id(s) that {csv_path} "
            f"references for shard {shard_name!r}: {shown}{suffix}"
        )

    n_extra = len(hdf5_id_set - referenced_ids)
    return len(hdf5_id_set), n_extra


def main() -> None:
    if len(sys.argv) != 4:
        sys.exit(f"usage: {sys.argv[0]} HDF5_PATH CSV_PATH SHARD_FILENAME")
    path, csv_path, shard_name = sys.argv[1], sys.argv[2], sys.argv[3]
    try:
        n_hdf5, n_extra = verify_shard(path, csv_path, shard_name)
    except (OSError, ValueError, KeyError) as e:
        sys.exit(f"error: {e}")
    extra_note = (f"; {n_extra} HDF5 exam(s) not referenced by exams.csv "
                  f"(harmless, never read)") if n_extra else ""
    print(f"OK: {path} verified ({n_hdf5} exams in HDF5{extra_note})")


if __name__ == "__main__":
    main()
