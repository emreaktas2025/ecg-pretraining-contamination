"""Standalone verifier for the FULL upstream CODE-15% exams.csv download
(all 345,779 rows, before it is filtered down to the staged shards).

Confirms: every column the pipeline needs is present, the row count is
EXACTLY the expected total, and every shard this run is staging has at
least one referencing row. Exits 0 on success; raises/exits non-zero with a
specific message otherwise.

Controller review Finding 1: the previous gate around this download was
`[ ! -s "$FULL_CSV" ]`, which is true only while the file is EMPTY -- a
preemption-truncated download (header intact, body cut short: non-empty,
passes a header-prefix grep) was accepted forever, and `wget -c` was never
re-invoked to complete it. This script is the real check that must pass
before scripts/slurm/lib_code15.sh's `verify_and_mark_exams_csv` is allowed
to write the completion marker that gates re-fetching -- pulled out into its
own callable unit (mirroring verify_code15_shard.py) so a test can drive it
directly against a truncated fixture rather than only reading the shell
script's text.
"""
import sys

import pandas as pd

REQUIRED_COLUMNS = {"exam_id", "age", "is_male", "patient_id", "trace_file",
                    "1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"}


def verify_exams_csv(csv_path: str, expected_total: int, required_shards: list[str]) -> int:
    """Raises ValueError for any problem; returns the verified row count iff
    `csv_path` has every required column, exactly `expected_total` rows, and
    at least one row for every shard in `required_shards`."""
    df = pd.read_csv(csv_path)

    missing_cols = REQUIRED_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"{csv_path} is missing expected column(s) {sorted(missing_cols)} "
            f"-- download is corrupt or incomplete"
        )
    if len(df) != expected_total:
        raise ValueError(
            f"{csv_path} has {len(df)} rows, expected exactly {expected_total} "
            f"-- download is truncated or corrupt"
        )
    present = set(df["trace_file"].unique())
    missing_shards = [s for s in required_shards if s not in present]
    if missing_shards:
        raise ValueError(
            f"{csv_path} has no rows for shard(s) {missing_shards} -- "
            f"unexpected upstream layout, or a corrupt/truncated download"
        )
    return len(df)


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(f"usage: {sys.argv[0]} CSV_PATH EXPECTED_TOTAL [SHARD_FILENAME ...]")
    csv_path, expected_arg = sys.argv[1], sys.argv[2]
    required_shards = sys.argv[3:]
    try:
        expected_total = int(expected_arg)
    except ValueError:
        sys.exit(f"error: expected total {expected_arg!r} is not an integer")
    try:
        n = verify_exams_csv(csv_path, expected_total, required_shards)
    except (OSError, ValueError, KeyError) as e:
        sys.exit(f"error: {e}")
    print(f"OK: {csv_path} verified ({n} rows, {len(required_shards)} staged shard(s) covered)")


if __name__ == "__main__":
    main()
