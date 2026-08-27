"""Standalone verifier for one extracted CODE-15% shard.

Confirms the file opens with h5py, has both expected datasets, and its
`exam_id` dataset has EXACTLY the expected length. Exits 0 on success, exits
non-zero with a specific message on stderr otherwise (missing file, a file
that isn't valid HDF5, missing datasets, or a wrong exam count).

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


def verify_shard(path: str, expected: int) -> None:
    """Raises ValueError for any problem; returns normally iff the shard at
    `path` opens and has exactly `expected` exams."""
    with h5py.File(path, "r") as fh:
        if "exam_id" not in fh or "tracings" not in fh:
            raise ValueError(f"{path} is missing exam_id/tracings datasets")
        n = fh["exam_id"].shape[0]
        if n != expected:
            raise ValueError(f"{path} has {n} exams, expected exactly {expected}")


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(f"usage: {sys.argv[0]} HDF5_PATH EXPECTED_EXAM_COUNT")
    path, expected_arg = sys.argv[1], sys.argv[2]
    try:
        expected = int(expected_arg)
    except ValueError:
        sys.exit(f"error: expected exam count {expected_arg!r} is not an integer")
    try:
        verify_shard(path, expected)
    except (OSError, ValueError) as e:
        sys.exit(f"error: {e}")
    print(f"OK: {path} verified ({expected} exams)")


if __name__ == "__main__":
    main()
