"""Shard manifest for CODE-15% staging (Controller Ruling R23).

CODE-15% (Zenodo record 4916206) ships as 18 shards, `exams_part0.hdf5` ..
`exams_part17.hdf5`, each paired with a same-named `.zip` on Zenodo. Every
shard holds exactly 20,000 exams except the last, part17, which holds the
5,779-exam remainder (345,779 exams total across all 18 -- measured directly
by downloading and analysing exams.csv; see the staging report).

R23: stage only a PARAMETERIZED PREFIX of shards (documented default: 6, ~120k
exams, ~16 GB) rather than all 18 (46.3 GB). Shards are effectively random
draws -- the measured spread in per-shard class prevalence is only
0.37-0.93 pp -- so any prefix is as representative as any other subset, and
120k exams is comparable in size to the ~88k records across this study's six
in-corpus Challenge datasets, so neither arm of the primary estimand
dominates the other by sample size alone.

This module is the SINGLE SOURCE OF TRUTH for which shards get staged and how
many exams each one is expected to hold, so `stage_code15.sh` and
`verify_staging.py` cannot silently disagree with each other -- and so the
shard-count parameter and its default are pinned by a test
(`tests/test_code15_shards.py`) independent of any shell-script text
assertion.
"""
import argparse
import json

TOTAL_SHARDS = 18                  # exams_part0.hdf5 .. exams_part17.hdf5
LAST_SHARD_INDEX = TOTAL_SHARDS - 1
FULL_SHARD_EXAM_COUNT = 20_000
LAST_SHARD_EXAM_COUNT = 5_779
FULL_CORPUS_EXAM_COUNT = FULL_SHARD_EXAM_COUNT * LAST_SHARD_INDEX + LAST_SHARD_EXAM_COUNT
DEFAULT_N_SHARDS = 6               # Controller Ruling R23's documented default


def shard_filename(index: int) -> str:
    return f"exams_part{index}.hdf5"


def zip_filename(index: int) -> str:
    return f"exams_part{index}.zip"


def expected_exam_count(index: int) -> int:
    """Exams in shard `index`. 20,000 for every shard except the last
    (part17), which holds the 5,779-exam remainder."""
    if index < 0 or index >= TOTAL_SHARDS:
        raise ValueError(f"shard index {index} out of range 0..{LAST_SHARD_INDEX}")
    return LAST_SHARD_EXAM_COUNT if index == LAST_SHARD_INDEX else FULL_SHARD_EXAM_COUNT


def shard_indices(n_shards: int) -> list[int]:
    """The first `n_shards` shard indices, i.e. `range(n_shards)` -- a PREFIX
    of the 18 shards, per R23. Raises for anything outside 1..18."""
    if not (1 <= n_shards <= TOTAL_SHARDS):
        raise ValueError(
            f"n_shards must be between 1 and {TOTAL_SHARDS} (CODE-15% has "
            f"{TOTAL_SHARDS} shards, exams_part0.hdf5..exams_part{LAST_SHARD_INDEX}.hdf5); "
            f"got {n_shards}"
        )
    return list(range(n_shards))


def expected_total_exams(n_shards: int) -> int:
    """Exact expected row count of exams.csv once filtered down to the
    staged shards -- used to detect a short/corrupt exams.csv download."""
    return sum(expected_exam_count(i) for i in shard_indices(n_shards))


def manifest(n_shards: int) -> list[dict]:
    return [
        {"index": i, "hdf5": shard_filename(i), "zip": zip_filename(i),
         "expected_exams": expected_exam_count(i)}
        for i in shard_indices(n_shards)
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-shards", type=int, default=DEFAULT_N_SHARDS,
                    help="number of shards to include, as a prefix of "
                         "0..17 (default: %(default)s, per Controller "
                         "Ruling R23)")
    ap.add_argument("--total-only", action="store_true",
                    help="print only the expected total exam count for "
                         "--n-shards and exit")
    ap.add_argument("--full-total-only", action="store_true",
                    help="print only FULL_CORPUS_EXAM_COUNT (345,779 -- the "
                         "row count of the FULL upstream exams.csv, all 18 "
                         "shards, regardless of --n-shards) and exit. Used "
                         "to verify the full upstream download before it is "
                         "filtered down to the staged shards.")
    ap.add_argument("--json", action="store_true",
                    help="print the manifest as JSON instead of TSV rows "
                         "(index, hdf5 filename, zip filename, expected "
                         "exam count)")
    args = ap.parse_args()

    if args.full_total_only:
        print(FULL_CORPUS_EXAM_COUNT)
        return

    if args.total_only:
        print(expected_total_exams(args.n_shards))
        return

    rows = manifest(args.n_shards)
    if args.json:
        print(json.dumps(rows))
        return
    for row in rows:
        print(f"{row['index']}\t{row['hdf5']}\t{row['zip']}\t{row['expected_exams']}")


if __name__ == "__main__":
    main()
