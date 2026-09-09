"""Post-staging sanity check for every registered ecgcontam dataset.

Run on the cluster AFTER the staging scripts (`stage_challenge2021.sh`,
`stage_code15.sh`, and `stage_sph.sh` for the post-hoc replication corpus)
have finished -- this script never fetches anything itself. For each dataset in `ecgcontam.datasets.registry.DATASETS`
it reports:

  - record count found on disk (cheap: a filesystem/metadata scan, no signal
    decoding);
  - patient count vs. record count (also cheap: for the five datasets with
    `patient_ids_available=False`, every record is its own patient by
    construction -- see `ecgcontam.datasets.challenge.load_challenge`'s
    docstring, Controller Ruling R9 -- so patient_count == record_count with
    no metadata read needed; for ptbxl and code15, real counts come straight
    from each dataset's own metadata file, never by loading a single signal);
  - a LOADER SMOKE TEST: `load_challenge`/`load_code15` over a small
    `--limit` sample, through the EXACT same code path
    `scripts/extract_embeddings.py` uses in production, so a staging bug
    that merely LOOKS complete (right file count, wrong format, misaligned
    exams.csv) is caught here rather than by the real GPU pipeline;
  - per-class label prevalence over that same smoke-test sample. This is
    explicitly SAMPLE-based, not corpus-wide: computing prevalence over every
    record would mean decoding every signal, which is what the real
    extraction pipeline is for, not this checker.

A dataset whose files are missing is reported as an explicit, specific
FAILURE for that dataset -- never silently skipped -- and this process exits
non-zero if any dataset failed, so it is safe to use as a gate before
submitting the real GPU jobs.
"""
import argparse
import sys

import numpy as np
import pandas as pd

from ecgcontam.datasets.challenge import load_challenge
from ecgcontam.datasets.code15 import load_code15
from ecgcontam.datasets.ptbxl_meta import (
    build_ptbxl_patient_id_map,
    parse_challenge_ptbxl_stem,
)
from ecgcontam.datasets.registry import DATASETS, DatasetSpec
from ecgcontam.datasets.sph import load_sph
from ecgcontam.labels import CLASSES

DEFAULT_LIMIT = 8
DEFAULT_FS_OUT = 100    # arbitrary common representation for this smoke test
DEFAULT_SECONDS = 10    # only -- independent of any specific model's native_fs/seconds


class DatasetCheckFailed(Exception):
    """A specific, actionable staging problem with exactly one dataset.

    Every raise site below names the missing file/directory and which
    staging script is supposed to have produced it -- never a bare/generic
    message -- so this is diagnosable from the printed report alone.
    """


def _inventory_challenge(spec: DatasetSpec) -> int:
    if not spec.root.exists():
        raise DatasetCheckFailed(
            f"root {spec.root} does not exist -- "
            f"scripts/slurm/stage_challenge2021.sh has not been run, or "
            f"failed, for dataset {spec.name!r}"
        )
    n = sum(1 for _ in spec.root.rglob("*.hea"))
    if n == 0:
        raise DatasetCheckFailed(
            f"root {spec.root} exists but contains no .hea files -- "
            f"staging is incomplete for dataset {spec.name!r}; rerun "
            f"scripts/slurm/stage_challenge2021.sh"
        )
    return n


def _inventory_code15(spec: DatasetSpec) -> tuple[int, pd.DataFrame]:
    csv_path = spec.root / "exams.csv"
    if not csv_path.exists():
        raise DatasetCheckFailed(
            f"{csv_path} does not exist -- scripts/slurm/stage_code15.sh "
            f"has not been run, or failed"
        )
    exams = pd.read_csv(csv_path)
    if len(exams) == 0:
        raise DatasetCheckFailed(f"{csv_path} exists but has 0 rows")
    return len(exams), exams


def _patient_counts_challenge(spec: DatasetSpec,
                              stems: list[str]) -> tuple[int, dict[int, str] | None]:
    """Returns (patient_count, patient_id_map_or_None). Cheap: filesystem
    record stems plus, for ptbxl, the native metadata CSV -- never loads a
    single signal.

    Mapping (Controller Ruling R25): each stem is parsed via
    `parse_challenge_ptbxl_stem` into PTB-XL's native `ecg_id` (the Challenge
    redistribution's `HR#####` naming, NOT any transformation of PTB-XL's own
    `filename_hr`/`filename_lr`), then looked up by ecg_id in `pid_map`. A
    malformed stem raises immediately -- same as `load_challenge` -- rather
    than being silently excluded from this inventory count.
    """
    if not spec.patient_ids_available:
        return len(stems), None   # every record is its own patient (see docstring above)
    csv_path = spec.root / "ptbxl_database.csv"
    if not csv_path.exists():
        raise DatasetCheckFailed(
            f"{spec.name!r} has patient_ids_available=True but "
            f"{csv_path} is missing. This is PTB-XL's NATIVE metadata "
            f"(patient_id + ecg_id columns) -- it does NOT ship with "
            f"the Challenge redistribution and is required to map records "
            f"to real patient ids (Controller Ruling R9). "
            f"scripts/slurm/stage_challenge2021.sh copies it in from "
            f"$PTBXL_NATIVE_CSV; rerun that script, or copy the file "
            f"manually if PTBXL_NATIVE_CSV is unset/wrong on this cluster."
        )
    pid_map = build_ptbxl_patient_id_map(csv_path)
    ecg_ids = [parse_challenge_ptbxl_stem(s) for s in stems]
    known = [e for e in ecg_ids if e in pid_map]
    missing = len(ecg_ids) - len(known)
    if missing:
        print(f"    warning: {missing}/{len(stems)} staged records have no "
              f"entry in {csv_path.name} (ecg_id not found)")
    return len({pid_map[e] for e in known}), pid_map


def _label_prevalence(labels: np.ndarray) -> dict[str, float]:
    if labels.shape[0] == 0:
        return {c: float("nan") for c in CLASSES}
    return {c: float(labels[:, i].mean()) for i, c in enumerate(CLASSES)}


def check_dataset(name: str, spec: DatasetSpec, limit: int,
                  fs_out: int = DEFAULT_FS_OUT, seconds: int = DEFAULT_SECONDS) -> dict:
    """Full check for one dataset. Returns a report dict on success; raises
    DatasetCheckFailed for a specific, actionable problem."""
    report: dict = {"name": name, "root": str(spec.root)}

    if name == "code15":
        n_records, _exams = _inventory_code15(spec)
        report["record_count"] = n_records
        report["record_count_source"] = "exams.csv rows"
        report["patient_count"] = int(_exams["patient_id"].nunique())
        report["patient_count_source"] = "exams.csv patient_id (full staged corpus)"
        batch = load_code15(spec, fs_out=fs_out, seconds=seconds, limit=limit)
    elif name == "sph":
        meta_path = spec.root / "metadata.csv"
        if not meta_path.exists():
            raise DatasetCheckFailed(
                f"{meta_path} does not exist -- scripts/slurm/stage_sph.sh "
                f"has not been run, or ECGCONTAM_DATA points at the wrong "
                f"root")
        meta = pd.read_csv(meta_path)
        n_records = len(meta)
        n_files = sum(1 for _ in (spec.root / "records").glob("*.h5")) \
            if (spec.root / "records").is_dir() else 0
        if n_files != n_records:
            raise DatasetCheckFailed(
                f"metadata.csv lists {n_records} record(s) but records/ "
                f"holds {n_files} .h5 file(s) -- scripts/slurm/stage_sph.sh "
                f"did not finish extracting, or extracted elsewhere")
        report["record_count"] = n_records
        report["record_count_source"] = "metadata.csv rows (== records/*.h5 count)"
        report["patient_count"] = int(meta["Patient_ID"].nunique())
        report["patient_count_source"] = "metadata.csv Patient_ID (full staged corpus)"
        batch = load_sph(spec, fs_out=fs_out, seconds=seconds, limit=limit)
    else:
        n_records = _inventory_challenge(spec)
        report["record_count"] = n_records
        report["record_count_source"] = ".hea files under root (recursive)"
        stems = [p.stem for p in spec.root.rglob("*.hea")]
        n_patients, pid_map = _patient_counts_challenge(spec, stems)
        report["patient_count"] = n_patients
        report["patient_count_source"] = (
            "ptbxl_database.csv patient_id (full staged corpus)"
            if spec.patient_ids_available else
            "== record_count (no real patient ids for this source, "
            "Controller Ruling R9)"
        )
        batch = load_challenge(spec, fs_out=fs_out, seconds=seconds, limit=limit,
                               patient_id_map=pid_map)

    report["sample_size"] = int(batch.signals.shape[0])
    if limit > 0 and report["sample_size"] == 0:
        raise DatasetCheckFailed(
            f"loader returned 0 records for a --limit={limit} smoke test "
            f"despite {n_records} record(s) reported on disk -- the staged "
            f"files themselves are broken, not just miscounted"
        )
    report["signal_shape"] = tuple(batch.signals.shape[1:])
    report["sample_patient_count"] = len(set(batch.patient_ids))
    report["label_prevalence_sample"] = _label_prevalence(batch.labels)
    return report


def _print_report(report: dict, limit: int) -> None:
    print(f"  records on disk  : {report['record_count']} "
          f"({report['record_count_source']})")
    print(f"  patients         : {report['patient_count']} "
          f"({report['patient_count_source']})")
    print(f"  loader smoke test: loaded {report['sample_size']}/{limit} "
          f"requested, signal shape {report['signal_shape']}, "
          f"{report['sample_patient_count']} distinct patient id(s) in sample")
    prevalence = ", ".join(f"{c}={p:.3f}" for c, p in report["label_prevalence_sample"].items())
    print(f"  label prevalence (sample of {report['sample_size']}): {prevalence}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=DEFAULT_LIMIT,
                    help="records to actually load per dataset for the "
                         "loader smoke test (default: %(default)s)")
    ap.add_argument("--fs-out", type=int, default=DEFAULT_FS_OUT)
    ap.add_argument("--seconds", type=int, default=DEFAULT_SECONDS)
    ap.add_argument("--dataset", action="append", dest="datasets",
                    help="check only this dataset (repeatable); default: "
                         "every registered dataset")
    args = ap.parse_args()

    names = args.datasets or sorted(DATASETS)
    unknown = sorted(set(names) - set(DATASETS))
    if unknown:
        sys.exit(f"error: unknown dataset(s) {unknown}; known: {sorted(DATASETS)}")

    ok, failures = [], []
    for name in names:
        # DATASETS[name] itself can raise (Controller Ruling R24: it reads
        # ECGCONTAM_DATA at access time and raises RuntimeError if unset) --
        # resolve it INSIDE the loop's error handling, not before, so a
        # missing env var is reported as a specific per-dataset failure for
        # all seven datasets, not an uncaught crash on the first one.
        try:
            spec = DATASETS[name]
        except Exception as e:   # noqa: BLE001 -- see the catch-all below; same reasoning
            print(f"== {name} ==")
            msg = f"cannot resolve dataset root: {type(e).__name__}: {e}"
            print(f"  FAIL: {msg}")
            failures.append((name, msg))
            print()
            continue
        print(f"== {name} ({spec.root}) ==")
        try:
            report = check_dataset(name, spec, args.limit, args.fs_out, args.seconds)
        except DatasetCheckFailed as e:
            print(f"  FAIL: {e}")
            failures.append((name, str(e)))
        except Exception as e:   # noqa: BLE001 -- intentional top-level catch-all so
            # one dataset's loader crashing (any exception type -- h5py, wfdb, pandas,
            # and this project's loaders all raise different types) doesn't abort
            # checking the other six; still surfaced specifically, never swallowed.
            msg = f"unexpected error from the loader: {type(e).__name__}: {e}"
            print(f"  FAIL: {msg}")
            failures.append((name, msg))
        else:
            ok.append(name)
            _print_report(report, args.limit)
        print()

    print("=" * 72)
    print(f"summary: {len(ok)}/{len(names)} datasets OK")
    if ok:
        print(f"  OK: {', '.join(ok)}")
    for name, msg in failures:
        print(f"  FAILED: {name}: {msg}")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
