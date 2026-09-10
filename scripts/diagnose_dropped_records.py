"""Which records each encoder drops, and why the sets differ.

WHY THIS EXISTS. The paper's data-handling paragraph says "nineteen records
(three in Georgia, sixteen in Ningbo; 0.02% of the in-corpus total) were
dropped". That number is ECG-FM's. It is not the study's: ST-MEM drops 83
(four in Georgia, seventy-nine in Ningbo), 4.4x as many, from the same raw
files. Reporting one encoder's figure as though it were global understates
the drop by a factor of four and hides an asymmetry that belongs in the
limitations.

THE MECHANISM, read off three lines of preprocess.py:

    sig = reorder_leads(...)
    sig = resample_signal(sig, fs_in, fs_out)
    return center_crop(sig, fs_out * seconds)

The centre crop is the LAST step, so it happens after resampling and the
window is what decides whether a corrupted region survives into the prepared
signal. On a 10-second Challenge record at 500 Hz:

    ecg_fm      500 Hz x 5 s  -> centre 2500 of 5000 -> raw [1250, 3750)
    hubert_ecg  100 Hz x 5 s  -> the same 5 seconds  -> raw [1250, 3750)
    st_mem      250 Hz x 9 s  -> centre 2250 of 2500 -> raw [ 250, 4750)

So a record whose only non-finite samples sit in the first 2.5 s or the last
2.5 s is dropped by ST-MEM and kept by the other two, and the drop sets are
nested rather than equal. That the two 5-second models drop byte-identical
sets while the 9-second model drops more is the prediction; this script
checks it against what was actually extracted.

WHY IT IS CHECKED AND NOT ASSERTED. An earlier version of this hypothesis was
reported as tested and rejected. It had not been tested: the scan walked the
first 4,000 record ids in sorted order and every affected id is JS10765 or
later, so it examined none of them. The result was vacuous, not negative. This
script therefore states its prediction, measures, and compares -- and its exit
status depends on the comparison, so a scan that reaches nothing fails instead
of passing quietly.

TWO PASSES, AND THE SECOND ONE IS THE AUTHORITY. The first run of this script
predicted drops from the crop window alone and got ecg_fm and hubert_ecg exactly
right on both affected datasets (16/16 in Ningbo, 3/3 in Georgia) while missing
three of ST-MEM's 79 in Ningbo. A hand-written model of a pipeline is a second
implementation of it, and the second implementation was wrong: prepare()
RESAMPLES before cropping, resample_signal is a no-op only when
fs_in == fs_out, and ecg_fm is the one encoder for which that holds. So the
authority here is prepare() ITSELF, called on each affected record at each
encoder's spec. That is exact by construction and costs nothing -- 103 records
across all six Challenge sources, not 87,606.

The crop-window prediction is still computed and still reported, but as an
EXPLANATION checked against the exact result rather than as the result. Where
the two disagree is where resampling moves the boundary, and the disagreeing
record ids are named.

THE OTHER THING THE FIRST RUN GOT WRONG. It compared its predicted drops against
`n_records - observed_kept` and attributed the whole difference to non-finite
signals. PTB-XL drops 38 records for an unrelated reason -- they have no entry
in canonical PTB-XL metadata, so `_drop_unmappable_ptbxl_records` removes them
before any signal is looked at -- and the script reported that as a failure of
the crop-window account. Two mechanisms, counted separately now.

WHAT IT DOES NOT DO. It reads raw WFDB signals and reports where the
non-finite samples are. It fits nothing, loads no model, and writes no number
that enters an estimand.
"""
from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys

import numpy as np
import wfdb

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from ecgcontam.datasets.registry import DATASETS  # noqa: E402
from ecgcontam.models.registry import MODELS  # noqa: E402
from ecgcontam.paths import embeddings_root, results_root  # noqa: E402
from ecgcontam.datasets.challenge import (  # noqa: E402
    _drop_unmappable_ptbxl_records)
from ecgcontam.datasets.ptbxl_meta import (  # noqa: E402
    build_ptbxl_patient_id_map)
from ecgcontam.preprocess import prepare  # noqa: E402
from ecgcontam.serialize import write_json  # noqa: E402

logger = logging.getLogger("dropped")


def crop_window(n_raw: int, fs_in: int, fs_out: int, seconds: int
                ) -> tuple[int, int]:
    """The raw-sample half-open interval that survives into the prepared signal.

    ``prepare`` resamples the whole record and then centre-crops, so the
    surviving region in RAW coordinates is the centre ``seconds`` of the
    record, independent of ``fs_out``. Expressed in raw samples so windows
    from encoders at different rates are directly comparable.

    ``center_crop`` pads rather than crops when the record is shorter than the
    requested window; the whole record survives and the window is the record.
    """
    want = int(round(seconds * fs_in))
    if want >= n_raw:
        return 0, n_raw
    start = (n_raw - want) // 2
    return start, start + want


def scan(dataset: str, windows: dict[str, tuple[int, int]] | None = None,
         limit: int | None = None) -> dict:
    spec = DATASETS[dataset]
    paths = sorted(spec.root.rglob("*.hea"))
    if limit is not None:
        paths = paths[:limit]
    logger.info("%s: scanning %d record(s)", dataset, len(paths))

    affected = {}
    for i, path in enumerate(paths):
        if i and i % 5000 == 0:
            logger.info("%s: %d/%d", dataset, i, len(paths))
        rec = wfdb.rdrecord(str(path.with_suffix("")))
        sig = np.asarray(rec.p_signal, dtype=np.float64)   # (n_samples, n_leads)
        bad = ~np.isfinite(sig)
        if not bad.any():
            continue
        rows = np.flatnonzero(bad.any(axis=1))
        affected[path.stem] = {
            "path": str(path),
            "n_raw": int(sig.shape[0]),
            "fs": int(rec.fs),
            "n_bad_samples": int(bad.any(axis=1).sum()),
            "leads_affected": sorted(int(c) for c in
                                     np.flatnonzero(bad.any(axis=0))),
            "first_bad": int(rows.min()),
            "last_bad": int(rows.max()),
            # The exact indices, not just their bounds. A corrupted region that
            # STRADDLES a window boundary without placing a bad sample inside it
            # is a false positive for a bounds test, and the first run of this
            # script reported 29 such records as unresolvable.
            "bad_rows": [int(r) for r in rows],
        }
    logger.info("%s: %d record(s) carry a non-finite raw sample",
                dataset, len(affected))
    return {"n_records": len(paths), "affected": affected}


def exact_drops(affected: dict, models: list[str]) -> dict[str, list[str]]:
    """Which records each encoder ACTUALLY drops, by running the real pipeline.

    ``prepare`` reorders leads, resamples and then centre-crops, and
    ``drop_non_finite_records`` drops a record iff the result is not entirely
    finite. Calling it here rather than reimplementing its geometry is the
    whole point: the reimplementation was wrong for the two encoders that
    resample, and a diagnostic that is a second implementation of the thing it
    checks can only ever agree or disagree, never adjudicate.
    """
    out = {m: [] for m in models}
    for rid, info in sorted(affected.items()):
        rec = wfdb.rdrecord(info["path"].removesuffix(".hea"))
        raw = rec.p_signal.T
        leads = list(rec.sig_name)
        for model in models:
            spec = MODELS[model]
            prepared = prepare(raw, fs_in=int(rec.fs), leads_in=leads,
                               fs_out=spec.native_fs, seconds=spec.seconds)
            if not np.isfinite(prepared).all():
                out[model].append(rid)
    return out


def predict_drops(affected: dict, seconds_by_model: dict[str, int]
                  ) -> dict[str, list[str]]:
    """Which records each encoder's window should drop.

    A record is dropped iff its crop window contains a non-finite raw sample.
    ``first_bad``/``last_bad`` bound the corrupted region, and the test uses
    the bound rather than the exact set: an interval that straddles the window
    without any bad sample inside it would be a false positive here. That is
    reported as an ambiguity rather than silently resolved -- see main().
    """
    out = {m: [] for m in seconds_by_model}
    for rid, info in sorted(affected.items()):
        rows = np.asarray(info["bad_rows"])
        for model, seconds in seconds_by_model.items():
            lo, hi = crop_window(info["n_raw"], info["fs"], info["fs"], seconds)
            if ((rows >= lo) & (rows < hi)).any():
                out[model].append(rid)
    return out



def metadata_drops(dataset: str) -> int:
    """Records the loader removes BEFORE any signal is inspected.

    PTB-XL is the one Challenge source with real patient identifiers, and the
    redistribution ships 21,837 records against the canonical release's 21,799.
    A record whose ecg_id has no canonical entry is dropped rather than given a
    synthetic patient id, because a synthetic id would reintroduce the
    patient-level leak the map exists to prevent. That has nothing to do with
    non-finite samples, and counting the two together is what made the first
    run of this script report a 38-record "mismatch" in a dataset with zero
    corrupted records.
    """
    spec = DATASETS[dataset]
    if not spec.patient_ids_available:
        return 0
    paths = sorted(spec.root.rglob("*.hea"))
    pid_map = build_ptbxl_patient_id_map(spec.root / "ptbxl_database.csv")
    return len(paths) - len(_drop_unmappable_ptbxl_records(paths, pid_map, dataset))


def observed_kept(model: str, dataset: str) -> int | None:
    p = embeddings_root() / model / dataset / "labels.npy"
    if not p.exists():
        return None
    return int(np.load(p, mmap_mode="r").shape[0])


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+",
                    default=["ptbxl", "cpsc", "cpsc_extra", "chapman",
                             "ningbo", "georgia"],
                    help="Challenge datasets to scan. All six by default: "
                         "'the other four are clean' is a claim the paper makes "
                         "implicitly by not mentioning them, and one pass over "
                         "data already on disk is cheaper than making it on "
                         "faith.")
    ap.add_argument("--models", nargs="+",
                    default=["ecg_fm", "hubert_ecg", "st_mem"])
    ap.add_argument("--limit", type=int, default=None,
                    help="truncate by sorted record stem. FOR SMOKE TESTS "
                         "ONLY: every affected Ningbo record is JS10765 or "
                         "later, so a small limit scans none of them and the "
                         "comparison below passes vacuously.")
    ap.add_argument("--scan-cache", default=None,
                    help="where the raw non-finite scan is cached (default: "
                         "<results>/e4/nonfinite_scan.json). The scan reads "
                         "87,606 WFDB records and takes ~30 minutes; every "
                         "question after it touches only the ~100 affected "
                         "ones, so it is paid once. Delete the file to redo "
                         "it. Ignored when --limit is given, since a truncated "
                         "scan must never be cached as though it were "
                         "complete.")
    ap.add_argument("--out", default="dropped_records.json")
    args = ap.parse_args()

    seconds = {m: MODELS[m].seconds for m in args.models}
    logger.info("crop windows (seconds of the record centre): %s",
                json.dumps(seconds))

    cache = (pathlib.Path(args.scan_cache) if args.scan_cache
             else results_root() / "e4" / "nonfinite_scan.json")
    cached = {}
    if args.limit is None and cache.exists():
        cached = json.loads(cache.read_text())
        logger.info("scan cache: %s", cache)

    report, mismatches, unexplained = {}, [], []
    scanned_any = False
    for ds in args.datasets:
        if ds in cached:
            scanned = cached[ds]
            logger.info("%s: cached (%d record(s) with a non-finite raw sample)",
                        ds, len(scanned["affected"]))
        else:
            scanned = scan(ds, limit=args.limit)
            cached[ds] = scanned
            scanned_any = True

        # THE AUTHORITY: prepare() itself, on the affected records only.
        actual = exact_drops(scanned["affected"], args.models)
        # THE EXPLANATION: the crop window, checked against it.
        predicted = predict_drops(scanned["affected"], seconds)
        meta = metadata_drops(ds)

        per_model = {}
        for model in args.models:
            kept = observed_kept(model, ds)
            entry = {"n_records": scanned["n_records"],
                     "metadata_drops": meta,
                     "non_finite_drops": len(actual[model]),
                     "non_finite_drop_ids": actual[model],
                     "crop_window_predicts": len(predicted[model]),
                     "observed_kept": kept}
            # Two independent mechanisms remove records, and only their SUM is
            # observable from the extracted count.
            if kept is not None:
                entry["observed_drops"] = scanned["n_records"] - kept
                expected = len(actual[model]) + meta
                if entry["observed_drops"] != expected:
                    mismatches.append(
                        f"{model}/{ds}: prepare() drops {len(actual[model])} "
                        f"for non-finite signals and the loader drops {meta} "
                        f"for missing metadata, {expected} together, but "
                        f"extraction kept {kept} of {scanned['n_records']} "
                        f"-- {entry['observed_drops']} dropped")
            # Where the crop-window account and the real pipeline disagree, the
            # difference is resampling: prepare() resamples BEFORE cropping and
            # resample_signal is a no-op only when fs_in == fs_out, which holds
            # for ecg_fm on 500 Hz Challenge data and for no one else.
            only_actual = sorted(set(actual[model]) - set(predicted[model]))
            only_pred = sorted(set(predicted[model]) - set(actual[model]))
            if only_actual or only_pred:
                entry["crop_window_disagrees"] = {
                    "dropped_but_window_says_clean": only_actual,
                    "window_says_dropped_but_kept": only_pred}
                unexplained.append(
                    f"{model}/{ds}: crop window off by "
                    f"+{len(only_actual)}/-{len(only_pred)} "
                    f"(native {MODELS[model].native_fs} Hz, "
                    f"{'no resampling' if MODELS[model].native_fs == 500 else 'resampled'})")
            per_model[model] = entry

        report[ds] = {"n_records": scanned["n_records"],
                      "n_with_non_finite_raw": len(scanned["affected"]),
                      "affected": scanned["affected"],
                      "per_model": per_model}

    if scanned_any and args.limit is None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(cached))
        logger.info("wrote scan cache: %s", cache)

    # Nesting: the two 5-second encoders drop identical sets; the 9-second one
    # a superset. Computed from the ACTUAL drops, not the predicted ones.
    nesting = {}
    for ds in args.datasets:
        sets = {m: set(report[ds]["per_model"][m]["non_finite_drop_ids"])
                for m in args.models}
        nesting[ds] = {
            "identical_pairs": sorted(
                f"{a}=={b}" for i, a in enumerate(args.models)
                for b in args.models[i + 1:] if sets[a] == sets[b]),
            "strict_subsets": sorted(
                f"{a}<{b}" for a in args.models for b in args.models
                if a != b and sets[a] < sets[b])}

    out = results_root() / "e4"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / args.out, {"crop_seconds": seconds,
                                "native_fs": {m: MODELS[m].native_fs
                                              for m in args.models},
                                "datasets": report,
                                "nesting": nesting,
                                "mismatches": mismatches,
                                "crop_window_disagreements": unexplained})
    print(f"wrote {out / args.out}")

    total_raw = 0
    for ds in args.datasets:
        r = report[ds]
        total_raw += r["n_with_non_finite_raw"]
        print(f"\n{ds}: {r['n_with_non_finite_raw']} of {r['n_records']} "
              f"record(s) carry a non-finite raw sample")
        for model in args.models:
            e = r["per_model"][model]
            print(f"  {model:12s} {seconds[model]}s @ {MODELS[model].native_fs:3d} Hz"
                  f" -> dropped {e['non_finite_drops']:3d}"
                  f"  (crop window alone would say {e['crop_window_predicts']:3d})"
                  f"  observed total {e.get('observed_drops', 'n/a')}"
                  f" = {e['non_finite_drops']} + {e['metadata_drops']} metadata")
        print(f"  nesting: {nesting[ds]}")

    if unexplained:
        print("\nWHERE THE CROP-WINDOW EXPLANATION IS INCOMPLETE:")
        for u in unexplained:
            print(f"  {u}")
    if mismatches:
        print("\nMISMATCH -- the two known mechanisms do not account for the "
              "extracted counts:")
        for m in mismatches:
            print(f"  {m}")
        return 1
    if not total_raw:
        print("\nSCAN REACHED NOTHING: no record carried a non-finite raw "
              "sample, so the comparison above proved nothing. This is the "
              "vacuous-scan failure the docstring describes.")
        return 1
    print("\nOK: every extracted drop count is accounted for.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
