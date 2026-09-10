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
            "n_raw": int(sig.shape[0]),
            "fs": int(rec.fs),
            "n_bad_samples": int(bad.any(axis=1).sum()),
            "leads_affected": sorted(int(c) for c in
                                     np.flatnonzero(bad.any(axis=0))),
            "first_bad": int(rows.min()),
            "last_bad": int(rows.max()),
        }
    logger.info("%s: %d record(s) carry a non-finite raw sample",
                dataset, len(affected))
    return {"n_records": len(paths), "affected": affected}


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
        for model, seconds in seconds_by_model.items():
            lo, hi = crop_window(info["n_raw"], info["fs"], info["fs"], seconds)
            if info["first_bad"] < hi and info["last_bad"] >= lo:
                out[model].append(rid)
    return out


def observed_kept(model: str, dataset: str) -> int | None:
    p = embeddings_root() / model / dataset / "labels.npy"
    if not p.exists():
        return None
    return int(np.load(p, mmap_mode="r").shape[0])


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", default=["georgia", "ningbo"],
                    help="Challenge datasets to scan. The default is the two "
                         "that have any non-finite raw samples at all; pass "
                         "more to prove the others are clean rather than "
                         "assuming it.")
    ap.add_argument("--models", nargs="+",
                    default=["ecg_fm", "hubert_ecg", "st_mem"])
    ap.add_argument("--limit", type=int, default=None,
                    help="truncate by sorted record stem. FOR SMOKE TESTS "
                         "ONLY: every affected Ningbo record is JS10765 or "
                         "later, so a small limit scans none of them and the "
                         "comparison below passes vacuously.")
    ap.add_argument("--out", default="dropped_records.json")
    args = ap.parse_args()

    seconds = {m: MODELS[m].seconds for m in args.models}
    logger.info("crop windows (seconds of the record centre): %s",
                json.dumps(seconds))

    report, mismatches, ambiguous = {}, [], []
    for ds in args.datasets:
        scanned = scan(ds, limit=args.limit)
        predicted = predict_drops(scanned["affected"], seconds)

        per_model = {}
        for model in args.models:
            kept = observed_kept(model, ds)
            n_pred = len(predicted[model])
            entry = {"predicted_drops": n_pred,
                     "predicted_ids": predicted[model],
                     "observed_kept": kept,
                     "n_records": scanned["n_records"]}
            if kept is not None:
                entry["observed_drops"] = scanned["n_records"] - kept
                if entry["observed_drops"] != n_pred:
                    mismatches.append(
                        f"{model}/{ds}: crop window predicts {n_pred} drop(s), "
                        f"extraction dropped {entry['observed_drops']}")
            per_model[model] = entry

        # Records whose corrupted region straddles a window boundary: the
        # bound-based test cannot tell whether a bad sample actually lands
        # inside. None are expected -- the observed runs are contiguous NaN
        # blocks -- but an unreported one would quietly weaken every count.
        for rid, info in scanned["affected"].items():
            for model in args.models:
                lo, hi = crop_window(info["n_raw"], info["fs"], info["fs"],
                                     seconds[model])
                if info["first_bad"] < lo < info["last_bad"] or \
                   info["first_bad"] < hi <= info["last_bad"]:
                    ambiguous.append(f"{model}/{ds}/{rid}")

        report[ds] = {"n_records": scanned["n_records"],
                      "n_with_non_finite_raw": len(scanned["affected"]),
                      "affected": scanned["affected"],
                      "per_model": per_model}

    # Nesting: the 5-second encoders' drop sets should be identical to each
    # other and a subset of the 9-second one's.
    nesting = {}
    for ds in args.datasets:
        sets = {m: set(report[ds]["per_model"][m]["predicted_ids"])
                for m in args.models}
        nesting[ds] = {
            "identical_pairs": sorted(
                f"{a}=={b}" for i, a in enumerate(args.models)
                for b in args.models[i + 1:] if sets[a] == sets[b]),
            "strict_subsets": sorted(
                f"{a}<{b}" for a in args.models for b in args.models
                if a != b and sets[a] < sets[b]),
        }

    out = results_root() / "e4"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / args.out, {"crop_seconds": seconds,
                                "datasets": report,
                                "nesting": nesting,
                                "mismatches": mismatches,
                                "boundary_ambiguous": ambiguous})
    print(f"wrote {out / args.out}")

    for ds in args.datasets:
        print(f"\n{ds}: {report[ds]['n_with_non_finite_raw']} of "
              f"{report[ds]['n_records']} record(s) carry a non-finite raw sample")
        for model in args.models:
            e = report[ds]["per_model"][model]
            print(f"  {model:12s} {seconds[model]}s window -> "
                  f"predicted {e['predicted_drops']:3d}   "
                  f"observed {e.get('observed_drops', 'n/a')}")
        print(f"  nesting: {nesting[ds]}")

    if ambiguous:
        print(f"\nBOUNDARY-AMBIGUOUS ({len(ambiguous)}): {ambiguous[:10]}")
    if mismatches:
        print("\nMISMATCH -- the crop-window account does not explain the "
              "extracted counts:")
        for m in mismatches:
            print(f"  {m}")
        return 1
    if not any(report[ds]["n_with_non_finite_raw"] for ds in args.datasets):
        print("\nSCAN REACHED NOTHING: no record carried a non-finite raw "
              "sample, so the comparison above proved nothing. This is the "
              "vacuous-scan failure the docstring describes.")
        return 1
    print("\nOK: every extracted drop count is explained by the crop window.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
