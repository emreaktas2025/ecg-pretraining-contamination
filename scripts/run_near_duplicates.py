"""E10 -- is the contamination map's dataset granularity hiding record-level
overlap?

WHAT IS UNMEASURED. Table 1 is a claim about DATASETS: this model pretrained on
that corpus. It says nothing about whether the same tracing, or the same
patient, appears in two of the pooled sources under different identifiers. If
it does, then a dataset marked "verified absent" from a corpus can still share
records with one that is in it, and the held-out arm is not as clean as the map
says. That would upgrade the paper's central claim from DOCUMENTED overlap to
MEASURED overlap -- and, if the held-out arm is implicated, would weaken it.
Either way it is currently unknown, which is the worst of the three states.

METHOD. A fingerprint per record, then an exhaustive cross-dataset search.

  fingerprint: the prepared signal (12 x 2500 at 500 Hz, ECG-FM's crop),
               z-scored per lead, mean-pooled to 12 x 64, flattened to 768 and
               L2-normalised. Cosine similarity is then a shape agreement that
               is invariant to per-lead gain and offset -- which is what a
               redistribution between sources most plausibly changes, since
               units and baseline conventions differ across the six Challenge
               sources while the underlying tracing does not.

  search:      every cross-dataset pair, by chunked matrix product. This is not
               approximate and not sampled. The six in-corpus sources give
               ~2.9e9 cross-source pairs and the in-corpus/CODE-15% comparison
               ~1.1e10; at 768 dimensions both are minutes of BLAS, so there is
               no reason to accept the false-negative rate of an ANN index.

WHY THE PREPARED SIGNALS AND NOT THE RAW RECORDS. They are a deterministic
function of the raw record, they are already on disk, and using them costs one
pass over a memory-mapped array instead of re-reading 208,000 WFDB files. The
price is stated below rather than hidden.

THE THRESHOLD IS CALIBRATED, NOT CHOSEN. PTB-XL is the one source with real
patient identifiers -- 21,799 records over 18,869 patients -- so it supplies
labelled positives that no other dataset here can:

  * same patient, different record: the "same person, second tracing" case,
    which is the leakage a patient-grouped split exists to prevent;
  * different patient: the null.

The separation between those two distributions is what a threshold can be set
against, and it also measures the method's sensitivity honestly: if
same-patient pairs are indistinguishable from different-patient pairs, this
fingerprint cannot detect patient-level redistribution at all and the
cross-dataset null below means much less. That is reported either way.

WHAT THIS CANNOT SEE, stated plainly because a null result is only as strong as
its sensitivity. The fingerprint is not time-shift invariant: `prepare` centre-
crops, so the same tracing redistributed with a different record length or a
different alignment yields a different 5-second window and a low similarity. A
shift-invariant search over raw records would catch those and is the obvious
extension. So a null here is evidence against ALIGNED duplication, not against
duplication.

RESUMABLE. Fingerprints and per-pair results are written as separate files and
skipped if present, so a preempted run resumes at the next pair rather than the
beginning.
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from ecgcontam.paths import embeddings_root, prepared_root, results_root  # noqa: E402
from ecgcontam.serialize import write_json  # noqa: E402

logger = logging.getLogger("nearpub")

POOL = 64          # fingerprint samples per lead after mean-pooling
CHUNK = 2000       # rows of A held against all of B at once


def fingerprint(signals: np.ndarray) -> np.ndarray:
    """(n, 12, t) prepared signals -> (n, 12*POOL) unit-norm fingerprints.

    Per-lead z-scoring first, so a source that ships millivolts against one
    that ships microvolts does not look like a different tracing. A lead that
    is constant (some Challenge records have one) z-scores to zeros rather than
    NaN, which keeps it from poisoning the whole fingerprint the way a NaN
    would.
    """
    x = np.asarray(signals, dtype=np.float32)
    n, leads, t = x.shape
    keep = (t // POOL) * POOL
    x = x[:, :, :keep].reshape(n, leads, POOL, keep // POOL).mean(axis=3)
    mu = x.mean(axis=2, keepdims=True)
    sd = x.std(axis=2, keepdims=True)
    x = np.divide(x - mu, sd, out=np.zeros_like(x), where=sd > 0)
    f = x.reshape(n, leads * POOL)
    norm = np.linalg.norm(f, axis=1, keepdims=True)
    return np.divide(f, norm, out=np.zeros_like(f), where=norm > 0)


def build_fingerprints(model: str, dataset: str, cache: pathlib.Path,
                       batch: int = 4000) -> pathlib.Path:
    out = cache / f"{dataset}.npy"
    if out.exists():
        logger.info("%s: fingerprints cached", dataset)
        return out
    path = prepared_root() / model / dataset / "signals.npy"
    sig = np.load(path, mmap_mode="r")
    logger.info("%s: fingerprinting %d record(s) from %s", dataset, len(sig), path)
    parts = [fingerprint(np.asarray(sig[i:i + batch]))
             for i in range(0, len(sig), batch)]
    f = np.concatenate(parts) if parts else np.zeros((0, 12 * POOL), np.float32)
    # Written through a temporary name and renamed, so a kill mid-write leaves
    # no half file for the next run to load as though it were complete.
    #
    # np.save is handed an open FILE HANDLE, not the path. Given a path whose
    # name does not already end in ".npy" it appends one silently, so
    # np.save("ptbxl.npy.tmp", f) writes "ptbxl.npy.tmp.npy" and the rename
    # below then fails on a file that was never created. A handle suppresses
    # that entirely.
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.save(fh, f)
    tmp.replace(out)
    return out


def calibrate_on_ptbxl(fp: np.ndarray, patient_ids: np.ndarray,
                       rng: np.random.Generator, n_null: int = 200_000) -> dict:
    """Same-patient against different-patient similarity, inside PTB-XL."""
    order = np.argsort(patient_ids, kind="stable")
    pid = patient_ids[order]
    boundaries = np.flatnonzero(np.r_[True, pid[1:] != pid[:-1], True])
    same = []
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        if b - a < 2:
            continue
        idx = order[a:b]
        for i, j in itertools.combinations(idx, 2):
            same.append(float(fp[i] @ fp[j]))
    if not same:
        raise ValueError("no PTB-XL patient has two records; cannot calibrate")

    # The null is sampled, not exhaustive: 21,799 records give 2.4e8 pairs and
    # the quantiles of interest are stable long before that.
    i = rng.integers(0, len(fp), n_null)
    j = rng.integers(0, len(fp), n_null)
    ok = (i != j) & (patient_ids[i] != patient_ids[j])
    diff = np.einsum("ij,ij->i", fp[i[ok]], fp[j[ok]])

    same = np.asarray(same)
    return {"n_same_patient_pairs": int(same.size),
            "n_different_patient_pairs": int(diff.size),
            "same_patient": {"median": float(np.median(same)),
                             "p05": float(np.quantile(same, 0.05)),
                             "p95": float(np.quantile(same, 0.95)),
                             "max": float(same.max())},
            "different_patient": {"median": float(np.median(diff)),
                                  "p95": float(np.quantile(diff, 0.95)),
                                  "p999": float(np.quantile(diff, 0.999)),
                                  "max": float(diff.max())},
            # The operating threshold: above essentially every different-patient
            # pair in a source where we KNOW the patient labels.
            "threshold_p999_different_patient": float(np.quantile(diff, 0.999))}


def cross_pairs(a: np.ndarray, b: np.ndarray, threshold: float,
                cap: int = 20000) -> tuple[list[tuple[int, int, float]], dict]:
    """Every (i, j) with cosine similarity >= threshold, plus the full
    distribution's upper tail so a null is reportable as more than a count."""
    hits, top = [], []
    n_pairs = 0
    for start in range(0, len(a), CHUNK):
        s = a[start:start + CHUNK] @ b.T
        n_pairs += s.size
        top.append(float(s.max()) if s.size else -1.0)
        ii, jj = np.nonzero(s >= threshold)
        for i, j in zip(ii, jj):
            if len(hits) < cap:
                hits.append((int(start + i), int(j), float(s[i, j])))
    return hits, {"n_pairs": int(n_pairs),
                  "max_similarity": max(top) if top else None,
                  "n_at_or_above_threshold": len(hits),
                  "truncated": len(hits) >= cap}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="ecg_fm",
                    help="whose prepared signals supply the fingerprints. This "
                         "is a property of the DATA, not the model -- prepare() "
                         "is deterministic -- but the crop and rate come from "
                         "one model's spec and are recorded in the artifact.")
    ap.add_argument("--datasets", nargs="+",
                    default=["ptbxl", "cpsc", "cpsc_extra", "chapman",
                             "ningbo", "georgia", "code15"])
    ap.add_argument("--calibrate-on", default="ptbxl",
                    help="the one source with real patient ids")
    ap.add_argument("--threshold", type=float, default=None,
                    help="override the calibrated threshold. Doing so discards "
                         "the only evidence in this script about its own false "
                         "positive rate, so it is not the default.")
    ap.add_argument("--cache", default=None,
                    help="fingerprint cache directory (default: "
                         "<results>/e10/fingerprints)")
    ap.add_argument("--out", default="near_duplicates.json")
    args = ap.parse_args()

    root = results_root()
    cache = pathlib.Path(args.cache) if args.cache else root / "e10" / "fingerprints"
    cache.mkdir(parents=True, exist_ok=True)

    paths = {ds: build_fingerprints(args.model, ds, cache)
             for ds in args.datasets}
    fps = {ds: np.load(p, mmap_mode="r") for ds, p in paths.items()}
    for ds, f in fps.items():
        logger.info("%s: %d fingerprint(s)", ds, len(f))

    cal_ds = args.calibrate_on
    pid = np.load(embeddings_root() / args.model / cal_ds / "patient_ids.npy",
                  allow_pickle=True)
    cal_fp = np.asarray(fps[cal_ds])
    if len(pid) != len(cal_fp):
        raise ValueError(
            f"{cal_ds}: {len(pid)} patient ids against {len(cal_fp)} "
            f"fingerprints. The prepared signals and the extracted labels come "
            f"from different runs; re-extract rather than truncating.")
    cal = calibrate_on_ptbxl(cal_fp, np.asarray(pid),
                             np.random.default_rng(0))
    logger.info("\ncalibration on %s: same-patient median %.4f (p05 %.4f), "
                "different-patient median %.4f (p99.9 %.4f)",
                cal_ds, cal["same_patient"]["median"], cal["same_patient"]["p05"],
                cal["different_patient"]["median"],
                cal["different_patient"]["p999"])

    threshold = (args.threshold if args.threshold is not None
                 else cal["threshold_p999_different_patient"])
    logger.info("threshold: %.4f (%s)\n", threshold,
                "given" if args.threshold is not None else "calibrated")

    results = {}
    for a, b in itertools.combinations(args.datasets, 2):
        key = f"{a}|{b}"
        part = root / "e10" / f"pair_{a}__{b}.json"
        if part.exists():
            results[key] = json.loads(part.read_text())
            logger.info("%-26s cached", key)
            continue
        hits, summary = cross_pairs(np.asarray(fps[a]), np.asarray(fps[b]),
                                    threshold)
        summary["hits"] = hits[:200]
        results[key] = summary
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_text(json.dumps(summary))
        logger.info("%-26s %11d pairs   max %.4f   >= threshold: %d",
                    key, summary["n_pairs"], summary["max_similarity"],
                    summary["n_at_or_above_threshold"])

    total = sum(r["n_at_or_above_threshold"] for r in results.values())
    write_json(root / "e10" / args.out,
               {"model": args.model,
                "fingerprint": {"pool": POOL, "dim": 12 * POOL,
                                "per_lead_zscore": True, "metric": "cosine"},
                "calibration": {"dataset": cal_ds, **cal},
                "threshold": threshold,
                "threshold_source": ("given" if args.threshold is not None
                                     else "calibrated"),
                "pairs": results,
                "total_at_or_above_threshold": total})
    print(f"\nwrote {root / 'e10' / args.out}")
    print(f"cross-dataset record pairs at or above the calibrated threshold: {total}")


if __name__ == "__main__":
    main()
