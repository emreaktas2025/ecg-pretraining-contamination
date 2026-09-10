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

THE CALIBRATION, AND THE FACT THAT IT FAILED. PTB-XL is the one source with
real patient identifiers -- 21,799 records over 18,869 patients -- so it
supplies labelled positives that no other dataset here can: same patient,
different record, against a different-patient null. It was built to set the
threshold. It instead disqualified itself, and that is the more useful result:

    same patient        median -0.0161   p05 -0.1842   p95 0.2439   max 0.9207
    different patient   median -0.0035   p95  0.1397   p99.9 0.4420  max 0.6881

The two distributions almost entirely overlap; same-patient pairs are, if
anything, slightly LESS similar than different-patient ones. The reason is
mechanical. Two recordings of one heart taken at different times are not
phase-aligned -- the R peaks land at different offsets -- and a waveform
correlation is phase-sensitive, so it reads them as unrelated. **This
fingerprint cannot see patient-level redistribution.** The search below is for
the SAME TRACING, not the same person, and a null in it must be reported as
that narrower claim.

The first version of this script took the p99.9 of the different-patient
distribution as its operating threshold. That distribution is noise, its p99.9
is 0.4420, and the run duly returned 397,345 "hits" -- a number with no meaning
that would have gone into a paper as one. A calibration that fails its own test
is now reported as failed and is never reused as a threshold.

TWO LEVELS INSTEAD, neither picked by eye:

  duplicate >= 0.99   a record scores exactly 1.0 against itself and the
                      fingerprint is invariant to per-lead gain and offset, so
                      a redistributed copy scores 1.0 as well. 0.99 leaves room
                      for a differing quantisation and for nothing else.
  elevated  >= 0.6881 the largest similarity reached by ANY known-different-
                      patient pair during calibration. Above it is beyond what
                      difference produced in the one source where difference is
                      verifiable.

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
import heapq
import itertools
import json
import logging
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from ecgcontam.datasets.registry import DATASETS  # noqa: E402
from ecgcontam.paths import embeddings_root, prepared_root, results_root  # noqa: E402
from ecgcontam.serialize import write_json  # noqa: E402

logger = logging.getLogger("nearpub")

POOL = 64          # fingerprint samples per lead after mean-pooling
CHUNK = 2000       # rows of A held against all of B at once
MAX_DUPLICATES = 100_000   # refuse rather than truncate; see cross_pairs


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
            # THE VERDICT, not a threshold. Calibration succeeds only if the
            # labelled positives are separable from the null. If they are not,
            # this fingerprint cannot see same-patient redistribution, and the
            # cross-dataset search below is answering a narrower question than
            # the one E10 was set. Reported either way; never silently reused
            # as a threshold, which is what the first run did with a p99.9 of
            # what turned out to be noise.
            "same_patient_separable": bool(
                np.quantile(same, 0.05) > np.quantile(diff, 0.999)),
            # The empirical ceiling on a pair KNOWN to be two different people,
            # over the sampled null. Anything above it is beyond what
            # difference produced here, which is a real operating point even
            # when the same-patient test fails.
            "different_patient_max": float(diff.max())}


def cross_pairs(a: np.ndarray, b: np.ndarray, levels: dict[str, float],
                keep: int = 200) -> dict:
    """Counts at each level, and the `keep` most similar pairs overall.

    THE HITS ARE THE TOP BY SIMILARITY, kept in a heap. The first version of
    this function collected hits in encounter order and truncated at a cap, so
    the sample it stored for chapman|ningbo topped out at 0.70 while the
    reported maximum for the same pair was 1.0000005 -- the artifact recorded
    that a duplicate existed and gave no way to find it. Order of encounter is
    not a property of anything; similarity is the only ordering that makes the
    stored sample answer the next question.
    """
    lowest = min(levels.values())
    dup_level = levels["duplicate"]
    counts = {name: 0 for name in levels}
    heap: list[tuple[float, int, int]] = []
    # EVERY duplicate-level pair, not a sample of them. The heap is a bounded
    # view of the general tail and is the right shape for that; the duplicate
    # set is what gets re-checked against the signals and then reported as a
    # count, so a capped list would mean reporting "352 pairs" having verified
    # 200. It is small by construction -- at 0.99 on z-scored waveforms almost
    # nothing qualifies -- and if that ever stops being true the run should
    # fail loudly rather than silently truncate, hence the guard.
    duplicates: list[tuple[int, int, float]] = []
    n_pairs = 0
    best = -1.0
    for start in range(0, len(a), CHUNK):
        s = a[start:start + CHUNK] @ b.T
        n_pairs += s.size
        if s.size:
            best = max(best, float(s.max()))
        for name, level in levels.items():
            counts[name] += int((s >= level).sum())
        ii, jj = np.nonzero(s >= lowest)
        for i, j in zip(ii, jj):
            v = float(s[i, j])
            if v >= dup_level:
                duplicates.append((int(start + i), int(j), v))
            if len(heap) < keep:
                heapq.heappush(heap, (v, int(start + i), int(j)))
            elif v > heap[0][0]:
                heapq.heapreplace(heap, (v, int(start + i), int(j)))
    if len(duplicates) > MAX_DUPLICATES:
        raise ValueError(
            f"{len(duplicates)} pairs at or above {dup_level}, more than the "
            f"{MAX_DUPLICATES} this is willing to verify one by one. That many "
            f"near-identical cross-dataset records is either a finding far "
            f"larger than the one this was written for or a broken "
            f"fingerprint; either way it needs looking at, not truncating.")
    duplicates.sort(key=lambda p: -p[2])
    top = sorted(heap, reverse=True)
    return {"n_pairs": int(n_pairs),
            "max_similarity": best if best >= 0 else None,
            "counts": counts,
            "duplicates": duplicates,
            "top": [(i, j, v) for v, i, j in top]}


def verify_duplicates(model: str, a: str, b: str,
                      pairs: list[tuple[int, int, float]]) -> list[dict]:
    """Check duplicate-level hits against the prepared signals themselves.

    A cosine of 1.0 between two fingerprints is not yet a duplicate. The
    fingerprint zeroes any lead with zero variance, so a record whose leads are
    mostly flat contributes a mostly-zero vector, and two such records can
    agree on the little that is left. That is a degenerate collision, not a
    redistributed tracing, and it would be an embarrassing thing to report as
    record-level duplication in a paper about other people's data hygiene.

    So each hit is re-checked on the (12, 2500) prepared arrays the fingerprint
    was derived from: elementwise equality, the largest absolute difference,
    and how many leads are constant on each side. For ecg_fm those arrays are
    the raw centre five seconds and nothing else -- prepare() does no
    resampling at 500 Hz in and 500 Hz out -- so equality there is equality of
    the underlying tracing over that window.
    """
    if not pairs:
        return []
    sa = np.load(prepared_root() / model / a / "signals.npy", mmap_mode="r")
    sb = np.load(prepared_root() / model / b / "signals.npy", mmap_mode="r")
    out = []
    for i, j, sim in pairs:
        xa = np.asarray(sa[i], dtype=np.float64)
        xb = np.asarray(sb[j], dtype=np.float64)
        flat_a = int((xa.std(axis=1) == 0).sum())
        flat_b = int((xb.std(axis=1) == 0).sum())
        out.append({
            "a_index": i, "b_index": j, "fingerprint_similarity": sim,
            "prepared_identical": bool(np.array_equal(xa, xb)),
            "max_abs_difference": float(np.abs(xa - xb).max()),
            "constant_leads_a": flat_a, "constant_leads_b": flat_b,
            # The verdict. A hit that is not identical AND has flat leads on
            # either side is the degenerate case, not a duplicate.
            "verdict": ("duplicate" if np.array_equal(xa, xb)
                        else "degenerate-collision" if (flat_a or flat_b)
                        else "near-duplicate")})
    return out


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
    ap.add_argument("--duplicate-level", type=float, default=0.99,
                    help="cosine at or above which two records are treated as "
                         "the SAME tracing. A record against itself scores "
                         "exactly 1.0 and the fingerprint is invariant to "
                         "per-lead gain and offset, so a redistributed copy "
                         "scores 1.0 too; 0.99 leaves room for a differing "
                         "quantisation and nothing else.")
    ap.add_argument("--elevated-level", type=float, default=None,
                    help="secondary, softer level. Default: the largest "
                         "similarity reached by any KNOWN-different-patient "
                         "pair during calibration. Pairs above it are beyond "
                         "what difference produced in the one source where "
                         "difference is verifiable -- which is a usable "
                         "operating point even when the same-patient test "
                         "fails, and it is derived rather than picked.")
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

    if not cal["same_patient_separable"]:
        logger.warning(
            "\nCALIBRATION FAILED ITS OWN TEST. Inside %s, same-patient pairs "
            "are NOT separable from different-patient pairs (same-patient p05 "
            "%.4f against different-patient p99.9 %.4f). Two recordings of one "
            "heart taken at different times are not phase-aligned, and a "
            "waveform correlation is phase-sensitive, so this fingerprint "
            "cannot see patient-level redistribution. What follows is a search "
            "for the SAME TRACING, not for the same person, and a null in it "
            "must be reported as the narrower claim.", cal_ds,
            cal["same_patient"]["p05"], cal["different_patient"]["p999"])

    elevated = (args.elevated_level if args.elevated_level is not None
                else cal["different_patient_max"])
    levels = {"duplicate": args.duplicate_level, "elevated": elevated}
    logger.info("\nlevels: duplicate >= %.4f, elevated >= %.4f (%s)\n",
                levels["duplicate"], levels["elevated"],
                "given" if args.elevated_level is not None
                else f"largest similarity between two known-different patients "
                     f"in {cal_ds}")

    # Row index -> whatever identifier the extraction wrote. For the five
    # Challenge sources with no native patient id, load_challenge synthesises
    # "<dataset>:<record stem>", so this IS the record id; for ptbxl and code15
    # it is a real patient id. The artifact records which, because a hit
    # reported as a bare row index is not something anyone can go and look at.
    ident = {}
    for ds in args.datasets:
        q = embeddings_root() / args.model / ds / "patient_ids.npy"
        ident[ds] = (np.load(q, allow_pickle=True) if q.exists() else None)

    def label(ds, i):
        v = ident[ds]
        return str(v[i]) if v is not None and i < len(v) else f"{ds}#{i}"

    results = {}
    for a, b in itertools.combinations(args.datasets, 2):
        key = f"{a}|{b}"
        part = root / "e10" / f"pair_{a}__{b}.json"
        if part.exists():
            results[key] = json.loads(part.read_text())
            logger.info("%-26s cached", key)
            continue
        summary = cross_pairs(np.asarray(fps[a]), np.asarray(fps[b]), levels)
        # Re-check the duplicate-level hits on the prepared arrays before any
        # of them is called a duplicate.
        summary["verified"] = verify_duplicates(
            args.model, a, b, summary.pop("duplicates"))
        for v in summary["verified"]:
            v["a"] = label(a, v["a_index"])
            v["b"] = label(b, v["b_index"])
        summary["n_verified_duplicate"] = sum(
            1 for v in summary["verified"] if v["verdict"] == "duplicate")
        summary["n_degenerate_collision"] = sum(
            1 for v in summary["verified"] if v["verdict"] == "degenerate-collision")
        summary["top"] = [{"a": label(a, i), "b": label(b, j),
                           "a_index": i, "b_index": j, "similarity": v}
                          for i, j, v in summary["top"]]
        results[key] = summary
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_text(json.dumps(summary))
        logger.info("%-26s %11d pairs   max %.6f   dup>=%.2f: %d "
                    "(verified %d, degenerate %d)   elevated: %d",
                    key, summary["n_pairs"], summary["max_similarity"],
                    levels["duplicate"], summary["counts"]["duplicate"],
                    summary["n_verified_duplicate"],
                    summary["n_degenerate_collision"],
                    summary["counts"]["elevated"])

    dup_total = sum(r["counts"]["duplicate"] for r in results.values())
    write_json(root / "e10" / args.out,
               {"model": args.model,
                "fingerprint": {"pool": POOL, "dim": 12 * POOL,
                                "per_lead_zscore": True, "metric": "cosine"},
                "calibration": {"dataset": cal_ds, **cal},
                "levels": levels,
                "elevated_level_source": (
                    "given" if args.elevated_level is not None
                    else f"different_patient_max in {cal_ds}"),
                "identifier_kind": {
                    ds: ("record stem (synthesised patient id)"
                         if ident[ds] is not None
                         and not DATASETS[ds].patient_ids_available
                         else "patient id" if ident[ds] is not None
                         else "row index only")
                    for ds in args.datasets},
                "pairs": results,
                "total_duplicate_pairs": dup_total,
                "total_verified_duplicate": sum(
                    r["n_verified_duplicate"] for r in results.values()),
                "total_degenerate_collision": sum(
                    r["n_degenerate_collision"] for r in results.values())})
    print(f"\nwrote {root / 'e10' / args.out}")

    print("\n=== pairs reaching the duplicate level, VERIFIED on the "
          "prepared signals ===")
    any_dup = False
    for key, r in sorted(results.items(), key=lambda kv: -kv[1]["max_similarity"]):
        if not r["counts"]["duplicate"]:
            continue
        any_dup = True
        print(f"  {key:26s} {r['counts']['duplicate']:7d} at >= "
              f"{levels['duplicate']}, max {r['max_similarity']:.6f}   "
              f"-> {r['n_verified_duplicate']} identical, "
              f"{r['n_degenerate_collision']} degenerate")
        for v in r["verified"][:5]:
            print(f"      {v['a']:26s} {v['b']:26s} cos {v['fingerprint_similarity']:.6f}  "
                  f"maxdiff {v['max_abs_difference']:.3e}  "
                  f"flat {v['constant_leads_a']}/{v['constant_leads_b']}  "
                  f"{v['verdict']}")
    if not any_dup:
        print("  none. Highest cross-dataset similarity anywhere: "
              f"{max(r['max_similarity'] for r in results.values()):.6f}")
    verified = sum(r["n_verified_duplicate"] for r in results.values())
    degenerate = sum(r["n_degenerate_collision"] for r in results.values())
    print(f"\nat the duplicate level: {dup_total} pair(s); of the top hits "
          f"re-checked, {verified} are identical prepared signals and "
          f"{degenerate} are degenerate fingerprint collisions.")


if __name__ == "__main__":
    main()
