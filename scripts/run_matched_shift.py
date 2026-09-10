"""E11 -- is distributional distance, not corpus membership, what the estimand
measures?

THE COMPETING EXPLANATION. CODE-15% differs from the six PhysioNet/CinC sources
on more axes than pretraining-corpus membership: continent, care setting, class
prevalence. So a lower advantage on the held-out arm is confounded with
distributional distance, and the paper's limitations section says so. The
evidence offered there is thin on purpose -- six cross-arm dataset pairs against
fifteen within-arm ones, called "suggestive rather than conclusive".

THIS SCRIPT MAKES IT A TEST, WITH NO NEW COMPUTE. Both ingredients are already
on disk:

  * pairwise dataset-identity AUROC under the shared PCA-50 pipeline
    (results/e3/identity.json) -- a direct, model-side measure of how far apart
    two datasets sit in the encoder's representation. 0.5 is indistinguishable,
    1.0 is perfectly separable.
  * each dataset's advantage, foundation model over supervised comparator
    (results/e2/*.json), which is what the estimand averages.

If distance is the mechanism, then two datasets far apart should differ in
advantage regardless of which arm they are in, and the cross-arm pairs should
be unremarkable once distance is matched. If corpus membership is doing work
that distance is not, cross-arm pairs should stand out at matched distance.

WHY IT IS RUN ON BOTH COMPARATORS AND ON THE PLACEBO. The interesting version
of this question is not about the null. It is about the +0.0737 the weak
comparator produced: THAT is the number a distance explanation would have to
account for. Running the analysis only on the comparator that reports no
effect would be choosing the arm where nothing can be learnt.

WHAT THIS IS NOT. It is descriptive. Twenty-one pairs is not a sample to test
hypotheses in, the pairs are not independent (each dataset appears in six of
them), and no p-value is reported -- the pre-registration says every comparison
other than the primary estimand is descriptive, and this is one of them.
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

from ecgcontam.corpora import partition_side  # noqa: E402
from ecgcontam.paths import results_root  # noqa: E402
from ecgcontam.serialize import write_json  # noqa: E402

logger = logging.getLogger("matched_shift")


def identity_distances(path: pathlib.Path, model: str) -> dict[frozenset, float]:
    rows = json.loads(path.read_text())
    out = {}
    for r in rows:
        if r.get("model") != model or "pair" not in r:
            continue
        a, b = r["pair"].split("|")
        out[frozenset((a, b))] = float(r["identity_auroc"])
    if not out:
        raise KeyError(f"no pairwise identity rows for model {model!r} in {path}")
    return out


def advantages(path: pathlib.Path, model: str) -> dict[str, float]:
    """Per-dataset advantage from a probes or placebo artifact.

    Both file shapes carry the same two dicts -- ``in_corpus`` and ``held_out``,
    dataset -> advantage -- but at different depths, and the arm a dataset sits
    in is read back from the file rather than recomputed, so a file written
    under a different partition cannot be silently reinterpreted under this
    one.
    """
    d = json.loads(path.read_text())
    if "models" in d:
        node = d["models"][model]
    elif "placebo" in d:
        node = d["placebo"]
    else:
        raise KeyError(f"{path} is neither a probes nor a placebo artifact")
    adv, side = {}, {}
    for arm in ("in_corpus", "held_out"):
        for ds, value in node[arm].items():
            adv[ds] = float(value)
            side[ds] = arm
    for ds, arm in side.items():
        expected = partition_side(model, ds)
        if expected != arm:
            raise ValueError(
                f"{path}: {ds} is recorded in the {arm} arm but corpora.py "
                f"puts it in {expected}. The artifact was written under a "
                f"different partition; refusing to reinterpret it.")
    return adv


def analyse(model: str, dist: dict[frozenset, float],
            adv: dict[str, float]) -> dict:
    datasets = sorted(set(adv) & {d for pair in dist for d in pair})
    pairs = []
    for a, b in itertools.combinations(datasets, 2):
        key = frozenset((a, b))
        if key not in dist:
            continue
        cross = partition_side(model, a) != partition_side(model, b)
        # Pair names are canonicalised to alphabetical order here, so a
        # pair reported as "code15|ningbo" is identity.json's
        # "ningbo|code15". The distance lookup is by frozenset and does
        # not depend on either ordering.
        pairs.append({"pair": f"{a}|{b}",
                      "identity_auroc": dist[key],
                      "abs_advantage_diff": abs(adv[a] - adv[b]),
                      "cross_arm": cross})
    if not pairs:
        raise ValueError(f"no usable pairs for {model}")

    cross = [p for p in pairs if p["cross_arm"]]
    within = [p for p in pairs if not p["cross_arm"]]

    # MATCHED SUBSET. The cross-arm pairs span a range of distances; the
    # within-arm pairs matched to them are those inside that range. Matching on
    # the range rather than on the median keeps every cross-arm pair in the
    # comparison instead of discarding the ones at the extremes, which is where
    # a distance explanation would do its work.
    lo = min(p["identity_auroc"] for p in cross)
    hi = max(p["identity_auroc"] for p in cross)
    matched = [p for p in within if lo <= p["identity_auroc"] <= hi]

    def summarise(group):
        if not group:
            return None
        v = np.array([p["abs_advantage_diff"] for p in group])
        d = np.array([p["identity_auroc"] for p in group])
        return {"n": len(group),
                "median_abs_advantage_diff": float(np.median(v)),
                "max_abs_advantage_diff": float(v.max()),
                "median_identity_auroc": float(np.median(d))}

    # The pair that carries the most advantage difference, and the pair that is
    # most distant. If distance were the mechanism these would tend to be the
    # same pair.
    by_adv = max(pairs, key=lambda p: p["abs_advantage_diff"])
    by_dist = max(pairs, key=lambda p: p["identity_auroc"])

    # Spearman by hand rather than pulling in scipy for one number: ranks of
    # ties averaged, then Pearson on the ranks.
    def rank(x):
        order = np.argsort(np.argsort(x))
        r = order.astype(float)
        for value in np.unique(x):
            m = x == value
            if m.sum() > 1:
                r[m] = r[m].mean()
        return r
    dvec = np.array([p["identity_auroc"] for p in pairs])
    avec = np.array([p["abs_advantage_diff"] for p in pairs])
    rho = float(np.corrcoef(rank(dvec), rank(avec))[0, 1])

    return {"n_pairs": len(pairs),
            "spearman_distance_vs_advantage_diff": rho,
            "cross_arm": summarise(cross),
            "within_arm_all": summarise(within),
            "within_arm_matched": summarise(matched),
            "matched_distance_range": [lo, hi],
            "largest_advantage_difference": by_adv,
            "most_distant_pair": by_dist,
            "pairs": sorted(pairs, key=lambda p: -p["abs_advantage_diff"])}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="ecg_fm")
    ap.add_argument("--identity", default="e3/identity.json")
    # Both comparators AND the weak comparator's placebo. Naming them
    # explicitly rather than globbing: a glob would silently pick up the
    # restricted-budget arms, whose advantages are not comparable to these.
    ap.add_argument("--arms", nargs="+",
                    default=["e2/probes.json",
                             "e2/probes_xresnet1d101.json",
                             "e4/placebo.json",
                             "e4/placebo_xresnet1d101.json"])
    ap.add_argument("--out", default="matched_shift.json")
    args = ap.parse_args()

    root = results_root()
    dist = identity_distances(root / args.identity, args.model)

    report = {}
    for rel in args.arms:
        path = root / rel
        if not path.exists():
            logger.info("%s: missing, skipped", rel)
            continue
        report[rel] = analyse(args.model, dist, advantages(path, args.model))
        r = report[rel]
        logger.info("\n=== %s ===", rel)
        logger.info("  Spearman(distance, |advantage difference|) over %d pairs: %+.3f",
                    r["n_pairs"], r["spearman_distance_vs_advantage_diff"])
        for name in ("cross_arm", "within_arm_all", "within_arm_matched"):
            s = r[name]
            if s:
                logger.info("  %-18s n=%-3d median |dadv|=%.4f  max=%.4f  "
                            "median identity=%.4f", name, s["n"],
                            s["median_abs_advantage_diff"],
                            s["max_abs_advantage_diff"],
                            s["median_identity_auroc"])
        b = r["largest_advantage_difference"]
        logger.info("  largest |dadv|: %-22s %.4f at identity %.4f (%s)",
                    b["pair"], b["abs_advantage_diff"], b["identity_auroc"],
                    "cross-arm" if b["cross_arm"] else "WITHIN-ARM")
        m = r["most_distant_pair"]
        logger.info("  most distant:   %-22s identity %.4f, |dadv| %.4f",
                    m["pair"], m["identity_auroc"], m["abs_advantage_diff"])

    if not report:
        raise SystemExit(
            "no arms were readable; nothing was analysed. Refusing to write an "
            "empty artifact that would look like a completed analysis.")

    out = results_root() / "e11"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / args.out, {"model": args.model,
                                "identity_source": args.identity,
                                "arms": report})
    print(f"\nwrote {out / args.out}")


if __name__ == "__main__":
    main()
