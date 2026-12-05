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

THE CORRECTED ARM, AND WHY IT IS THE ONE THAT MATTERS. An advantage is
``probe - comparator``, so the four arms above all inherit whichever comparator
produced them. The quantity the paper actually claims is the placebo-corrected
one, and per dataset that is

    adv_real[ds] - adv_placebo[ds] = probe_fm[ds] - probe_randinit[ds]

with the comparator cancelling exactly, because a real arm and its placebo are
built against the same comparator by construction. ``--corrected`` forms that
difference and analyses it as an arm in its own right. Running the distance
test only on comparator-bearing advantages, when the claim under test is
comparator-free, would answer a question nobody asked.

Two corrected arms built from different comparators agree exactly when the real
and placebo runs share one comparator fit, because the comparator cancels. In
saved results they can differ slightly, because each run retrained the
comparator and it does not reproduce exactly. The cause is NOT which classes
are scorable: that was measured and is the same under every comparator
(the retraction record, claims 3 and 4). The residual is reported, not asserted away.

SPH. The post-hoc replication corpus (E7) is analysed the same way. Its pairwise
identity rows live inside ``results/sph/replication.json`` rather than in
``results/e3/identity.json`` -- E3 predates SPH being extractable -- so
``--extra-identity`` merges them in. Nothing here needs new compute.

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


def _identity_rows(path: pathlib.Path) -> list[dict]:
    """The pairwise identity rows in an artifact, wherever it keeps them.

    ``results/e3/identity.json`` is a bare list. A SPH replication artifact
    carries the same rows, written by the same code, under an ``identity`` key
    -- E3 ran before SPH was extractable, so the sph pairs exist only there.
    """
    d = json.loads(path.read_text())
    if isinstance(d, list):
        return d
    if isinstance(d, dict) and isinstance(d.get("identity"), list):
        return d["identity"]
    raise KeyError(f"{path} carries no identity rows")


def identity_distances(paths, model: str) -> dict[frozenset, float]:
    """Merged pairwise identity AUROC for one model, keyed by unordered pair.

    Merging rather than concatenating, because the same pair appearing twice
    with two different values would mean two different PCA fits are being
    treated as one distance scale. That is refused rather than resolved: there
    is no correct way to pick between them here.
    """
    if isinstance(paths, (str, pathlib.Path)):
        paths = [paths]
    out: dict[frozenset, float] = {}
    origin: dict[frozenset, pathlib.Path] = {}
    for path in paths:
        for r in _identity_rows(pathlib.Path(path)):
            if r.get("model") != model or "pair" not in r:
                continue
            a, b = r["pair"].split("|")
            key = frozenset((a, b))
            value = float(r["identity_auroc"])
            if key in out and abs(out[key] - value) > 1e-12:
                raise ValueError(
                    f"pair {r['pair']} has identity {out[key]!r} in "
                    f"{origin[key]} and {value!r} in {path}. Two different "
                    "fits cannot share one distance axis; refusing to merge.")
            out[key], origin[key] = value, pathlib.Path(path)
    if not out:
        raise KeyError(f"no pairwise identity rows for model {model!r} in {list(paths)}")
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
    elif "replication" in d:
        node = d["replication"]
    else:
        raise KeyError(
            f"{path} is not a probes, placebo or SPH replication artifact")
    adv, side = {}, {}
    # A replication artifact names its held-out arm "posthoc_held_out" -- the
    # name records that SPH was chosen after the primary result was observed,
    # and it is deliberately not spelled the same as the pre-registered arm.
    # It is still one side of the estimand, and corpora.py is still the
    # authority on which side, so it is checked identically below.
    for arm, key in (("in_corpus", "in_corpus"),
                     ("held_out", "held_out"),
                     ("held_out", "posthoc_held_out")):
        for ds, value in node.get(key, {}).items():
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


def comparator_spec(path: pathlib.Path) -> dict:
    """The comparator an arm was scored against, however the artifact spells it.

    Probes and replication artifacts carry a top-level ``comparator``; a
    placebo carries the same four fields inside ``placebo.provenance``,
    alongside the ``baseline_tag`` naming the directory whose comparator
    predictions it reused. Both are normalised here so two arms can be checked
    for having shared one.
    """
    d = json.loads(path.read_text())
    src = d.get("comparator") or (d.get("placebo") or {}).get("provenance")
    if not src:
        raise KeyError(f"{path} records no comparator; cannot pair it safely")
    spec = {k: src[k] for k in ("arch", "recipe", "epochs", "batch_size")}
    if "baseline_tag" in src:
        spec["baseline_tag"] = src["baseline_tag"]
    return spec


def corrected_arm(real: pathlib.Path, placebo: pathlib.Path,
                  model: str) -> dict[str, float]:
    """Per-dataset ``adv_real - adv_placebo``, which is comparator-free.

    The subtraction is only comparator-free if the two arms were scored
    against the SAME comparator, so that is checked rather than assumed. The
    ``baseline_tag`` field is exempt from the check: a placebo's tag names the
    directory it READ the comparator predictions from, which is its partner's
    tag, not its own.
    """
    a, b = comparator_spec(real), comparator_spec(placebo)
    shared = ("arch", "recipe", "epochs", "batch_size")
    if any(a[k] != b[k] for k in shared):
        raise ValueError(
            f"{real} was scored against {[a[k] for k in shared]} and "
            f"{placebo} against {[b[k] for k in shared]}. Differencing them "
            "does not cancel the comparator; it subtracts two of them.")
    ra, rb = advantages(real, model), advantages(placebo, model)
    if set(ra) != set(rb):
        raise ValueError(
            f"{real} scores {sorted(ra)} and {placebo} scores {sorted(rb)}; "
            "a corrected arm needs both sides on every dataset.")
    return {ds: ra[ds] - rb[ds] for ds in ra}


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
    # SPH's pairwise identity rows live inside the replication artifact, not
    # in e3/identity.json, because E3 ran before SPH could be extracted.
    ap.add_argument("--extra-identity", nargs="*", default=[],
                    help="further artifacts carrying pairwise identity rows; "
                         "merged into the distance table")
    # REAL:PLACEBO. The difference is the placebo-corrected, comparator-free
    # per-dataset quantity -- the one the paper's claim is actually about.
    ap.add_argument("--corrected", nargs="*", default=[], metavar="REAL:PLACEBO",
                    help="pair of arms to difference into a corrected arm")
    ap.add_argument("--out", default="matched_shift.json")
    args = ap.parse_args()

    root = results_root()
    sources = [root / args.identity]
    sources += [root / rel for rel in args.extra_identity if (root / rel).exists()]
    missing = [rel for rel in args.extra_identity if not (root / rel).exists()]
    for rel in missing:
        logger.info("extra identity %s: missing, skipped", rel)
    dist = identity_distances(sources, args.model)
    logger.info("distance table: %d pairs over %d datasets from %d source(s)",
                len(dist), len({d for pair in dist for d in pair}), len(sources))

    arms: dict[str, dict[str, float]] = {}
    for rel in args.arms:
        path = root / rel
        if not path.exists():
            logger.info("%s: missing, skipped", rel)
            continue
        arms[rel] = advantages(path, args.model)

    corrected: dict[str, dict[str, float]] = {}
    for spec in args.corrected:
        real_rel, _, placebo_rel = spec.partition(":")
        if not placebo_rel:
            raise SystemExit(f"--corrected wants REAL:PLACEBO, got {spec!r}")
        real, placebo = root / real_rel, root / placebo_rel
        if not (real.exists() and placebo.exists()):
            logger.info("corrected %s: missing an arm, skipped", spec)
            continue
        name = f"corrected({real_rel} - {placebo_rel})"
        corrected[name] = arms[name] = corrected_arm(real, placebo, args.model)

    # THE RESIDUAL. Two corrected arms differ only through which classes
    # like_for_like_advantage could average over, since the comparator itself
    # cancels. Reported, never asserted: it is small, and I have already once
    # mistaken small-and-stable for comparator independence.
    residual = None
    if len(corrected) > 1:
        names = list(corrected)
        base = corrected[names[0]]
        residual = {}
        for other in names[1:]:
            shared = sorted(set(base) & set(corrected[other]))
            residual[f"{names[0]} vs {other}"] = {
                "max_abs_per_dataset": max(
                    abs(base[ds] - corrected[other][ds]) for ds in shared),
                "datasets": len(shared)}
        for k, v in residual.items():
            logger.info("corrected-arm residual, %s: max |per-dataset| = %.6f",
                        k, v["max_abs_per_dataset"])

    report = {}
    for rel, adv in arms.items():
        report[rel] = analyse(args.model, dist, adv)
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
                                "extra_identity_sources": args.extra_identity,
                                "corrected_arm_residual": residual,
                                "arms": report})
    print(f"\nwrote {out / args.out}")


if __name__ == "__main__":
    main()
