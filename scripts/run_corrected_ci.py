"""An interval for the placebo-corrected estimand, which never had one.

THE GAP THIS FILLS. Every headline in this study is a gap Delta reported with a
patient-level bootstrap interval. But the quantity the paper's argument turns
on is Delta - Delta_placebo, and that was reported as a bare point estimate
everywhere it appeared: +0.0022 on CODE-15%, +0.0376 on SPH, -0.045 on ST-MEM.
A reviewer asking "is +0.0376 distinguishable from +0.0022?" had nothing in the
paper to answer with, and the honest answer might well have been no.

WHY IT CANNOT BE READ OFF THE TWO INTERVALS. The obvious move -- subtract the
endpoints -- assumes the arms are independent. They are the opposite of
independent: a real arm and its placebo are scored on the SAME resampled
patients in every replicate, differ only in which encoder produced the probe
embeddings, and share their comparator predictions exactly. Their gaps move
together, so differencing endpoints inflates the width badly.

WHAT THIS DOES. It differences the two arms REPLICATE BY REPLICATE, which is
valid because the bootstrap's patient draws depend on the seed, the replicate
count and the datasets' patient arrays -- and on nothing about the encoder. It
refuses any pair whose recorded draw fingerprints differ rather than assuming
that (see ecgcontam.stats.bootstrap.paired_gap_ci).

NO NEW MODEL FITS. It reads the stored replicates out of artifacts on disk.
Arms written before replicate storage existed carry none, and are reported as
needing a re-run rather than silently skipped.

-------------------------------------------------------------------------
HOW THESE INTERVALS MAY BE READ, written down BEFORE the first one was seen.
-------------------------------------------------------------------------

Committing to this in advance because the SPH number is the one result in
this study pointing toward contamination, an interval that excludes zero is
the most over-readable object a paper can contain, and the author of this
comment has retracted three claims today for letting a result choose its own
interpretation.

WHAT AN INTERVAL EXCLUDING ZERO WOULD MEAN. That the pretrained encoder's
advantage over its own random-init twin is smaller on the held-out corpus
than on the in-corpus mean, by more than PATIENT-LEVEL sampling noise within
the datasets actually used. Nothing else.

WHAT IT WOULD NOT MEAN, and none of these become true at any width:

  - Not that the difference is caused by corpus membership. The bootstrap
    resamples patients, not corpora, not models, not label schemes.
  - Not that it generalises to other held-out corpora. This is the
    limitation corrected in the paper today: arm length does not buy
    between-corpus variability at any length, and the one time we exchanged
    the corpus the quantity moved by a factor of seventeen. An interval
    computed within a corpus cannot speak about the choice of corpus.
  - Not that SPH's interval and CODE-15%'s are comparable as evidence. SPH
    was chosen after the primary result was seen; CODE-15% was not. A
    tighter interval on a post-hoc corpus is a more precise measurement of
    something we went looking for.
  - Not a p-value, and not a test. The pre-registration makes every
    comparison other than the primary estimand descriptive.

WHAT WOULD ACTUALLY CHANGE THE PAPER'S CLAIM. A second post-hoc corpus with
a record-scope absence claim, a prediction registered before it was scored,
and a matched placebo. We have not run one, and no interval computed here
substitutes for it.

If a reader can restate the SPH result without using the word "contamination",
the paper has reported it correctly.
"""
from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from ecgcontam.paths import results_root  # noqa: E402
from ecgcontam.serialize import write_json  # noqa: E402
from ecgcontam.stats.bootstrap import paired_gap_ci  # noqa: E402

logger = logging.getLogger("corrected_ci")

# The pairs the paper reports a placebo-corrected number for. Named rather than
# globbed: a glob would pair arms that never shared a comparator, and the
# fingerprint check would then reject them one by one with no indication that
# the pairing itself was wrong.
PAIRS = [
    ("code15 / reference comparator",
     "e2/probes.json", "e4/placebo.json", "ecg_fm"),
    ("code15 / strong comparator",
     "e2/probes_xresnet1d101.json", "e4/placebo_xresnet1d101.json", "ecg_fm"),
    ("sph / reference comparator",
     "sph/replication.json", "sph/replication_placebo.json", None),
    ("sph / strong comparator",
     "sph/replication_xresnet1d101.json",
     "sph/replication_placebo_xresnet1d101.json", None),
    ("st_mem / strong comparator",
     "e2/probes_st_mem_xresnet1d101.json",
     "e4/placebo_st_mem_xresnet1d101.json", "st_mem"),
]


def load_ci(path: pathlib.Path, model: str | None) -> dict:
    """The bootstrap interval node of an artifact, whichever shape it is.

    ``model`` selects the row in a multi-model probes artifact and is ignored
    by the single-arm shapes, which carry exactly one.
    """
    d = json.loads(path.read_text())
    if "models" in d:
        if model is None:
            raise KeyError(f"{path} holds several models; name one")
        node = d["models"][model]
    elif "placebo" in d:
        node = d["placebo"]
    elif "replication" in d:
        node = d["replication"]
    else:
        raise KeyError(f"{path} carries no estimand arm")
    return node["ci"]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", nargs="*", default=None, metavar="NAME",
                    help="subset of the named pairs; default is all of them")
    ap.add_argument("--extra", nargs="*", default=[],
                    metavar="NAME:REAL:PLACEBO[:MODEL]",
                    help="an additional pair, for arms added after this list")
    ap.add_argument("--out", default="corrected_ci.json")
    args = ap.parse_args()

    root = results_root()
    wanted = list(PAIRS)
    for spec in args.extra:
        parts = spec.split(":")
        if len(parts) not in (3, 4):
            raise SystemExit(f"--extra wants NAME:REAL:PLACEBO[:MODEL], got {spec!r}")
        name, real, placebo = parts[:3]
        wanted.append((name, real, placebo, parts[3] if len(parts) == 4 else None))
    if args.pairs:
        wanted = [row for row in wanted if row[0] in set(args.pairs)]
        if not wanted:
            raise SystemExit(f"no pair matched {args.pairs}")

    report, needs_rerun = {}, []
    for name, real_rel, placebo_rel, model in wanted:
        real_p, placebo_p = root / real_rel, root / placebo_rel
        if not (real_p.exists() and placebo_p.exists()):
            logger.info("%-32s missing an artifact, skipped", name)
            continue
        try:
            paired = paired_gap_ci(load_ci(real_p, model),
                                   load_ci(placebo_p, model))
        except KeyError as exc:
            # An arm bootstrapped before replicates were stored. This is a
            # re-run, not a defect, and saying so is more useful than a skip.
            needs_rerun.append({"pair": name, "reason": str(exc),
                                "real": real_rel, "placebo": placebo_rel})
            logger.info("%-32s no replicates on disk -- re-run both arms", name)
            continue
        report[name] = {"real": real_rel, "placebo": placebo_rel,
                        "model": model, **paired}
        logger.info("%-32s %+.4f  [%+.4f, %+.4f]  %s  (paired %d/%d)",
                    name, paired["point"], paired["lo"], paired["hi"],
                    "covers zero" if paired["covers_zero"] else "EXCLUDES zero",
                    paired["paired_replicates"], paired["b"])

    if not report:
        raise SystemExit(
            "no pair yielded an interval; refusing to write an artifact that "
            "would look like a completed analysis. "
            + (f"{len(needs_rerun)} pair(s) need their arms re-run with "
               "replicate storage." if needs_rerun else ""))

    out = results_root() / "e12"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / args.out, {"pairs": report, "needs_rerun": needs_rerun})
    print(f"\nwrote {out / args.out}")


if __name__ == "__main__":
    main()
