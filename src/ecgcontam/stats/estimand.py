"""The pre-registered primary estimand (spec section 6).

gap = mean(advantage over baseline | in-corpus) - mean(advantage | held-out)

Positive means contamination inflates the reported foundation-model advantage.

The advantage itself is **per-class over the intersection of classes scorable
in both arms** -- never a difference of two macro averages. See
``like_for_like_advantage``.
"""
from collections.abc import Mapping

import numpy as np

from ..labels import CLASSES


def like_for_like_advantage(fm: Mapping[str, float],
                            baseline: Mapping[str, float]) -> float:
    """Mean per-class (foundation model - baseline) AUROC over the classes that
    are scorable in BOTH arms.

    Why not ``fm["macro"] - baseline["macro"]``: each macro averages only its
    OWN non-NaN classes, and the two arms do not share an evaluation
    population -- the probe is 5-fold out-of-fold over all N records, the
    baseline a single 20% ``GroupShuffleSplit`` holdout. A class can therefore
    be degenerate (single-valued, hence unscorable) in the baseline's small
    holdout while remaining perfectly scorable in the probe's OOF predictions.
    The two macros are then built from different class sets and their
    difference is not an advantage at all.

    Worked example, the exact one the reviewer measured. Suppose 1dAVb and
    RBBB score 0.80 in both arms, and LBBB scores 0.60 in the probe but is
    degenerate (NaN) in the baseline's holdout:

        fm macro      = mean(0.80, 0.80, 0.60) = 0.7333
        baseline macro= mean(0.80, 0.80)       = 0.8000
        naive         = -0.0667      <- a spurious deficit
        like-for-like = mean(0.80-0.80, 0.80-0.80) = 0.0000

    The two arms are genuinely equivalent on every class both can score, so
    the advantage is zero. The bias is worst on rare-class datasets -- i.e.
    asymmetric across exactly the two arms (in-corpus vs. held-out) that form
    the estimand, so it does not cancel.

    An empty intersection means the estimand is undefined for this dataset.
    That is an error, not a zero: raising here is what stops a NaN or a
    fabricated 0.0 from reaching the headline.
    """
    shared = [c for c in CLASSES
              if c in fm and c in baseline
              and np.isfinite(fm[c]) and np.isfinite(baseline[c])]
    if not shared:
        raise ValueError(
            "no class is scorable in both the probe and the baseline, so the "
            "advantage is undefined; scorable in probe="
            f"{sorted(c for c in CLASSES if c in fm and np.isfinite(fm[c]))}, "
            "in baseline="
            f"{sorted(c for c in CLASSES if c in baseline and np.isfinite(baseline[c]))}"
        )
    return float(np.mean([fm[c] - baseline[c] for c in shared]))


def contamination_gap(in_corpus: dict[str, float], held_out: dict[str, float]) -> float:
    """mean(in-corpus advantage) - mean(held-out advantage).

    Refuses to return a non-finite value. A dataset that is all-negative for
    every class (spec section 3.2 explicitly RETAINS such records) yields a NaN
    macro AUROC, and a single NaN advantage propagates straight through this
    mean into the paper's headline number -- where ``json.dumps`` would write a
    bare ``NaN`` token (invalid JSON per RFC 8259) and ``figure1`` would render
    it without complaint. A NaN gap is an error condition to surface loudly at
    the point the estimand is assembled, never a number to serialize or plot.
    See also ``ecgcontam.serialize``, the second line of defence.
    """
    if not in_corpus or not held_out:
        raise ValueError("both partitions must be non-empty; see spec section 3.1")
    _require_finite(in_corpus, "in_corpus")
    _require_finite(held_out, "held_out")
    gap = float(np.mean(list(in_corpus.values())) - np.mean(list(held_out.values())))
    if not np.isfinite(gap):
        raise ValueError(
            f"contamination_gap is non-finite ({gap}); refusing to report it")
    return gap


def _require_finite(partition: Mapping[str, float], side: str) -> None:
    bad = {k: v for k, v in partition.items() if not np.isfinite(v)}
    if bad:
        raise ValueError(
            f"non-finite advantage in the {side} partition: {bad}. A NaN "
            "advantage means at least one dataset had no class scorable in "
            "both arms (e.g. an all-negative dataset, which spec section 3.2 "
            "retains). Fix or exclude the dataset -- do not average over it."
        )
