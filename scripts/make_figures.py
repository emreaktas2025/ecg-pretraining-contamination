"""Figure 1: advantage over baseline, in-corpus vs held-out.
   Figure 2: dataset-identity AUROC vs diagnosis AUROC, same embeddings.

Both figures target ML4H's 4-page limit at one-column width and must stay
legible in grayscale (reviewers may print or read on e-ink) -- in-corpus vs.
held-out is distinguished by marker shape (circle vs. triangle), not colour
alone, and figures are kept small (~5.5 x 3.2 in).
"""
import math

import matplotlib

from ecgcontam.paths import results_root
from ecgcontam.serialize import read_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = results_root() / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def figure1() -> None:
    # read_json rejects the bare NaN/Infinity tokens json.loads would happily
    # accept, so a hand-edited or legacy probes.json cannot put a non-finite
    # headline number onto Figure 1 as a silently absent point.
    data = read_json(results_root() / "e2" / "probes.json")
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    for i, (model, r) in enumerate(data["models"].items()):
        ax.scatter([i - 0.1] * len(r["in_corpus"]), list(r["in_corpus"].values()),
                   marker="o", color="black", facecolors="none",
                   label="in-corpus" if i == 0 else None)
        ax.scatter([i + 0.1] * len(r["held_out"]), list(r["held_out"].values()),
                   marker="^", color="black",
                   label="held-out" if i == 0 else None)
    ax.axhline(0, lw=0.8, color="k")
    ax.set_xticks(range(len(data["models"])), list(data["models"]))
    ax.set_ylabel("macro-AUROC advantage over baseline")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "figure1.pdf")
    plt.close(fig)


def _finite_cells(rows: list[dict], key: str) -> tuple[list[float], int]:
    """Values for ``key`` that are finite numbers, plus how many were excluded
    because the cell was ``null`` -- deliberately written by
    ``serialize.nullify_non_finite`` for a class no arm could score, see
    ``run_identity.py`` -- or otherwise non-finite.

    Dropping those cells silently would show a reader a truncated
    distribution with no sign anything was missing; the excluded count is
    returned so the caller can say so.
    """
    raw = [r[key] for r in rows if key in r]
    finite = [v for v in raw if v is not None and math.isfinite(v)]
    return finite, len(raw) - len(finite)


def _ylabel(n_excluded: int) -> str:
    label = "AUROC (same embeddings, same PCA-50 pipeline)"
    if n_excluded:
        cell = "cell" if n_excluded == 1 else "cells"
        label += f" -- {n_excluded} non-finite {cell} excluded"
    return label


def figure2() -> None:
    """Both boxes come from run_identity.py, where identity and diagnosis are
    measured on the same embeddings under the same StandardScaler -> PCA-50 ->
    LogisticRegression pipeline (rows carry pipeline="pca50"). Plotting a
    diagnosis number produced by a different pipeline on these shared axes
    would compare preprocessing, not decodability -- see run_identity's
    docstring for why that number differs from E2's probe.

    A cell can legitimately be ``null``: ``run_identity.py`` passes its rows
    through ``nullify_non_finite`` before writing, so a class no arm could
    score for a given dataset comes back as JSON ``null`` rather than sinking
    the whole E3 table. That is a real, reportable outcome, not a bug -- so
    it is dropped from the plotted distribution (never plotted as a point,
    never left in to crash the boxplot) and the exclusion count is folded
    into the y-axis label so a reader is never shown a silently truncated
    distribution. An arm that is null in EVERY row has nothing to plot at
    all, which is an error worth raising loudly rather than rendering an
    empty box.
    """
    rows = read_json(results_root() / "e3" / "identity.json")
    ident, n_ident_excluded = _finite_cells(rows, "identity_auroc")
    diag, n_diag_excluded = _finite_cells(rows, "diagnosis_auroc")
    for name, values in (("identity_auroc", ident), ("diagnosis_auroc", diag)):
        if not values:
            raise ValueError(
                f"every {name} cell in results/e3/identity.json is null or "
                "non-finite -- an empty arm is not a figure. Check "
                "run_identity.py's output for this model.")

    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.boxplot([ident, diag], tick_labels=["dataset identity", "diagnosis"])
    ax.axhline(0.5, ls="--", lw=0.8, color="k")
    ax.set_ylabel(_ylabel(n_ident_excluded + n_diag_excluded))
    fig.tight_layout()
    fig.savefig(OUT / "figure2.pdf")
    plt.close(fig)


if __name__ == "__main__":
    figure1()
    figure2()
    print(f"wrote figures to {OUT}")
