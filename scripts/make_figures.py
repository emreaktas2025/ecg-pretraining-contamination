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


# The four cells of the estimand. Each is (label, path, key) where `key` is the
# top-level object the gap lives under -- run_probes nests per model under
# "models", run_placebo writes a single "placebo" object.
_GAP_CELLS = [
    ("original\ncomparator", "e2/probes.json", "models"),
    ("original\nplacebo", "e4/placebo.json", "placebo"),
    ("strong\ncomparator", "e2/probes_xresnet1d101.json", "models"),
    ("strong\nplacebo", "e4/placebo_xresnet1d101.json", "placebo"),
]


def _read_gap(rel: str, key: str):
    """(gap, lo, hi) for one cell, or None if that run has not landed yet."""
    path = results_root() / rel
    if not path.exists():
        return None
    obj = read_json(path)[key]
    if key == "models":
        obj = next(iter(obj.values()))
    # This figure plots gaps WITH their intervals, so a run that predates CI
    # reporting has nothing to draw here and is treated as absent rather than
    # as a point with no uncertainty. Every current run writes "ci".
    if "ci" not in obj:
        return None
    ci = obj["ci"]
    return obj["gap"], ci["lo"], ci["hi"]


def figure3() -> None:
    """The estimand under both comparators, real encoder against placebo.

    This is the figure the result actually needs. Figure 1 reads probes.json
    alone, so it can show neither the second comparator nor the placebo -- and
    the claim is not any single gap, it is how the four compare. A placebo that
    tracks the real arm means the estimand is measuring the datasets (or the
    comparator's behaviour on them) rather than pretraining, and only the
    side-by-side shows that.

    Draws whatever cells exist. The strong-comparator placebo lands hours after
    the rest, and a figure that refused until then would be unreadable exactly
    while it is most useful. An empty figure IS refused: it would look like a
    result rather than an absence.
    """
    if not any((results_root() / rel).exists() for _, rel, _ in _GAP_CELLS):
        raise FileNotFoundError(
            "figure3 needs at least one of "
            + ", ".join(rel for _, rel, _ in _GAP_CELLS)
            + f" under {results_root()}; none exists. Run scripts/run_probes.py "
              "and scripts/run_placebo.py first.")
    cells = [(label, _read_gap(rel, key)) for label, rel, key in _GAP_CELLS]
    if all(v is None for _, v in cells):
        # Files exist but none carries a "ci". Nothing to draw, and an axis of
        # four "not run" labels would read as a finding rather than an absence.
        print("figure3: no cell has a bootstrap CI to plot; skipping")
        return

    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    for i, (label, v) in enumerate(cells):
        if v is None:
            ax.text(i, 0, "not run", ha="center", va="center", fontsize=7,
                    style="italic", color="0.45", rotation=90)
            continue
        gap, lo, hi = v
        # Filled = real encoder, open = placebo, so the pairing survives
        # grayscale printing without relying on colour.
        placebo = "placebo" in label
        ax.errorbar(i, gap, yerr=[[gap - lo], [hi - gap]], fmt="o" if not placebo else "s",
                    color="black", markerfacecolor="none" if placebo else "black",
                    capsize=3, lw=1)
    ax.axhline(0, lw=0.8, color="k")
    ax.set_xticks(range(len(cells)), [label for label, _ in cells], fontsize=8)
    ax.set_xlim(-0.5, len(cells) - 0.5)
    ax.set_ylabel("in-corpus $-$ held-out advantage")
    fig.tight_layout()
    fig.savefig(OUT / "figure3.pdf")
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



def _models_in(rows: list[dict]) -> list[str]:
    """Model names present in an E3 row list, in stable order.

    One panel per model, never a pooled box: ecg_fm's and hubert_ecg's rows are
    AUROCs over two different embedding spaces, and pooling them makes each box
    a mixture of the two while the axis still says "same embeddings". Their
    identity medians differ by about 7 points, so the mixture is not a
    measurement of anything.
    """
    return sorted({r["model"] for r in rows if "model" in r})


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
    models = _models_in(rows)
    n_excluded = 0
    panels = []
    for model in models:
        model_rows = [r for r in rows if r.get("model") == model]
        ident, n_ident = _finite_cells(model_rows, "identity_auroc")
        diag, n_diag = _finite_cells(model_rows, "diagnosis_auroc")
        for name, values in (("identity_auroc", ident), ("diagnosis_auroc", diag)):
            if not values:
                raise ValueError(
                    f"every {name} cell for model {model!r} in "
                    "results/e3/identity.json is null or non-finite -- an empty "
                    "arm is not a figure. Check run_identity.py's output for "
                    "this model.")
        n_excluded += n_ident + n_diag
        panels.append((model, ident, diag))

    fig, axes = plt.subplots(1, len(panels), figsize=(5.5, 3.2), sharey=True)
    if len(panels) == 1:
        axes = [axes]
    for ax, (model, ident, diag) in zip(axes, panels):
        ax.boxplot([ident, diag], tick_labels=["identity", "diagnosis"])
        ax.axhline(0.5, ls="--", lw=0.8, color="k")
        ax.set_title(model, fontsize=9)
    axes[0].set_ylabel(_ylabel(n_excluded))
    fig.tight_layout()
    fig.savefig(OUT / "figure2.pdf")
    plt.close(fig)


if __name__ == "__main__":
    figure1()
    figure2()
    figure3()
    print(f"wrote figures to {OUT}")
