"""Figure 1: advantage over baseline, in-corpus vs held-out.
   Figure 2: dataset-identity AUROC vs diagnosis AUROC, same embeddings.

Both figures target ML4H's 4-page limit at one-column width and must stay
legible in grayscale (reviewers may print or read on e-ink) -- in-corpus vs.
held-out is distinguished by marker shape (circle vs. triangle), not colour
alone, and figures are kept small (~5.5 x 3.2 in).
"""
import matplotlib

from ecgcontam.paths import results_root
from ecgcontam.serialize import read_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (must follow matplotlib.use)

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


def figure2() -> None:
    """Both boxes come from run_identity.py, where identity and diagnosis are
    measured on the same embeddings under the same StandardScaler -> PCA-50 ->
    LogisticRegression pipeline (rows carry pipeline="pca50"). Plotting a
    diagnosis number produced by a different pipeline on these shared axes
    would compare preprocessing, not decodability -- see run_identity's
    docstring for why that number differs from E2's probe."""
    rows = read_json(results_root() / "e3" / "identity.json")
    ident = [r["identity_auroc"] for r in rows if "identity_auroc" in r]
    diag = [r["diagnosis_auroc"] for r in rows if "diagnosis_auroc" in r]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.boxplot([ident, diag], tick_labels=["dataset identity", "diagnosis"])
    ax.axhline(0.5, ls="--", lw=0.8, color="k")
    ax.set_ylabel("AUROC (same embeddings, same PCA-50 pipeline)")
    fig.tight_layout()
    fig.savefig(OUT / "figure2.pdf")
    plt.close(fig)


if __name__ == "__main__":
    figure1()
    figure2()
    print(f"wrote figures to {OUT}")
