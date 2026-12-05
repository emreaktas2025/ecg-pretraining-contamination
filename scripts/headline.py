"""Rebuild the README's headline table and figure from saved result files.

    uv run python scripts/headline.py

Reads results/e2 and results/e4 only. No GPU, no cluster, no training.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from make_paper_figures import _gap_ci, gaps  # noqa: E402

# (comparator, real-arm file, placebo file). One thing changes per row.
ROWS = [
    ("SmallResNet1d, original recipe, batch 32",
     "e2/probes.json", "e4/placebo.json"),
    ("SmallResNet1d, strong recipe, batch 32",
     "e2/probes_small_strong_b32.json", "e4/placebo_small_strong_b32.json"),
    ("SmallResNet1d, strong recipe, batch 128",
     "e2/probes_small_strong_b128.json", "e4/placebo_small_strong_b128.json"),
    ("xresnet1d101, strong recipe, batch 128",
     "e2/probes_xresnet1d101.json", "e4/placebo_xresnet1d101.json"),
]


def headline_rows() -> list[dict]:
    """One dict per comparator: the gap for the real model, for its placebo,
    and the difference between the two."""
    rows = []
    for comparator, real, placebo in ROWS:
        delta = _gap_ci(real, "models")[0]
        plac = _gap_ci(placebo, "placebo")[0]
        rows.append({"comparator": comparator, "delta": delta,
                     "placebo": plac, "difference": delta - plac})
    return rows


def main() -> None:
    print("| comparator | real model | placebo | difference |")
    print("|---|---|---|---|")
    for r in headline_rows():
        print(f"| {r['comparator']} | {r['delta']:+.4f} | {r['placebo']:+.4f} "
              f"| {r['difference']:+.4f} |")
    gaps(out=pathlib.Path("results") / "figures" / "headline.png")


if __name__ == "__main__":
    main()
