"""The paper's exhibits, at submission quality.

Three figures, each earning its place against a 4-page limit:

**ceiling.pdf** -- comparator performance and foundation-model advantage side
by side, per dataset. Six of seven datasets sit within 0.034 of a perfect
comparator score and have advantages within +/-0.007 of zero; the one dataset
with real headroom has the only real advantage. That is why the near-zero
estimand cannot distinguish "no contamination effect" from "no room to measure
one" -- the motivation for the label-budget experiment.

Deliberately NOT a scatter with a fitted line and an r value. Pearson over the
seven datasets is +0.98, but Spearman is +0.39, and dropping the single
high-headroom dataset takes Pearson to +0.59 and Spearman to +0.03. The
relationship is one point, so the figure reports the description and not a
coefficient.

**gaps.pdf** -- the estimand under both comparators, real encoder against
random-init placebo, with patient-level bootstrap intervals. The reader's
question is whether each real arm separates from its own placebo, so the pairs
sit adjacent and the intervals are the point. Filled = real, open = placebo.

**label_fraction.pdf** -- the estimand across label budgets, real and placebo.
Written only when the sweep has landed.

Everything that carries meaning is encoded by position, shape or fill, never by
hue: these print in greyscale with no information lost. See ecgcontam.figstyle.
"""
import argparse

import matplotlib.pyplot as plt

from ecgcontam.figstyle import (
    ACCENT,
    FULL_WIDTH,
    HALF_WIDTH,
    INK,
    MUTED,
    RULE,
    strip_axes,
    use_paper_style,
    zero_rule,
)
from ecgcontam.paths import results_root
from ecgcontam.serialize import read_json


def _out_dir():
    """Resolved per call, not at import: ecgcontam.paths reads the environment
    (and the cwd) at call time, and the tests import this module after
    chdir-ing. A module-level constant would bind the wrong directory."""
    d = results_root() / "figures"
    d.mkdir(parents=True, exist_ok=True)
    return d

# Shorter forms for plotting; the paper's prose uses the same names.
LABEL = {"ptbxl": "PTB-XL", "cpsc": "CPSC", "cpsc_extra": "CPSC-Extra",
         "chapman": "Chapman", "ningbo": "Ningbo", "georgia": "Georgia",
         "code15": "CODE-15%"}


def _advantages(probes: dict, model: str = "ecg_fm") -> dict[str, float]:
    row = probes["models"][model]
    return {**row["in_corpus"], **row["held_out"]}


def ceiling(probes_path: str = "e2/probes_xresnet1d101.json") -> None:
    """Comparator performance and foundation-model advantage, per dataset.

    Two panels sharing a dataset axis rather than one scatter with a fitted
    line. The scatter version invited a correlation claim the data does not
    support: Pearson r over the seven datasets is +0.98, but Spearman rho is
    +0.39, and removing the single high-headroom dataset drops Pearson to +0.59
    and rho to +0.03. The apparent relationship is one point, so no line is
    drawn and no coefficient is reported.

    What the panels show instead is the descriptive fact that motivates the
    label-budget experiment: where the comparator is at ceiling (left), the
    advantage is at zero (right), and only the one dataset with real headroom
    departs from either.
    """
    data = read_json(results_root() / probes_path)
    base = data["baselines"]["ecg_fm"]
    adv = _advantages(data)
    held_out = set(data["models"]["ecg_fm"]["held_out"])

    # Most headroom at the top: the reader should meet the exception first.
    ds = sorted(adv, key=lambda d: base[d]["macro"])
    ypos = list(range(len(ds)))
    lead = max(ds, key=lambda d: adv[d])

    use_paper_style()
    fig, (axl, axr) = plt.subplots(
        1, 2, figsize=(FULL_WIDTH, 2.2), sharey=True,
        gridspec_kw={"wspace": 0.08, "width_ratios": [1, 1]})

    for ax in (axl, axr):
        strip_axes(ax, left=False)
        ax.tick_params(axis="y", length=0)

    for ax, values, ref in ((axl, [base[d]["macro"] for d in ds], 1.0),
                            (axr, [adv[d] for d in ds], 0.0)):
        ax.axvline(ref, lw=0.6, color=MUTED, zorder=0)
        for d, y, v in zip(ds, ypos, values):
            is_lead = d == lead
            # Stem from the reference line, so distance-from-ceiling and
            # distance-from-zero are both read as length, not position.
            ax.plot([ref, v], [y, y], lw=0.9,
                    color=ACCENT if is_lead else RULE, zorder=2)
            ax.scatter(v, y, s=24 if is_lead else 17,
                       marker="^" if d in held_out else "o",
                       facecolor=ACCENT if is_lead else "white",
                       edgecolor=ACCENT if is_lead else MUTED,
                       linewidth=0.9, zorder=3)

    axl.set_yticks(ypos)
    axl.set_yticklabels([LABEL[d] for d in ds], fontsize=7)
    for tick, d in zip(axl.get_yticklabels(), ds):
        tick.set_color(INK if d == lead else MUTED)

    axl.set_xlabel("comparator macro-AUROC")
    axr.set_xlabel("advantage over comparator")
    axl.set_xlim(0.86, 1.006)
    axl.invert_xaxis()          # ceiling on the right edge, adjacent to panel 2
    axr.set_xlim(-0.012, 0.045)
    # Headroom at the top of the plot, inside the axes so tight bbox keeps it.
    axl.set_ylim(-0.7, len(ds) - 0.15)
    axl.annotate("perfect", xy=(1.0, len(ds) - 0.45), xytext=(-4, 0),
                 textcoords="offset points", fontsize=6.5, color=MUTED,
                 ha="right", va="center", style="italic")
    axr.annotate("no advantage", xy=(0.0, len(ds) - 0.45), xytext=(5, 0),
                 textcoords="offset points", fontsize=6.5, color=MUTED,
                 ha="left", va="center", style="italic")
    # One dataset is held out, so it is direct-labelled rather than given a
    # legend box for a single entry.
    if held_out:
        only = min(held_out)
        axr.annotate("held out", xy=(adv[only], ds.index(only)),
                     xytext=(9, -1), textcoords="offset points",
                     fontsize=6, color=MUTED, ha="left", va="center")

    fig.savefig(_out_dir() / "ceiling.pdf")
    plt.close(fig)
    print(f"wrote {_out_dir() / 'ceiling.pdf'}  (n = {len(ds)}, no fit line by design)")


def _gap_ci(path: str, key: str):
    p = results_root() / path
    if not p.exists():
        return None
    obj = read_json(p)[key]
    if key == "models":
        obj = next(iter(obj.values()))
    ci = obj["ci"]
    return obj["gap"], ci["lo"], ci["hi"]


def gaps(out=None) -> None:
    """The estimand under both comparators, real encoder vs placebo.

    `out` overrides the default `<results>/figures/gaps.pdf`; the extension
    picks the format."""
    rows = [
        ("original comparator", "real",
         _gap_ci("e2/probes.json", "models")),
        ("original comparator", "placebo",
         _gap_ci("e4/placebo.json", "placebo")),
        ("strong comparator", "real",
         _gap_ci("e2/probes_xresnet1d101.json", "models")),
        ("strong comparator", "placebo",
         _gap_ci("e4/placebo_xresnet1d101.json", "placebo")),
    ]
    rows = [r for r in rows if r[2] is not None]
    if not rows:
        raise FileNotFoundError("no gap artifacts under results/; run E2 first")

    use_paper_style()
    fig, ax = plt.subplots(figsize=(HALF_WIDTH, 1.95))
    strip_axes(ax, left=False)
    zero_rule(ax, horizontal=False)

    # Tight within a comparator, loose between them: the reader's question is
    # "does real separate from its own placebo", so the pair must read as a
    # pair before the two comparators read as different rows.
    ypos = []
    for i, (_, arm, (gap, lo, hi)) in enumerate(rows):
        y = -(i // 2) * 1.85 - (i % 2) * 0.72
        ypos.append(y)
        real = arm == "real"
        ax.plot([lo, hi], [y, y], lw=1.1, color=INK if real else MUTED,
                solid_capstyle="round", zorder=2)
        ax.scatter(gap, y, s=26, marker="o",
                   facecolor=INK if real else "white",
                   edgecolor=INK if real else MUTED, linewidth=0.9, zorder=3)

    ax.set_yticks(ypos)
    ax.set_yticklabels([f"{arm}" for _, arm, _ in rows])
    ax.tick_params(axis="y", length=0)

    # Comparator names sit as group headings rather than repeating on every row.
    seen = set()
    for (comp, _, _), y in zip(rows, ypos):
        if comp in seen:
            continue
        seen.add(comp)
        ax.annotate(comp, xy=(0, y + 0.52), xycoords=("axes fraction", "data"),
                    xytext=(-56, 0), textcoords="offset points",
                    fontsize=7, color=INK, ha="left", va="center")

    ax.set_xlabel("in-corpus $-$ held-out advantage")
    ax.set_ylim(min(ypos) - 0.45, max(ypos) + 0.85)
    out = out or _out_dir() / "gaps.pdf"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"wrote {out}  ({len(rows)} of 4 cells)")


def _series(pattern: str, key: str, budgets):
    """Point estimate + CI per budget for one arm, skipping budgets not yet run."""
    out = []
    for n in budgets:
        v = _gap_ci(pattern.format(n=n), key)
        if v:
            out.append((n, *v))
    return out


def label_budget(budgets=(100, 300, 1000)) -> None:
    """The estimand across EQUAL per-dataset label budgets, real vs placebo.

    The full-label estimand is ceiling-limited -- six of seven comparators sit
    at 0.98-0.99, so neither arm can move -- and this is the figure that says
    whether the null survives where headroom exists.

    Budgets are absolute patient counts, identical for every dataset. A
    fractional budget was tried first and is not plotted as the primary: the
    estimand subtracts the held-out arm, that arm is CODE-15% at 30x the size
    of the smallest in-corpus dataset, and a fraction therefore hands it up to
    29x more labels than the datasets it is subtracted from. See
    ``label_fraction`` for the secondary version and why it is only ever read
    against its own placebo.

    The full-label result is drawn detached at the right rather than as a fifth
    point: at full labels each dataset uses all of its own patients, which is
    the maximally UNEQUAL budget, and joining it to the curve would imply a
    continuation of the same experiment.
    """
    real = _series("e2/probes_xresnet1d101_n{n}.json", "models", budgets)
    plac = _series("e4/placebo_xresnet1d101_n{n}.json", "placebo", budgets)
    if len(real) < 2:
        print(f"label_budget: only {len(real)} point(s); the sweep has not "
              "landed, skipping rather than drawing a one-point curve")
        return

    full_r = _gap_ci("e2/probes_xresnet1d101.json", "models")
    full_p = _gap_ci("e4/placebo_xresnet1d101.json", "placebo")

    use_paper_style()
    fig, ax = plt.subplots(figsize=(HALF_WIDTH, 2.5))
    strip_axes(ax)
    zero_rule(ax)

    for series, is_real in ((real, True), (plac, False)):
        if not series:
            continue
        xs = [s[0] for s in series]
        ax.fill_between(xs, [s[2] for s in series], [s[3] for s in series],
                        color=INK if is_real else MUTED,
                        alpha=0.10, linewidth=0, zorder=1)
        ax.plot(xs, [s[1] for s in series], lw=1.2 if is_real else 1.0,
                color=INK if is_real else MUTED, zorder=3)
        ax.scatter(xs, [s[1] for s in series], s=20, marker="o",
                   facecolor=INK if is_real else "white",
                   edgecolor=INK if is_real else MUTED, linewidth=0.9, zorder=4)
        ax.annotate("pretrained" if is_real else "random-init",
                    xy=(xs[-1], series[-1][1]), textcoords="offset points",
                    xytext=(5, 2), fontsize=6.5,
                    color=INK if is_real else MUTED)

    ax.set_xscale("log")
    ax.set_xticks([s[0] for s in real])
    ax.set_xticklabels([str(s[0]) for s in real])
    ax.set_xlabel("labelled patients per dataset")
    ax.set_ylabel("in-corpus $-$ held-out advantage")
    lo, hi = min(s[0] for s in real) * 0.7, max(s[0] for s in real)

    # The full-label arm, detached. Its budget is every dataset's own patient
    # count, so it is not a point on an equal-budget curve.
    if full_r:
        x_full = hi * 3.2
        ax.axvline(hi * 1.75, lw=0.6, color=RULE, zorder=0)
        for v, is_real in ((full_r, True), (full_p, False)):
            if not v:
                continue
            ax.plot([x_full, x_full], [v[1], v[2]], lw=1.1,
                    color=INK if is_real else MUTED, zorder=2)
            ax.scatter(x_full, v[0], s=20, marker="o",
                       facecolor=INK if is_real else "white",
                       edgecolor=INK if is_real else MUTED, linewidth=0.9,
                       zorder=4)
        ax.annotate("full\nlabels", xy=(x_full, 0), xytext=(0, -14),
                    textcoords="offset points", fontsize=6, color=MUTED,
                    ha="center", va="top")
        hi = x_full * 1.5
    ax.set_xlim(lo, hi)

    fig.savefig(_out_dir() / "label_budget.pdf")
    plt.close(fig)
    print(f"wrote {_out_dir() / 'label_budget.pdf'}  ({len(real)} equal-budget "
          f"points{', full-label reference' if full_r else ''})")


def label_fraction() -> None:
    """SECONDARY: the estimand across FRACTIONAL label budgets.

    Kept for the appendix and drawn only as a real/placebo PAIR. A fraction
    gives the held-out arm (CODE-15%, 102,385 patients) up to 29x the labels of
    the in-corpus datasets it is subtracted from, so the level of either curve
    is confounded with dataset size. What survives is the SEPARATION between
    them: a random-init encoder is subject to the same asymmetry, so the
    placebo absorbs it. The point estimate of the real arm alone -- the -0.0367
    the 1% run produced -- is not evidence about contamination and is never
    reported on its own.
    """
    fracs = [(0.01, "01"), (0.05, "05"), (0.10, "10"), (0.25, "25")]
    real = [(f, *v) for f, tag in fracs
            if (v := _gap_ci(f"e2/probes_xresnet1d101_lf{tag}.json", "models"))]
    plac = [(f, *v) for f, tag in fracs
            if (v := _gap_ci(f"e4/placebo_xresnet1d101_lf{tag}.json", "placebo"))]
    # One point is not a curve, and a real arm without its placebo is the error
    # the placebo exists to catch -- so this figure requires both.
    if len(real) < 2 or len(plac) < 2:
        print(f"label_fraction: {len(real)} real / {len(plac)} placebo "
              "point(s); the secondary sweep needs at least two matched pairs, "
              "skipping")
        return

    use_paper_style()
    fig, ax = plt.subplots(figsize=(HALF_WIDTH, 2.5))
    strip_axes(ax)
    zero_rule(ax)

    for series, is_real in ((real, True), (plac, False)):
        xs = [s[0] for s in series]
        ax.fill_between(xs, [s[2] for s in series], [s[3] for s in series],
                        color=INK if is_real else MUTED,
                        alpha=0.10, linewidth=0, zorder=1)
        ax.plot(xs, [s[1] for s in series], lw=1.2 if is_real else 1.0,
                color=INK if is_real else MUTED, zorder=3)
        ax.scatter(xs, [s[1] for s in series], s=20, marker="o",
                   facecolor=INK if is_real else "white",
                   edgecolor=INK if is_real else MUTED, linewidth=0.9, zorder=4)
        ax.annotate("pretrained" if is_real else "random-init",
                    xy=(xs[-1], series[-1][1]), textcoords="offset points",
                    xytext=(5, 2), fontsize=6.5,
                    color=INK if is_real else MUTED)

    ax.set_xscale("log")
    ax.set_xticks([s[0] for s in real])
    ax.set_xticklabels([f"{s[0]:.0%}" for s in real])
    ax.set_xlabel("fraction of each dataset's patients")
    ax.set_ylabel("in-corpus $-$ held-out advantage")
    ax.set_xlim(min(s[0] for s in real) * 0.75,
                max(s[0] for s in real) * 1.9)
    fig.savefig(_out_dir() / "label_fraction.pdf")
    plt.close(fig)
    print(f"wrote {_out_dir() / 'label_fraction.pdf'}  ({len(real)} pairs; "
          "SECONDARY -- levels are size-confounded, read the separation only)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", choices=("ceiling", "gaps", "label_budget",
                                       "label_fraction"),
                    help="render a single figure instead of all of them")
    args = ap.parse_args()
    for name, fn in (("ceiling", ceiling), ("gaps", gaps),
                     ("label_budget", label_budget),
                     ("label_fraction", label_fraction)):
        if args.only in (None, name):
            fn()


if __name__ == "__main__":
    main()
