"""Shared figure style for the paper's exhibits.

Design constraints, in priority order:

1. **Grayscale-native, not grayscale-safe.** Reviewers print, and ML4H is read
   on e-ink as often as on a screen. Every distinction that carries meaning is
   encoded by position, marker shape, or fill (filled vs open) -- never by hue
   alone. Colour is a single accent used for emphasis; removing it entirely
   loses no information. This is why there is no categorical palette here to
   validate: no two series are told apart by colour.

2. **Recessive chrome.** Hairline axes on the left and bottom only, no top or
   right spine, no box, no dashed gridlines. The data is the darkest thing on
   the page.

3. **Selective direct labels.** Seven scatter points get dataset names because
   identity IS the reader's question there; nothing gets a printed value that
   the axis already carries.

4. **Serif text, to sit inside a Times-set paper** without looking like a
   pasted-in screenshot, which is exactly what default matplotlib looks like.

Sizes assume ML4H's single-column text block: FULL_WIDTH spans it, HALF_WIDTH
lets two figures sit side by side in one figure environment, which is worth
roughly half a page against a 4-page limit.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FULL_WIDTH = 6.5
HALF_WIDTH = 3.25

# One accent, used only for emphasis; everything else is ink or rule grey.
INK = "#1a1a1a"
MUTED = "#8a8a8a"
RULE = "#c9c9c9"
ACCENT = "#8c1d18"     # deep brick: distinct from ink in print, dark in greyscale


def use_paper_style() -> None:
    """Apply the shared rcParams. Idempotent; call before creating a figure."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.edgecolor": RULE,
        "axes.linewidth": 0.6,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.grid": False,
        "legend.frameon": False,
        "figure.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,     # embed TrueType; avoids Type-3 rejection at venues
        "ps.fonttype": 42,
    })


def strip_axes(ax, left: bool = True, bottom: bool = True) -> None:
    """Remove the top/right spines and push the rest back to hairlines."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side, keep in (("left", left), ("bottom", bottom)):
        ax.spines[side].set_visible(keep)
        if keep:
            ax.spines[side].set_color(RULE)
    ax.tick_params(direction="out", pad=2)


def zero_rule(ax, horizontal: bool = True) -> None:
    """A reference line at zero, drawn as chrome rather than as data."""
    draw = ax.axhline if horizontal else ax.axvline
    draw(0, lw=0.6, color=MUTED, zorder=0)
