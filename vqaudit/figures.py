"""Figures of the paper.

Each figure exists to support a specific claim, and is named after it.
Nothing decorative: if a figure does not change what the reader believes, it
should go.
"""
from __future__ import annotations

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from vqaudit.paths import FIGURES_DIR  # noqa: E402

FIG_DIR = FIGURES_DIR

# Sober palette, legible in greyscale, which is how it gets printed.
INK = "#1a1a1a"
ACCENT = "#b2182b"
MUTED = "#7f7f7f"
LIGHT = "#cfcfcf"
# Grey for lettering: MUTED on white has a contrast of 4.0:1, below the 4.5:1
# that the journal asks for; this one has 7.0:1.
MUTED_TEXT = "#595959"

# Figures are drawn at the size at which they are printed, so that lettering
# keeps its nominal 8 pt. Widths in inches of one column and of the full page
# of the journal template.
COLUMN = 2.99
PAGE = 6.29
LETTERING = 8


def _setup():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": LETTERING,
        "axes.labelsize": LETTERING,
        "xtick.labelsize": LETTERING,
        "ytick.labelsize": LETTERING,
        "legend.fontsize": LETTERING,
        # TrueType instead of Type 3, so that the fonts are embedded as such.
        "pdf.fonttype": 42,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
        # No tight bounding box: it would change the width, and with it the
        # size of the lettering once printed.
        "figure.constrained_layout.use": True,
    })
    FIG_DIR.mkdir(exist_ok=True)


def _save(fig, name):
    # Without the creation date, redrawing an unchanged figure gives the same file.
    fig.savefig(FIG_DIR / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(FIG_DIR / f"{name}.png")
    plt.close(fig)
    return FIG_DIR / f"{name}.pdf"


def figure_weight_blocks(weights_by_date: dict[str, np.ndarray], labels: list[str],
                         name="weight_blocks"):
    """The portfolio is a union of intervals of the asset list.

    A heat map of weights by date. What should be visible at a glance are
    contiguous horizontal bands: the map selects stretches of the order in which
    the assets are listed, not individual assets for their properties.
    """
    _setup()
    dates = list(weights_by_date)
    matrix = np.array([weights_by_date[d] for d in dates]).T

    fig, ax = plt.subplots(figsize=(COLUMN, 0.16 * len(labels) + 1.15))
    im = ax.imshow(matrix, aspect="auto", cmap="Greys", vmin=0,
                   interpolation="nearest")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    step = max(1, len(dates) // 8)
    ax.set_xticks(range(0, len(dates), step))
    ax.set_xticklabels([dates[i] for i in range(0, len(dates), step)],
                       rotation=90)
    ax.set_ylabel("asset, in wire order")
    fig.colorbar(im, ax=ax, label="weight", fraction=0.05, pad=0.02)
    return _save(fig, name)


def figure_permutation(perm_returns: np.ndarray, alphabetical: float,
                       method_spread: float, name="permutation"):
    """The order of the tickers moves more than the difference between methods.

    The distribution under permutation is drawn and, over it, the band that
    separates the methods compared in the audited study. If that band fits
    comfortably inside the distribution, the comparison does not distinguish
    methods.
    """
    _setup()
    fig, ax = plt.subplots(figsize=(COLUMN, 2.3))

    counts, _, _ = ax.hist(perm_returns * 100, bins=18, color=LIGHT,
                           edgecolor=MUTED, linewidth=0.6)
    ax.axvline(alphabetical * 100, color=ACCENT, linewidth=1.6,
               label="alphabetical order")

    # The annotation goes in a clear band ABOVE the tallest bar. Anchoring it to
    # a fraction of ylim, as an earlier version did, put it on top of the bars:
    # ylim is set by the tallest bar, so 0.86 of that limit falls inside the data
    # whenever a tall bar is nearby.
    ceiling = counts.max()
    ax.set_ylim(0, ceiling * 1.3)
    band = ceiling * 1.12

    centre = float(np.median(perm_returns)) * 100
    # The bar is named in the legend and not next to it: its length depends on
    # the universe and may leave no room on either side.
    ax.plot([centre - method_spread * 50, centre + method_spread * 50], [band, band],
            color=INK, linewidth=1.1, marker="|", markersize=6,
            label=f"1/N vs. mean-variance: {method_spread*100:.1f} points")

    ax.set_xlabel("mean annual return (%)")
    ax.set_ylabel("permutations")
    # Above the axes: inside, it would cover the bars.
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    return _save(fig, name)


def figure_budget(budgets, sharpe, equal_fraction, reference_sharpe,
                  paper_budget=100, name="budget"):
    """An undocumented decision moves the result from one extreme to the other.

    Two axes: the Sharpe ratio and how closely the portfolio resembles 1/N. The
    paper's budget is marked because it is an arbitrary point on the continuum,
    not an optimum.
    """
    _setup()
    fig, ax = plt.subplots(figsize=(COLUMN, 2.7))
    x = np.arange(len(budgets))

    ax.plot(x, sharpe, "o-", color=INK, linewidth=1.4, markersize=4,
            label="aggregate Sharpe")
    ax.axhline(reference_sharpe, color=MUTED, linestyle=":", linewidth=1.1,
               label="equal weight")
    ax.set_xticks(x)
    ax.set_xticklabels([str(b) for b in budgets])
    # The budgets are not equally spaced and the positions are: this is stated.
    ax.set_xlabel("optimiser steps (categorical, not to scale)")
    ax.set_ylabel("aggregate Sharpe")

    twin = ax.twinx()
    twin.plot(x, equal_fraction, "s--", color=ACCENT, linewidth=1.2, markersize=4,
              label="closeness to 1/N")
    twin.set_ylabel("fraction of the way to 1/N", color=ACCENT)
    twin.tick_params(axis="y", colors=ACCENT)
    twin.spines["right"].set_visible(True)
    twin.spines["right"].set_color(ACCENT)

    # Extra room above the second series, so that the two curves do not coincide.
    low, high = min(equal_fraction), max(equal_fraction)
    twin.set_ylim(low - 0.10 * (high - low), high + 0.22 * (high - low))

    if paper_budget in list(budgets):
        # Anchoring the label at min(sharpe) would put it where the two curves and
        # the equal-weight line cross, over the data. Headroom is opened above and
        # the label hangs from it, next to the vertical line.
        lo, hi = min(min(sharpe), reference_sharpe), max(sharpe)
        margin = (hi - lo) or 1.0
        ax.set_ylim(lo - 0.10 * margin, hi + 0.38 * margin)
        i = list(budgets).index(paper_budget)
        ax.axvline(i, color=INK, linewidth=0.8, alpha=0.35)
        ax.text(i + 0.12, hi + 0.35 * margin, "audited\nconfiguration",
                va="top", ha="left", color=INK)

    handles = ax.get_legend_handles_labels()[0] + twin.get_legend_handles_labels()[0]
    labels = ax.get_legend_handles_labels()[1] + twin.get_legend_handles_labels()[1]
    # Above the axes: at this width any position inside covers a curve.
    ax.legend(handles, labels, frameon=False, ncol=2, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), handlelength=1.8, columnspacing=1.0)
    return _save(fig, name)


def figure_noise_control(vqa_sharpe: float, noise_sharpe: np.ndarray,
                         equal_sharpe: float, name="noise_control"):
    """On the metric it optimises, the VQA is indistinguishable from noise."""
    _setup()
    fig, ax = plt.subplots(figsize=(COLUMN, 1.7))

    ax.scatter(noise_sharpe, np.zeros_like(noise_sharpe), s=34, color=LIGHT,
               edgecolor=MUTED, linewidth=0.6, zorder=2,
               label="noise matched on distance to 1/N")
    ax.scatter([equal_sharpe], [0], s=60, marker="D", color=MUTED, zorder=3,
               label="equal weight")
    ax.scatter([vqa_sharpe], [0], s=80, marker="*", color=ACCENT, zorder=4,
               label="VQA")

    ax.set_yticks([])
    ax.set_xlabel("aggregate Sharpe")
    ax.spines["left"].set_visible(False)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    return _save(fig, name)


def figure_noise_collapse(universes, name="noise_collapse"):
    """The trap: the circuit stops choosing and the Sharpe barely falls.

    It is the central figure of the paper, and that is why it carries both series
    together. The left one shows the portfolio going to 1/N; the right one, that
    the Sharpe does not notice. Separately, each looks like a minor result;
    together they say that the reported metric does not see the failure.

    `universes` is a list of (levels, fraction, sharpe, equal_sharpe), one row of
    panels each. Which universe is in which row is said in the caption.
    """
    _setup()
    fig, axes = plt.subplots(len(universes), 2, squeeze=False,
                             figsize=(PAGE, 1.85 * len(universes)))
    for row, (levels, fraction, sharpe, equal_sharpe) in zip(axes, universes):
        ax, bx = row
        x = np.arange(len(levels))

        ax.plot(x, fraction, "o-", color=ACCENT, linewidth=1.5, markersize=4)
        ax.axhline(1.0, color=MUTED, linestyle=":", linewidth=1.1)
        ax.text(0, 1.01, "equal weight", va="bottom", color=MUTED_TEXT)
        ax.set_ylim(0, 1.18)
        ax.set_ylabel("fraction of the way to 1/N")

        bx.plot(x, sharpe, "o-", color=INK, linewidth=1.5, markersize=4)
        bx.axhline(equal_sharpe, color=MUTED, linestyle=":", linewidth=1.1)
        # The line is labelled instead of using a legend: with the curve
        # descending from left to right, any legend box lands on the data.
        bx.text(0, equal_sharpe, "equal weight", va="bottom", color=MUTED_TEXT)
        span = max(sharpe) - min(sharpe)
        bx.set_ylim(min(equal_sharpe, min(sharpe)) - 0.25 * span,
                    max(sharpe) + 0.25 * span)
        bx.set_ylabel("aggregate Sharpe")

        for panel in row:
            panel.set_xticks(x)
            panel.set_xticklabels([f"{p:g}" for p in levels])
            panel.set_xlabel("depolarising noise p (categorical, not to scale)")
    for letter, panel in zip("abcdefgh", axes.flat):
        panel.set_title(letter, loc="left", fontsize=LETTERING, fontweight="bold")
    return _save(fig, name)


def figure_size_scaling(sizes, vqa, best_classical, equal, name="size_scaling",
                         min_variance=None, sd=None):
    """The circuit sits between 1/N and minimum variance at all sizes.

    `sd` is {series: standard deviation across draws}. The bars are that
    standard deviation, not a confidence interval: with five nested draws there
    is no basis for one, and the caption says so.
    """
    _setup()
    fig, ax = plt.subplots(figsize=(COLUMN, 2.9))
    x = np.asarray(sizes, dtype=float)
    sd = sd or {}
    top = min_variance if min_variance is not None else best_classical

    def series(y, key, fmt, color, label, **kw):
        if key in sd:
            ax.errorbar(x, y, yerr=sd[key], fmt=fmt, color=color, capsize=2,
                        elinewidth=0.8, label=label, **kw)
        else:
            ax.plot(x, y, fmt, color=color, label=label, **kw)

    ax.fill_between(x, equal, vqa, color=LIGHT, alpha=0.45)
    ax.fill_between(x, vqa, top, color=ACCENT, alpha=0.12)
    series(top, "min_variance", "s-", INK, "minimum variance", linewidth=1.4, markersize=4)
    if min_variance is not None:
        ax.plot(x, best_classical, "x", color=INK, markersize=5,
                label="best classical per draw")
    series(vqa, "vqa", "o-", ACCENT, "circuit", linewidth=1.5, markersize=4)
    series(equal, "equal_weight", "^:", MUTED, "equal weight", linewidth=1.2, markersize=4)

    ax.set_xlabel("number of assets")
    ax.set_ylabel("aggregate Sharpe")
    ax.set_xticks(x)
    # The legend goes ABOVE the axes: the series fill the whole box and any inner
    # position covered data.
    ax.legend(frameon=False, ncol=2, loc="lower center",
              bbox_to_anchor=(0.45, 1.0), handlelength=1.6, columnspacing=1.0)
    return _save(fig, name)


def figure_effort_robustness(arms, labels, name="effort_robustness"):
    """The classical control reaches the same optimum from anywhere. The
    circuit does not.

    `arms` is {name: [costs per configuration]}. The full distribution is drawn
    and not just the best, because the finding is not the minimum --which too--
    but the DISPERSION: the classical version of the map is robust to everything
    and the quantum one is fragile to everything.
    """
    _setup()
    fig, ax = plt.subplots(figsize=(COLUMN, 2.1))
    colours = [MUTED, LIGHT, ACCENT]
    for i, (key, values) in enumerate(arms.items()):
        v = np.asarray(values, dtype=float)
        y = np.full_like(v, i, dtype=float) + np.random.default_rng(i).normal(0, 0.06, len(v))
        ax.scatter(v, y, s=13, color=colours[i % len(colours)],
                   edgecolor=INK, linewidth=0.4, alpha=0.75, zorder=2)
        ax.scatter([v.min()], [i], s=70, marker="|", color=INK, zorder=3,
                   linewidth=1.6)
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("training cost (lower is better)")
    ax.invert_xaxis()
    return _save(fig, name)
