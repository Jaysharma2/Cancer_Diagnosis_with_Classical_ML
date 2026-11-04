"""Static matplotlib figures: reliability diagram and confusion / precision / recall matrices."""

from __future__ import annotations

import numpy as np

SERIES_BLUE = "#2a78d6"
REFERENCE_GRAY = "#8a8985"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
# Single-hue sequential ramp (light -> dark) for magnitudes.
SEQUENTIAL_BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def _style(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(REFERENCE_GRAY)
    ax.tick_params(colors=TEXT_SECONDARY)


def plot_reliability(table: list[dict], title: str = "Reliability (top-label)", ax=None):
    """Mean confidence vs. accuracy per bin; marker area is not used, counts are annotated."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    rows = [r for r in table if r["count"]]
    conf = [r["mean_confidence"] for r in rows]
    acc = [r["accuracy"] for r in rows]
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.5, color=REFERENCE_GRAY)
    ax.plot(conf, acc, color=SERIES_BLUE, linewidth=2, marker="o", markersize=6)
    for x, y, r in zip(conf, acc, rows, strict=True):
        ax.annotate(
            f"n={r['count']}", (x, y), textcoords="offset points", xytext=(4, -10), fontsize=7, color=TEXT_SECONDARY
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted probability of the predicted class", color=TEXT_PRIMARY)
    ax.set_ylabel("Fraction correct", color=TEXT_PRIMARY)
    ax.set_title(title, color=TEXT_PRIMARY, loc="left", pad=16)
    ax.text(
        0.0,
        1.0,
        "dashed line = perfect calibration; n = rows per bin",
        transform=ax.transAxes,
        va="bottom",
        fontsize=8,
        color=TEXT_SECONDARY,
    )
    _style(ax)
    return ax


def plot_confusion_matrices(cms: dict[str, np.ndarray], classes, title_prefix: str = ""):
    """Counts, precision (columns sum to 1) and recall (rows sum to 1) heat maps."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQUENTIAL_BLUES)
    panels = [
        ("counts", "Confusion matrix (counts)", "d"),
        ("precision", "Precision matrix (each column sums to 1)", ".2f"),
        ("recall", "Recall matrix (each row sums to 1)", ".2f"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    labels = [str(c) for c in classes]
    for ax, (key, title, fmt) in zip(axes, panels, strict=True):
        m = np.asarray(cms[key])
        vmax = m.max() if m.max() > 0 else 1
        ax.imshow(m, cmap=cmap, vmin=0, vmax=vmax)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                ink = "#ffffff" if m[i, j] > 0.55 * vmax else TEXT_PRIMARY
                ax.text(j, i, format(m[i, j], fmt), ha="center", va="center", fontsize=7, color=ink)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("Predicted class", color=TEXT_PRIMARY)
        ax.set_ylabel("True class", color=TEXT_PRIMARY)
        ax.set_title(f"{title_prefix}{title}", color=TEXT_PRIMARY, loc="left", fontsize=10)
        ax.tick_params(colors=TEXT_SECONDARY, length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.tight_layout()
    return fig
