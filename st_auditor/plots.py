"""Two static figures for reports and the README.

Palette: the validated default categorical order (blue, orange, aqua) for the
three named trust scores; gray for "everything else" and for references.
Orange and aqua sit below 3:1 contrast on white, so every line is also
direct-labelled and every number is in the report's tables.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def auroc_bars(summary, path, ceiling: float | None = None, title: str = ""):
    """Horizontal bars: within-gene AUROC per trust score, auditor highlighted."""
    s = summary.sort_values("within_auroc")
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(s) + 1.4), dpi=160)
    colors = [BLUE if nm == "auditor" else GRAY for nm in s.index]
    y = np.arange(len(s))
    ax.barh(y, s["within_auroc"] - 0.5, left=0.5, height=0.62, color=colors)
    ax.set_yticks(y, [nm.replace("_", " ") for nm in s.index])
    for yi, v, nm in zip(y, s["within_auroc"], s.index):
        ax.text(max(v, 0.5) + 0.002, yi, f"{v:.3f}", va="center", fontsize=8.5,
                color=INK if nm == "auditor" else INK2, fontweight="bold" if nm == "auditor" else None)
    ax.axvline(0.5, color=AXIS, lw=1)
    ax.text(0.5, len(s) - 0.35, " coin flip", color=INK2, fontsize=8, va="bottom")
    if ceiling is not None:
        ax.axvline(ceiling, color=INK2, lw=1, ls=(0, (3, 3)))
        ax.text(ceiling, len(s) - 0.35, f" achievable ≈ {ceiling:.2f}", color=INK2, fontsize=8, va="bottom")
    lo = min(0.47, s["within_auroc"].min() - 0.01)
    hi = max(s["within_auroc"].max(), ceiling or 0) + 0.04
    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.6, len(s) + 0.3)
    ax.set_xlabel("Within-gene AUROC for flagging the worst 20% of predictions (higher is better)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    _style(ax)
    if title:
        ax.set_title(title, loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def risk_coverage(curves: dict, path, title: str = ""):
    """Average error of the predictions you keep, as you keep more of them."""
    cov = np.array(curves["coverage"]) * 100
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=160)
    lines = [("random", GRAY, (0, (4, 3)), "random order"),
             ("disagreement", AQUA, "-", "model disagreement"),
             ("predicted_level", ORANGE, "-", "predicted level"),
             ("auditor", BLUE, "-", "ST-Auditor"),
             ("oracle", INK2, (0, (1, 2)), "oracle (knows the truth)")]
    starts = []
    for key, color, ls, label in lines:
        yv = np.array(curves[key])
        ax.plot(cov, yv, color=color, lw=2, ls=ls, label=label)
        starts.append([yv[0], key, label])
    # direct labels at the left end, nudged apart so they never overlap
    starts.sort()
    lo, hi = ax.get_ylim()
    gap = 0.055 * (hi - lo)
    for i in range(1, len(starts)):
        starts[i][0] = max(starts[i][0], starts[i - 1][0] + gap)
    for yv0, key, label in starts:
        ax.text(cov[0] - 1.5, yv0, label, color=INK2 if key in ("random", "oracle") else INK,
                fontsize=8, ha="right", va="center")
    ax.set_xlim(-38, 102)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Share of predictions kept, most-trusted first (%)")
    ax.set_ylabel("Error of kept predictions\n(relative to keeping everything)")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK2)
    _style(ax)
    if title:
        ax.set_title(title, loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
