"""Concept illustration: weight-shared iterative blocks in feedforward nets."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


BG = "#0f1320"
FG = "#e8ecf5"
MUTED = "#8892a6"
SHARED = "#ff4d6d"
NEUTRAL = "#3b4253"


def box(ax, x, y, w, h, color, text, text_color=FG, fontsize=10, weight="bold"):
    patch = FancyBboxPatch((x, y), w, h,
                           boxstyle="round,pad=0.02,rounding_size=0.12",
                           linewidth=0, facecolor=color)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            color=text_color, fontsize=fontsize, fontweight=weight)


def arrow(ax, x1, y1, x2, y2, color=FG, lw=1.5):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color=color, lw=lw,
                                shrinkA=0, shrinkB=0))


def draw_plain(ax):
    ax.set_xlim(0, 12); ax.set_ylim(-0.2, 2.2); ax.axis("off")

    ax.text(0.1, 1.85, "Plain deep MLP", fontsize=17, fontweight="bold", color=FG)
    ax.text(0.1, 1.52, "9 independent layers   ·   ~8.5k unique params",
            fontsize=11, color=MUTED)

    box(ax, 0.1, 0.35, 0.55, 0.6, NEUTRAL, "x\n(2)", fontsize=9)
    arrow(ax, 0.65, 0.65, 0.95, 0.65)

    cmap = plt.cm.plasma
    xs = [0.95 + i * 1.05 for i in range(9)]
    for i, x in enumerate(xs):
        c = cmap(0.15 + i * 0.08)
        box(ax, x, 0.35, 0.85, 0.6, c, f"L{i+1}", fontsize=10)
        if i < 8:
            arrow(ax, x + 0.85, 0.65, x + 1.05, 0.65)

    tail = xs[-1] + 0.85
    arrow(ax, tail, 0.65, tail + 0.2, 0.65)
    box(ax, tail + 0.2, 0.35, 0.55, 0.6, NEUTRAL, "y\n(1)", fontsize=9)


def draw_iterative(ax):
    ax.set_xlim(0, 12); ax.set_ylim(-0.5, 4.0); ax.axis("off")

    ax.text(0.1, 3.6, "Iterative MLP  (weight-shared)", fontsize=17,
            fontweight="bold", color=FG)
    ax.text(0.1, 3.22, "1 core block applied 2×   ·   ~4.4k unique params   ·   same effective depth",
            fontsize=11, color=MUTED)

    y_row = 0.8
    box(ax, 0.8, y_row - 0.3, 0.55, 0.6, NEUTRAL, "x\n(2)", fontsize=9)
    arrow(ax, 1.35, y_row, 1.75, y_row)

    box(ax, 1.75, y_row - 0.3, 1.0, 0.6, "#555c6e", "embed\n2→32", fontsize=9)
    arrow(ax, 2.75, y_row, 3.35, y_row)

    box(ax, 3.35, y_row - 0.6, 2.6, 1.2, SHARED,
        "CORE\n4 layers × 32\n(shared weights)",
        fontsize=12, text_color="white")

    loop = FancyArrowPatch((5.95, y_row + 0.6), (3.35, y_row + 0.6),
                           connectionstyle="arc3,rad=0.85",
                           arrowstyle="-|>,head_width=7,head_length=10",
                           color=SHARED, lw=3, mutation_scale=1)
    ax.add_patch(loop)
    ax.text(4.65, y_row + 2.0, "×2", fontsize=28, color=SHARED,
            fontweight="bold", ha="center", va="center")

    arrow(ax, 5.95, y_row, 6.55, y_row)
    box(ax, 6.55, y_row - 0.3, 1.0, 0.6, "#555c6e", "head\n32→1", fontsize=9)
    arrow(ax, 7.55, y_row, 7.95, y_row)
    box(ax, 7.95, y_row - 0.3, 0.55, 0.6, NEUTRAL, "y\n(1)", fontsize=9)

    ax.text(9.0, y_row + 0.5, r"$h_{t+1} = \mathrm{core}(h_t)$",
            fontsize=16, color=FG)
    ax.text(9.0, y_row - 0.1, "same weights,\nreused each step",
            fontsize=10, color=MUTED)


def main(out="runs/illustration.png"):
    fig = plt.figure(figsize=(13, 7.3), facecolor=BG)
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.3], hspace=0.35)

    ax_top = fig.add_subplot(gs[0]); ax_top.set_facecolor(BG)
    ax_bot = fig.add_subplot(gs[1]); ax_bot.set_facecolor(BG)

    draw_plain(ax_top)
    draw_iterative(ax_bot)

    fig.text(0.5, 0.965, "Weight-shared iterative blocks in MLPs",
             ha="center", fontsize=22, fontweight="bold", color=FG)
    fig.text(0.5, 0.93,
             "same effective depth, half the parameters — and sometimes better generalization",
             ha="center", fontsize=12, color=MUTED, style="italic")

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor=BG)
    print(f"saved figure to {out}")


if __name__ == "__main__":
    main()
