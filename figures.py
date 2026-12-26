"""Draws Figures 2 and 3 of the paper.  usage: figures.py RESULTS_DIR FIGURE_DIR"""
import json
import pathlib
import sys

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

RES, FIG = map(pathlib.Path, sys.argv[1:3])
FIG.mkdir(parents=True, exist_ok=True)
load = lambda n: json.loads((RES / f"{n}.json").read_text())
INK, SOFT, GRID, BASE, GRAY = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9c9c9c"
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8.5, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
    "axes.edgecolor": BASE, "axes.linewidth": 0.7, "xtick.major.size": 0, "ytick.major.size": 0, "pdf.fonttype": 42, "axes.titlesize": 9, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlecolor": INK,
})


def out(fig, name):
    fig.savefig(FIG / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    print("wrote", FIG / name)


# ---------------------------------------------------------------- Figure 2: where the no goes, and what a wait or a way out does
feed, pause = load("feed"), load("pause")["experiment"]
n = feed["gap10"]["rejections_per_exit"]["est"]
fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.55), width_ratios=[1, 1.45], layout="constrained")
fig.get_layout_engine().set(wspace=0.09)
a.set_title("(a) Where the “no” goes")
a.set(xlim=(0, 7), ylim=(-0.9, 4.9), aspect="equal", anchor="NW")
a.axis("off")
unit = lambda x, y, color: a.add_patch(FancyBboxPatch((x, y), 0.62, 0.8, boxstyle="round,pad=0,rounding_size=0.1", fc=color, ec="none"))
for i in range(round(n)):
    unit(i % 7, 4.0 - 1.1 * (i // 7), BLUE)
a.text(0, 2.62, f"{round(n)} clips swiped away within\n3 seconds …", va="top", fontsize=8.5, linespacing=1.25)
unit(0, 0.35, ORANGE)
a.text(0, 0.07, "… for each time a person\nleft the feed", va="top", fontsize=8.5, linespacing=1.25)

b.set_title("(b) What a wait or a way out does")
rows = [("nothing", "Nothing added", GRAY), ("message", "A message", GRAY), ("wait", "A silent 10-second wait", ORANGE), ("way_out_a", "A way out before the start, version 1", BLUE), ("way_out_b", "A way out before the start, version 2", BLUE)]
for y, (k, label, color) in enumerate(rows[::-1]):
    x = pause[k]
    b.plot([100 * x["lo"], 100 * x["hi"]], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
    b.plot(100 * x["est"], y, "o", ms=7.5, color=color, mec="white", mew=1.4, zorder=3)
    b.text(0, y + 0.31, label, fontsize=8, va="center", bbox=dict(fc="white", ec="none", pad=0.8))
    b.text(100 * x["est"], y - 0.33, f"{int(100 * x['est'] + 0.5)}%", ha="center", va="center", fontsize=8, color=INK, bbox=dict(fc="white", ec="none", pad=0.5))
b.set(xlim=(0, 50), ylim=(-0.62, 4.62), yticks=[], xticks=[0, 10, 20, 30, 40, 50], xticklabels=["0", "10", "20", "30", "40", "50%"])
b.set_xlabel("Clips skipped (dot) and 95% interval (line)", fontsize=8)
b.grid(axis="x", color=GRID, lw=0.7)
b.set_axisbelow(True)
b.spines[["top", "right", "left"]].set_visible(False)
out(fig, "figure2")

# ---------------------------------------------------------------- Figure 3: harder or locked
m = load("models")
fig, axes = plt.subplots(3, 2, figsize=(6.3, 3.3), sharex=True, sharey=True, layout="constrained")
moments = [("before", "Before"), ("end_of_aid", "While someone\nelse asks"), ("long_after", "Long after\nthat has ended")]
for col, (name, title, color) in enumerate((("harder", "(a) Stopping only gets harder", BLUE), ("locked", "(b) Stopping can lock", ORANGE))):
    for row, (k, label) in enumerate(moments):
        ax = axes[row, col]
        y = 100 * np.array(m[name]["histogram"][k])
        x = np.arange(20) * 5 + 2.5
        ax.bar(x[y > 0], y[y > 0], width=4.2, color=color if row == 2 else GRAY, zorder=2)
        ax.set(xlim=(0, 100), ylim=(0, 104), xticks=[0, 25, 50, 75, 100], xticklabels=["0", "25", "50", "75", "100%"], yticks=[0, 50, 100], yticklabels=["0", "50", "100%"])
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        if row == 0:
            ax.set_title(title)
        if col == 0:
            ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8.5, color=INK, labelpad=6)
    axes[2, col].set_xlabel("Chance that a person pauses unasked", fontsize=8)
axes[2, 0].text(42, 62, "each drifts back", fontsize=8)
axes[2, 1].text(50, 62, "people split in two", fontsize=8, ha="center")
out(fig, "figure3")
