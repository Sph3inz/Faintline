"""Draw the benchmark figure of the README from the stored blind searches.

python scripts/make_figures.py     # needs matplotlib; reads runs/world, writes docs/images/recall.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SURFACE, INK, MUTED, GRID = "#0b0b0e", "#f4efd9", "#a8a497", "#26262c"
ARMS = (("wbase", "PCA", "#5b8fd9"), ("wk1", "World model", "#c98f00"))
FIELDS = (("tess-s013-c1-4", "Sector 13, very crowded"), ("tess-s018-c1-4", "Sector 18"))
FIND = 6.5
EDGES = np.arange(18.5, 22.6, 0.5)


def main() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, facecolor=SURFACE)
    for ax, (slug, name) in zip(axes, FIELDS, strict=True):
        ax.set_facecolor(SURFACE)
        depths = {}
        for tag, label, color in ARMS:
            run = json.loads((ROOT / "runs" / "world" / f"run_{tag}_{slug}.json").read_text())
            mag, hit = np.array(run["injections"]["mag"]), np.array(run["injections"]["z"]) >= FIND
            which = np.digitize(mag, EDGES) - 1
            share = [hit[which == i].mean() * 100 for i in range(len(EDGES) - 1)]
            depths[label] = run["table"][str(FIND)]["V50"]
            ax.plot(EDGES[:-1] + 0.25, share, color=color, lw=2, marker="o", ms=7, mec=SURFACE, mew=2, label=label)
        text = f"half found at {depths['World model']:.2f} (PCA {depths['PCA']:.2f})"
        ax.set_title(f"{name}\n", loc="left", fontsize=13, color=INK, fontweight="bold")
        ax.text(0, 1.03, text, transform=ax.transAxes, color=MUTED, fontsize=11)
        ax.axhline(50, color=MUTED, lw=1, ls=(0, (3, 4)))
        ax.set(xlabel="Brightness (TESS magnitude, fainter to the right)", ylim=(0, 102), xlim=(18.6, 22.4))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0)
        ax.xaxis.label.set_color(MUTED)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("Simulated objects found", color=MUTED)
    axes[0].legend(frameon=False, labelcolor=INK, loc="lower left")
    fig.tight_layout(w_pad=3)
    out = ROOT / "docs" / "images" / "recall.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    print(out)


if __name__ == "__main__":
    main()
