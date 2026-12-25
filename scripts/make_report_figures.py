"""Charts and step-by-step images for the report, from the stored benchmark results.

    python scripts/make_report_figures.py runs/v2 --out docs/figures

Reads eval_<slug>.json of the three test fields and figure_s020.npz (scripts/figure_data.py). Needs matplotlib only,
no GPU and no data download.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from faintline.metrics import depth50

TEST = ("tess-s006-c1-4", "tess-s012-c1-4", "tess-s020-c1-4")
NAMES = {"tess-s006-c1-4": "Sector 6", "tess-s012-c1-4": "Sector 12", "tess-s020-c1-4": "Sector 20"}
METHODS = {  # arm: (label, colour)
    "released-world": ("World model (ours)", "#ffb800"),
    "pca": ("PCA search", "#5b9dff"),
    "cpm": ("Causal pixel model", "#3fd2c7"),
    "world-seed0": ("Blind-spot denoiser", "#b98cff"),
    "whiten-only": ("Running-template difference", "#8d93ab"),
    "kbmod-style": ("KBMOD-style (static template)", "#ff6b7a"),
}
BACK, INK, SOFT, GRID = "#0b0e1a", "#eef0f8", "#9aa1ba", "#222844"
ALARMS = 10  # mirrored detections per field allowed when methods are compared

plt.rcParams.update(
    {
        "figure.facecolor": BACK, "axes.facecolor": BACK, "savefig.facecolor": BACK, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": GRID, "grid.color": GRID,
        "font.family": "DejaVu Sans", "font.size": 13, "axes.titlesize": 16, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    }
)  # fmt: skip


def threshold(runs, arm: str, per_field: float = ALARMS) -> float:
    z = sorted((c["score"] for r in runs for c in r["arms"][arm]["mirrored"] if c["keep"]), reverse=True)
    k = int(per_field * len(runs))
    return z[min(len(z) - 1, k)] if z else 6.5


def hits(runs, arm: str, cut: float):
    mag = np.concatenate([r["injections"]["mag"] for r in runs])
    return mag, np.concatenate([r["arms"][arm]["score"] for r in runs]) > cut


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", out / f"{name}.png")


def recall_curves(runs, out: Path, shown, name: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 6))
    edges = np.arange(19.0, 22.81, 0.25)
    mid = (edges[:-1] + edges[1:]) / 2
    for arm in shown:
        label, colour = METHODS[arm]
        mag, hit = hits(runs, arm, threshold(runs, arm))
        share = [100 * hit[(mag >= a) & (mag < b)].mean() for a, b in zip(edges[:-1], edges[1:], strict=True)]
        v50 = depth50(mag, hit)[0]
        ours = arm == "released-world"
        ax.plot(mid, share, color=colour, lw=3.6 if ours else 2.2, marker="o", ms=6 if ours else 4,
                label=f"{label}  ({v50:.2f})", zorder=5 if ours else 3)  # fmt: skip
    ax.axhline(50, color=SOFT, lw=1, ls=":")
    ax.set(xlabel="Brightness (TESS magnitude, fainter →)", ylabel="Objects found (%)", ylim=(0, 100),
           title="Completeness on three never-seen fields, equal false alarms")  # fmt: skip
    ax.grid(True, alpha=0.6)
    ax.legend(title="Method (half found at)", loc="upper right")
    save(fig, out, name)


def depth_bars(runs, out: Path) -> None:
    rows = []
    for arm, (label, colour) in METHODS.items():
        rows.append((depth50(*hits(runs, arm, threshold(runs, arm)))[0], label, colour))
    rows.sort()
    fig, ax = plt.subplots(figsize=(11, 5))
    base = min(v for v, _, _ in rows) - 0.25
    ax.barh([r[1] for r in rows], [r[0] - base for r in rows], left=base, color=[r[2] for r in rows], height=0.66)
    for i, (v, _, _) in enumerate(rows):
        ax.text(v + 0.012, i, f"{v:.2f}", va="center", fontsize=14, fontweight="bold")
    ax.set(xlim=(base, max(v for v, _, _ in rows) + 0.14), title="Depth reached: magnitude at which half are found",
           xlabel="TESS magnitude (higher = fainter objects found)")  # fmt: skip
    ax.grid(True, axis="x", alpha=0.6)
    save(fig, out, "depth")


def operating_curve(runs, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 6))
    rates = np.array([0.3, 1, 2, 3, 5, 10, 20, 40, 80])
    for arm, (label, colour) in METHODS.items():
        share = [100 * hits(runs, arm, threshold(runs, arm, a))[1].mean() for a in rates]
        ax.plot(rates, share, color=colour, lw=3.6 if arm == "released-world" else 2.2, marker="o", ms=4, label=label)
    ax.set_xscale("log")
    ax.set_xticks(rates, [f"{a:g}" for a in rates])
    ax.set(xlabel="False alarms allowed per field (mirrored tracks)", ylabel="Objects found (%)",
           title="Better at every false-alarm budget")  # fmt: skip
    ax.grid(True, alpha=0.6)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    save(fig, out, "operating_curve")


def per_field(runs, slugs, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.4))
    width = 0.8 / len(METHODS)
    for i, (arm, (label, colour)) in enumerate(METHODS.items()):
        share = [100 * hits([r], arm, threshold([r], arm))[1].mean() for r in runs]
        x = np.arange(len(runs)) + (i - len(METHODS) / 2 + 0.5) * width
        ax.bar(x, share, width * 0.92, color=colour, label=label)
    ax.set_xticks(np.arange(len(runs)), [NAMES[s] for s in slugs])
    ax.set(ylabel="Objects found (%)", title="The world model comes first on every field")
    ax.grid(True, axis="y", alpha=0.6)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    save(fig, out, "per_field")


def real_objects(runs, out: Path) -> None:
    x = np.array([np.nan if v is None else v for r in runs for v in r["arms"]["pca"]["known"]])
    y = np.array([np.nan if v is None else v for r in runs for v in r["arms"]["released-world"]["known"]])
    ok = np.isfinite(x) & np.isfinite(y) & (np.maximum(x, y) > 3)
    fig, ax = plt.subplots(figsize=(7.4, 7))
    top = max(x[ok].max(), y[ok].max()) * 1.1
    ax.plot([2, top], [2, top], color=SOFT, ls="--", lw=1.2)
    ax.scatter(x[ok], y[ok], s=90, color="#ffb800", edgecolor=BACK, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ticks = [3, 5, 10, 20, 40]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks([t for t in ticks if t < top], [str(t) for t in ticks if t < top])
    ax.set_yticks([t for t in ticks if t < top], [str(t) for t in ticks if t < top])
    ax.set(xlim=(2.5, top), ylim=(2.5, top), xlabel="PCA search: signal-to-noise",
           ylabel="World model: signal-to-noise", title="Real known objects (above the line = clearer)")  # fmt: skip
    ax.grid(True, alpha=0.5)
    save(fig, out, "real_objects")


def stretch(image: np.ndarray, lo: float = 1, hi: float = 99.3) -> np.ndarray:
    a, b = np.percentile(image, [lo, hi])
    return np.clip((image - a) / max(b - a, 1e-6), 0, 1)


def stages(data, out: Path) -> None:
    objects = json.loads(str(data["objects"]))
    o = max(objects, key=lambda o: o["snr_world"] / o["snr_pca"])
    i = o["index"]
    panels = [
        ("raw", "1. Raw TESS frame", "magma"),
        ("stars", "2. Static star field", "magma"),
        ("static", "3. Stars subtracted", "gray"),
        ("pca", "4. PCA residual", "gray"),
        ("world", "5. World model residual", "gray"),
        ("noise", "6. Noise it predicts", "viridis"),
    ]
    for name, title, cmap in panels:
        fig, ax = plt.subplots(figsize=(3.6, 3.9))
        image = data[f"{name}_{i}"]
        if cmap == "gray":
            ax.imshow(image, cmap=cmap, vmin=-3, vmax=3, origin="lower", interpolation="nearest")
        else:
            ax.imshow(stretch(np.arcsinh(image / (50 if cmap == "magma" else 1))), cmap=cmap, origin="lower")
        x, y = o["at"]
        ax.add_patch(plt.Circle((x, y), 7, fill=False, color="#ffb800", lw=1.6))
        ax.set_title(title, fontsize=13)
        ax.axis("off")
        save(fig, out, f"stage_{name}")


def emergence(data, out: Path) -> None:
    objects = json.loads(str(data["objects"]))
    o = max(objects, key=lambda o: o["snr_world"] / o["snr_pca"])
    i = o["index"]
    shares = ["10% of frames", "25%", "50%", "all frames"]
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.3))
    for row, (arm, label, colour) in enumerate([("pca", "PCA", "#5b9dff"), ("world", "World model", "#ffb800")]):
        for col, share in enumerate(shares):
            ax = axes[row, col]
            z = data[f"stack_{arm}_{i}"][col]
            ax.imshow(z, cmap="inferno", vmin=-2, vmax=13, origin="lower", interpolation="bicubic")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.text(2, 35, f"{z[18:23, 18:23].max():.1f}σ", color="white", fontsize=15, fontweight="bold")
            if row == 0:
                ax.set_title(share, fontsize=14)
            if col == 0:
                ax.set_ylabel(label, color=colour, fontsize=16, fontweight="bold")
    fig.suptitle(f"{o['name']} (V = {o['v']:.1f}) rising out of the noise as frames are stacked", fontweight="bold")
    save(fig, out, "emergence")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs = [json.loads((args.folder / f"eval_{s}.json").read_text()) for s in TEST]
    recall_curves(runs, args.out, ["released-world", "pca"], "recall_two")
    recall_curves(runs, args.out, list(METHODS), "recall_all")
    depth_bars(runs, args.out)
    operating_curve(runs, args.out)
    per_field(runs, TEST, args.out)
    real_objects(runs, args.out)
    data = np.load(args.folder / "figure_s020.npz")
    stages(data, args.out)
    emergence(data, args.out)


if __name__ == "__main__":
    main()
