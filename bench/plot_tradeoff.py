"""Recall@10 vs median query time for HNSW and IVFFlat (inline design, planner mode)."""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS = Path(__file__).parent / "results"
SERIES = {"hnsw": ("HNSW", "#2a78d6"), "ivfflat": ("IVFFlat", "#eb6834")}


def plot(n: int):
    rows = [r for r in csv.DictReader((RESULTS / f"results_{n}.csv").open())
            if r["design"] == "inline" and r["mode"] == "planner"]
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    for key, (label, color) in SERIES.items():
        pts = [(float(r["median_ms"]), float(r["recall_at_10"]), r["search_param"])
               for r in rows if r["index"] == key]
        xs, ys, ps = zip(*pts)
        ax.plot(xs, ys, color=color, lw=2, marker="o", ms=8,
                markeredgecolor="#fcfcfb", markeredgewidth=2, label=label)
        for i, (x, y, p) in enumerate(pts):
            p = p.replace("ef_search", "ef")
            offset = (0, 10) if key == "hnsw" and i % 2 == 0 else (0, -16)
            if key == "ivfflat":
                offset = (8, -4)
            ax.annotate(p, (x, y), textcoords="offset points", xytext=offset,
                        ha="center" if key == "hnsw" else "left", fontsize=8, color="#52514e")
    none = next(r for r in rows if r["index"] == "none")
    ax.axvline(float(none["median_ms"]), color="#52514e", lw=1, ls="--")
    ax.annotate(f"no index (exact): {float(none['median_ms']):.0f} ms",
                (float(none["median_ms"]), 0.80), xytext=(-6, 0), textcoords="offset points",
                ha="right", fontsize=8, color="#52514e")
    ax.set_xscale("log")
    ax.set_xlabel("Median query time (ms, log scale)", color="#52514e")
    ax.set_ylabel("Recall@10", color="#52514e")
    ax.set_title(f"Accuracy vs speed at {n:,} vectors", loc="left", color="#0b0b0b")
    ax.grid(True, color="#e6e5e1", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c9c8c3")
    ax.tick_params(colors="#52514e", labelsize=8)
    ax.legend(frameon=False, fontsize=9, loc="center left")
    fig.tight_layout()
    out = RESULTS / f"tradeoff_{n}.png"
    fig.savefig(out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    for arg in sys.argv[1:] or ["1000000"]:
        plot(int(arg))
