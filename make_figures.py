"""
Figures for the report and slides, built from the results files (rerun after
new runs; nothing here is typed in by hand).

  figures/benchmark_test.png  where each system's picks end up, HELD-OUT requests (headline)
  figures/benchmark.png       the same for the development requests
  figures/hide_recover.png  hit rate and hallucination rate (hide-and-recover)

Every number in a figure is also printed as a table, so the slides can cite exact values.

Run:  .venv\\Scripts\\python make_figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only, no window
import matplotlib.pyplot as plt

BENCHMARK = Path("results") / "benchmark.jsonl"            # development set
BENCHMARK_TEST = Path("results") / "benchmark_test.jsonl"  # held-out set (the headline)
HIDE_RECOVER = Path("results") / "results.jsonl"
OUT = Path("figures")

# Colors: validated categorical palette, fixed order (one color per category,
# same category -> same color in every figure). Ink colors for text and axes.
SURFACE, INK, INK_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
CATEGORIES = [  # (results key, label, color)
    ("satisfied", "Satisfied all constraints", "#2a78d6"),
    ("violated", "Violated a constraint", "#eb6834"),
    ("unverifiable", "Could not be verified", "#1baf7a"),
    ("nonexistent", "Does not exist", "#eda100"),
    ("already_read", "Already read", "#e87ba4"),
    ("duplicate", "Duplicate", "#008300"),
]
MISSING_COLOR = "#e1e0d9"  # neutral gray: "no pick returned" is an absence, not a category
LABEL_MIN = 0.06  # print a % inside a segment only if it is at least this wide


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=INK_2, labelsize=10)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def load(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def mean(rows, key):
    return sum(r[key] for r in rows) / len(rows)


def benchmark_figure(path, filename, subtitle, k=5):
    rows = [r for r in load(path) if r["k"] == k]
    if not rows:
        print(f"no benchmark results yet ({subtitle})")
        return
    groups = {}
    for r in rows:
        groups.setdefault((r["model"], r["system"]), []).append(r)
    names = sorted(groups)  # stable order: by model, then system
    labels = [f"{system}\n{model}  (n={len(groups[(model, system)])})" for model, system in names]

    fig, ax = plt.subplots(figsize=(10, 1.2 + 0.9 * len(names)), facecolor=SURFACE)
    style(ax)
    print(f"\nConstrained benchmark, {subtitle} (k={k}): share of picks per category")
    print(f"{'system':34}" + "".join(f"{key[:12]:>14}" for key, _, _ in CATEGORIES))
    for row, name in enumerate(names):
        left = 0.0
        shares = [mean(groups[name], f"{key}_rate") for key, _, _ in CATEGORIES]
        print(f"{' / '.join(reversed(name)):34}" + "".join(f"{s:14.2f}" for s in shares))
        for (key, _, color), share in zip(CATEGORIES, shares):
            if share <= 0:
                continue
            # The surface-colored edge draws the 2px gap between stacked segments.
            ax.barh(row, share, left=left, height=0.55, color=color, edgecolor=SURFACE, linewidth=2)
            if share >= LABEL_MIN:
                ax.text(left + share / 2, row, f"{share:.0%}", ha="center", va="center",
                        fontsize=10, color=INK)
            left += share
        if 1 - left > 0.005:  # picks the system never returned (e.g. agent hit the step cap)
            ax.barh(row, 1 - left, left=left, height=0.55, color=MISSING_COLOR, edgecolor=SURFACE, linewidth=2)
            if 1 - left >= LABEL_MIN:
                ax.text(left + (1 - left) / 2, row, f"{1 - left:.0%}", ha="center", va="center",
                        fontsize=10, color=INK_2)
    ax.set_yticks(range(len(names)), labels)
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel(f"Share of the {k} requested picks", color=INK_2)
    ax.set_title(f"Where each system's picks end up ({subtitle})", loc="left", color=INK, fontsize=13, pad=34)
    handles = [matplotlib.patches.Patch(color=c, label=l) for _, l, c in CATEGORIES]
    handles.append(matplotlib.patches.Patch(color=MISSING_COLOR, label="No pick returned"))
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, frameon=False, fontsize=9,
              labelcolor=INK_2)
    save(fig, filename)


def hide_recover_figure(k=10, n_hide=5):
    rows = [r for r in load(HIDE_RECOVER) if r["k"] == k and r["n_hide"] == n_hide and r["system"] != "fake"]
    if not rows:
        print("no hide-and-recover results yet")
        return
    groups = {}
    for r in rows:
        groups.setdefault((r["model"], r["system"]), []).append(r)
    names = sorted(groups)
    labels = [f"{system}\n{model}  (seeds={len(groups[(model, system)])})" for model, system in names]

    # Two measures -> two panels on their own axes (never one chart with two scales).
    panels = [("hit_rate", "Hit rate (hidden favorites found)"),
              ("hallucination_rate", "Hallucination rate (picks that do not exist)")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 1.4 + 0.8 * len(names)), facecolor=SURFACE, sharey=True)
    print(f"\nHide-and-recover (k={k}, {n_hide} hidden)")
    print(f"{'system':34}{'hit rate':>12}{'halluc.':>12}")
    for name in names:
        print(f"{' / '.join(reversed(name)):34}{mean(groups[name], 'hit_rate'):12.2f}"
              f"{mean(groups[name], 'hallucination_rate'):12.2f}")
    for ax, (key, title) in zip(axes, panels):
        style(ax)
        values = [mean(groups[name], key) for name in names]
        # One series per panel: a single color, the axis labels carry identity.
        ax.barh(range(len(names)), values, height=0.55, color=CATEGORIES[0][2])
        for row, value in enumerate(values):
            ax.text(value + 0.02, row, f"{value:.0%}", va="center", fontsize=10, color=INK)
        ax.set_xlim(0, 1.15)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_title(title, loc="left", color=INK, fontsize=12)
    axes[0].set_yticks(range(len(names)), labels)
    axes[0].tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    save(fig, "hide_recover.png")


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(f"saved {OUT / name}")


if __name__ == "__main__":
    benchmark_figure(BENCHMARK_TEST, "benchmark_test.png", "held-out requests")
    benchmark_figure(BENCHMARK, "benchmark.png", "development requests")
    hide_recover_figure()
