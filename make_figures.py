"""
Figures for the report and slides, built from the results files (rerun after
new runs; nothing here is typed in by hand).

  figures/benchmark_test.png       where each system's picks end up, HELD-OUT requests (headline),
                                   agent v5 (current) next to agent v1 (before the Nov fixes)
  figures/benchmark.png            the same for the development requests (v1 only)
  figures/hide_recover_test.png    hit / hallucination / duplicate rate, HELD-OUT seeds 5-9 (v5)
  figures/hide_recover.png         the same on the development seeds 0-4 (v1)
  figures/dev_versions.png         agent v1 -> v5 on the development seeds: picks returned, runs finished

Every number in a figure is also printed as a table, so the slides can cite exact values.

Run:  .venv\\Scripts\\python make_figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only, no window
import matplotlib.pyplot as plt

RESULTS = Path("results")
BENCHMARK = RESULTS / "benchmark.jsonl"                    # development requests, agent v1
BENCHMARK_TEST_V1 = RESULTS / "benchmark_test.jsonl"       # held-out requests, agent v1 (Oct)
BENCHMARK_TEST_V5 = RESULTS / "benchmark_test_v5.jsonl"    # held-out requests, agent v5 (+ baseline)
BENCHMARK_TEST_V7 = RESULTS / "benchmark_test_v7.jsonl"    # held-out requests, agent v7 (headline)
HIDE_RECOVER = RESULTS / "results.jsonl"                   # development seeds 0-4, v1
HIDE_RECOVER_TEST = RESULTS / "results_heldout.jsonl"      # held-out seeds 5-9, v5
# Agent versions on the development seeds 0-4 (each file is one round of fixes).
DEV_VERSIONS = [("v1", HIDE_RECOVER), ("v2", RESULTS / "results_v2_dev.jsonl"),
                ("v3", RESULTS / "results_v3_dev.jsonl"), ("v4", RESULTS / "results_v4_dev.jsonl"),
                ("v5", RESULTS / "results_v5_dev.jsonl")]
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


def tagged_rows(sources, k):
    """Rows from several files. Each source is (path, version label, systems to keep);
    the label tells two runs of the same system apart, e.g. agent v1 and agent v5."""
    rows = []
    for path, version, systems in sources:
        for r in load(path):
            if r["k"] == k and r["system"] in systems:
                rows.append({**r, "system": f"{r['system']} {version}" if version else r["system"]})
    return rows


def group(rows):
    """{(model, system): [rows]} in a fixed, readable order: agents first, newest first."""
    groups = {}
    for r in rows:
        groups.setdefault((r["model"], r["system"]), []).append(r)
    order = lambda name: (name[0], not name[1].startswith("agent"), [-ord(c) for c in name[1]])
    return groups, sorted(groups, key=order)


def benchmark_figure(sources, filename, subtitle, k=5):
    groups, names = group(tagged_rows(sources, k))
    if not names:
        print(f"no benchmark results yet ({subtitle})")
        return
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


def hide_recover_figure(path, version, filename, subtitle, k=10, n_hide=5):
    rows = [r for r in tagged_rows([(path, None, {"agent", "baseline"})], k) if r["n_hide"] == n_hide]
    rows = [{**r, "system": f"{r['system']} {version}" if r["system"] == "agent" else r["system"]}
            for r in rows]
    groups, names = group(rows)
    if not names:
        print(f"no hide-and-recover results yet ({subtitle})")
        return
    labels = [f"{system}\n{model}  (seeds={len(groups[(model, system)])})" for model, system in names]

    # Three measures -> three panels on their own axes (never one chart with two scales).
    panels = [("hit_rate", "Hit rate\n(hidden favorites found)"),
              ("hallucination_rate", "Hallucination rate\n(picks that do not exist)"),
              ("duplicate_rate", "Duplicate rate\n(same series picked again)")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 1.6 + 0.8 * len(names)), facecolor=SURFACE, sharey=True)
    fig.suptitle(f"Hide-and-recover, {subtitle} (k={k}, {n_hide} hidden favorites)", x=0.01, ha="left",
                 color=INK, fontsize=13)
    print(f"\nHide-and-recover, {subtitle} (k={k}, {n_hide} hidden)")
    print(f"{'system':34}{'hit rate':>12}{'halluc.':>12}{'dup.':>12}")
    for name in names:
        print(f"{' / '.join(reversed(name)):34}" + "".join(f"{mean(groups[name], key):12.2f}" for key, _ in panels))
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
    for ax in axes:
        ax.tick_params(axis="y", length=0)  # no tick marks on any panel
    axes[0].invert_yaxis()
    save(fig, filename)


def dev_versions_figure(k=10):
    """Agent v1 -> v5 on the development seeds: did each round of fixes make runs more reliable?"""
    versions = []
    for label, path in DEV_VERSIONS:
        rows = [r for r in load(path) if r["system"] == "agent" and r["k"] == k]
        if rows:
            versions.append((label, rows))
    if not versions:
        print("no development-version results yet")
        return
    # Two measures with different units -> two panels, each on its own axis.
    panels = [(f"Average picks returned (of {k})", lambda rows: mean(rows, "n_picks"), k, "{:.1f}"),
              ("Runs that finished (of 5 seeds)",
               lambda rows: sum(r["stop_reason"] == "done" for r in rows), None, "{:.0f}")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 1.6 + 0.55 * len(versions)), facecolor=SURFACE, sharey=True)
    fig.suptitle("Agent versions on the development seeds 0-4 (qwen2.5:7b)", x=0.01, ha="left",
                 color=INK, fontsize=13)
    print(f"\nAgent versions, development seeds (k={k})")
    print(f"{'version':10}{'avg picks':>12}{'finished':>12}{'runs':>8}{'hit rate':>12}")
    for label, rows in versions:
        print(f"{label:10}{mean(rows, 'n_picks'):12.1f}{sum(r['stop_reason'] == 'done' for r in rows):12d}"
              f"{len(rows):8d}{mean(rows, 'hit_rate'):12.2f}")
    for ax, (title, measure, top, fmt) in zip(axes, panels):
        style(ax)
        values = [measure(rows) for _, rows in versions]
        top = top or max(len(rows) for _, rows in versions)
        ax.barh(range(len(versions)), values, height=0.55, color=CATEGORIES[0][2])
        for row, value in enumerate(values):
            ax.text(value + top * 0.02, row, fmt.format(value), va="center", fontsize=10, color=INK)
        ax.set_xlim(0, top * 1.15)
        ax.set_title(title, loc="left", color=INK, fontsize=12)
    axes[1].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    axes[0].set_yticks(range(len(versions)), [f"agent {label}" for label, _ in versions])
    for ax in axes:
        ax.tick_params(axis="y", length=0)  # no tick marks on any panel
    axes[0].invert_yaxis()
    save(fig, "dev_versions.png")


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(f"saved {OUT / name}")


if __name__ == "__main__":
    both = {"agent", "baseline"}
    # Held-out: agent v7 (current), v5 and v1 for before/after, and the baseline from the v5 run.
    # (The baseline did not change between the two runs; its answers came from the cache.)
    benchmark_figure([(BENCHMARK_TEST_V7, "v7", {"agent"}), (BENCHMARK_TEST_V5, "v5", {"agent"}),
                      (BENCHMARK_TEST_V5, None, {"baseline"}),
                      (BENCHMARK_TEST_V1, "v1", {"agent"})],
                     "benchmark_test.png", "held-out requests")
    benchmark_figure([(BENCHMARK, "v1", {"agent"}), (BENCHMARK, None, {"baseline"})],
                     "benchmark.png", "development requests")
    hide_recover_figure(HIDE_RECOVER_TEST, "v5", "hide_recover_test.png", "held-out seeds 5-9")
    hide_recover_figure(HIDE_RECOVER, "v1", "hide_recover.png", "development seeds 0-4")
    dev_versions_figure()
