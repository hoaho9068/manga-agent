"""
Blind rating: are the picks actually good for me? (Hit rate cannot answer that:
a good pick that was not hidden counts as a miss.)

The picks of both systems from the held-out hide-and-recover runs are pooled into
ONE shuffled list. The screen never says which system made a pick, so I rate the
series, not the system. Then `report` reveals the systems.

- A series picked by both systems is rated once and counts for both.
- Invented titles (only the baseline has them) are NOT shown, since a fake title
  would give the system away. In the report they count as "can't be read".
- Ratings are saved after every answer, so `rate` can be stopped and resumed.

Run:
  .venv\\Scripts\\python blind_rating.py rate      # rate 1-5, s = skip for now, q = quit
  .venv\\Scripts\\python blind_rating.py report    # reveal: average rating per system
"""

import json
import random
import sys
from pathlib import Path

import titles
from verify import lookup

RESULTS = Path("results") / "results_heldout.jsonl"
RATINGS = Path("results") / "blind_ratings.json"
SHUFFLE_SEED = 42  # fixed, so the order is the same every time `rate` starts
GOOD = 4           # a rating of 4 or 5 counts as "I would read this"


def pool(results_path=RESULTS):
    """One entry per distinct real series: {key: {"id", "title", "systems"}},
    plus the number of invented picks per system."""
    items, invented = {}, {}
    for line in Path(results_path).read_text(encoding="utf-8").splitlines():
        run = json.loads(line)
        for pick in run["picks"]:
            if not pick["exists"]:
                invented[run["system"]] = invented.get(run["system"], 0) + 1
                continue
            # Same series picked twice (same id, or another edition) -> one item.
            key = next((k for k, item in items.items()
                        if k == pick["resolved_id"]
                        or titles.titles_match(item["title"], pick["resolved_title"])),
                       pick["resolved_id"])
            item = items.setdefault(key, {"id": pick["resolved_id"],
                                          "title": pick["resolved_title"], "systems": set()})
            item["systems"].add(run["system"])
    return items, invented


def load_ratings():
    return json.loads(RATINGS.read_text(encoding="utf-8")) if RATINGS.exists() else {}


def rate():
    items, _ = pool()
    ratings = load_ratings()
    order = sorted(items)
    random.Random(SHUFFLE_SEED).shuffle(order)
    todo = [key for key in order if key not in ratings]
    print(f"{len(items)} series in the pool, {len(ratings)} rated, {len(todo)} to go.")
    print("Rate each: 1 (would not read) to 5 (would definitely read); s = skip for now; q = quit.\n")
    for number, key in enumerate(todo, 1):
        summary = lookup(items[key]["id"]) or {}
        print(f"[{number}/{len(todo)}] {items[key]['title']}  ({summary.get('status', '?')}, "
              f"{summary.get('year') or '?'}, {summary.get('original_language', '?')})")
        print("   tags:", ", ".join(summary.get("tags", [])[:8]))
        print("  ", (summary.get("description") or "(no synopsis)")[:300])
        answer = input("   rating> ").strip().lower()
        if answer == "q":
            break
        if answer in {"1", "2", "3", "4", "5"}:
            ratings[key] = int(answer)
            RATINGS.write_text(json.dumps(ratings, indent=1), encoding="utf-8")
        print()
    print(f"Saved {len(ratings)} ratings to {RATINGS}.")


def scores(items, invented, ratings):
    """Per system: average rating of its rated real picks, share rated GOOD or higher,
    and the same average with every invented pick counted as 0 (cannot be read)."""
    out = {}
    for system in sorted({s for item in items.values() for s in item["systems"]} | set(invented)):
        rated = [ratings[k] for k, item in items.items() if system in item["systems"] and k in ratings]
        fake = invented.get(system, 0)
        out[system] = {
            "real_series": sum(system in item["systems"] for item in items.values()),
            "rated": len(rated),
            "avg_rating": round(sum(rated) / len(rated), 2) if rated else None,
            "share_good": round(sum(r >= GOOD for r in rated) / len(rated), 2) if rated else None,
            "invented_picks": fake,
            "avg_with_invented_as_0": round(sum(rated) / (len(rated) + fake), 2) if rated or fake else None,
        }
    return out


def report():
    items, invented = pool()
    ratings = load_ratings()
    print(f"Blind rating of held-out picks: {len(ratings)} of {len(items)} series rated "
          f"(1-5; 'good' = {GOOD}+)\n")
    print(f"{'system':10}{'series':>8}{'rated':>7}{'avg':>7}{'good':>7}{'invented':>10}{'avg, invented=0':>18}")
    for system, s in scores(items, invented, ratings).items():
        fmt = lambda v, f: f.format(v) if v is not None else "-"
        print(f"{system:10}{s['real_series']:8}{s['rated']:7}{fmt(s['avg_rating'], '{:.2f}'):>7}"
              f"{fmt(s['share_good'], '{:.0%}'):>7}{s['invented_picks']:10}"
              f"{fmt(s['avg_with_invented_as_0'], '{:.2f}'):>18}")


if __name__ == "__main__":
    {"rate": rate, "report": report}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()
