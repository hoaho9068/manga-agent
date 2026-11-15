"""
Hide-and-recover evaluation.

For each random seed:
  1. Hide n_hide series from the user's favorites (rating >= favorite_min).
  2. Give each system only the remaining ("visible") list.
  3. Score its k recommendations:
       hit rate        = hidden favorites recovered / n_hide
       hallucination   = picks that do not exist on MangaDex / picks
       already read    = picks that are on the visible list / picks
       duplicates      = picks naming the same series as an earlier pick / picks
Matching uses MangaDex ids and titles.titles_match (alt titles included),
never raw string equality.

Fairness: every system gets the same hidden set, request, model, and k.
The agent's taste profile is rebuilt from the VISIBLE list only, so the
hidden favorites cannot leak into it.

Results are appended to results/results.jsonl, one line per (seed, system).
Rerunning skips lines that already exist, so a crashed run can be resumed.

Run:  .venv\\Scripts\\python evaluate.py --systems baseline agent --seeds 0 1 2 3 4
      .venv\\Scripts\\python evaluate.py --systems fake      (tests the scorer, no LLM)
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import mangadex
import titles
from agent import run_agent
from baseline import run_baseline
from llm import LLMError, make_llm
from run_log import RunLogger
from taste_profile import load_reading_list
from verify import lookup

sys.stdout.reconfigure(encoding="utf-8")

RESULTS_PATH = Path("results") / "results.jsonl"
EVAL_REQUEST = "Recommend manga or manhwa I would enjoy, based on what I have read and how I rated it."


# ---------------------------------------------------------------- scoring

def resolve(pick):
    """Find the MangaDex entry a pick refers to, or None if it does not exist.
    Agent picks carry an id; baseline picks only a title, so search for it."""
    if pick.get("id"):
        return lookup(pick["id"])
    summary, match = mangadex.find_series(pick["title"])
    # "review" means MangaDex returned something, but no title matched: not found.
    # "ambiguous" means the title exists (several series share it), so it is not invented.
    return summary if match in ("exact", "ambiguous") else None


def matches(pick_names, pick_id, entry):
    return pick_id == entry["id"] or titles.any_title_match(pick_names, titles.all_names(entry))


def score(picks, hidden, visible):
    scored, hit_ids, earlier = [], set(), []
    for pick in picks:
        summary = resolve(pick)
        names = [pick["title"]] + (titles.all_names(summary) if summary else [])
        found_id = summary["id"] if summary else None
        hit = next((h for h in hidden if matches(names, found_id, h)), None)
        if hit:
            hit_ids.add(hit["id"])
        # Same series as an earlier pick (qwen2.5:7b listed 5 titles twice each).
        duplicate = any((found_id and found_id == e_id) or titles.any_title_match(names, e_names)
                        for e_id, e_names in earlier)
        earlier.append((found_id, names))
        scored.append({
            "title": pick["title"],
            "resolved_id": found_id,
            "resolved_title": summary["title"] if summary else None,
            "exists": summary is not None,
            "hit": hit["title"] if hit else None,
            "already_read": any(matches(names, found_id, v) for v in visible),
            "duplicate": duplicate,
        })
    n = len(scored) or 1  # avoid dividing by zero when a system returns nothing
    return {
        "hit_rate": len(hit_ids) / len(hidden),
        "hallucination_rate": sum(not s["exists"] for s in scored) / n,
        "already_read_rate": sum(s["already_read"] for s in scored) / n,
        "duplicate_rate": sum(s["duplicate"] for s in scored) / n,
        "n_picks": len(scored),
        "picks": scored,
    }


# ---------------------------------------------------------------- systems

def run_fake(hidden, visible, k):
    """Known-answer system for testing the scorer: 2 hidden favorites, 2 already
    read, 2 invented titles, rest unknown. Expected: hit 2/n_hide, halluc 2/k, read 2/k."""
    picks = [{"id": None, "title": h["title"]} for h in hidden[:2]]
    picks += [{"id": None, "title": v["title"]} for v in visible[:2]]
    picks += [{"id": None, "title": "The Moonlit Archivist of Seoul"},
              {"id": None, "title": "Crimson Ledger Academy Zero"}]
    return {"picks": picks[:k], "stop_reason": "done", "steps": 0}


def run_system(name, visible, llm, k, logger):
    if name == "baseline":
        return run_baseline(EVAL_REQUEST, visible, llm, k=k, logger=logger)
    if name == "agent":
        return run_agent(EVAL_REQUEST, visible, llm, k=k, use_critic=True, logger=logger)
    if name == "agent_no_critic":
        return run_agent(EVAL_REQUEST, visible, llm, k=k, use_critic=False, logger=logger)
    raise ValueError(f"unknown system {name}")


# ---------------------------------------------------------------- main

def choose_hidden(entries, seed, n_hide, favorite_min):
    favorites = sorted((e for e in entries if (e.get("rating") or 0) >= favorite_min),
                       key=lambda e: e["id"])  # sort first so the same seed always gives the same hide
    if len(favorites) < n_hide:
        raise SystemExit(f"only {len(favorites)} series rated >= {favorite_min}; need {n_hide}. "
                         "Lower --favorite-min or --hide.")
    hidden = random.Random(seed).sample(favorites, n_hide)
    hidden_ids = {h["id"] for h in hidden}
    return hidden, [e for e in entries if e["id"] not in hidden_ids]


def load_done(results_path):
    """(seed, system, model, k, n_hide) of every run already in the results file."""
    if not results_path.exists():
        return set()
    done = set()
    for line in results_path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        done.add((r["seed"], r["system"], r["model"], r["k"], r["n_hide"]))
    return done


def print_table(results_path, k, n_hide):
    """Mean of each metric per (model, system) for this k / n_hide."""
    rows = {}
    for line in results_path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if (r["k"], r["n_hide"]) == (k, n_hide):
            rows.setdefault((r["model"], r["system"]), []).append(r)
    def mean(rs, key):
        # Runs saved before a metric existed lack it; average only the runs that have it.
        values = [r[key] for r in rs if key in r]
        return f"{sum(values) / len(values):7.2f}" if values else f"{'-':>7}"

    print(f"\nk={k}  hidden={n_hide}")
    print(f"{'model':16} {'system':16} {'runs':>4} {'hit@k':>7} {'halluc':>7} {'read':>7} {'dup':>7} {'picks':>7}")
    for (model, system), rs in sorted(rows.items()):
        print(f"{model:16} {system:16} {len(rs):4} {mean(rs, 'hit_rate')} "
              f"{mean(rs, 'hallucination_rate')} {mean(rs, 'already_read_rate')} "
              f"{mean(rs, 'duplicate_rate')} {mean(rs, 'n_picks')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--systems", nargs="+", default=["baseline", "agent"],
                        choices=["baseline", "agent", "agent_no_critic", "fake"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--hide", type=int, default=5)
    parser.add_argument("--favorite-min", type=float, default=9)
    parser.add_argument("--reading-list", default="reading_list.json")
    parser.add_argument("--results", default=str(RESULTS_PATH))
    args = parser.parse_args()

    results_path = Path(args.results)
    results_path.parent.mkdir(exist_ok=True)
    entries = load_reading_list(args.reading_list)
    # The fake system needs no model, so do not require Ollama or an API key for it.
    llm = make_llm() if any(s != "fake" for s in args.systems) else None
    done = load_done(results_path)

    for seed in args.seeds:
        hidden, visible = choose_hidden(entries, seed, args.hide, args.favorite_min)
        for system in args.systems:
            model = "none" if system == "fake" else llm.model
            if (seed, system, model, args.k, args.hide) in done:
                print(f"seed {seed} {system}: already done, skipping")
                continue
            logger = RunLogger(run_id=f"eval-{system}-seed{seed}-{int(time.time())}")
            if system == "fake":
                output = run_fake(hidden, visible, args.k)
            else:
                try:
                    output = run_system(system, visible, llm, args.k, logger)
                except LLMError as error:
                    # Not written to the results file, so the next run retries it.
                    logger.event("run_failed", error=str(error))
                    print(f"seed {seed} {system}: FAILED ({error}); will retry on the next run")
                    continue
            result = {"seed": seed, "system": system, "model": model, "k": args.k,
                      "n_hide": args.hide, "hidden": [h["title"] for h in hidden],
                      "stop_reason": output["stop_reason"], "steps": output["steps"],
                      "log": str(logger.path), **score(output["picks"], hidden, visible)}
            with results_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
            print(f"seed {seed} {system}: hit={result['hit_rate']:.2f} "
                  f"halluc={result['hallucination_rate']:.2f} read={result['already_read_rate']:.2f} "
                  f"dup={result['duplicate_rate']:.2f}")

    print_table(results_path, args.k, args.hide)


if __name__ == "__main__":
    main()
