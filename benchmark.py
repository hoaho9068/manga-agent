"""
Constrained-request benchmark: can each system satisfy HARD, checkable
constraints ("completed Korean manhwa under 150 chapters, no romance")?

This is the second experiment, next to hide-and-recover (evaluate.py):
- It needs no hidden favorites, so a good pick never counts as a miss.
- Scoring is objective: verify.check_constraints() against hand-written GOLD
  constraints in benchmark/requests.json. Systems only see the request text.
  The agent extracts its own constraints, so extraction mistakes count against it.

Each pick is classified as exactly one of:
  satisfied     - exists, unread, not a duplicate, data proves every constraint
  violated      - data disproves at least one constraint
  unverifiable  - no constraint is disproved, but some data is missing
  nonexistent   - no such series on MangaDex (hallucinated)
  already_read  - on the user's reading list
  duplicate     - same series as an earlier pick
satisfied_rate = satisfied / k, so returning fewer than k picks also costs.

Two request sets: benchmark/requests.json is the DEVELOPMENT set (problems were
found and fixed on it); benchmark/requests_test.json is HELD OUT (written before
the extraction fix, never used for tuning). Report the held-out numbers.

Run:  .venv\\Scripts\\python benchmark.py --check                 (are all requests satisfiable?)
      .venv\\Scripts\\python benchmark.py --systems baseline agent --k 5
"""

import argparse
import json
import sys
import time
from pathlib import Path

import anilist
import titles
from agent import run_agent
from baseline import run_baseline
from constraints import extract_constraints
from evaluate import resolve
from llm import LLMError, make_llm
from run_log import RunLogger
from taste_profile import load_reading_list
from tools import Toolbox
from verify import check_constraints, is_read, needs_anilist

sys.stdout.reconfigure(encoding="utf-8")

REQUESTS_PATH = Path("benchmark") / "requests.json"
RESULTS_PATH = Path("results") / "benchmark.jsonl"
CATEGORIES = ["satisfied", "violated", "unverifiable", "nonexistent", "already_read", "duplicate"]


# ---------------------------------------------------------------- scoring

def classify(pick, gold, read_entries, earlier):
    """One category for one pick (see module docstring). `earlier` = summaries already seen."""
    summary = resolve(pick)
    if summary is None:
        return "nonexistent", None, []
    if needs_anilist(gold):
        summary = anilist.enrich(summary)
    if is_read(summary, {e["id"] for e in read_entries}, read_entries):
        return "already_read", summary, []
    if any(summary["id"] == e["id"] or titles.any_title_match(titles.all_names(summary), titles.all_names(e))
           for e in earlier):
        return "duplicate", summary, []
    violations, unknowns = check_constraints(summary, gold)
    if violations:
        return "violated", summary, violations
    if unknowns:
        return "unverifiable", summary, unknowns
    return "satisfied", summary, []


def score(picks, gold, read_entries, k):
    scored, earlier = [], []
    for pick in picks[:k]:
        category, summary, reasons = classify(pick, gold, read_entries, earlier)
        if summary:
            earlier.append(summary)
        scored.append({"title": pick["title"], "resolved_title": summary["title"] if summary else None,
                       "category": category, "reasons": reasons})
    rates = {f"{c}_rate": sum(s["category"] == c for s in scored) / k for c in CATEGORIES}
    return {**rates, "n_picks": len(scored), "picks": scored}


def normalize_constraints(c):
    """Comparable form: drop empty fields, sort lists."""
    return {key: sorted(v) if isinstance(v, list) else v for key, v in c.items() if v not in (None, [], "")}


# ---------------------------------------------------------------- systems

def run_system(system, item, entries, llm, k, logger):
    """Returns (picks, extra info for the results line)."""
    if system == "baseline":
        output = run_baseline(item["request"], entries, llm, k=k, logger=logger)
        return output["picks"], {"stop_reason": output["stop_reason"], "steps": output["steps"]}

    constraints, warnings = extract_constraints(item["request"], llm)
    output = run_agent(item["request"], entries, llm, constraints=constraints, k=k,
                       use_critic=(system == "agent"), logger=logger)
    extracted, gold = normalize_constraints(constraints), normalize_constraints(item["gold"])
    return output["picks"], {
        "stop_reason": output["stop_reason"], "steps": output["steps"],
        "extracted_constraints": extracted, "extraction_exact": extracted == gold,
        "extraction_warnings": warnings,
    }


# ---------------------------------------------------------------- feasibility

def check_feasible(requests, entries, k):
    """For each request, look for k satisfying unread series among popular candidates.
    Uses the same tool + verifier code as the agent, but no LLM."""
    toolbox = Toolbox(read_ids=[e["id"] for e in entries], read_entries=entries)
    for item in requests:
        gold = item["gold"]
        found, offset = [], 0
        while len(found) < k and offset < 45:
            result = toolbox.search_by_filters(
                include_tags=gold.get("include_tags"), exclude_tags=gold.get("exclude_tags"),
                status=gold.get("status"), original_language=gold.get("original_language"),
                limit=15, offset=offset)
            if "error" in result or not result["results"]:
                break
            for candidate in result["results"]:
                category, _, _ = classify({"id": candidate["id"], "title": candidate["title"]},
                                          gold, entries, [])
                if category == "satisfied":
                    found.append(candidate["title"])
                if len(found) == k:
                    break
            offset += 15
        status = "OK " if len(found) >= k else "LOW"
        print(f"{status} {item['id']} {len(found)}/{k}  {item['request']}")
        if status == "LOW":
            print(f"      found only: {found}")


# ---------------------------------------------------------------- main

def print_table(results_path, k):
    rows = {}
    for line in results_path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["k"] == k:
            rows.setdefault((r["model"], r["system"]), []).append(r)
    print(f"\nk={k}   (rates are shares of k picks; satisfied is the headline)")
    header = "".join(f"{c[:10]:>11}" for c in CATEGORIES)
    print(f"{'model':16} {'system':16} {'n':>3}{header} {'extract':>8}")
    for (model, system), rs in sorted(rows.items()):
        cells = "".join(f"{sum(r[f'{c}_rate'] for r in rs) / len(rs):11.2f}" for c in CATEGORIES)
        ex = [r["extraction_exact"] for r in rs if "extraction_exact" in r]
        extract = f"{sum(ex) / len(ex):8.2f}" if ex else f"{'-':>8}"
        print(f"{model:16} {system:16} {len(rs):3}{cells} {extract}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--systems", nargs="+", default=["baseline", "agent"],
                        choices=["baseline", "agent", "agent_no_critic"])
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--only", nargs="+", help="request ids to run, e.g. r01 r02")
    parser.add_argument("--reading-list", default="reading_list.json")
    parser.add_argument("--requests", default=str(REQUESTS_PATH),
                        help="benchmark/requests.json (development) or benchmark/requests_test.json (held out)")
    parser.add_argument("--results", default=str(RESULTS_PATH))
    parser.add_argument("--check", action="store_true", help="only check every request is satisfiable")
    args = parser.parse_args()

    requests = json.loads(Path(args.requests).read_text(encoding="utf-8"))
    if args.only:
        requests = [r for r in requests if r["id"] in args.only]
    entries = load_reading_list(args.reading_list)
    if args.check:
        check_feasible(requests, entries, args.k)
        return

    results_path = Path(args.results)
    results_path.parent.mkdir(exist_ok=True)
    done = set()
    if results_path.exists():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["request_id"], r["system"], r["model"], r["k"]))

    llm = make_llm()
    for item in requests:
        for system in args.systems:
            if (item["id"], system, llm.model, args.k) in done:
                print(f"{item['id']} {system}: already done, skipping")
                continue
            logger = RunLogger(run_id=f"bench-{item['id']}-{system}-{int(time.time())}")
            try:
                picks, extra = run_system(system, item, entries, llm, args.k, logger)
            except LLMError as error:
                # Not written to the results file, so the next run retries it.
                logger.event("run_failed", error=str(error))
                print(f"{item['id']} {system}: FAILED ({error}); will retry on the next run")
                continue
            result = {"request_id": item["id"], "system": system, "model": llm.model, "k": args.k,
                      "request": item["request"], "gold": item["gold"], "log": str(logger.path),
                      **extra, **score(picks, item["gold"], entries, args.k)}
            with results_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
            print(f"{item['id']} {system}: satisfied={result['satisfied_rate']:.2f} "
                  f"violated={result['violated_rate']:.2f} nonexistent={result['nonexistent_rate']:.2f}")

    if results_path.exists():
        print_table(results_path, args.k)


if __name__ == "__main__":
    main()
