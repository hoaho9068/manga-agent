"""
Demo entry point: the whole pipeline for one request.

  user request -> constraints -> agent loop (tools, verification, critic) -> picks
                       ^ taste profile from reading_list.json + profile.json
  picks -> where to read (AniList) + optional price check (Google Books) -> output

The last step is plain code, not the model: every pick is already verified,
so the harness only adds facts about it.

Run:  .venv\\Scripts\\python recommend.py "completed manhwa under 150 chapters, no romance"
      .venv\\Scripts\\python recommend.py "something like Vagabond" --k 5 --no-critic
      .venv\\Scripts\\python recommend.py "completed manhwa on WEBTOON" --budget 15
"""

import argparse
import logging
import sys

import prices
import taste_profile
from agent import run_agent
from constraints import extract_constraints
from llm import make_llm
from run_log import RunLogger
from verify import lookup

sys.stdout.reconfigure(encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("request")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--no-critic", action="store_true")
    parser.add_argument("--quiet", action="store_true", help="hide the step-by-step trace")
    parser.add_argument("--budget", type=float, help="flag picks whose Vol. 1 ebook costs more (USD)")
    parser.add_argument("--reading-list", default=str(taste_profile.READING_LIST_PATH))
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    llm = make_llm()
    entries = taste_profile.load_reading_list(args.reading_list)
    constraints, warnings = extract_constraints(args.request, llm)
    print(f"Constraints: {constraints or 'none'}")
    for w in warnings:
        print(f"  warning: {w}")

    logger = RunLogger(echo=not args.quiet)
    result = run_agent(args.request, entries, llm, constraints=constraints, k=args.k,
                       use_critic=not args.no_critic, logger=logger,
                       adjustments=taste_profile.load_adjustments())

    print(f"\n{len(result['picks'])} recommendations ({result['stop_reason']}, "
          f"{result['steps']} steps, log: {logger.path})\n")
    for i, pick in enumerate(result["picks"], 1):
        print(f"{i}. {pick['title']}\n   https://mangadex.org/title/{pick['id']}\n   {pick['reason']}")
        details = lookup(pick["id"], with_anilist=True)
        if details and details["read_online"]:
            print(f"   read officially: {', '.join(details['read_online'][:3])}")
        price = prices.price_check(pick["title"])
        logger.event("price", id=pick["id"], title=pick["title"], result=price)
        line = prices.describe(price)
        if args.budget is not None and price["status"] == "ok" and price["offer"]["price"] > args.budget:
            line += f"  <- over your {args.budget:.2f} budget"
        print(f"   {line}\n")


if __name__ == "__main__":
    main()
