"""
Feedback into the taste profile (the "profile receives feedback" arrow).

  python feedback.py rate "Omniscient Reader's Viewpoint" 9
      Adds/updates the series on reading_list.json; tag weights are recomputed.
  python feedback.py say "I'm tired of romance, more horror please"
      One LLM call maps the text to tag adjustments (each -2..+2), validated in
      code against real MangaDex tags, saved in profile.json.
  python feedback.py show
      Prints the current profile.

Both are persistent, so the next session starts from the updated profile.
"""

import sys

import mangadex
import taste_profile
from llm import make_llm, parse_json
from verify import lookup

sys.stdout.reconfigure(encoding="utf-8")
MAX_ADJUSTMENT = 2.0

SAY_PROMPT = """A user gave feedback about their manga taste: "{text}"

Map it to adjustments of MangaDex tags. Positive = wants more, negative = wants less.
Use values between -2 and 2. Only use tags from this list: {tags}

Reply with JSON only: {{"adjustments": {{"<tag>": <number>}}}}"""


def rate(query, rating):
    """query is a title or a MangaDex id (use the id when a title is ambiguous)."""
    entries = taste_profile.load_reading_list()
    summary, match = (lookup(query), "id") if mangadex.UUID.fullmatch(query) else mangadex.find_series(query)
    if match == "ambiguous":
        print(f"Several series are titled {query!r}. Rerun with the id of the one you mean:")
        for candidate in mangadex.same_title_candidates(query):
            print("  " + mangadex.describe(candidate))
        return
    if summary is None or match not in ("exact", "id"):
        print(f"Could not find {query!r} exactly on MangaDex"
              + (f" (closest: {summary['title']!r})" if summary else ""))
        return
    entries = [e for e in entries if e["id"] != summary["id"]]  # replace an old rating
    entries.append({**summary, "rating": float(rating), "query": query, "match": "feedback"})
    taste_profile.save_reading_list(entries)
    weights = taste_profile.save_profile(entries, taste_profile.load_adjustments())
    print(f"Rated {summary['title']} {rating}/10.\n{taste_profile.summarize_profile(weights)}")


def say(text, llm=None):
    llm = llm or make_llm()
    canonical = {n.lower(): n for n in mangadex.tag_ids() if n != "Doujinshi"}
    reply = llm.chat([{"role": "user", "content": SAY_PROMPT.format(
        text=text, tags=", ".join(sorted(canonical.values())))}], json_mode=True)
    parsed = parse_json(reply.get("content"))
    raw = parsed.get("adjustments") if isinstance(parsed, dict) else None
    if not isinstance(raw, dict):
        print("Could not understand the model's reply; profile unchanged.")
        return

    adjustments = taste_profile.load_adjustments()
    for tag, delta in raw.items():
        name = canonical.get(str(tag).lower())
        try:
            delta = max(-MAX_ADJUSTMENT, min(MAX_ADJUSTMENT, float(delta)))  # clamp
        except (TypeError, ValueError):
            name = None
        if name is None:
            print(f"  ignored {tag!r}: {delta!r}")
            continue
        adjustments[name] = adjustments.get(name, 0.0) + delta
        print(f"  {name}: {delta:+.1f}")
    weights = taste_profile.save_profile(taste_profile.load_reading_list(), adjustments)
    print(taste_profile.summarize_profile(weights))


def show():
    weights = taste_profile.compute_tag_weights(taste_profile.load_reading_list(),
                                                taste_profile.load_adjustments())
    print(taste_profile.summarize_profile(weights))


if __name__ == "__main__":
    command, *rest = sys.argv[1:] or ["show"]
    if command == "rate" and len(rest) == 2:
        rate(rest[0], rest[1])
    elif command == "say" and rest:
        say(" ".join(rest))
    elif command == "show":
        show()
    else:
        print(__doc__)
