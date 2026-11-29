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
`rate` and `say` RETURN a result dict and never print, so the same functions
serve this command line and the web app's "My taste" tab (app.py).
"""

import sys

import mangadex
import taste_profile
from llm import make_llm, parse_json
from verify import lookup

MAX_ADJUSTMENT = 2.0

SAY_PROMPT = """A user gave feedback about their manga taste: "{text}"

Map it to adjustments of MangaDex tags. Positive = wants more, negative = wants less.
Use values between -2 and 2. Only use tags from this list: {tags}

Reply with JSON only: {{"adjustments": {{"<tag>": <number>}}}}"""


def rate(query, rating, list_path=taste_profile.READING_LIST_PATH,
         profile_path=taste_profile.PROFILE_PATH):
    """Add or update one rating. `query` is a title or a MangaDex id (use the id
    when a title is ambiguous). Returns one of:
      {"status": "ok", "title", "weights"}
      {"status": "ambiguous", "candidates": [summary, ...]}
      {"status": "not_found", "closest": title or None}
      {"status": "bad_rating"}"""
    try:
        rating = float(rating)
    except (TypeError, ValueError):
        return {"status": "bad_rating"}
    if not 0 <= rating <= 10:
        return {"status": "bad_rating"}
    summary, match = (lookup(query), "id") if mangadex.UUID.fullmatch(query) else mangadex.find_series(query)
    if match == "ambiguous":
        return {"status": "ambiguous", "candidates": mangadex.same_title_candidates(query)}
    if summary is None or match not in ("exact", "id"):
        return {"status": "not_found", "closest": summary["title"] if summary else None}

    entries = [e for e in taste_profile.load_reading_list(list_path)
               if e["id"] != summary["id"]]  # replace an old rating of the same series
    entries.append({**summary, "rating": rating, "query": query, "match": "feedback"})
    taste_profile.save_reading_list(entries, list_path)
    weights = taste_profile.save_profile(entries, taste_profile.load_adjustments(profile_path), profile_path)
    return {"status": "ok", "title": summary["title"], "weights": weights}


def say(text, llm=None, list_path=taste_profile.READING_LIST_PATH,
        profile_path=taste_profile.PROFILE_PATH):
    """Free-text feedback -> tag adjustments. Returns
      {"status": "ok", "applied": {tag: delta}, "ignored": [text], "weights"} or
      {"status": "unclear"} when the model's reply could not be read (profile unchanged)."""
    llm = llm or make_llm()
    canonical = {n.lower(): n for n in mangadex.tag_ids() if n != "Doujinshi"}
    reply = llm.chat([{"role": "user", "content": SAY_PROMPT.format(
        text=text, tags=", ".join(sorted(canonical.values())))}], json_mode=True)
    parsed = parse_json(reply.get("content"))
    raw = parsed.get("adjustments") if isinstance(parsed, dict) else None
    if not isinstance(raw, dict):
        return {"status": "unclear"}

    adjustments = taste_profile.load_adjustments(profile_path)
    applied, ignored = {}, []
    for tag, delta in raw.items():
        name = canonical.get(str(tag).lower())   # only real MangaDex tags count
        try:
            delta = max(-MAX_ADJUSTMENT, min(MAX_ADJUSTMENT, float(delta)))  # clamp
        except (TypeError, ValueError):
            name = None
        if name is None:
            ignored.append(f"{tag!r}: {delta!r}")
            continue
        adjustments[name] = adjustments.get(name, 0.0) + delta
        applied[name] = delta
    weights = taste_profile.save_profile(taste_profile.load_reading_list(list_path), adjustments, profile_path)
    return {"status": "ok", "applied": applied, "ignored": ignored, "weights": weights}


def current_weights(list_path=taste_profile.READING_LIST_PATH, profile_path=taste_profile.PROFILE_PATH):
    return taste_profile.compute_tag_weights(taste_profile.load_reading_list(list_path),
                                             taste_profile.load_adjustments(profile_path))


# ---------------------------------------------------------------- command line

def print_rate(result, query):
    if result["status"] == "ok":
        print(f"Rated {result['title']}.\n{taste_profile.summarize_profile(result['weights'])}")
    elif result["status"] == "ambiguous":
        print(f"Several series are titled {query!r}. Rerun with the id of the one you mean:")
        for candidate in result["candidates"]:
            print("  " + mangadex.describe(candidate))
    elif result["status"] == "not_found":
        closest = f" (closest: {result['closest']!r})" if result["closest"] else ""
        print(f"Could not find {query!r} exactly on MangaDex{closest}")
    else:
        print("Rating must be a number from 0 to 10.")


def print_say(result):
    if result["status"] != "ok":
        print("Could not understand the model's reply; profile unchanged.")
        return
    for name, delta in result["applied"].items():
        print(f"  {name}: {delta:+.1f}")
    for item in result["ignored"]:
        print(f"  ignored {item}")
    print(taste_profile.summarize_profile(result["weights"]))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    command, *rest = sys.argv[1:] or ["show"]
    if command == "rate" and len(rest) == 2:
        print_rate(rate(rest[0], rest[1]), rest[0])
    elif command == "say" and rest:
        print_say(say(" ".join(rest)))
    elif command == "show":
        print(taste_profile.summarize_profile(current_weights()))
    else:
        print(__doc__)
