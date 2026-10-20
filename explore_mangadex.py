"""
Exploration script: look at raw MangaDex data before designing the tool functions.

This is NOT part of the agent. It answers three questions:
  1. What does a title search return?
  2. What fields does a single manga entry have?
  3. How do tag/status filters work?

Run:  .venv\\Scripts\\python explore_mangadex.py
"""

import json
import sys
import time
from pathlib import Path

import requests

# Windows consoles can choke on Korean/Japanese alt titles; force UTF-8 output.
sys.stdout.reconfigure(encoding="utf-8")

BASE_URL = "https://api.mangadex.org"
# MangaDex asks clients to identify themselves; a custom User-Agent is polite.
HEADERS = {"User-Agent": "csc4330-manga-agent/0.1 (student project)"}
OUTPUT_DIR = Path("explore_output")
OUTPUT_DIR.mkdir(exist_ok=True)


def get(path, params=None):
    """GET a MangaDex endpoint and return the parsed JSON. Stops on HTTP errors."""
    response = requests.get(BASE_URL + path, params=params, headers=HEADERS, timeout=15)
    response.raise_for_status()
    time.sleep(0.5)  # stay well under the rate limit
    return response.json()


def english_title(manga):
    """Pick a readable title: the 'en' main title, else an English alt title, else anything."""
    attrs = manga["attributes"]
    if "en" in attrs["title"]:
        return attrs["title"]["en"]
    for alt in attrs["altTitles"]:
        if "en" in alt:
            return alt["en"]
    return next(iter(attrs["title"].values()))


def print_summary(manga):
    attrs = manga["attributes"]
    print(f"  {english_title(manga)}")
    print(f"    id={manga['id']}")
    print(f"    status={attrs['status']}  year={attrs['year']}  "
          f"lang={attrs['originalLanguage']}  lastChapter={attrs['lastChapter']!r}")


# ---------------------------------------------------------------- 1. title search
print("=== 1. Search: 'Solo Leveling' ===")
search = get("/manga", params={"title": "Solo Leveling", "limit": 5})
print(f"total matches reported by API: {search['total']}")
for manga in search["data"]:
    print_summary(manga)

# ---------------------------------------------------------------- 2. one full entry
print("\n=== 2. Full JSON of the first result ===")
first = search["data"][0]
dump_path = OUTPUT_DIR / "solo_leveling_entry.json"
dump_path.write_text(json.dumps(first, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(first, indent=2, ensure_ascii=False))
print(f"(also saved to {dump_path})")

# ---------------------------------------------------------------- 3. filtered search
print("\n=== 3. Filtered search: completed Korean Action+Fantasy, excluding Romance ===")
# Tags are filtered by ID, not name, so first fetch the tag list and build name -> id.
tag_list = get("/manga/tag")
tag_ids = {tag["attributes"]["name"]["en"]: tag["id"] for tag in tag_list["data"]}
print(f"MangaDex has {len(tag_ids)} tags, e.g. {sorted(tag_ids)[:8]}")

filtered = get("/manga", params={
    "includedTags[]": [tag_ids["Action"], tag_ids["Fantasy"]],
    "excludedTags[]": [tag_ids["Romance"]],
    "status[]": ["completed"],
    "originalLanguage[]": ["ko"],          # ko = manhwa
    "order[followedCount]": "desc",        # most-followed first
    "limit": 10,
})
print(f"total matches reported by API: {filtered['total']}")
for manga in filtered["data"]:
    print_summary(manga)
