"""
MangaDex access layer.

- get(): every HTTP call goes through here, so caching, retry with backoff,
  and logging are written once and shared by all tools.
- summarize_manga(): shrinks a raw manga entry to the few fields the LLM and
  the verifier need (~200 tokens instead of ~3 KB of JSON).
- tag_ids(): MangaDex filters tags by ID, so this maps tag names to IDs.
"""

import hashlib
import json
import logging
import re
import time
from pathlib import Path

import requests

import titles

BASE_URL = "https://api.mangadex.org"
HEADERS = {"User-Agent": "csc4330-manga-agent/0.1 (student project)"}
CACHE_DIR = Path("cache")
MAX_RETRIES = 4
REQUEST_DELAY = 0.25  # seconds after each real request; MangaDex allows ~5 req/s

# Tag groups worth showing the model. "format" (Long Strip, Full Color, ...)
# says nothing about taste, so it is dropped. "content" (Gore, ...) is kept
# because users often want to exclude it.
USEFUL_TAG_GROUPS = {"genre", "theme", "content"}

# Languages kept in alt_titles: English plus romanized Japanese/Korean/Chinese.
# These are the spellings a user or an LLM is likely to type.
ALT_TITLE_LANGS = {"en", "ja-ro", "ko-ro", "zh-ro"}

DESCRIPTION_MAX_CHARS = 300
# Shape of a MangaDex id, used to tell ids from titles in user input.
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")

log = logging.getLogger("mangadex")


class MangaDexError(Exception):
    """Raised when a request still fails after all retries."""


def _cache_path(path, params):
    # Same path + same params -> same file. sort_keys makes the key independent
    # of dict order; sha1 just turns it into a safe filename.
    key = json.dumps([path, params], sort_keys=True)
    return CACHE_DIR / (hashlib.sha1(key.encode()).hexdigest() + ".json")


def get(path, params=None, use_cache=True):
    """GET a MangaDex endpoint and return parsed JSON.

    Responses are cached on disk forever (delete cache/ to refresh). That makes
    evaluation runs reproducible and re-runs nearly free.
    """
    params = params or {}
    cache_file = _cache_path(path, params)
    if use_cache and cache_file.exists():
        log.debug("cache hit %s %s", path, params)
        return json.loads(cache_file.read_text(encoding="utf-8"))

    for attempt in range(MAX_RETRIES):
        try:
            response = requests.get(BASE_URL + path, params=params,
                                    headers=HEADERS, timeout=15)
        except requests.RequestException as error:  # network down, timeout, ...
            wait = 2 ** attempt
            log.warning("request error %s (attempt %d), retrying in %ss",
                        error, attempt + 1, wait)
            time.sleep(wait)
            continue

        # 429 = rate limited, 5xx = server problem: both are worth retrying.
        if response.status_code == 429 or response.status_code >= 500:
            wait = int(response.headers.get("Retry-After", 2 ** attempt))
            log.warning("HTTP %d on %s (attempt %d), retrying in %ss",
                        response.status_code, path, attempt + 1, wait)
            time.sleep(wait)
            continue

        # Other 4xx errors (bad params, unknown id) will not fix themselves.
        if response.status_code >= 400:
            raise MangaDexError(f"HTTP {response.status_code} on {path}: "
                                f"{response.text[:200]}")

        data = response.json()
        log.info("fetched %s %s", path, params)
        CACHE_DIR.mkdir(exist_ok=True)
        cache_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        time.sleep(REQUEST_DELAY)
        return data

    raise MangaDexError(f"giving up on {path} after {MAX_RETRIES} attempts")


_tag_ids = None


def tag_ids():
    """{tag name: tag id} for every MangaDex tag, e.g. {"Action": "391b..."}."""
    global _tag_ids
    if _tag_ids is None:
        data = get("/manga/tag")
        _tag_ids = {t["attributes"]["name"]["en"]: t["id"] for t in data["data"]}
    return _tag_ids


def tag_groups():
    """{tag name: group} where group is genre, theme, content, or format."""
    data = get("/manga/tag")
    return {t["attributes"]["name"]["en"]: t["attributes"]["group"] for t in data["data"]}


def resolve_tags(names):
    """Map tag names to IDs case-insensitively. Returns (ids, unknown_names)."""
    lookup = {name.lower(): tag_id for name, tag_id in tag_ids().items()}
    ids, unknown = [], []
    for name in names:
        if name.lower() in lookup:
            ids.append(lookup[name.lower()])
        else:
            unknown.append(name)
    return ids, unknown


def find_series(query):
    """Look a title up on MangaDex. Returns (summary, match) where match is:
      "exact"     - a result's title or alt title matches the query
      "ambiguous" - several DIFFERENT series have exactly this main title
                    ("Monster": a 2021 webtoon, a 2021 manga, and Urasawa's
                    1994 manga); summary is the most relevant one
      "review"    - nothing matched; summary is just the top result
      None        - no results at all (summary is None)
    Used by both build_reading_list.py and the evaluation scorer, so they
    always resolve titles the same way.
    """
    summaries = _search_summaries(query)
    if not summaries:
        return None, None
    candidates = same_title_candidates(query)
    if len(candidates) > 1:
        return candidates[0], "ambiguous"
    # MangaDex has several entries per series (Book Version, Official Colored, ...),
    # and the edition often lists the plain name as an alt title. So try, in order:
    # strict match on the main title, strict on any title, then loose.
    tiers = [
        lambda s: titles.titles_match(query, s["title"], strict=True),
        lambda s: titles.any_title_match([query], titles.all_names(s), strict=True),
        lambda s: titles.any_title_match([query], titles.all_names(s)),
    ]
    for tier in tiers:
        for summary in summaries:
            if tier(summary):
                return summary, "exact"
    return summaries[0], "review"


def describe(summary):
    """One line for a human choosing between candidates."""
    length = f"{summary['last_chapter']} ch" if summary["last_chapter"] else "length unknown"
    return (f"{summary['title']!r} ({summary['year']}, {summary['original_language']}, "
            f"{summary['status']}, {length}) id={summary['id']}")


def same_title_candidates(query):
    """Results whose MAIN title equals the query exactly. No fuzzy matching here:
    "Monsters" is a different series from "Monster"."""
    target = titles.normalize(query, strict=True)
    return [s for s in _search_summaries(query) if titles.normalize(s["title"], strict=True) == target]


def _search_summaries(query):
    data = get("/manga", params={"title": query, "limit": 10,
                                 "order[relevance]": "desc",  # default order buries short titles like "Monster"
                                 "excludedTags[]": [tag_ids()["Doujinshi"]]})
    return [summarize_manga(m) for m in data["data"]]


def display_title(attrs):
    """English main title, else an English alt title, else the first main title."""
    if "en" in attrs["title"]:
        return attrs["title"]["en"]
    for alt in attrs["altTitles"]:
        if "en" in alt:
            return alt["en"]
    return next(iter(attrs["title"].values()))


def alt_titles(attrs, exclude):
    """Main title + alt titles in ALT_TITLE_LANGS, without duplicates or `exclude`."""
    candidates = list(attrs["title"].values())
    for alt in attrs["altTitles"]:
        for lang, text in alt.items():
            if lang in ALT_TITLE_LANGS:
                candidates.append(text)
    result = []
    for text in candidates:
        if text != exclude and text not in result:
            result.append(text)
    return result


def shorten(text, limit=DESCRIPTION_MAX_CHARS):
    """Cut text to `limit` characters at a word boundary."""
    text = " ".join(text.split())  # collapse newlines / repeated spaces
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + "..."


def summarize_manga(manga):
    """Reduce one raw /manga entry to a small dict for the LLM and the verifier."""
    attrs = manga["attributes"]
    title = display_title(attrs)
    return {
        "id": manga["id"],
        "title": title,
        "alt_titles": alt_titles(attrs, exclude=title),
        "status": attrs["status"],
        "year": attrs["year"],
        "original_language": attrs["originalLanguage"],
        # String like "200" or "222.5"; None when MangaDex leaves it empty,
        # which means the length is unknown (not zero).
        "last_chapter": attrs["lastChapter"] or None,
        "tags": [tag["attributes"]["name"]["en"] for tag in attrs["tags"]
                 if tag["attributes"]["group"] in USEFUL_TAG_GROUPS],
        "description": shorten(attrs["description"].get("en", "")),
        # Prequels/sequels/spin-offs, used by verify.py to avoid recommending
        # a sequel of something the user already read.
        "related_ids": [rel["id"] for rel in manga["relationships"]
                        if rel["type"] == "manga"],
        # Cross-references used by anilist.enrich(); not shown to the model.
        "anilist_id": _anilist_id(attrs.get("links")),
        "official_english_link": "engtl" in (attrs.get("links") or {}),
    }


def _anilist_id(links):
    """MangaDex stores the AniList id as a string under links["al"]."""
    value = (links or {}).get("al", "")
    return int(value) if str(value).isdigit() else None
