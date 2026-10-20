"""
AniList access layer: a second, independent data source, joined to MangaDex
through the AniList id that MangaDex stores in each entry's links.

What AniList adds that MangaDex lacks:
- official reading sites per language (WEBTOON English, MANGA Plus, Tapas...)
- total chapter count for finished series (fills MangaDex's empty lastChapter)
- community recommendations ("readers of X also liked Y"), used by get_similar

Same infrastructure pattern as mangadex.get(): disk cache, retry with backoff,
and a delay between real requests (AniList currently allows 30 requests/min).
No API key is needed for public data.
"""

import hashlib
import json
import logging
import time
from pathlib import Path

import requests

API_URL = "https://graphql.anilist.co"
CACHE_DIR = Path("cache") / "anilist"
MAX_RETRIES = 4
REQUEST_DELAY = 2.1  # seconds; 30 requests per minute
MAX_READ_ONLINE = 6  # reading sites shown to the model

# One query fetches everything we use, so each series costs one request.
MEDIA_QUERY = """
query ($id: Int) {
  Media(id: $id, type: MANGA) {
    id
    status
    chapters
    volumes
    averageScore
    externalLinks { site type language }
    recommendations(perPage: 10, sort: RATING_DESC) {
      nodes { rating mediaRecommendation { id type title { english romaji } } }
    }
  }
}"""

log = logging.getLogger("anilist")


class AniListError(Exception):
    """Raised when AniList still fails after all retries."""


def query(graphql, variables):
    """POST a GraphQL query and return its "data" field (None if not found)."""
    key = json.dumps([graphql, variables], sort_keys=True)
    cache_file = CACHE_DIR / (hashlib.sha1(key.encode()).hexdigest() + ".json")
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    for attempt in range(MAX_RETRIES):
        try:
            response = requests.post(API_URL, json={"query": graphql, "variables": variables},
                                     timeout=20)
        except requests.RequestException as error:
            wait = 2 ** attempt
            log.warning("AniList request error %s, retrying in %ss", error, wait)
            time.sleep(wait)
            continue
        if response.status_code == 429 or response.status_code >= 500:
            wait = int(response.headers.get("Retry-After", 2 ** (attempt + 2)))
            log.warning("AniList HTTP %d, retrying in %ss", response.status_code, wait)
            time.sleep(wait)
            continue
        if response.status_code == 404:  # AniList answers 404 for an unknown id
            data = None
        elif response.status_code >= 400:
            raise AniListError(f"HTTP {response.status_code}: {response.text[:200]}")
        else:
            data = response.json()["data"]
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        time.sleep(REQUEST_DELAY)
        return data
    raise AniListError(f"giving up after {MAX_RETRIES} attempts")


def media(anilist_id):
    """Simplified AniList entry, or None if the id does not exist."""
    data = query(MEDIA_QUERY, {"id": int(anilist_id)})
    if not data or not data.get("Media"):
        return None
    m = data["Media"]
    return {
        "anilist_id": m["id"],
        "chapters": m["chapters"],  # None while a series is still releasing
        "volumes": m["volumes"],
        "score": m["averageScore"],
        "links": [(l["site"], l["type"], l["language"]) for l in m["externalLinks"]],
        "recommendations": [
            {"anilist_id": n["mediaRecommendation"]["id"],
             "title_english": n["mediaRecommendation"]["title"]["english"],
             "title_romaji": n["mediaRecommendation"]["title"]["romaji"],
             "votes": n["rating"]}
            for n in m["recommendations"]["nodes"]
            # Deleted entries come back as null; anime recommendations are skipped.
            if n["mediaRecommendation"] and n["mediaRecommendation"]["type"] == "MANGA"],
    }


def enrich(summary):
    """Add AniList facts to a MangaDex summary (returns a new dict).

    Added fields (None = unknown, e.g. no AniList link or AniList unreachable):
      chapters_total      total chapters from AniList
      official_languages  languages with an official release or reading site
      read_online         official reading sites, e.g. ["WEBTOON (English)"]
    """
    result = {**summary, "chapters_total": None, "official_languages": None, "read_online": None}
    languages = {"English"} if summary.get("official_english_link") else set()

    info = None
    if summary.get("anilist_id"):
        try:
            info = media(summary["anilist_id"])
        except AniListError as error:
            log.warning("AniList unavailable for %s: %s", summary["title"], error)

    if info is None:
        # MangaDex's engtl link alone still proves an English release.
        result["official_languages"] = sorted(languages) or None
        return result

    official = [(site, kind, lang) for site, kind, lang in info["links"]
                if kind in ("STREAMING", "INFO") and lang]
    languages |= {lang for _, _, lang in official}
    streaming = sorted({(site, lang) for site, kind, lang in official if kind == "STREAMING"},
                       key=lambda sl: (sl[1] != "English", sl))  # English first
    result["chapters_total"] = info["chapters"]
    result["official_languages"] = sorted(languages)
    result["read_online"] = [f"{site} ({lang})" for site, lang in streaming][:MAX_READ_ONLINE]
    result["_reading_sites"] = sorted({site for site, _ in streaming})  # full list, for the verifier
    return result
