"""
Tool layer: the functions the LLM is allowed to call, plus their JSON schemas.

Design choices:
- Only 5 tools. Small local models pick the wrong tool more often when the list is long.
  Availability (official languages, reading sites) is a field of get_details,
  not a tool of its own, for the same reason.
- Tools never raise. Bad arguments come back as {"error": "..."} so the model
  can read the message and try again, instead of crashing the run.
- Search results hide titles already on the user's reading list. That saves
  tokens and removes the most common bad pick before verification even runs.
- Doujinshi (fan works) are excluded from searches by default.
"""

import anilist
import mangadex
import titles
import verify
from mangadex import MangaDexError

VALID_STATUSES = {"ongoing", "completed", "hiatus", "cancelled"}
SORT_ORDERS = {
    "follows": {"order[followedCount]": "desc"},
    "rating": {"order[rating]": "desc"},
    "latest": {"order[latestUploadedChapter]": "desc"},
}
MAX_RESULTS = 15
# include_tags means "must have ALL of these". qwen2.5:7b passed all 8 liked
# tags at once and got 0 results, then settled for obscure series that happened
# to have every tag. A small cap plus a hint on empty results steers it back.
MAX_INCLUDE_TAGS = 3


def _as_list(value):
    """Small models sometimes send "Action" instead of ["Action"]. Accept both."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    return list(value)


def _brief(summary):
    """Search results skip the description to save tokens; get_details has it."""
    return {key: summary[key] for key in
            ("id", "title", "status", "year", "original_language", "last_chapter", "tags")}


class Toolbox:
    """Holds per-run state (which IDs the user has read) and runs tools by name."""

    def __init__(self, read_ids, read_entries=()):
        self.read_ids = set(read_ids)
        self.read_entries = list(read_entries)  # lets get_similar accept a title from the list

    def _search(self, params):
        doujinshi_id = mangadex.tag_ids()["Doujinshi"]
        params = {**params, "excludedTags[]": params.get("excludedTags[]", []) + [doujinshi_id]}
        data = mangadex.get("/manga", params=params)
        summaries = [mangadex.summarize_manga(m) for m in data["data"]]
        unread = [s for s in summaries if s["id"] not in self.read_ids]
        return {
            "total_matches": data["total"],
            "already_read_hidden": len(summaries) - len(unread),
            "results": [_brief(s) for s in unread],
        }

    # ---------------------------------------------------------------- tools

    def search_title(self, query, limit=5):
        if not query or not str(query).strip():
            return {"error": "query must be a non-empty title"}
        limit = max(1, min(int(limit), MAX_RESULTS))
        return self._search({"title": query, "limit": limit,
                             "order[relevance]": "desc"})

    def get_details(self, manga_id):
        summary = verify.lookup(manga_id, with_anilist=True)
        if summary is None:
            return {"error": f"no manga with id {manga_id!r}. Use an id from a search result."}
        summary["already_read"] = summary["id"] in self.read_ids
        # Internal cross-reference fields; the model does not need them.
        for key in ("related_ids", "anilist_id", "official_english_link", "_reading_sites"):
            summary.pop(key, None)
        return summary

    def get_similar(self, series, limit=8):
        """Series AniList readers recommend for this one, mapped back to MangaDex ids.
        `series` is a MangaDex id or a title (titles on the reading list resolve
        to the exact entry the user rated)."""
        source = self._resolve_series(str(series))
        if source is None:
            return {"error": f"could not find {series!r}. Use a title from the reading list or an id."}
        if not source["anilist_id"]:
            return {"error": f"{source['title']!r} has no AniList link, so no recommendations. "
                             "Use search_by_filters instead."}
        info = anilist.media(source["anilist_id"])
        if info is None:
            return {"error": "AniList has no entry for this series. Use search_by_filters instead."}

        results, hidden = [], 0
        for rec in info["recommendations"][:max(1, min(int(limit), 10))]:
            found = self._find_on_mangadex(rec)
            if found is None:
                continue
            if found["id"] in self.read_ids:
                hidden += 1
                continue
            results.append({**_brief(found), "recommended_by_readers": rec["votes"]})
        return {"similar_to": source["title"], "already_read_hidden": hidden, "results": results}

    def _resolve_series(self, series):
        if mangadex.UUID.fullmatch(series.strip()):
            return verify.lookup(series.strip())
        for entry in self.read_entries:
            if titles.any_title_match([series], titles.all_names(entry)):
                return verify.lookup(entry["id"])
        summary, match = mangadex.find_series(series)
        return summary if match in ("exact", "ambiguous") else None

    @staticmethod
    def _find_on_mangadex(rec):
        """MangaDex entry for an AniList recommendation, or None.
        Titles are ambiguous ("Monster" x3), so a match only counts when the
        MangaDex entry links back to the SAME AniList id."""
        for name in (rec["title_english"], rec["title_romaji"]):
            if not name:
                continue
            for candidate in [mangadex.find_series(name)[0], *mangadex.same_title_candidates(name)]:
                if candidate and candidate["anilist_id"] == rec["anilist_id"]:
                    return candidate
        return None

    def search_by_filters(self, include_tags=None, exclude_tags=None, status=None,
                          original_language=None, sort="follows", limit=10, offset=0,
                          max_chapters=None):
        include_tags, exclude_tags = _as_list(include_tags), _as_list(exclude_tags)
        statuses, languages = _as_list(status), _as_list(original_language)

        if len(include_tags) > MAX_INCLUDE_TAGS:
            return {"error": f"use at most {MAX_INCLUDE_TAGS} include_tags. A series must have ALL of "
                             f"them, so pick the 1-{MAX_INCLUDE_TAGS} most important and search again."}
        include_ids, unknown_in = mangadex.resolve_tags(include_tags)
        exclude_ids, unknown_ex = mangadex.resolve_tags(exclude_tags)
        if unknown_in or unknown_ex:
            valid = sorted(n for n in mangadex.tag_ids() if n != "Doujinshi")
            return {"error": f"unknown tags {unknown_in + unknown_ex}. Valid tags: {valid}"}
        bad_status = [s for s in statuses if s not in VALID_STATUSES]
        if bad_status:
            return {"error": f"unknown status {bad_status}. Use {sorted(VALID_STATUSES)}"}
        if sort not in SORT_ORDERS:
            return {"error": f"unknown sort {sort!r}. Use {sorted(SORT_ORDERS)}"}

        params = {
            "includedTags[]": include_ids,
            "excludedTags[]": exclude_ids,
            "status[]": statuses,
            "originalLanguage[]": languages,
            "limit": max(1, min(int(limit), MAX_RESULTS)),
            "offset": max(0, int(offset)),
            **SORT_ORDERS[sort],
        }
        result = self._search(params)
        if max_chapters is not None:
            # MangaDex cannot filter by length, so drop results KNOWN to be too long.
            # Unknown lengths stay; the verifier checks them against AniList later.
            limit_ch = float(max_chapters)
            kept = [r for r in result["results"]
                    if verify.chapter_count(r) is None or verify.chapter_count(r) <= limit_ch]
            result["too_long_hidden"] = len(result["results"]) - len(kept)
            result["results"] = kept
        if result["total_matches"] == 0 and include_tags:
            result["hint"] = "No series has all of these include_tags. Remove one or more and search again."
        return result

    # ---------------------------------------------------------------- dispatch

    def run(self, name, arguments):
        """Call a tool by name. Returns a JSON-serializable dict, never raises."""
        functions = {
            "search_title": self.search_title,
            "get_details": self.get_details,
            "search_by_filters": self.search_by_filters,
            "get_similar": self.get_similar,
        }
        if name not in functions:
            return {"error": f"unknown tool {name!r}. Available: {sorted(functions)}"}
        try:
            return functions[name](**arguments)
        except TypeError as error:  # wrong / missing argument names
            return {"error": f"bad arguments for {name}: {error}"}
        except (ValueError, MangaDexError, anilist.AniListError) as error:
            return {"error": str(error)}


# JSON schemas in the OpenAI "tools" format, which Ollama also accepts.
# The descriptions are prompts too: they tell the model when to use each tool.
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_title",
            "description": "Find a series on MangaDex by name (English, romanized, or alternate titles). "
                           "Use this to check that a title you have in mind really exists and to get its id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Series title"},
                    "limit": {"type": "integer", "description": "Max results (default 5)"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_details",
            "description": "Get tags, status, length, synopsis, official release languages, and official "
                           "reading sites for one series by its MangaDex id.",
            "parameters": {
                "type": "object",
                "properties": {"manga_id": {"type": "string", "description": "MangaDex id"}},
                "required": ["manga_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_by_filters",
            "description": "Build a pool of candidate series by tags, status, and original language. "
                           "Already-read titles are hidden from results.",
            "parameters": {
                "type": "object",
                "properties": {
                    "include_tags": {"type": "array", "items": {"type": "string"},
                                     "description": "1-3 tags. Series must have ALL of them, e.g. [\"Action\", \"Fantasy\"]"},
                    "exclude_tags": {"type": "array", "items": {"type": "string"},
                                     "description": "Series must have NONE of these tags"},
                    "status": {"type": "array", "items": {"type": "string",
                               "enum": sorted(VALID_STATUSES)}},
                    "original_language": {"type": "array", "items": {"type": "string"},
                                          "description": "ja = manga, ko = manhwa, zh = manhua"},
                    "sort": {"type": "string", "enum": sorted(SORT_ORDERS),
                             "description": "follows = popular, rating = best rated, latest = recently updated"},
                    "limit": {"type": "integer", "description": "Max results (default 10, max 15)"},
                    "offset": {"type": "integer", "description": "Skip this many results to see more"},
                    "max_chapters": {"type": "integer",
                                     "description": "Hide series known to have more chapters than this"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_similar",
            "description": "Series that readers of the given series recommend (from AniList). "
                           "Use it on the user's top-rated series to find ones they are likely to enjoy.",
            "parameters": {
                "type": "object",
                "properties": {
                    "series": {"type": "string",
                               "description": "Title of a series from the user's reading list (or a MangaDex id)"},
                    "limit": {"type": "integer", "description": "Max results (default 8)"},
                },
                "required": ["series"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_recommendations",
            "description": "Submit your final recommendations. Every pick must use an id you got from a tool. "
                           "If some picks fail verification you will get the errors and can submit again.",
            "parameters": {
                "type": "object",
                "properties": {
                    "picks": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string", "description": "MangaDex id"},
                                "title": {"type": "string"},
                                "reason": {"type": "string",
                                           "description": "One sentence: why this fits the user, citing its tags or synopsis"},
                            },
                            "required": ["id", "title", "reason"],
                        },
                    },
                },
                "required": ["picks"],
            },
        },
    },
]
