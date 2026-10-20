"""
Turn a free-text request into hard constraints for the verifier.

"completed manhwa under 100 chapters, no romance"
  -> {"status": ["completed"], "original_language": ["ko"],
      "max_chapters": 100, "exclude_tags": ["Romance"]}

One LLM call does the reading; plain code then validates every field against
what MangaDex actually supports and drops anything invalid (with a warning).
This runs BEFORE the agent, so the agent cannot quietly loosen the rules.
"""

import mangadex
from llm import parse_json
from tools import VALID_STATUSES

LANGUAGES = {"ja": "manga (Japanese)", "ko": "manhwa (Korean)", "zh": "manhua (Chinese)"}
# Language names as AniList writes them (for "officially available in ...").
RELEASE_LANGUAGES = {"English", "Japanese", "Korean", "Chinese", "French", "German", "Spanish",
                     "Portuguese", "Italian", "Indonesian", "Thai", "Vietnamese", "Polish", "Russian"}
# Official sites as AniList names them. Others are kept, with a warning.
KNOWN_SITES = {"WEBTOON", "Tapas", "Tappytoon", "Manta", "MANGA Plus", "VIZ", "K MANGA",
               "Azuki", "INKR", "Comikey", "Lezhin", "Pocket Comics", "MANGA MILLION"}

PROMPT = """Extract the HARD constraints from this manga/manhwa request. Only include
what the user explicitly asked for; vague preferences ("something fun") are not constraints.

Request: {request}

Valid tags: {tags}
Valid status values: {statuses}
Languages: {languages}
available_in: official release languages the user requires, e.g. ["English"] for
  "officially in English" or "legally readable in English". Valid: {release_languages}
read_on: reading sites/apps the user named, e.g. ["WEBTOON"], ["MANGA Plus"], ["Tapas"]

Reply with JSON only, using empty lists / null when not specified:
{{"include_tags": [], "exclude_tags": [], "status": [], "original_language": [],
 "max_chapters": null, "available_in": [], "read_on": []}}"""


def extract_constraints(request, llm):
    """Returns (constraints, warnings)."""
    tag_names = sorted(n for n in mangadex.tag_ids() if n != "Doujinshi")
    prompt = PROMPT.format(request=request, tags=", ".join(tag_names),
                           statuses=", ".join(sorted(VALID_STATUSES)),
                           languages=", ".join(f"{k} = {v}" for k, v in LANGUAGES.items()),
                           release_languages=", ".join(sorted(RELEASE_LANGUAGES)))
    reply = llm.chat([{"role": "user", "content": prompt}], json_mode=True)
    parsed = parse_json(reply.get("content"))
    if not isinstance(parsed, dict):
        return {}, ["could not read constraints from the model's reply; running with none"]
    return validate(parsed)


def validate(raw):
    """Keep only values MangaDex supports. Returns (constraints, warnings)."""
    warnings, constraints = [], {}
    canonical = {name.lower(): name for name in mangadex.tag_ids()}

    for field in ("include_tags", "exclude_tags"):
        kept = []
        for tag in _as_list(raw.get(field)):
            if str(tag).lower() in canonical:
                kept.append(canonical[str(tag).lower()])
            else:
                warnings.append(f"ignored unknown tag {tag!r}")
        if kept:
            constraints[field] = kept

    statuses = [s for s in _as_list(raw.get("status")) if s in VALID_STATUSES]
    if statuses:
        constraints["status"] = statuses
    languages = [l for l in _as_list(raw.get("original_language")) if l in LANGUAGES]
    if languages:
        constraints["original_language"] = languages

    max_chapters = raw.get("max_chapters")
    if max_chapters is not None:
        try:
            if int(max_chapters) > 0:
                constraints["max_chapters"] = int(max_chapters)
        except (TypeError, ValueError):
            warnings.append(f"ignored max_chapters {max_chapters!r}")

    release = {name.lower(): name for name in RELEASE_LANGUAGES}
    available = [release[str(l).lower()] for l in _as_list(raw.get("available_in")) if str(l).lower() in release]
    if available:
        constraints["available_in"] = available

    known = {site.lower(): site for site in KNOWN_SITES}
    sites = []
    for site in _as_list(raw.get("read_on")):
        site = str(site).strip()
        if site.lower() in known:
            sites.append(known[site.lower()])
        elif 0 < len(site) <= 40:
            sites.append(site)
            warnings.append(f"read_on site {site!r} is not in the known list; matched exactly against AniList")
    if sites:
        constraints["read_on"] = sites
    return constraints, warnings


def _as_list(value):
    if value is None:
        return []
    return [value] if isinstance(value, str) else list(value)
