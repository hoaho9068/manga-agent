"""
Turn a free-text request into hard constraints for the verifier.

"completed manhwa under 100 chapters, no romance"
  -> {"status": ["completed"], "original_language": ["ko"],
      "max_chapters": 100, "exclude_tags": ["Romance"]}

One LLM call does the reading; plain code then validates every field against
what MangaDex actually supports and drops anything invalid (with a warning).
This runs BEFORE the agent, so the agent cannot quietly loosen the rules.
"""

import re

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
        constraints, warnings = {}, ["could not read constraints from the model's reply"]
    else:
        constraints, warnings = validate(parsed)
        constraints = drop_unnamed(request, constraints, warnings)
    return add_named_tags(request, constraints, warnings)


# ---------------------------------------------------------------- code check: nothing invented
# Found in the web app (Nov 28), not on either benchmark: for "a complete korean
# manwha with op protagonist" qwen2.5:7b added "available in English" and four
# genres (Action, Adventure, Fantasy, Isekai) that the request never names. The
# verifier then enforced them as hard rules, and the run ended with 0 picks.
# Rule: a tag, release language or reading site is a HARD constraint only if the
# request names it. (Checked: all 40 benchmark answer keys name theirs.)

def _squash(text):
    """'MANGA Plus' -> 'mangaplus', for matching site names written with or without spaces."""
    return "".join(_words(text))


def drop_unnamed(request, constraints, warnings):
    named_tags = tag_mentions(request)
    words, squashed = set(_words(request)), _squash(request)
    out = dict(constraints)
    for field in ("include_tags", "exclude_tags"):
        kept = [t for t in out.get(field, []) if t in named_tags]
        for tag in out.get(field, []):
            if tag not in named_tags:
                warnings.append(f"dropped {tag!r} from {field}: the request does not name it")
        out[field] = kept
    checks = {"available_in": lambda lang: lang.lower() in words,
              "read_on": lambda site: _squash(site) in squashed}
    for field, is_named in checks.items():
        kept = [v for v in out.get(field, []) if is_named(v)]
        for value in out.get(field, []):
            if not is_named(value):
                warnings.append(f"dropped {value!r} from {field}: the request does not name it")
        out[field] = kept
    return {k: v for k, v in out.items() if v not in ([], None)}


# ---------------------------------------------------------------- code check on tags
# Found on the development benchmark: qwen2.5:7b often dropped the main genre
# ("historical manga" -> no Historical tag), and the verifier then enforced the
# incomplete constraints. Tag names are a fixed list, so plain code can find them.

NEGATIONS = {"no", "without", "not", "avoid", "except", "minus", "zero", "non"}
NEGATION_WINDOW = 3  # a negation word up to 3 words before the tag negates it


def _words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def tag_mentions(request):
    """{tag: negated} for every MangaDex tag named in the request.
    Matches whole words, plus the singular of a plural tag ("zombie" -> Zombies)."""
    words = _words(request)
    mentions = {}
    for name, group in mangadex.tag_groups().items():
        if group == "format":  # "Long Strip", "Oneshot"... describe layout, not content
            continue
        tag = _words(name)
        forms = {tuple(tag)}
        if tag[-1].endswith("s"):
            forms.add(tuple(tag[:-1] + [tag[-1][:-1]]))
        for i in range(len(words)):
            if any(tuple(words[i:i + len(form)]) == form for form in forms):
                negated = any(w in NEGATIONS for w in words[max(0, i - NEGATION_WINDOW):i])
                mentions[name] = mentions.get(name, False) or negated
    return mentions


def add_named_tags(request, constraints, warnings):
    """Make include/exclude tags agree with the tags the request names.
    Known limitation: a title containing a tag word ("something like Monster")
    also counts as naming the tag; the warning makes that visible."""
    include = list(constraints.get("include_tags", []))
    exclude = list(constraints.get("exclude_tags", []))
    for tag, negated in tag_mentions(request).items():
        right, wrong = (exclude, include) if negated else (include, exclude)
        if tag in wrong:
            wrong.remove(tag)
            right.append(tag)
            warnings.append(f"moved {tag!r} to {'exclude' if negated else 'include'}_tags (request text)")
        elif tag not in right:
            right.append(tag)
            warnings.append(f"added {tag!r} to {'exclude' if negated else 'include'}_tags (named in the request)")
    constraints = {k: v for k, v in constraints.items() if k not in ("include_tags", "exclude_tags")}
    if include:
        constraints["include_tags"] = include
    if exclude:
        constraints["exclude_tags"] = exclude
    return constraints, warnings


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
