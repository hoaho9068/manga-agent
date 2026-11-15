"""
Verification step: plain, deterministic code (no LLM) that checks every pick
the agent submits. Failed picks are sent back to the agent as error messages
so it can replace them.

Checks for each pick:
  1. The id exists on MangaDex.
  2. The title the model wrote belongs to that id (catches a real id paired
     with an invented or wrong title).
  3. It is not already on the reading list (by id or by matching title).
  4. It is not a duplicate of another pick.
  5. Its metadata satisfies the user's constraints: tags, status, original
     language, length, official release language, reading site.

Constraints are fixed BEFORE the agent runs (see constraints.py), so the
agent cannot loosen them by "forgetting" them.

Each constraint result is one of three things:
  satisfied  - the data proves it
  violated   - the data disproves it ("has 200 chapters, limit is 150")
  unknown    - the data is missing ("chapter count unknown")
For the agent, unknown counts as a failure: "cannot confirm" is not "passes".
The benchmark reports violated and unknown separately, to be fair to systems
whose picks might be fine but undocumented.
"""

import anilist
import mangadex
import titles
from mangadex import MangaDexError

# Constraints that need AniList data; only these trigger the (slower) AniList lookup.
NEEDS_ANILIST = {"max_chapters", "available_in", "read_on"}


def lookup(manga_id, with_anilist=False):
    """Summary for an id, or None if it does not exist."""
    try:
        summary = mangadex.summarize_manga(mangadex.get(f"/manga/{manga_id}")["data"])
    except MangaDexError:
        return None
    return anilist.enrich(summary) if with_anilist else summary


def needs_anilist(constraints):
    return any(constraints.get(key) for key in NEEDS_ANILIST)


def check_constraints(summary, constraints):
    """Returns (violations, unknowns): two lists of human-readable reasons."""
    violations, unknowns = [], []
    tags = {t.lower() for t in summary["tags"]}

    missing = [t for t in constraints.get("include_tags", []) if t.lower() not in tags]
    if missing:
        violations.append(f"missing required tags {missing}")
    forbidden = [t for t in constraints.get("exclude_tags", []) if t.lower() in tags]
    if forbidden:
        violations.append(f"has excluded tags {forbidden}")

    statuses = constraints.get("status", [])
    if statuses and summary["status"] not in statuses:
        violations.append(f"status is {summary['status']!r}, need one of {statuses}")

    languages = constraints.get("original_language", [])
    if languages and summary["original_language"] not in languages:
        violations.append(f"original language is {summary['original_language']!r}, need one of {languages}")

    max_chapters = constraints.get("max_chapters")
    if max_chapters is not None:
        length = chapter_count(summary)
        if length is None:
            unknowns.append("chapter count is unknown (MangaDex and AniList), so it cannot be "
                            f"confirmed to be under {max_chapters} chapters")
        elif length > max_chapters:
            violations.append(f"has {length:g} chapters, limit is {max_chapters}")

    wanted_languages = constraints.get("available_in", [])
    if wanted_languages:
        official = summary.get("official_languages")
        if official is None:
            unknowns.append("no official-release data, so it cannot be confirmed to be "
                            f"available in {wanted_languages}")
        elif not set(wanted_languages) & set(official):
            violations.append(f"officially available only in {official}, need one of {wanted_languages}")

    wanted_sites = constraints.get("read_on", [])
    if wanted_sites:
        sites = summary.get("_reading_sites")
        if sites is None:
            unknowns.append(f"no reading-site data, so it cannot be confirmed to be on {wanted_sites}")
        elif not {site_key(s) for s in wanted_sites} & {site_key(s) for s in sites}:
            violations.append(f"readable on {sites or 'no listed sites'}, need one of {wanted_sites}")
    return violations, unknowns


def constraint_errors(summary, constraints):
    """All reasons a series fails the constraints (violations and unknowns)."""
    violations, unknowns = check_constraints(summary, constraints)
    return violations + unknowns


def site_key(name):
    """'MANGA Plus' -> 'mangaplus'. Exact after this, so 'Naver Webtoon' != 'WEBTOON'."""
    return "".join(ch for ch in name.lower() if ch.isalnum())


def chapter_count(summary):
    """Total chapters: MangaDex's lastChapter if numeric, else AniList's count, else None."""
    try:
        return float(summary["last_chapter"])
    except (TypeError, ValueError):
        total = summary.get("chapters_total")
        return float(total) if total else None


def verify_picks(picks, read_entries, constraints, earlier=()):
    """Check every pick.

    `earlier` holds the summaries of picks accepted in earlier submissions, so a
    duplicate is caught across rounds too.

    Returns (accepted, rejected):
      accepted: list of {"summary": ..., "reason": ...} for picks that passed
      rejected: list of {"id", "title", "errors"} for picks that failed
    """
    read_ids = {entry["id"] for entry in read_entries}
    with_anilist = needs_anilist(constraints)
    accepted, rejected = [], []
    kept = list(earlier)  # summaries of every pick accepted so far

    for pick in picks:
        manga_id = str(pick.get("id", "")).strip()
        claimed_title = str(pick.get("title", "")).strip()
        errors = []

        summary = lookup(manga_id, with_anilist) if manga_id else None
        if summary is None:
            rejected.append({"id": manga_id, "title": claimed_title,
                             "errors": ["this id does not exist on MangaDex"]})
            continue

        if claimed_title and not titles.any_title_match([claimed_title], titles.all_names(summary)):
            errors.append(f"id {manga_id} is {summary['title']!r}, not {claimed_title!r}")
        if is_read(summary, read_ids, read_entries):
            errors.append("the user has already read this")
        twin = next((other for other in kept if same_series(summary, other)), None)
        if twin:
            errors.append(f"duplicate of another pick ({twin['title']!r})")
        errors += constraint_errors(summary, constraints)

        if errors:
            rejected.append({"id": manga_id, "title": summary["title"], "errors": errors})
        else:
            kept.append(summary)
            accepted.append({"summary": summary, "reason": pick.get("reason", "")})

    return accepted, rejected


def same_series(a, b):
    """Same id, or matching titles. MangaDex lists some series more than once
    ("Dragon Ball Super" and its "Digital Colored Comics" edition), and the
    evaluation scorer counts those as one series, so the verifier must too."""
    return a["id"] == b["id"] or titles.any_title_match(titles.all_names(a), titles.all_names(b))


def is_read(summary, read_ids, read_entries):
    return summary["id"] in read_ids or any(
        titles.any_title_match(titles.all_names(summary), titles.all_names(entry))
        for entry in read_entries)
