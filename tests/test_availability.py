"""Tests for the AniList join: enrichment, availability constraints, get_similar mapping.
AniList and MangaDex calls are replaced with fakes, so these run offline."""

import anilist
import mangadex
import tools
from constraints import validate
from verify import check_constraints

FAKE_MEDIA = {
    "anilist_id": 1, "chapters": 120, "volumes": 12, "score": 80,
    "links": [("WEBTOON", "STREAMING", "English"), ("Naver Webtoon", "STREAMING", "Korean"),
              ("Yen Press", "INFO", "English"), ("Twitter", "SOCIAL", "Korean")],
    "recommendations": [],
}
SUMMARY = {"id": "md-1", "title": "Some Webtoon", "tags": ["Action"], "status": "completed",
           "original_language": "ko", "last_chapter": None, "year": 2020, "anilist_id": 1,
           "official_english_link": False}


def test_enrich_adds_languages_sites_and_length(monkeypatch):
    monkeypatch.setattr(anilist, "media", lambda _id: FAKE_MEDIA)
    e = anilist.enrich(SUMMARY)
    assert e["chapters_total"] == 120
    assert e["official_languages"] == ["English", "Korean"]          # SOCIAL links ignored
    assert e["read_online"][0] == "WEBTOON (English)"               # English first
    assert e["_reading_sites"] == ["Naver Webtoon", "WEBTOON"]


def test_enrich_without_anilist_falls_back_to_mangadex_link():
    e = anilist.enrich({**SUMMARY, "anilist_id": None, "official_english_link": True})
    assert e["official_languages"] == ["English"] and e["read_online"] is None


def test_availability_constraints(monkeypatch):
    monkeypatch.setattr(anilist, "media", lambda _id: FAKE_MEDIA)
    e = anilist.enrich(SUMMARY)
    assert check_constraints(e, {"available_in": ["English"], "read_on": ["Webtoon"],
                                 "max_chapters": 150}) == ([], [])  # AniList fills the length
    violations, _ = check_constraints(e, {"available_in": ["French"], "read_on": ["Tapas"]})
    assert len(violations) == 2
    # "Naver Webtoon" must not satisfy "WEBTOON": exact site match only.
    only_naver = {**e, "_reading_sites": ["Naver Webtoon"]}
    assert check_constraints(only_naver, {"read_on": ["WEBTOON"]})[0]


def test_missing_data_is_unknown_not_violation():
    bare = anilist.enrich({**SUMMARY, "anilist_id": None})
    violations, unknowns = check_constraints(bare, {"available_in": ["English"], "read_on": ["WEBTOON"],
                                                    "max_chapters": 100})
    assert violations == [] and len(unknowns) == 3


def test_validate_new_constraint_fields():
    constraints, warnings = validate({"available_in": ["english", "Klingon"],
                                      "read_on": ["webtoon", "MyFanSite"]})
    assert constraints == {"available_in": ["English"], "read_on": ["WEBTOON", "MyFanSite"]}
    assert len(warnings) == 1  # only the unknown site warns; unknown languages are dropped


def test_get_similar_only_keeps_matches_that_link_back(monkeypatch):
    recs = [{"anilist_id": 10, "title_english": "Right One", "title_romaji": None, "votes": 50},
            {"anilist_id": 20, "title_english": "Same Name", "title_romaji": None, "votes": 40}]
    monkeypatch.setattr(anilist, "media", lambda _id: {**FAKE_MEDIA, "recommendations": recs})
    monkeypatch.setattr(tools.verify, "lookup", lambda _id, with_anilist=False: SUMMARY)
    entries = {"Right One": {**SUMMARY, "id": "md-10", "title": "Right One", "anilist_id": 10},
               # MangaDex has a series with this title, but it is a DIFFERENT AniList entry.
               "Same Name": {**SUMMARY, "id": "md-99", "title": "Same Name", "anilist_id": 999}}
    monkeypatch.setattr(mangadex, "find_series", lambda name: (entries[name], "exact"))
    monkeypatch.setattr(mangadex, "same_title_candidates", lambda name: [entries[name]])

    result = tools.Toolbox(read_ids=[]).get_similar("00000000-0000-4000-8000-000000000001")
    assert [r["title"] for r in result["results"]] == ["Right One"]
