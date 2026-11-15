"""Unit tests for the pure functions: title matching, constraint checks, profile weights."""

import taste_profile
import titles
from verify import constraint_errors


def test_title_matching():
    assert titles.titles_match("Solo Leveling", "solo leveling!")
    assert titles.titles_match("Solo Leveling", "Solo Leveling (Book Version)")  # editions match loosely
    assert not titles.titles_match("Solo Leveling", "Solo Leveling (Book Version)", strict=True)
    assert not titles.titles_match("Solo Leveling", "Solo Leveling: Ragnarok")   # sequel is a different series
    assert titles.titles_match("One Punch-Man", "One-Punch Man")


SERIES = {"tags": ["Action", "Fantasy", "Romance"], "status": "completed",
          "original_language": "ko", "last_chapter": "120"}


def test_constraints_pass_and_fail():
    assert constraint_errors(SERIES, {}) == []
    assert constraint_errors(SERIES, {"include_tags": ["action"], "status": ["completed"],
                                      "original_language": ["ko"], "max_chapters": 150}) == []
    errors = constraint_errors(SERIES, {"include_tags": ["Horror"], "exclude_tags": ["Romance"],
                                        "status": ["ongoing"], "max_chapters": 100})
    assert len(errors) == 4


def test_unknown_length_cannot_pass_a_length_limit():
    ongoing = {**SERIES, "last_chapter": None}
    assert "unknown" in constraint_errors(ongoing, {"max_chapters": 100})[0]


def test_profile_weights():
    entries = [{"tags": ["Action"], "rating": 10},
               {"tags": ["Action"], "rating": 8},
               {"tags": ["Romance"], "rating": 3}]
    weights = taste_profile.compute_tag_weights(entries)
    assert weights["Action"] > 0 > weights["Romance"]
    # Manual adjustments are added on top of the computed weights.
    adjusted = taste_profile.compute_tag_weights(entries, {"Romance": 5})
    assert adjusted["Romance"] == weights["Romance"] + 5


def test_constraint_validation_drops_invalid_values():
    from constraints import validate
    constraints, warnings = validate({"include_tags": ["action", "Murim"], "exclude_tags": "Romance",
                                      "status": ["completed", "finished"], "original_language": ["ko"],
                                      "max_chapters": "100"})
    assert constraints == {"include_tags": ["Action"], "exclude_tags": ["Romance"],
                           "status": ["completed"], "original_language": ["ko"], "max_chapters": 100}
    assert warnings == ["ignored unknown tag 'Murim'"]


def test_content_warnings_are_never_liked():
    entries = [{"tags": ["Action", "Sexual Violence"], "rating": 10},
               {"tags": ["Romance", "Gore"], "rating": 2}]
    text = taste_profile.summarize_profile(taste_profile.compute_tag_weights(entries))
    liked, disliked = text.split("\n")
    assert "Sexual Violence" not in liked and "Action" in liked
    assert "Gore" in disliked  # a disliked content warning is still useful


def test_too_many_include_tags_is_rejected_with_advice():
    from tools import Toolbox
    result = Toolbox(read_ids=[]).run("search_by_filters",
                                      {"include_tags": ["Magic", "Fantasy", "Survival", "Adventure"]})
    assert "at most 3" in result["error"]


def test_max_chapters_hides_known_long_series(monkeypatch):
    from tools import Toolbox
    fake = {"total_matches": 3, "already_read_hidden": 0, "results": [
        {"title": "Long", "last_chapter": "500"}, {"title": "Short", "last_chapter": "40"},
        {"title": "Unknown", "last_chapter": None}]}
    toolbox = Toolbox(read_ids=[])
    monkeypatch.setattr(toolbox, "_search", lambda params: dict(fake, results=list(fake["results"])))
    result = toolbox.search_by_filters(include_tags=["Comedy"], max_chapters=60)
    assert [r["title"] for r in result["results"]] == ["Short", "Unknown"]
    assert result["too_long_hidden"] == 1


def test_request_tags_are_removed_from_profile_text():
    from agent import run_agent
    seen = {}

    class OneShot:  # captures the system prompt, then stops the loop
        model = "fake"
        def chat(self, messages, tools=None, json_mode=False):
            seen["system"] = messages[0]["content"]
            return {"role": "assistant", "content": "done"}

    entries = [{"id": "a", "title": "A", "tags": ["Villainess"], "rating": 2},
               {"id": "b", "title": "B", "tags": ["Action"], "rating": 10}]
    run_agent("villainess please", entries, OneShot(), constraints={"include_tags": ["Villainess"]},
              k=1, use_critic=False)
    profile_lines = [l for l in seen["system"].splitlines() if l.startswith(("Liked", "Disliked"))]
    assert "Villainess" not in " ".join(profile_lines)
    assert "override the taste profile" in seen["system"]


def test_tag_mentions_finds_genres_plurals_and_negations():
    from constraints import tag_mentions
    assert tag_mentions("A completed Japanese historical manga, no romance.") == \
        {"Historical": False, "Romance": True}
    assert tag_mentions("A completed zombie series with no sexual violence.") == \
        {"Zombies": False, "Sexual Violence": True}
    assert tag_mentions("Korean manhwa without harem or gore") == {"Harem": True, "Gore": True}
    assert "Magic" not in tag_mentions("a magical girls story")  # whole words only


def test_add_named_tags_fills_gaps_and_fixes_sides():
    from constraints import add_named_tags
    constraints, warnings = add_named_tags(
        "A completed supernatural manga with no romance",
        {"include_tags": ["Romance"], "status": ["completed"]}, [])
    assert constraints == {"status": ["completed"], "include_tags": ["Supernatural"],
                           "exclude_tags": ["Romance"]}
    assert len(warnings) == 2  # one move, one addition
