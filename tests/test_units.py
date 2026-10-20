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
