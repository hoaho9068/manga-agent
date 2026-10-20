"""Benchmark scoring tests: each pick lands in exactly the right category."""

import benchmark

SERIES = {
    "Good One":  {"id": "a", "title": "Good One", "tags": ["Horror"], "status": "completed",
                  "original_language": "ja", "last_chapter": "40"},
    "Too Long":  {"id": "b", "title": "Too Long", "tags": ["Horror"], "status": "completed",
                  "original_language": "ja", "last_chapter": "300"},
    "No Length": {"id": "c", "title": "No Length", "tags": ["Horror"], "status": "completed",
                  "original_language": "ja", "last_chapter": None, "chapters_total": None},
    "Read It":   {"id": "d", "title": "Read It", "tags": ["Horror"], "status": "completed",
                  "original_language": "ja", "last_chapter": "10"},
}


def test_categories(monkeypatch):
    monkeypatch.setattr(benchmark, "resolve", lambda pick: SERIES.get(pick["title"]))
    monkeypatch.setattr(benchmark.anilist, "enrich", lambda s: s)  # no AniList in tests
    picks = [{"title": t} for t in ["Good One", "Too Long", "No Length", "Made Up", "Read It", "Good One"]]
    gold = {"include_tags": ["Horror"], "max_chapters": 100}
    result = benchmark.score(picks, gold, read_entries=[SERIES["Read It"]], k=6)
    assert [p["category"] for p in result["picks"]] == [
        "satisfied", "violated", "unverifiable", "nonexistent", "already_read", "duplicate"]
    assert result["satisfied_rate"] == 1 / 6


def test_missing_picks_count_against_satisfied_rate(monkeypatch):
    monkeypatch.setattr(benchmark, "resolve", lambda pick: SERIES.get(pick["title"]))
    result = benchmark.score([{"title": "Good One"}], {}, read_entries=[], k=5)
    assert result["satisfied_rate"] == 0.2  # 1 good pick out of the 5 asked for


def test_constraint_comparison_ignores_order_and_empty_fields():
    assert benchmark.normalize_constraints({"include_tags": ["B", "A"], "exclude_tags": [], "max_chapters": None}) \
        == benchmark.normalize_constraints({"include_tags": ["A", "B"]})
