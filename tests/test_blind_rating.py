"""The blind-rating pool and scores, on a tiny made-up results file (no network)."""

import json

import blind_rating


def test_pool_merges_shared_series_and_scores_per_system(tmp_path):
    runs = [
        {"system": "agent", "picks": [
            {"exists": True, "resolved_id": "a", "resolved_title": "Shared Series"},
            {"exists": True, "resolved_id": "b", "resolved_title": "Agent Only"}]},
        {"system": "baseline", "picks": [
            {"exists": True, "resolved_id": "a", "resolved_title": "Shared Series"},
            {"exists": False, "resolved_id": None, "resolved_title": None},
            {"exists": False, "resolved_id": None, "resolved_title": None}]},
    ]
    path = tmp_path / "results.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in runs), encoding="utf-8")

    items, invented = blind_rating.pool(path)
    assert set(items) == {"a", "b"}                        # the shared series appears once
    assert items["a"]["systems"] == {"agent", "baseline"}
    assert invented == {"baseline": 2}                     # invented picks are never shown

    s = blind_rating.scores(items, invented, {"a": 2, "b": 5})
    assert s["agent"]["avg_rating"] == 3.5 and s["agent"]["share_good"] == 0.5
    assert s["baseline"]["avg_rating"] == 2 and s["baseline"]["avg_with_invented_as_0"] == round(2 / 3, 2)
