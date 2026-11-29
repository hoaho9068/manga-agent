"""feedback.rate and feedback.say on temporary files, with MangaDex and the LLM faked (no network)."""

import json

import feedback
import mangadex

SERIES = {"id": "md-new", "title": "New Series", "alt_titles": [], "tags": ["Horror", "Action"],
          "status": "completed", "original_language": "ko", "year": 2020, "last_chapter": "80"}


def make_list(tmp_path):
    path = tmp_path / "reading_list.json"
    old = [{**SERIES, "id": f"md-{i}", "title": f"Old {i}", "rating": r} for i, r in enumerate((6, 8, 9))]
    path.write_text(json.dumps(old), encoding="utf-8")
    return path, tmp_path / "profile.json"


def test_rate_adds_then_replaces_a_series(tmp_path, monkeypatch):
    list_path, profile_path = make_list(tmp_path)
    monkeypatch.setattr(mangadex, "find_series", lambda q: (dict(SERIES), "exact"))

    result = feedback.rate("New Series", 9, list_path, profile_path)
    assert result["status"] == "ok" and result["title"] == "New Series"
    feedback.rate("New Series", 7.5, list_path, profile_path)          # rate again: replaces
    entries = json.loads(list_path.read_text(encoding="utf-8"))
    assert [e["rating"] for e in entries if e["id"] == "md-new"] == [7.5]
    assert profile_path.exists()                                         # weights saved for inspection


def test_rate_reports_problems_without_saving(tmp_path, monkeypatch):
    list_path, profile_path = make_list(tmp_path)
    before = list_path.read_text(encoding="utf-8")
    monkeypatch.setattr(mangadex, "find_series", lambda q: (dict(SERIES), "ambiguous"))
    monkeypatch.setattr(mangadex, "same_title_candidates", lambda q: [SERIES, {**SERIES, "id": "md-other"}])
    assert len(feedback.rate("Monster", 9, list_path, profile_path)["candidates"]) == 2
    monkeypatch.setattr(mangadex, "find_series", lambda q: (dict(SERIES), "review"))
    assert feedback.rate("Nwe Seires", 9, list_path, profile_path) == {"status": "not_found",
                                                                      "closest": "New Series"}
    assert feedback.rate("New Series", 11, list_path, profile_path)["status"] == "bad_rating"
    assert list_path.read_text(encoding="utf-8") == before                # nothing was written


class FakeLLM:
    def __init__(self, content):
        self.content = content

    def chat(self, messages, tools=None, json_mode=False):
        return {"role": "assistant", "content": self.content}


def test_say_keeps_only_real_tags_and_clamps(tmp_path, monkeypatch):
    list_path, profile_path = make_list(tmp_path)
    monkeypatch.setattr(mangadex, "tag_ids", lambda: {"Horror": "t1", "Romance": "t2", "Doujinshi": "t3"})
    llm = FakeLLM('{"adjustments": {"horror": 1.5, "Romance": -5, "Not A Tag": 1}}')

    result = feedback.say("less romance, more horror", llm, list_path, profile_path)
    assert result["applied"] == {"Horror": 1.5, "Romance": -2.0}          # case fixed, -5 clamped to -2
    assert len(result["ignored"]) == 1
    saved = json.loads(profile_path.read_text(encoding="utf-8"))["adjustments"]
    assert saved == {"Horror": 1.5, "Romance": -2.0}


def test_say_with_an_unreadable_reply_changes_nothing(tmp_path, monkeypatch):
    list_path, profile_path = make_list(tmp_path)
    monkeypatch.setattr(mangadex, "tag_ids", lambda: {"Horror": "t1"})
    assert feedback.say("hmm", FakeLLM("sorry, I can't"), list_path, profile_path) == {"status": "unclear"}
    assert not profile_path.exists()
