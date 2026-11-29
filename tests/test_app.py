"""End-to-end test of the web app with a scripted fake model (no Ollama needed).
MangaDex/AniList calls are real but cached after the first run."""

import json

import llm
from streamlit.testing.v1 import AppTest


class ScriptedLLM:
    """Replaces llm.LLM inside the app: constraints -> search -> submit."""
    model = "scripted"

    def __init__(self, *args, **kwargs):
        self.calls = 0

    def chat(self, messages, tools=None, json_mode=False):
        self.calls += 1
        if self.calls == 1:  # constraint extraction
            return {"role": "assistant", "content": "{}"}
        if self.calls == 2:
            return {"role": "assistant", "content": None, "tool_calls": [{
                "id": "c1", "type": "function",
                "function": {"name": "search_title", "arguments": json.dumps({"query": "Kingdom"})}}]}
        result = json.loads(messages[-1]["content"])["results"][0]
        return {"role": "assistant", "content": None, "tool_calls": [{
            "id": "c2", "type": "function", "function": {"name": "submit_recommendations",
            "arguments": json.dumps({"picks": [{"id": result["id"], "title": result["title"],
                                                "reason": "test reason"}]})}}]}


def test_recommend_flow_shows_trace_and_card(monkeypatch):
    monkeypatch.setattr(llm, "LLM", ScriptedLLM)
    monkeypatch.delenv("GOOGLE_BOOKS_API_KEY", raising=False)
    at = AppTest.from_file("../app.py", default_timeout=120).run()  # path is relative to this file
    at.sidebar.slider[0].set_value(1)
    at.sidebar.checkbox[0].uncheck()                                   # no critic
    at.sidebar.text_input[0].set_value("tests/sample_reading_list.json")
    at.text_input[0].input("something historical").run()
    at.button[0].click().run()

    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "search_title" in text                                       # live trace
    assert "Kingdom" in text and "test reason" in text                  # pick card
    assert any("accepted 1" in s.value for s in at.success)             # verifier line


def test_taste_tab_shows_profile_and_saves_a_rating(monkeypatch):
    import feedback
    calls = []
    monkeypatch.setattr(feedback, "rate", lambda q, r, path: calls.append((q, r, path)) or
                        {"status": "ok", "title": "Frieren", "weights": {}})
    at = AppTest.from_file("../app.py", default_timeout=120).run()
    at.sidebar.text_input[0].set_value("tests/sample_reading_list.json").run()
    assert not at.exception
    headers = [h.value for h in at.subheader]
    assert "Liked tags" in headers and any(h.startswith("Reading list (") for h in headers)

    at.text_input(key="rate_query").input("Frieren")
    at.slider(key="rate_value").set_value(9.5)
    next(b for b in at.button if b.label == "Save rating").click().run()
    assert calls == [("Frieren", 9.5, "tests/sample_reading_list.json")]  # saved to the chosen list
    assert any("Saved: Frieren" in s.value for s in at.success)
