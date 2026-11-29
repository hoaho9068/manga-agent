"""Tests for the OpenAI <-> Claude message conversion. No API key needed:
the last test swaps in a fake Claude client."""

import json

from agent import run_agent
from llm import ClaudeLLM, from_claude_response, to_claude_request
from taste_profile import load_reading_list


def test_swallowed_tool_call_is_retried_as_text(monkeypatch):
    """Ollama returned "" with no tool call although the model generated tokens. The client
    asks again without `tools`; the call comes back as text (here missing its final "}")
    and the agent can still read it."""
    import llm
    from agent import extract_tool_calls

    sent = []

    class Reply:
        status_code = 200

        def __init__(self, data):
            self.data = data

        def json(self):
            return self.data

    def fake_post(url, json, headers, timeout):
        sent.append(json)
        if len(sent) == 1:   # Ollama's parser dropped the call
            return Reply({"choices": [{"message": {"content": ""}}], "usage": {"completion_tokens": 113}})
        return Reply({"choices": [{"message": {"content":
                      '<tool_call>\n{"name": "get_details", "arguments": {"manga_ids": ["a", "b"]}\n</tool_call>'}}]})

    monkeypatch.setattr(llm.requests, "post", fake_post)
    tools = [{"type": "function", "function": {"name": "get_details", "parameters": {}}}]
    message = llm.LLM(use_cache=False).chat([{"role": "system", "content": "sys"},
                                             {"role": "user", "content": "go"}], tools=tools)

    assert "tools" in sent[0] and "tools" not in sent[1]            # second try: no Ollama parsing
    assert "<tools>" in sent[1]["messages"][0]["content"]          # tool list moved into the prompt
    assert extract_tool_calls(message) == [(None, "get_details", {"manga_ids": ["a", "b"]})]


def test_parse_json_closes_missing_brackets_but_not_inside_strings():
    import llm
    assert llm.parse_json('{"a": {"b": [1, 2]}') == {"a": {"b": [1, 2]}}
    assert llm.parse_json('{"a": "x}{]"') == {"a": "x}{]"}
    assert llm.parse_json("no json here") is None


def test_to_claude_request_converts_roles_and_tools():
    messages = [
        {"role": "system", "content": "be helpful"},
        {"role": "user", "content": "recommend"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "t1", "type": "function", "function": {"name": "a", "arguments": '{"x": 1}'}},
            {"id": "t2", "type": "function", "function": {"name": "b", "arguments": {"y": 2}}}]},
        {"role": "tool", "tool_call_id": "t1", "content": "r1"},
        {"role": "tool", "tool_call_id": "t2", "content": "r2"},
        {"role": "user", "content": "keep going"},
    ]
    system, out = to_claude_request(messages)
    assert system == "be helpful"
    assert [m["role"] for m in out] == ["user", "assistant", "user"]
    assert out[1]["content"] == [
        {"type": "tool_use", "id": "t1", "name": "a", "input": {"x": 1}},
        {"type": "tool_use", "id": "t2", "name": "b", "input": {"y": 2}}]
    # Both results and the follow-up text land in ONE user message.
    assert [b["type"] for b in out[2]["content"]] == ["tool_result", "tool_result", "text"]


def test_saved_claude_blocks_are_replayed_unchanged():
    blocks = [{"type": "thinking", "thinking": "", "signature": "sig"},
              {"type": "text", "text": "hi"}]
    _, out = to_claude_request([{"role": "user", "content": "q"},
                                {"role": "assistant", "content": "hi", "_claude_content": blocks}])
    assert out[1]["content"] is blocks


def test_from_claude_response():
    message = from_claude_response({"content": [
        {"type": "thinking", "thinking": "", "signature": "s"},
        {"type": "text", "text": "Searching."},
        {"type": "tool_use", "id": "tu1", "name": "search_title", "input": {"query": "Berserk"}}]})
    assert message["content"] == "Searching."
    assert message["tool_calls"][0]["function"] == {"name": "search_title",
                                                     "arguments": {"query": "Berserk"}}
    assert message["_claude_content"][0]["type"] == "thinking"


class FakeResponse:
    def __init__(self, content):
        self.content, self.stop_reason, self.stop_details = content, "tool_use", None

    def to_dict(self):
        return {"content": self.content}


class FakeClaudeClient:
    """Stands in for anthropic.Anthropic(): records every request, plays back scripted replies."""
    def __init__(self, replies):
        self.replies, self.requests = list(replies), []
        self.beta = self
        self.messages = self

    def create(self, **params):
        self.requests.append(params)
        return FakeResponse(self.replies.pop(0)(params))


def test_agent_runs_on_claude_backend():
    thinking = {"type": "thinking", "thinking": "", "signature": "abc"}

    def search(params):
        return [thinking, {"type": "tool_use", "id": "tu1", "name": "search_by_filters",
                           "input": {"include_tags": ["Action"], "limit": 5}}]

    def submit(params):
        result = json.loads(params["messages"][-1]["content"][0]["content"])["results"][0]
        return [{"type": "tool_use", "id": "tu2", "name": "submit_recommendations",
                 "input": {"picks": [{"id": result["id"], "title": result["title"], "reason": "r"}]}}]

    client = FakeClaudeClient([search, submit])
    llm = ClaudeLLM(model="claude-opus-5-5", use_cache=False, client=client)
    result = run_agent("action", load_reading_list("tests/sample_reading_list.json"),
                       llm, k=1, use_critic=False)

    assert result["stop_reason"] == "done" and len(result["picks"]) == 1
    second = client.requests[1]
    assert "temperature" not in second and second["system"]
    assert second["tools"][0]["input_schema"]["type"] == "object"
    assert second["messages"][1]["content"][0] == thinking          # replayed unchanged
    assert second["messages"][2]["content"][0]["tool_use_id"] == "tu1"
