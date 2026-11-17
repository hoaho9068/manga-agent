"""
Agent-loop tests with a scripted fake LLM (no Ollama needed). MangaDex calls
are real but cached after the first run.

The script makes the mistakes small models really make, and checks the
harness catches each one.
"""

import json

from agent import run_agent
from taste_profile import load_reading_list

READING_LIST = load_reading_list("tests/sample_reading_list.json")
SOLO_LEVELING = next(e for e in READING_LIST if e["title"] == "Solo Leveling")
FAKE_ID = "00000000-0000-4000-8000-000000000000"


class ScriptedLLM:
    """Plays back a list of steps. Each step is a function(messages) -> assistant message,
    so later steps can read ids out of earlier tool results, like a real model would."""
    model = "scripted"

    def __init__(self, steps):
        self.steps = list(steps)
        self.calls = []

    def chat(self, messages, tools=None, json_mode=False):
        self.calls.append(list(messages))  # snapshot: the agent keeps appending to `messages`
        return self.steps.pop(0)(messages)


def tool_call(name, args, call_id="c1"):
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": call_id, "type": "function",
         "function": {"name": name, "arguments": json.dumps(args)}}]}


def last_search_results(messages):
    for m in reversed(messages):
        if m["role"] == "tool" and '"results"' in m["content"]:
            return json.loads(m["content"])["results"]
    raise AssertionError("no search result in conversation")


def test_agent_recovers_from_typical_mistakes():
    def step_search(messages):
        return tool_call("search_by_filters", {"include_tags": ["Action"],
                                               "original_language": ["ko"], "limit": 10})

    def step_bad_submit(messages):
        r = last_search_results(messages)
        return tool_call("submit_recommendations", {"picks": [
            {"id": FAKE_ID, "title": "Invented Series", "reason": "x"},
            {"id": SOLO_LEVELING["id"], "title": "Solo Leveling", "reason": "x"},
            {"id": r[0]["id"], "title": "Totally Wrong Title", "reason": "x"},
            {"id": r[1]["id"], "title": r[1]["title"], "reason": "good fit"},
        ]}, call_id="c2")

    def step_chatter(messages):
        return {"role": "assistant", "content": "Let me think about more options."}

    def step_text_submit(messages):
        r = last_search_results(messages)
        # Tool call written as JSON text instead of a real tool call.
        return {"role": "assistant", "content": json.dumps({
            "name": "submit_recommendations",
            "arguments": {"picks": [{"id": r[2]["id"], "title": r[2]["title"], "reason": "y"},
                                    {"id": r[3]["id"], "title": r[3]["title"], "reason": "z"}]}})}

    llm = ScriptedLLM([step_search, step_bad_submit, step_chatter, step_text_submit])
    result = run_agent("action manhwa please", READING_LIST, llm, k=3, use_critic=False)

    assert result["stop_reason"] == "done"
    assert len(result["picks"]) == 3
    read_ids = {e["id"] for e in READING_LIST}
    assert not any(p["id"] in read_ids for p in result["picks"])

    # The verification feedback the model saw after the bad submit:
    feedback = json.loads(llm.calls[2][-1]["content"])
    errors = {r["title"]: r["errors"] for r in feedback["rejected"]}
    assert feedback["still_needed"] == 2
    assert errors["Invented Series"] == ["this id does not exist on MangaDex"]
    assert errors["Solo Leveling"] == ["the user has already read this"]
    assert any("not 'Totally Wrong Title'" in e for e in next(
        v for k, v in errors.items() if k not in ("Invented Series", "Solo Leveling")))
    # The chatter step got a nudge to use tools.
    assert "call" in llm.calls[3][-1]["content"].lower()


def test_critic_rejection_sends_agent_back_for_replacements():
    def step_search(messages):
        return tool_call("search_by_filters", {"include_tags": ["Action"], "limit": 10})

    def step_submit_two(messages):
        r = last_search_results(messages)
        return tool_call("submit_recommendations", {"picks": [
            {"id": r[i]["id"], "title": r[i]["title"], "reason": "fit"} for i in range(2)]})

    def step_critic(messages):
        # The critic gets one user message; reject the first candidate.
        candidates = [json.loads(line) for line in messages[0]["content"].splitlines()
                      if line.startswith('{"id"')]
        return {"role": "assistant", "content": json.dumps({"verdicts": [
            {"id": candidates[0]["id"], "keep": False, "conflict_tags": ["Action"],
             "explanation": "too much action"},
            {"id": candidates[1]["id"], "keep": True, "explanation": "grounded reason"}]})}

    def step_submit_replacement(messages):
        r = last_search_results(messages)
        return tool_call("submit_recommendations", {"picks": [
            {"id": r[5]["id"], "title": r[5]["title"], "reason": "replacement"}]})

    llm = ScriptedLLM([step_search, step_submit_two, step_critic, step_submit_replacement])
    # adjustments make Action a disliked tag, so the critic's evidence is real.
    result = run_agent("action", READING_LIST, llm, k=2, use_critic=True, adjustments={"Action": -5})

    assert result["stop_reason"] == "done"
    assert [p["reason"] for p in result["picks"]] == ["grounded reason", "replacement"]


def test_critic_needs_evidence_and_its_drops_stick():
    def step_search(messages):
        return tool_call("search_by_filters", {"include_tags": ["Action"], "limit": 10})

    def step_submit_two(messages):
        r = last_search_results(messages)
        return tool_call("submit_recommendations", {"picks": [
            {"id": r[i]["id"], "title": r[i]["title"], "reason": "fit"} for i in range(2)]})

    def step_critic(messages):
        candidates = [json.loads(line) for line in messages[0]["content"].splitlines()
                      if line.startswith('{"id"')]
        return {"role": "assistant", "content": json.dumps({"verdicts": [
            # Real evidence: Action is disliked and this series has it. The drop stands.
            {"id": candidates[0]["id"], "keep": False, "conflict_tags": ["Action"], "explanation": "x"},
            # No evidence: the named tag is not on the series. The drop is overruled.
            {"id": candidates[1]["id"], "keep": False, "conflict_tags": ["Not A Real Tag"],
             "explanation": "has tags the user dislikes"}]})}

    def step_resubmit_dropped(messages):
        r = last_search_results(messages)
        return tool_call("submit_recommendations", {"picks": [
            {"id": r[0]["id"], "title": r[0]["title"], "reason": "again"}]})

    def step_submit_replacement(messages):
        r = last_search_results(messages)
        return tool_call("submit_recommendations", {"picks": [
            {"id": r[5]["id"], "title": r[5]["title"], "reason": "replacement"}]})

    llm = ScriptedLLM([step_search, step_submit_two, step_critic,
                       step_resubmit_dropped, step_submit_replacement])
    result = run_agent("action", READING_LIST, llm, k=2, use_critic=True, adjustments={"Action": -5})

    assert result["stop_reason"] == "done"
    assert [p["reason"] for p in result["picks"]] == ["fit", "replacement"]  # overruled pick kept
    # Resubmitting the dropped pick got the critic's reason back, not an acceptance.
    feedback = json.loads(llm.calls[4][-1]["content"])
    assert feedback["still_needed"] == 1
    assert feedback["rejected"][0]["errors"] == ["critic: has disliked tag(s): Action"]


def test_empty_reply_gets_a_specific_nudge():
    empty = lambda messages: {"role": "assistant", "content": ""}
    llm = ScriptedLLM([empty] + [lambda m: tool_call("search_title", {"query": "Berserk"})] * 25)
    run_agent("anything", READING_LIST, llm, k=3, use_critic=False)
    assert "not valid JSON" in llm.calls[1][-1]["content"]


def test_scattered_chatter_does_not_end_the_run():
    """Only several replies IN A ROW without a tool call stop the agent."""
    chatter = lambda messages: {"role": "assistant", "content": "Let me think."}
    search = lambda messages: tool_call("search_by_filters", {"include_tags": ["Action"], "limit": 10})

    def submit(messages):
        r = last_search_results(messages)
        return tool_call("submit_recommendations", {"picks": [
            {"id": r[0]["id"], "title": r[0]["title"], "reason": "fit"}]})

    llm = ScriptedLLM([chatter, search, chatter, search, chatter, search, chatter, submit])
    result = run_agent("action", READING_LIST, llm, k=1, use_critic=False)
    assert result["stop_reason"] == "done"   # 4 chatter replies in total, never 4 in a row


def test_step_cap_stops_a_looping_model():
    loop = lambda messages: tool_call("search_title", {"query": "Berserk"})
    llm = ScriptedLLM([loop] * 50)
    result = run_agent("anything", READING_LIST, llm, k=3, use_critic=False)
    assert result["stop_reason"] == "step_cap"
    assert result["picks"] == []
