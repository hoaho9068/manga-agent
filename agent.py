"""
The agent loop (plain Python, no framework).

Each step:
  1. Send the conversation + tool schemas to the LLM.
  2. If it called tools, run them and append the results to the conversation.
  3. If it called submit_recommendations, run verification (and the critic).
     Rejected picks go back to the model as errors so it can replace them.
  4. Stop when k picks are accepted, or when the step cap is hit.

The model decides which tools to call and when to submit. That is what makes
it an agent rather than a fixed workflow. The code decides what counts as a
valid answer.
"""

import json

import taste_profile
from critic import critique
from llm import parse_json
from tools import TOOL_SCHEMAS, Toolbox
from verify import verify_picks

MAX_STEPS = 20          # hard cap on LLM calls, so a confused model cannot loop forever
MAX_NUDGES = 3          # how many times we re-ask after a reply with no tool call
MAX_RESULT_CHARS = 6000  # trim huge tool results so they do not flood the context

SYSTEM_PROMPT = """You are a manga/manhwa recommendation agent backed by the MangaDex database.

Rules:
- Recommend exactly {k} series the user has NOT read.
- Every pick must use a MangaDex id that appeared in one of your tool results. Never invent ids.
- Work with tools: get_similar on the user's top-rated series to see what their readers also liked,
  search_by_filters to build candidate pools from tags the user likes, search_title to look up a
  specific series you have in mind, get_details for the synopsis, length, and where it can be read.
- When you have {k} good candidates, call submit_recommendations. Code will verify every pick;
  rejected picks come back with the reason, and you then submit replacements for those only.

User taste profile (computed from their ratings):
{profile}

Series the user already read, with their rating out of 10:
{reading_list}

Hard constraints (enforced by code): {constraints}
The request and these constraints override the taste profile."""


def describe_constraints(constraints):
    parts = []
    if constraints.get("include_tags"):
        parts.append(f"must have tags {constraints['include_tags']}")
    if constraints.get("exclude_tags"):
        parts.append(f"must not have tags {constraints['exclude_tags']}")
    if constraints.get("status"):
        parts.append(f"status in {constraints['status']}")
    if constraints.get("original_language"):
        parts.append(f"original language in {constraints['original_language']}")
    if constraints.get("max_chapters") is not None:
        parts.append(f"at most {constraints['max_chapters']} chapters")
    if constraints.get("available_in"):
        parts.append(f"officially released in {constraints['available_in']} (check get_details)")
    if constraints.get("read_on"):
        parts.append(f"readable on {constraints['read_on']} (check get_details)")
    return "; ".join(parts) or "none"


def extract_tool_calls(message):
    """Return [(call_id, name, arguments_dict_or_None)].

    Normal case: the API's tool_calls field. Fallback: small models sometimes
    write the call as JSON text in `content` instead, e.g.
    {"name": "search_title", "arguments": {"query": "..."}}.
    """
    calls = []
    for call in message.get("tool_calls") or []:
        raw = call["function"]["arguments"]
        args = raw if isinstance(raw, dict) else parse_json(raw)
        calls.append((call["id"], call["function"]["name"], args))
    if calls:
        return calls

    parsed = parse_json(message.get("content"))
    if isinstance(parsed, dict) and isinstance(parsed.get("name"), str):
        args = parsed.get("arguments", parsed.get("parameters", {}))
        return [(None, parsed["name"], args if isinstance(args, dict) else None)]
    return []


def run_agent(request, read_entries, llm, constraints=None, k=10,
              use_critic=True, logger=None, adjustments=None):
    """Run one recommendation session. Returns a result dict with the picks."""
    constraints = constraints or {}
    log = logger.event if logger else (lambda *a, **kw: None)

    weights = taste_profile.compute_tag_weights(read_entries, adjustments)
    # The request speaks for itself on the tags it names. Without this, a request
    # for "villainess manhwa" from a user whose profile dislikes Villainess made
    # qwen2.5:7b exclude the very tag it was asked for, and loop until the step cap.
    named = set(constraints.get("include_tags", [])) | set(constraints.get("exclude_tags", []))
    profile_text = taste_profile.summarize_profile(
        {tag: w for tag, w in weights.items() if tag not in named})
    toolbox = Toolbox(read_ids=[e["id"] for e in read_entries], read_entries=read_entries)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(
            k=k, profile=profile_text, reading_list=taste_profile.format_reading_list(read_entries),
            constraints=describe_constraints(constraints))},
        {"role": "user", "content": request},
    ]
    log("start", request=request, constraints=constraints, k=k, model=llm.model,
        use_critic=use_critic, profile=profile_text)

    accepted = {}          # id -> {"summary", "reason"}; kept across submissions
    critic_done = not use_critic
    nudges = 0
    stop_reason = "step_cap"

    for step in range(MAX_STEPS):
        message = llm.chat(messages, tools=TOOL_SCHEMAS)
        messages.append(message)
        log("llm", step=step, content=message.get("content"), tool_calls=message.get("tool_calls"))

        calls = extract_tool_calls(message)
        if not calls:
            nudges += 1
            if nudges > MAX_NUDGES:
                stop_reason = "no_tool_calls"
                break
            messages.append({"role": "user", "content":
                             "Please continue by calling a tool. When you have your picks, "
                             "call submit_recommendations."})
            continue

        finished = False
        for call_id, name, args in calls:
            if args is None:
                result = {"error": "arguments were not valid JSON. Send a JSON object."}
            elif name == "submit_recommendations":
                result, finished, critic_done = _handle_submit(
                    args, accepted, read_entries, constraints, k, critic_done,
                    request, profile_text, llm, logger, log)
            else:
                result = toolbox.run(name, args)
            log("tool", step=step, name=name, arguments=args, result=result)

            text = json.dumps(result, ensure_ascii=False)
            if len(text) > MAX_RESULT_CHARS:
                text = text[:MAX_RESULT_CHARS] + " ...(truncated)"
            if call_id is None:  # call came from the text fallback, no API id
                messages.append({"role": "user", "content": f"Result of {name}: {text}"})
            else:
                messages.append({"role": "tool", "tool_call_id": call_id, "content": text})
            if finished:
                break
        if finished:
            stop_reason = "done"
            break

    picks = [{"id": a["summary"]["id"], "title": a["summary"]["title"],
              "reason": a["reason"]} for a in list(accepted.values())[:k]]
    log("final", stop_reason=stop_reason, steps=step + 1, picks=picks)
    return {"picks": picks, "stop_reason": stop_reason, "steps": step + 1}


def _handle_submit(args, accepted, read_entries, constraints, k, critic_done,
                   request, profile_text, llm, logger, log):
    """Verify submitted picks, optionally run the critic once.
    Returns (tool_result, finished, critic_done)."""
    picks = args.get("picks")
    if not isinstance(picks, list):
        return {"error": "picks must be a list of {id, title, reason}"}, False, critic_done

    # The model often resubmits its whole list; skip picks accepted in an earlier round.
    new_picks = [p for p in picks if isinstance(p, dict) and p.get("id") not in accepted]
    good, bad = verify_picks(new_picks, read_entries, constraints)
    for g in good:
        accepted[g["summary"]["id"]] = g
    log("verify", accepted=[g["summary"]["id"] for g in good], rejected=bad)

    if len(accepted) >= k and not critic_done:
        critic_done = True
        verdicts = critique(list(accepted.values()), request, profile_text, llm, logger)
        dropped = []
        for manga_id, verdict in verdicts.items():
            if verdict["keep"]:
                accepted[manga_id]["reason"] = verdict["explanation"]
            else:
                dropped.append({"id": manga_id, "title": accepted[manga_id]["summary"]["title"],
                                "errors": [f"critic: {verdict['explanation']}"]})
                del accepted[manga_id]
        bad = bad + dropped

    if len(accepted) >= k:
        return {"status": "done", "accepted": len(accepted)}, True, critic_done
    return {
        "status": "need_more",
        "accepted_so_far": [a["summary"]["title"] for a in accepted.values()],
        "rejected": bad,
        "still_needed": k - len(accepted),
        "instruction": f"Find {k - len(accepted)} more series and submit ONLY the new picks.",
    }, False, critic_done
