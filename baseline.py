"""
Baseline: the plain-LLM system the agent is compared against.
Same model, same request, same reading list, but no tools, no verification,
no taste profile, no critic. One call, titles only.
"""

from llm import parse_json
from taste_profile import format_reading_list

BASELINE_PROMPT = """{request}

Series I already read, with my rating out of 10:
{reading_list}

Recommend exactly {k} series I have not read.
Reply with JSON only: {{"recommendations": [{{"title": "...", "reason": "..."}}]}}"""

MAX_ATTEMPTS = 2  # one retry if the reply is not valid JSON


def run_baseline(request, read_entries, llm, k=10, logger=None):
    prompt = BASELINE_PROMPT.format(request=request, k=k,
                                    reading_list=format_reading_list(read_entries))
    messages = [{"role": "user", "content": prompt}]

    for attempt in range(MAX_ATTEMPTS):
        reply = llm.chat(messages, json_mode=True)
        parsed = parse_json(reply.get("content"))
        recs = parsed.get("recommendations") if isinstance(parsed, dict) else None
        if isinstance(recs, list):
            picks = [{"id": None, "title": str(r.get("title", "")).strip(),
                      "reason": str(r.get("reason", ""))}
                     for r in recs if isinstance(r, dict) and r.get("title")][:k]
            if logger:
                logger.event("baseline", attempt=attempt, picks=picks)
            return {"picks": picks, "stop_reason": "done", "steps": attempt + 1}
        if logger:
            logger.event("baseline_malformed", attempt=attempt, content=reply.get("content"))
        messages += [reply, {"role": "user", "content": "That was not valid JSON. "
                             "Reply with JSON only in the format I gave."}]
    return {"picks": [], "stop_reason": "malformed", "steps": MAX_ATTEMPTS}
