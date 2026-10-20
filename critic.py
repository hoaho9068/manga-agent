"""
Critic step: ONE extra LLM call (not a separate agent) after verification.

Verification checks hard facts (exists, unread, constraints). The critic
checks the soft part: does each pick actually fit this user's taste, and is
the explanation grounded in the series' real tags and synopsis?

It sees only data retrieved from MangaDex, so its explanations can cite real
tags instead of whatever the agent remembered. If the critic's output is
malformed, every pick is kept: a broken critic must never break the run.
"""

import json

from llm import parse_json

CRITIC_PROMPT = """You review manga/manhwa recommendations for one user.

User request: {request}
User taste profile:
{profile}

Candidates (data retrieved from MangaDex):
{candidates}

For EACH candidate decide:
- keep: false ONLY if it clearly conflicts with the request or the disliked tags; otherwise true.
- explanation: one or two sentences on why it fits this user. Use ONLY the tags and synopsis shown above.

Reply with JSON only:
{{"verdicts": [{{"id": "<id>", "keep": true, "explanation": "..."}}]}}"""


def critique(accepted, request, profile_text, llm, logger=None):
    """Returns {id: {"keep": bool, "explanation": str}} for every accepted pick."""
    candidates = "\n".join(
        json.dumps({"id": a["summary"]["id"], "title": a["summary"]["title"],
                    "tags": a["summary"]["tags"], "synopsis": a["summary"]["description"]},
                   ensure_ascii=False)
        for a in accepted)
    prompt = CRITIC_PROMPT.format(request=request, profile=profile_text, candidates=candidates)
    reply = llm.chat([{"role": "user", "content": prompt}], json_mode=True)
    parsed = parse_json(reply.get("content"))

    # Default: keep everything with the agent's own reason.
    verdicts = {a["summary"]["id"]: {"keep": True, "explanation": a["reason"]} for a in accepted}
    if not isinstance(parsed, dict) or not isinstance(parsed.get("verdicts"), list):
        if logger:
            logger.event("critic_malformed", content=reply.get("content"))
        return verdicts

    for verdict in parsed["verdicts"]:
        if not isinstance(verdict, dict) or verdict.get("id") not in verdicts:
            continue  # ignore verdicts for ids we never sent
        verdicts[verdict["id"]] = {
            "keep": verdict.get("keep") is not False,
            "explanation": str(verdict.get("explanation") or verdicts[verdict["id"]]["explanation"]),
        }
    if logger:
        logger.event("critic", verdicts=verdicts)
    return verdicts
