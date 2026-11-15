"""
Critic step: ONE extra LLM call (not a separate agent) after verification.

Verification checks hard facts (exists, unread, constraints). The critic
checks the soft part: does each pick actually fit this user's taste, and is
the explanation grounded in the series' real tags and synopsis?

It sees only data retrieved from MangaDex, so its explanations can cite real
tags instead of whatever the agent remembered. If the critic's output is
malformed, every pick is kept: a broken critic must never break the run.

A rejection needs evidence that code can check. The critic must name the
disliked tag(s) the pick has, and the rejection only stands if the series
really has such a tag and it really is on the user's disliked list. Without
this, qwen2.5:7b rejected The Way of the Househusband for "Reincarnation,
Video Games, and Gore" (it has none of them) and rejected other picks for
Romance, which the profile listed as LIKED.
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
- keep: false ONLY if its "tags" include one of the user's disliked tags and that makes it a bad fit;
  otherwise true.
- conflict_tags: when keep is false, the disliked tags this candidate has, copied from its "tags".
  Otherwise an empty list.
- explanation: one or two sentences on why it fits this user. Use ONLY the tags and synopsis shown above.

Reply with JSON only:
{{"verdicts": [{{"id": "<id>", "keep": true, "conflict_tags": [], "explanation": "..."}}]}}"""


def critique(accepted, request, profile_text, llm, logger=None, disliked_tags=()):
    """Returns {id: {"keep": bool, "explanation": str}} for every accepted pick.
    `disliked_tags` are the tag names the profile lists as disliked."""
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

    tags_of = {a["summary"]["id"]: a["summary"]["tags"] for a in accepted}
    overruled = []  # rejections without checkable evidence; logged so they can be counted
    for verdict in parsed["verdicts"]:
        if not isinstance(verdict, dict) or verdict.get("id") not in verdicts:
            continue  # ignore verdicts for ids we never sent
        manga_id = verdict["id"]
        if verdict.get("keep") is False:
            claimed = verdict.get("conflict_tags")
            claimed = claimed if isinstance(claimed, list) else []
            proven = [t for t in claimed if t in disliked_tags and t in tags_of[manga_id]]
            if proven:
                verdicts[manga_id] = {"keep": False,
                                      "explanation": f"has disliked tag(s): {', '.join(proven)}"}
            else:
                overruled.append(manga_id)  # stays kept, with the agent's own reason
            continue
        verdicts[manga_id] = {
            "keep": True,
            "explanation": str(verdict.get("explanation") or verdicts[manga_id]["explanation"]),
        }
    if logger:
        logger.event("critic", verdicts=verdicts, overruled=overruled)
    return verdicts
