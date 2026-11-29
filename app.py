"""
Web demo (Streamlit). Same pipeline as recommend.py, but it shows the agent
working: every tool call, every verifier rejection, the critic, then the
final picks with facts the harness added (where to read, length, price).

Run:  double-click start_app.bat, or .venv\\Scripts\\streamlit run app.py
      (opens http://localhost:8501; Ollama must be running for the local model)

Tabs: Recommend (live agent trace + pick cards), My taste (reading list, taste
profile, rate a series, free-text feedback; uses feedback.py), Benchmark results.

How the live trace works: run_agent() already reports every step through
logger.event(...). LiveLogger is a RunLogger that ALSO draws each event on the
page, so the agent code is unchanged and the log file is still written.
"""

import json
import os
from pathlib import Path

import streamlit as st

import feedback
import taste_profile
from agent import run_agent
from constraints import extract_constraints
from llm import LLM, ClaudeLLM, LLMError
from recommend import pick_facts
from run_log import RunLogger

CLAUDE_MODELS = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"]
BENCHMARK_RESULTS = [  # held-out first: it is the headline
    (Path("results") / "benchmark_test_v7.jsonl", "Held-out requests, current agent (v7)"),
    (Path("results") / "benchmark_test_v6.jsonl", "Held-out requests, agent v6"),
    (Path("results") / "benchmark_test_v5.jsonl", "Held-out requests, agent v5"),
    (Path("results") / "benchmark_test.jsonl", "Held-out requests, first agent version (v1)"),
    (Path("results") / "benchmark.jsonl", "Development requests (v1)"),
]
CATEGORIES = ["satisfied", "violated", "unverifiable", "nonexistent", "already_read", "duplicate"]


# ---------------------------------------------------------------- live trace

class LiveLogger(RunLogger):
    """Writes events to logs/ like RunLogger, and also renders them into `box`."""

    def __init__(self, box):
        super().__init__()
        self.box = box

    def event(self, kind, **data):
        super().event(kind, **data)
        render_event(self.box, kind, data)


def render_event(box, kind, data):
    if kind == "start":
        box.caption(f"Model: {data['model']}  |  k = {data['k']}  |  critic: {data['use_critic']}")
        box.caption(data["profile"].replace("\n", "  \n"))
    elif kind == "llm" and not data.get("tool_calls"):
        if "<tool_call>" in (data.get("content") or ""):  # recovered by llm.LLM._send_tools_as_text
            box.info("Ollama could not parse this tool call, so the harness asked again without "
                     "Ollama's parser and read the call from the model's text.")
        elif (data.get("content") or "").strip():
            box.markdown(f"**Model (text, no tool call):** {data['content'][:300]}")
        else:  # Ollama drops a tool call it cannot parse and returns an empty reply
            box.warning("Model reply was empty (its tool call was not valid JSON). "
                        "The harness told it what went wrong and asked again.")
    elif kind == "tool" and data["name"] != "submit_recommendations":
        box.markdown(f"**Step {data['step']}: `{data['name']}`** `{json.dumps(data['arguments'], ensure_ascii=False)[:160]}`")
        box.caption(summarize_result(data["result"]))
    elif kind == "verify":
        if data["accepted"]:
            box.success(f"Verifier accepted {len(data['accepted'])} pick(s)")
        for rejected in data["rejected"]:
            box.error(f"Verifier rejected **{rejected['title']}**: {'; '.join(rejected['errors'])}")
    elif kind == "critic":
        for verdict in data["verdicts"].values():
            if not verdict["keep"]:
                box.warning(f"Critic dropped a pick: {verdict['explanation']}")
        if data.get("overruled"):
            box.info(f"Code overruled {len(data['overruled'])} critic rejection(s): "
                     "the critic named no disliked tag that the series really has.")
        box.caption("Critic reviewed the picks and wrote grounded explanations.")
    elif kind == "final":
        box.markdown(f"**Finished:** {data['stop_reason']} after {data['steps']} steps")


def summarize_result(result):
    """One line describing a tool result."""
    if "error" in result:
        return f"Error returned to the model: {result['error'][:200]}"
    if "results" in result:
        names = ", ".join(r["title"] for r in result["results"][:5])
        more = f" (+{len(result['results']) - 5} more)" if len(result["results"]) > 5 else ""
        hidden = result.get("already_read_hidden", 0)
        return f"{len(result['results'])} results: {names}{more}" + (f"  |  {hidden} already-read hidden" if hidden else "")
    if "series" in result:  # get_details: up to 4 series per call
        return "Details: " + "; ".join(
            f"{s['title']} ({s.get('status')})" if "title" in s else s.get("error", "?")[:80]
            for s in result["series"])
    return json.dumps(result, ensure_ascii=False)[:200]


# ---------------------------------------------------------------- pick cards

def render_pick(number, pick, facts):
    with st.container(border=True):
        st.markdown(f"### {number}. {pick['title']}")
        st.write(pick["reason"])
        details = facts["details"]
        if details:
            cols = st.columns(3)
            length = details["last_chapter"] or details.get("chapters_total") or "unknown"
            cols[0].markdown(f"**Status**  \n{details['status']}, {length} chapters")
            cols[1].markdown(f"**Tags**  \n{', '.join(details['tags'][:6])}")
            cols[2].markdown(f"**Read officially**  \n{', '.join((details.get('read_online') or ['not listed'])[:3])}")
        st.caption(facts["price_line"])
        st.link_button("Open on MangaDex", facts["url"])


# ---------------------------------------------------------------- pages

def sidebar_settings():
    """The sidebar, shared by every tab. Returns the chosen settings."""
    with st.sidebar:
        st.header("Settings")
        provider = st.radio("Model", ["Local (Ollama, free)", "Claude (uses API credit)"])
        claude_model = None
        if provider.startswith("Claude"):
            if not os.environ.get("ANTHROPIC_API_KEY"):
                st.error("ANTHROPIC_API_KEY is not set in the terminal that started the app.")
            claude_model = st.selectbox("Claude model", CLAUDE_MODELS)
        k = st.slider("Number of picks", 1, 10, 5)
        use_critic = st.checkbox("Critic step", value=True)
        budget = st.number_input("Budget per volume (USD, 0 = none)", min_value=0.0, value=0.0, step=1.0)
        reading_list_path = st.text_input("Reading list", str(taste_profile.READING_LIST_PATH))
    return {"claude_model": claude_model, "k": k, "use_critic": use_critic,
            "budget": budget, "reading_list": reading_list_path}


def make_llm_for(settings):
    return ClaudeLLM(model=settings["claude_model"]) if settings["claude_model"] else LLM()


def recommend_page(settings):
    k, use_critic, budget = settings["k"], settings["use_critic"], settings["budget"]
    request = st.text_input("What do you want to read?",
                            placeholder="A completed Korean manhwa under 150 chapters, no romance")
    if st.button("Recommend", type="primary", disabled=not request):
        try:
            llm = make_llm_for(settings)
            entries = taste_profile.load_reading_list(settings["reading_list"])
        except (LLMError, OSError) as error:
            st.error(str(error))
            return
        with st.status("Agent working...", expanded=True) as status:
            try:
                constraints, warnings = extract_constraints(request, llm)
                status.markdown(f"**Constraints (enforced by code):** `{constraints or 'none'}`")
                for w in warnings:
                    status.warning(w)
                logger = LiveLogger(status)
                result = run_agent(request, entries, llm, constraints=constraints, k=k,
                                   use_critic=use_critic, logger=logger,
                                   adjustments=taste_profile.load_adjustments())
                facts = [pick_facts(p, budget or None, logger) for p in result["picks"]]
            except LLMError as error:
                status.update(label="Failed", state="error")
                st.error(str(error))
                return
            status.update(label=f"Done: {len(result['picks'])} verified picks "
                                f"({result['steps']} steps)", state="complete", expanded=False)
        # Keep the result so it survives Streamlit's rerun on the next click.
        st.session_state["last"] = {"request": request, "result": result, "facts": facts,
                                    "log": str(logger.path)}

    last = st.session_state.get("last")
    if last:
        st.subheader(f"Recommendations for: {last['request']}")
        if not last["result"]["picks"]:
            st.warning(f"No pick passed verification ({last['result']['stop_reason']}).")
        for i, (pick, facts) in enumerate(zip(last["result"]["picks"], last["facts"]), 1):
            render_pick(i, pick, facts)
        st.caption(f"Full trace: {last['log']}")


def taste_page(settings):
    """The persistent taste profile: see it, rate a series, or say what you want.
    Changes are saved to disk (reading_list.json, profile.json) and the next
    recommendation uses them. The work is done by feedback.py; this only shows it."""
    list_path = settings["reading_list"]
    st.caption("Built from your ratings and feedback. The agent sees this profile in its prompt, "
               "and changes here are saved and used by the next request.")
    col_rate, col_say = st.columns(2)
    with col_rate.form("rate", clear_on_submit=True):
        st.subheader("Rate a series")
        query = st.text_input("Title or MangaDex id", placeholder="Frieren: Beyond Journey's End",
                              key="rate_query")
        rating = st.slider("Rating", 1.0, 10.0, 8.0, 0.5, key="rate_value")
        if st.form_submit_button("Save rating") and query.strip():
            with st.spinner("Looking it up on MangaDex..."):
                show_rate_result(feedback.rate(query.strip(), rating, list_path))
    with col_say.form("say", clear_on_submit=True):
        st.subheader("Tell it what you want")
        text = st.text_area("Feedback in your own words", placeholder="Less romance, more horror please",
                            key="say_text")
        if st.form_submit_button("Update profile") and text.strip():
            try:
                with st.spinner("The model is reading your feedback..."):
                    show_say_result(feedback.say(text.strip(), make_llm_for(settings), list_path))
            except LLMError as error:
                st.error(str(error))

    try:
        entries = taste_profile.load_reading_list(list_path)
    except OSError as error:
        st.error(str(error))
        return
    adjustments = taste_profile.load_adjustments()
    liked, disliked = taste_profile.liked_and_disliked(
        taste_profile.compute_tag_weights(entries, adjustments))
    col_liked, col_disliked = st.columns(2)
    col_liked.subheader("Liked tags")
    col_liked.dataframe([{"tag": t, "weight": round(w, 2)} for t, w in liked] or [{"tag": "none yet"}],
                        hide_index=True, use_container_width=True)
    col_disliked.subheader("Disliked tags")
    col_disliked.dataframe([{"tag": t, "weight": round(w, 2)} for t, w in disliked] or [{"tag": "none yet"}],
                           hide_index=True, use_container_width=True)
    if adjustments:
        st.caption("From your feedback: " + ", ".join(f"{t} {d:+.1f}" for t, d in sorted(adjustments.items())))

    rated = sorted(entries, key=lambda e: -(e.get("rating") or 0))
    st.subheader(f"Reading list ({len(rated)} series)")
    st.dataframe([{"title": e["title"], "rating": e.get("rating"), "language": e.get("original_language"),
                   "status": e.get("status"), "tags": ", ".join(e.get("tags", [])[:5])} for e in rated],
                 hide_index=True, use_container_width=True)


def show_rate_result(result):
    if result["status"] == "ok":
        st.success(f"Saved: {result['title']}. The profile below is updated.")
    elif result["status"] == "ambiguous":
        st.warning("Several series have that title. Paste the MangaDex id of the one you mean:")
        for candidate in result["candidates"]:
            st.code(f"{candidate['id']}  {candidate['title']} ({candidate.get('year') or '?'}, "
                    f"{candidate.get('original_language', '?')})", language=None)
    elif result["status"] == "not_found":
        closest = f" Closest match: {result['closest']}." if result["closest"] else ""
        st.error(f"Not found exactly on MangaDex.{closest} Try the exact title or its MangaDex id.")
    else:
        st.error("The rating must be a number from 0 to 10.")


def show_say_result(result):
    if result["status"] != "ok":
        st.error("The model's reply could not be read, so the profile is unchanged. Try rephrasing.")
        return
    if result["applied"]:
        st.success("Profile updated: " + ", ".join(f"{t} {d:+.1f}" for t, d in result["applied"].items()))
    else:
        st.warning("No real MangaDex tag matched, so the profile is unchanged.")
    if result["ignored"]:
        st.caption("Ignored (not a MangaDex tag): " + "; ".join(result["ignored"]))


def results_page():
    st.header("Constrained-request benchmark")
    st.write("Share of k picks in each category, averaged over requests. "
             "**Satisfied** = exists, unread, and the data proves every constraint.")
    for path, title in BENCHMARK_RESULTS:
        st.subheader(title)
        results_table(path)


def results_table(path):
    if not path.exists():
        st.info("No results yet. Run `benchmark.py`.")
        return
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    groups = {}
    for r in rows:
        groups.setdefault((r["model"], r["system"], r["k"]), []).append(r)
    table = []
    for (model, system, k), rs in sorted(groups.items()):
        row = {"model": model, "system": system, "k": k, "requests": len(rs)}
        row.update({c: round(sum(r[f"{c}_rate"] for r in rs) / len(rs), 2) for c in CATEGORIES})
        table.append(row)
    st.dataframe(table, hide_index=True)


def main():
    st.set_page_config(page_title="Grounded Manga Agent", layout="wide")
    st.title("Grounded Manga & Manhwa Agent")
    st.caption("Every pick is checked by code against MangaDex and AniList before you see it.")
    settings = sidebar_settings()
    tab_recommend, tab_taste, tab_results = st.tabs(["Recommend", "My taste", "Benchmark results"])
    with tab_recommend:
        recommend_page(settings)
    with tab_taste:
        taste_page(settings)
    with tab_results:
        results_page()


main()
