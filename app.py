"""
Web demo (Streamlit). Same pipeline as recommend.py, but it shows the agent
working: every tool call, every verifier rejection, the critic, then the
final picks with facts the harness added (where to read, length, price).

Run:  .venv\\Scripts\\streamlit run app.py
      (opens http://localhost:8501; Ollama must be running for the local model)

How the live trace works: run_agent() already reports every step through
logger.event(...). LiveLogger is a RunLogger that ALSO draws each event on the
page, so the agent code is unchanged and the log file is still written.
"""

import json
import os
from pathlib import Path

import streamlit as st

import taste_profile
from agent import run_agent
from constraints import extract_constraints
from llm import LLM, ClaudeLLM, LLMError
from recommend import pick_facts
from run_log import RunLogger

CLAUDE_MODELS = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"]
BENCHMARK_RESULTS = [  # held-out first: it is the headline
    (Path("results") / "benchmark_test_v5.jsonl", "Held-out requests, current agent (v5)"),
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
        if (data.get("content") or "").strip():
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

def recommend_page():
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

    request = st.text_input("What do you want to read?",
                            placeholder="A completed Korean manhwa under 150 chapters, no romance")
    if st.button("Recommend", type="primary", disabled=not request):
        try:
            llm = ClaudeLLM(model=claude_model) if claude_model else LLM()
            entries = taste_profile.load_reading_list(reading_list_path)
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
    tab_recommend, tab_results = st.tabs(["Recommend", "Benchmark results"])
    with tab_recommend:
        recommend_page()
    with tab_results:
        results_page()


main()
