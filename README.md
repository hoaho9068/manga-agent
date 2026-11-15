# manga-agent

An LLM agent that recommends manga and manhwa grounded in live MangaDex data,
with code-enforced verification, a persistent taste profile, and a measured
comparison against a plain-LLM baseline. See `NOTES.md` for the project plan.

## Architecture

```
user request ──> constraints.py ──> agent.py (loop) ──> recommendations
                 (LLM reads,        │  ▲
                  code validates)   │  │ errors for rejected picks
                                    ▼  │
                    tools.py ──> mangadex.py + anilist.py (cache, retry, logging)
                    submit ──> verify.py (deterministic) ──> critic.py (1 LLM call)
recommendations ──> where to read (AniList) + price check (prices.py, optional)

taste_profile.py ──(liked/disliked tags)──> agent prompt
feedback.py ──(ratings, free text)──> reading_list.json / profile.json
```

| File | Role |
|---|---|
| `mangadex.py` | HTTP layer: disk cache, retry with backoff, tag name→id, `summarize_manga`, `find_series` |
| `tools.py` | The 5 tools the model can call (search_title, get_details, search_by_filters, get_similar, submit) and their JSON schemas |
| `anilist.py` | Second data source joined by AniList id: official reading sites per language, chapter totals, reader recommendations |
| `prices.py` | Optional Vol. 1 ebook price from Google Books (informational, not a verified constraint) |
| `benchmark.py` | Constrained-request benchmark: share of picks that provably satisfy hard constraints |
| `agent.py` | The agent loop: step cap, malformed-output recovery, verification on submit |
| `verify.py` | Deterministic checks: exists, title matches id, unread, not duplicate, constraints (incl. length, official language, reading site); separates violated from unknown |
| `critic.py` | One extra LLM call: taste fit + grounded explanations |
| `taste_profile.py` | Tag weights from ratings + manual adjustments |
| `constraints.py` | Free-text request → validated hard constraints |
| `titles.py` | Title matching shared by verifier and scorer |
| `llm.py` | Ollama (OpenAI-compatible) or Claude client behind one `chat()` interface, response cache |
| `baseline.py` | Plain-LLM comparison system |
| `evaluate.py` | Hide-and-recover evaluation, resumable |
| `build_reading_list.py` | CSV of ratings → `reading_list.json` with MangaDex ids |
| `feedback.py` | Rate a series or give free-text feedback |
| `recommend.py` | Command-line entry point; `pick_facts()` adds where-to-read and price to each verified pick |
| `make_figures.py` | PNG figures + printed tables from `results/` for the report and slides |
| `app.py` | Streamlit web demo: live trace of tool calls, verifier rejections and critic, then pick cards; benchmark results tab |

## Setup (Windows)

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Install [Ollama](https://ollama.com), then in a separate terminal:

```
$env:OLLAMA_CONTEXT_LENGTH = "16384"
ollama serve
ollama pull qwen2.5:7b
```

To use a different model or a hosted OpenAI-compatible endpoint, set
`LLM_MODEL`, `LLM_BASE_URL`, `LLM_API_KEY`.

### Using Claude instead of Ollama

```
setx ANTHROPIC_API_KEY "sk-ant-..."     # once; open a new terminal afterwards
$env:LLM_PROVIDER = "claude"            # per terminal
# optional: $env:LLM_MODEL = "claude-sonnet-5-5"; $env:LLM_EFFORT = "high"
```

Default model is `claude-opus-5-5` at effort `medium`. Results are stored per
model, so Ollama and Claude runs show up as separate rows in the evaluation table.

## Usage

```
# 1. Write reading_list.csv (title,rating[,mangadex_id]) then:
.venv\Scripts\python build_reading_list.py

# 2. Recommend (web demo: live agent trace + pick cards, opens http://localhost:8501)
.venv\Scripts\streamlit run app.py
# or in the terminal:
.venv\Scripts\python recommend.py "completed manhwa under 150 chapters, no romance"

# 3. Feedback
.venv\Scripts\python feedback.py rate "Vagabond" 10
.venv\Scripts\python feedback.py say "less romance, more horror"

# 4. Evaluate
.venv\Scripts\python evaluate.py --systems fake                 # scorer sanity check, no LLM
.venv\Scripts\python evaluate.py --systems baseline agent --seeds 0 1 2 3 4

# 5. Constrained-request benchmark
.venv\Scripts\python benchmark.py --check                       # every request satisfiable?
.venv\Scripts\python benchmark.py --systems baseline agent --k 5

# 6. Figures for the report/slides (from the results files)
.venv\Scripts\python make_figures.py

# Optional price check: free key from Google Cloud ("Books API")
$env:GOOGLE_BOOKS_API_KEY = "..."

# Tests (no LLM needed)
.venv\Scripts\python -m pytest
```

`cache/` holds MangaDex and LLM responses. Deleting it forces fresh data;
keeping it makes reruns reproducible and gives a recorded run for the demo.
