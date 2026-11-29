# manga-agent

An LLM agent that recommends manga and manhwa grounded in live MangaDex data,
with code-enforced verification, a persistent taste profile, and a measured
comparison against a plain-LLM baseline that uses the same model.
Runs locally on a small model (qwen2.5:7b through Ollama); Claude is optional.

The model decides which tools to call and when to stop. Code decides what counts
as a valid answer: every pick must exist, be unread, and provably meet the
request's constraints before the user sees it.

## Results (held-out, qwen2.5:7b)

Held-out = written or chosen before tuning and run once with the final agent (v5).
Development data (25 requests, seeds 0-4) was used to find and fix problems.

**Constrained requests**, 15 held-out requests, 5 picks each (`results/benchmark_test_v5.jsonl`):

| | meets every constraint | violates a constraint | invented title |
|---|---|---|---|
| **agent v7 (current)** | **75%** | **3%** | **0%** |
| agent v6 | 60% | 0% | 0% |
| agent v5 | 60% | 0% | 0% |
| agent v1 (October) | 64% | 0% | 0% |
| baseline (plain LLM) | 1% | 12% | 87% |

v6 (Nov 28) adds one code check: a tag, release language or reading site counts as
a hard constraint only if the request names it (qwen had invented "available in
English" and four genres for "a complete korean manwha with op protagonist").
Constraints extracted exactly right: 73% (v5) -> 93% (v6); `results/benchmark_test_v6.jsonl`.
v7 (Nov 28) recovers tool calls Ollama drops: when Ollama returns an empty reply although
the model generated tokens, `llm.py` asks again without Ollama's tool parser and reads the
call from the model's text (`results/benchmark_test_v7.jsonl`). Picks never returned: 40% -> 23%.
The one violation (3%): for "A finished Japanese music manga" the extractor missed that
"finished" means completed, so 2 ongoing series passed. Found on the held-out set, so not fixed.

**Hide-and-recover on my reading list**, held-out seeds 5-9, 10 picks each (`results/results_heldout.jsonl`):

| | hidden favorites found | invented title | duplicate pick |
|---|---|---|---|
| **agent v5** | 0% | **0%** | **0%** |
| baseline | 0% | 82% | 42% |

Neither system found a hidden favorite. Measured ceiling: even a perfect top-10
list built from the agent's recommendation source holds only 1-4 of the 25
hidden favorites (my favorites sit at the bottom of other favorites' AniList
recommendation lists, and my ratings are bunched: mean 8.1, sd 1.26). So this
test cannot separate the systems on my list; the grounding results above can.

**Blind rating** (`blind_rating.py`, `results/blind_ratings.json`): both systems'
held-out picks in one shuffled list, rated 1-5 by me without knowing the system.
I would read (4-5) 18 of the agent's 30 real series (average 3.57). The baseline
had only 7 real series, all famous hits (average 4.57, all 4-5), and 41 invented
picks; counting those as unreadable, its average is 0.67. One rater, one list.

Figures: `figures/benchmark_test.png`, `figures/hide_recover_test.png`,
`figures/dev_versions.png` (agent v1 to v5 on the development seeds).
Full write-up of decisions, bugs and results: `SESSION_HISTORY.md`.

## Architecture

```
user request ──> constraints.py ──> agent.py (loop) ──> recommendations
                 (LLM reads,        │  ▲
                  code validates)   │  │ errors for rejected picks
                                    ▼  │
                    tools.py ──> mangadex.py + anilist.py (cache, retry, logging)
                    submit ──> verify.py (deterministic) ──> critic.py (1 LLM call, checked by code)
recommendations ──> where to read (AniList) + price check (prices.py, optional)

taste_profile.py ──(liked/disliked tags)──> agent prompt
feedback.py ──(ratings, free text)──> reading_list.json / profile.json
```

| File | Role |
|---|---|
| `agent.py` | The agent loop: 20-step cap, tool order in the prompt, nudges after replies without a tool call (a specific one after an empty reply), verification on submit, accepted picks and critic drops kept across submissions |
| `tools.py` | The 5 tools the model can call: `search_title`, `get_details` (up to 4 ids), `search_by_filters` (max 3 include tags, `max_chapters`), `get_similar` (up to 5 series, merged and ranked by how many agree), `submit_recommendations` |
| `verify.py` | Deterministic checks: exists, title matches id, unread, not a duplicate (id or title), constraints (incl. length, official language, reading site); separates violated from unknown |
| `critic.py` | One extra LLM call: taste fit and grounded explanations. A rejection only stands if the series really has a tag the profile lists as disliked |
| `constraints.py` | Free-text request -> validated hard constraints |
| `taste_profile.py` | Tag weights from ratings (tags on 3+ series, weak weights hidden) + manual adjustments |
| `mangadex.py` | HTTP layer: disk cache, retry with backoff, tag name -> id, `summarize_manga`, `find_series` |
| `anilist.py` | Second data source joined by AniList id: official reading sites per language, chapter totals, reader recommendations |
| `titles.py` | Title matching shared by the verifier and the scorers |
| `llm.py` | Ollama (OpenAI-compatible) or Claude behind one `chat()` interface; every reply cached on disk |
| `baseline.py` | Plain-LLM comparison system (reading list pasted into the prompt) |
| `evaluate.py` | Hide-and-recover evaluation, resumable |
| `benchmark.py` | Constrained-request benchmark: share of picks that provably satisfy hard constraints |
| `recommend.py` | Command-line entry point; `pick_facts()` adds where-to-read and price to each verified pick |
| `app.py` | Streamlit web app: live trace of tool calls, verifier rejections and critic, then pick cards; "My taste" tab to view the profile, rate series and give feedback; benchmark results tab |
| `start_app.bat` | Double-click launcher: starts Ollama if needed, then the web app |
| `build_reading_list.py` | CSV of ratings -> `reading_list.json` with MangaDex ids |
| `feedback.py` | Rate a series or give free-text feedback |
| `prices.py` | Optional Vol. 1 ebook price from Google Books (informational, not a verified constraint) |
| `make_figures.py` | PNG figures + printed tables from `results/` |
| `blind_rating.py` | Blind rating: both systems' held-out picks in one shuffled list, rated 1-5 without knowing the system, then revealed |
| `tests/` | 49 tests, offline with scripted fake models: `.venv\Scripts\python -m pytest` |

## Setup (Windows)

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Install [Ollama](https://ollama.com) and pull the model:

```
ollama pull qwen2.5:7b
```

Start the Ollama app from the Start menu (after every reboot), and set the
context length to 16k in the **Ollama app's Settings**; the app ignores the
`OLLAMA_CONTEXT_LENGTH` environment variable. "cannot reach ... Is Ollama
running?" means it is not. Runs are resumable: restart Ollama and rerun the
same command.

To use a different model or a hosted OpenAI-compatible endpoint, set
`LLM_MODEL`, `LLM_BASE_URL`, `LLM_API_KEY`.

### Using Claude instead of Ollama

```
setx ANTHROPIC_API_KEY "sk-ant-..."     # once; open a new terminal afterwards
$env:LLM_PROVIDER = "claude"            # per terminal
# optional: $env:LLM_MODEL = "claude-sonnet-5-5"; $env:LLM_EFFORT = "high"
```

Default model is `claude-opus-5-5` at effort `medium`. Results are stored per
model, so Ollama and Claude runs show up as separate rows.

## Usage

```
# 1. Write reading_list.csv (title;rating[;mangadex_id]) then:
.venv\Scripts\python build_reading_list.py

# 2. Web app (opens http://localhost:8501): double-click start_app.bat, or
.venv\Scripts\streamlit run app.py
#    Tabs: Recommend (live agent trace + pick cards), My taste (reading list,
#    taste profile, rate a series, free-text feedback), Benchmark results.
# or in the terminal:
.venv\Scripts\python recommend.py "completed manhwa under 150 chapters, no romance"

# 3. Feedback
.venv\Scripts\python feedback.py rate "Vagabond" 10
.venv\Scripts\python feedback.py say "less romance, more horror"

# 4. Hide-and-recover (seeds 0-4 = development, 5-9 = held out)
.venv\Scripts\python evaluate.py --systems fake                 # scorer sanity check, no LLM
.venv\Scripts\python evaluate.py --systems baseline agent --seeds 5 6 7 8 9 --results results/results_heldout.jsonl

# 5. Constrained-request benchmark (requests.json = development, requests_test.json = held out)
.venv\Scripts\python benchmark.py --check                       # every request satisfiable?
.venv\Scripts\python benchmark.py --requests benchmark/requests_test.json --results results/benchmark_test_v5.jsonl

# 6. Blind rating of the held-out picks (I rate, then the systems are revealed)
.venv\Scripts\python blind_rating.py rate
.venv\Scripts\python blind_rating.py report

# 7. Figures (from the results files)
.venv\Scripts\python make_figures.py

# Optional price check: free key from Google Cloud ("Books API")
$env:GOOGLE_BOOKS_API_KEY = "..."

# Tests (no LLM needed)
.venv\Scripts\python -m pytest
```

`cache/` holds MangaDex, AniList and LLM responses. Deleting it forces fresh
data; keeping it makes reruns reproducible, and a demo request run once
beforehand comes back instantly.

## Project notes

- `NOTES.md`: project plan, course context, dated progress log.
- `SESSION_HISTORY.md`: design decisions and reasons, bugs found by testing, evaluation method, full results, open items.
