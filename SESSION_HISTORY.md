# Session history: Grounded Manga/Manhwa Recommendation Agent

> Handoff from the Claude Code sessions of Oct 18 to Nov 15, 2026, which ran in
> `C:\Users\hoaho\Downloads\csc_4330\manga-agent` before the project moved to
> `csc_4700`. @-mention this file (and NOTES.md) at the start of a new session.
> NOTES.md has the project plan and a dated progress log; this file adds what the
> sessions did, the decisions and their reasons, the results, and the open items.

## How I want help (still applies)
- Graded individual project with an in-person code review: I must be able to explain every line.
- My instructor allows AI-written code as long as I understand the workflow and every design decision. Explain what each piece does and why, mapped to the architecture.
- Claude can run code in this environment (the "assistant cannot run my code" line in NOTES.md is out of date).
- Due **Nov 23** (Week 12). Presentation and live demo in Week 13.

## Environment
- Windows 11, 16 GB RAM, RTX 4060 laptop GPU (8 GB VRAM), Python 3.14, venv in `.venv`.
- `pip install -r requirements.txt`: requests, rapidfuzz, anthropic, streamlit, matplotlib, pytest.
- **Ollama** + `qwen2.5:7b`, fully on the GPU, about 3 s per call.
  - Start Ollama from the Start menu after every reboot. "cannot reach ... Is Ollama running?" means it isn't.
  - The context length must be set in the **Ollama app Settings (16k)**. The app ignores the `OLLAMA_CONTEXT_LENGTH` environment variable.
- **Claude API**: free key with $25 credit. `$env:ANTHROPIC_API_KEY = "..."` and `$env:LLM_PROVIDER = "claude"`, set again in each new terminal. Default model `claude-opus-5-5`; set `LLM_MODEL` for `claude-sonnet-5-5` or `claude-haiku-5-5`.
- Optional `GOOGLE_BOOKS_API_KEY` for prices (not set yet; the keyless quota was exhausted).
- A GateGuard hook asks for a short statement before the first shell command and before creating a new file.

## Architecture (what each file does)
```
request -> constraints.py (1 LLM call + code checks) -> agent.py loop -> picks
                                  tools.py (5 tools) -> mangadex.py + anilist.py (cache, retry)
              submit_recommendations -> verify.py (plain code) -> critic.py (1 LLM call)
picks -> recommend.pick_facts(): where to read (AniList) + price (prices.py, optional)
taste_profile.py: tag weights from ratings -> agent prompt; feedback.py updates them
```
| File | Role |
|---|---|
| `mangadex.py` | HTTP + disk cache + retry; `summarize_manga`; `find_series` (exact / ambiguous / review); tag lookup |
| `anilist.py` | Second data source joined by the AniList id in MangaDex links: official reading sites per language, chapter totals, reader recommendations. 30 req/min, so 2.1 s delay + cache |
| `tools.py` | `search_title`, `get_details` (adds availability), `search_by_filters` (max 3 include tags, `max_chapters`), `get_similar`, plus the `submit_recommendations` schema |
| `agent.py` | Loop: 20-step cap, nudge when the model replies without a tool call, tool calls written as text are accepted, verification runs inside submit, accepted picks kept across submissions |
| `verify.py` | Exists, title matches id, unread, not duplicate, constraints. Separates **violated** from **unknown** ("cannot confirm" is not "passes") |
| `constraints.py` | LLM extracts constraints, code validates them, then `add_named_tags` adds tags named in the request (with negation: "no romance" -> exclude) |
| `critic.py` | One LLM call: taste fit and explanations grounded in the retrieved tags and synopsis. If its output is malformed, all picks are kept |
| `taste_profile.py` | weight = sum(rating - mean) / (count + 2). Content warnings (Gore, Sexual Violence) never count as liked |
| `llm.py` | One `chat()` interface: Ollama (OpenAI-compatible, `max_tokens` 2048) or Claude (`anthropic` SDK; replays thinking blocks unchanged). Every reply cached on disk |
| `titles.py` | One title-matching rule shared by the verifier and the scorers |
| `baseline.py` | Plain LLM with the reading list pasted in |
| `evaluate.py` | Hide-and-recover (resumable; failed runs are skipped and retried later) |
| `benchmark.py` | Constrained-request benchmark (`--check` = feasibility, no LLM) |
| `build_reading_list.py` | CSV (`,` or `;`) -> `reading_list.json` with MangaDex ids; flags REVIEW and AMBIGUOUS matches |
| `app.py` | Streamlit demo: `.venv\Scripts\streamlit run app.py`. Live trace through a `RunLogger` subclass, pick cards, results tab |
| `make_figures.py` | PNG figures + printed tables from `results/` (colors checked with a colorblind validator) |
| `tests/` | 31 tests, run offline with fakes: `.venv\Scripts\python -m pytest` |

## Key design decisions and why
1. **The model stops by calling `submit_recommendations`**, and verification runs inside that call. This keeps it an agent (the model picks tools and when to stop) while code decides what counts as valid.
2. **Constraints are fixed before the agent runs**, so the agent cannot loosen them.
3. **Unknown data fails a hard constraint** for the agent. The benchmark reports violated and unverifiable separately, to be fair to the baseline.
4. **Profile tags named in the request are dropped from the profile text.** A villainess request with Villainess as a disliked tag made qwen exclude the very tag it was asked for, and loop until the step cap.
5. **Availability is a field of `get_details`, not a new tool**, to stay at 5 tools for small models.
6. **`get_similar` only keeps a match whose MangaDex entry links back to the same AniList id**, because titles are ambiguous ("Monster" is 3 different MangaDex series).
7. **Prices are informational, not a constraint**, because Google Books' manga coverage is incomplete.
8. **The evaluation profile is rebuilt from the visible list only**, so hidden favorites cannot leak into it.
9. **Every reply is cached on disk**: reruns are free and reproducible, and a demo request run once beforehand comes back instantly on stage.

## Bugs and lessons found by testing (good code-review material)
- MangaDex search order buried "Monster" (Urasawa), so all lookups use `order[relevance]`.
- Edition entries ("Book Version", "Official Colored") list the plain title as an alt title. Lookups match the main title strictly first.
- "Sexual Violence" became a *liked* tag because Berserk carries it. Fixed: content warnings can only be dislikes.
- qwen put all 8 liked tags in `include_tags` (which means ALL of them), got 0 results, and settled for obscure series. Fixed: max 3 tags and a hint when nothing matches.
- No way to filter by length, so the agent kept picking 500-chapter series. Fixed: `max_chapters` on `search_by_filters`.
- Ollama had no output limit, so a runaway generation hit the 300 s timeout 3 times and crashed the run. Fixed: `max_tokens` 2048, and a failed run is skipped instead of crashing.
- Every remaining agent "violation" on the dev set was the extractor dropping the main genre. Fixed with `add_named_tags`, using the held-out method below.

## Evaluation method (option A, chosen to avoid tuning on the test)
- `benchmark/requests.json`: **25 development requests**. Problems were found and fixed on these.
- `benchmark/requests_test.json`: **15 held-out requests**, written *before* the extraction fix and never used for tuning. The tag rule was audited on the dev set only (it matches gold on all 25). t09 was replaced before any run because the catalog had only 2 qualifying series; that is a catalog fact, not tuning.
- **Report the held-out numbers as the headline.**

## Results so far (all local qwen2.5:7b, free)
**Held-out benchmark (headline)**, 15 requests, k=5, `results/benchmark_test.jsonl`, `figures/benchmark_test.png`:

| | satisfied | violated | invented | already read | duplicate | extraction exact |
|---|---|---|---|---|---|---|
| agent | **64%** | **0%** | **0%** | 0% | 1% | 73% |
| baseline | 1% | 9% | **89%** | 0% | 0% | - |

**Development benchmark**, 25 requests, before the extraction fix, `results/benchmark.jsonl`: agent 53% satisfied, 10% violated, 0% invented, 37% no pick returned, extraction 52% exact; baseline 0% satisfied, 82% invented, 16% already read. The first agent version is kept in `results/benchmark_agent_v1.jsonl` (before/after evidence).

**Hide-and-recover on my real list**, 5 seeds, 5 hidden favorites, k=10, `results/results.jsonl`:

| | hit rate | hallucination | duplicate | avg picks | stops |
|---|---|---|---|---|---|
| agent | 0% | **0%** | 0% | 8.4 | 3 done, 1 step cap, 1 no tool calls |
| baseline | 0% | **98%** | 82% | 10 | all done |

Neither system recovered a hidden favorite. Likely reasons, to state honestly:
- My favorites are mostly recent Korean webtoons.
- My ratings are compressed (mean about 8.3), so tag weights are weak (max +0.5).
- A good pick that isn't a hidden title counts as a miss.

The agent's grounding still holds; the baseline invents nearly everything and repeats itself. This result has not been looked at in detail yet: the next step is to read which picks each system made.

Points that make the project different (for the report): code-enforced verification; joined MangaDex + AniList data; a constraint benchmark with a held-out set; measured against a plain-LLM baseline with the same model; small local model.

## Current repo state (Nov 15) - needs fixing first
- The project now lives in `C:\Users\hoaho\Downloads\csc_4700\manga-agent`. The old `csc_4330` folder is nearly empty (commit "place to work").
- There is also a **nested copy** at `csc_4700\manga-agent\manga-agent\` with its own NOTES.md and README.md. Check what it is before deleting anything.
- **No GitHub remote** in either folder, which is why GitHub Desktop shows "Publish repository". Publish as **private** (coursework, personal reading list).
- In `csc_4700` there are two branches:
  - `main` = "first MVP" (our work, older than what is on disk);
  - `master` = **checked out**, with 5 commits from a different, older line of work.
  - Our latest files show as untracked on `master`.
- **Proposed fix, not done yet:** `git symbolic-ref HEAD refs/heads/main` then `git reset`. This moves to `main` without touching any file on disk. Then commit the latest work, and leave `master` untouched.
- **Two overlapping codebases** in the folder. Older files with the same jobs as ours: `mangadex_tools.py`, `evaluation.py`, `reading_list.py`, `explore.py`, `explore_search.py`, `data/`. Compare them with ours (read-only), then keep or move them to `old/` with my OK, so the TA sees one implementation.

## Open items (in order)
1. Fix the branch, commit, publish as private.
2. Resolve the duplicate older files and the nested `manga-agent\manga-agent\` copy.
3. Look into the hide-and-recover picks (why 0 hits); decide what to report.
4. Final Claude run within $25. Options: Haiku on everything (a few dollars at most), or Opus on the 15 held-out requests (about $5-10). Measure one run's cost first.
5. Test the web app with a real request; pre-run the demo requests so they are cached.
6. Regenerate figures (`make_figures.py`), write the report and slides.
7. Ask the instructor: should AI use be disclosed, and may results include a paid model?
8. Optional: a Google Books key for prices.
9. Before the code review: read `agent.py`, `verify.py`, `tools.py`, `benchmark.py`, and ask about anything unclear.

## Reading list
`reading_list.csv` (semicolon-separated): 39 series, 18 rated 9 or higher.
- IDs pinned by hand: Overgeared (Team Argo) `3fc308c9...`, Villains Are Destined to Die `14569f2f...`, The Fragrant Flower Blooms with Dignity `418791c0...`.
- Not yet confirmed by me: the generic titles Plaything, Meet in the Middle, Foam of the Sea, Three Days of Happiness. Check them on `https://mangadex.org/title/<id>`.
