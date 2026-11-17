# Project Notes: Grounded Manga/Manhwa Recommendation Agent

> Handoff file. Paste or @-mention this at the start of a new chat or coding session so the assistant has the context. Update the "Progress log" as you go. Anything marked (verify) has not been confirmed yet.
>
> **See also `SESSION_HISTORY.md`**: what the Oct 18 - Nov 16 sessions built, decisions and reasons, results, repo state, and open items.

## How I want help (for any AI assistant)
- I am an undergrad. This is a graded course project with an in-person code review, so **I must be able to explain every line of my code.**
- Act like a tutor and pair programmer. Explain what code does and why. Do not silently write large files I have not seen.
- I am writing the **core agent loop myself in plain Python** (no LangChain/LlamaIndex or similar). Small helper libraries are fine (`requests`, `rapidfuzz`, `sentence-transformers`, `openai` client pointed at Ollama).
- **No paid API keys.** Use a local model through Ollama, and optionally a free-tier hosted model.
- The assistant can run my code in this environment (it could not at the start of the project).
- Never add a Claude co-author line to commits, and never push for me: I push myself.

## Course context
- Category: **Agentic Systems** (build a custom harness for an LLM agent). Touches agentic RAG, but MangaDex returns clean JSON, so I am not claiming complex data parsing.
- Requirements: not already possible in ChatGPT/Claude, non-trivial, individual project.
- Dates: proposal submitted Sep 21. Approval by Week 6 (Sep 28). Project due Week 12 (Nov 23). Final presentation and live demo Week 13.
- Grading (20% of course): 10% technical proficiency, 5% presentation, 5% code review with the TA.

## Project summary
An LLM agent that recommends manga and manhwa grounded in live MangaDex data. Chat assistants can invent titles, forget preferences between sessions, and ignore constraints. My harness addresses this, and I measure whether it actually helps.

### Harness components
1. **Tool layer** (keep to about 4-5 tools; small models get confused by long lists):
   - `search_title(query)`: find a series by name, including alternate titles
   - `get_details(id)`: tags, description, status, length information
   - `search_by_filters(include_tags, exclude_tags, status, ...)`: build a candidate pool
   - optional: `get_similar(id)`
2. **Persistent taste profile** (JSON or SQLite): weighted liked/disliked tags, updated from my ratings and free-text feedback.
3. **Verification step** (plain code, deterministic, no LLM): each recommendation must exist in MangaDex, must not already be in my reading list, and its metadata (tags, status, length) must satisfy the stated constraints. Failures go back to the agent as errors so it can retry.
4. **Critic step** (a second LLM call, not a separate agent): checks each pick against the profile and grounds the explanation in retrieved synopsis and tags. **First thing to cut if time is short.**
5. **Infrastructure:** response caching, retry with backoff, logging every tool call and decision to disk, resumable runs.

Agent vs. workflow: the model must actually choose which tools to call and when to stop. Verification can be fixed code that runs after the model proposes picks.

## Evaluation (hide-and-recover)
1. Keep a rated reading list (JSON/CSV) with MangaDex IDs attached. Aim for **40+ rated series**.
2. Randomly hide about 5 of my highest-rated series ("hidden favorites").
3. Give each system the remaining list and ask for recommendations (k = 10 to start).
4. Systems compared, with the same hidden set, prompt, and underlying model:
   - **Baseline:** plain LLM with the list pasted in
   - **Full agent:** tools + verification + profile + critic
   - (Optional, if time: add components one at a time)
5. Metrics:
   - **Hit rate@k:** hidden favorites recovered, matched by **MangaDex ID or alt titles**, not raw strings
   - **Hallucination rate:** share of recommended titles that do not exist in MangaDex (check flagged titles by hand, since MangaDex may lack real series or spell them differently)
6. Repeat with several random hides and average. Log every result with configuration and random seed.

Known limitation to state honestly: a good recommendation that is not one of my hidden titles counts as a miss, so hit rate undercounts quality. Small local models may show small or noisy differences, and that is still a valid result.

## Existing work (read before making claims; hedge with "to my knowledge")
- MyAnimeList (myanimelist.net) and AniList (anilist.co): trackers with suggestions
- MangaVerse: https://github.com/samarthdjoshi/AI-Manga-Recommendation-System (manga/manhwa/manhua, merged catalog, semantic recs, RAG assistant, list import)
- AniAI: https://github.com/Cam28-3/AniAI (anime, agentic RAG, uses paid API keys)
- osusume: https://github.com/LookUpMark/osusume (anime, local LLM explanations, dropped titles as a negative signal)
- AniList MCP servers let chat assistants query AniList
- AniBrain: (verify) I have no source for it shutting down. Find a source or cut it.
- My difference: code-enforced verification, a measured comparison against a plain-LLM baseline, small local models, MangaDex as the source.

## MangaDex API notes
- Base URL: `https://api.mangadex.org`. Docs: https://api.mangadex.org/docs/ (see the Manga > Search page)
- `GET /manga` with params such as `title`, `includedTags[]`, `excludedTags[]`, `status[]`, `contentRating[]`, `order[...]`, `limit`
- `GET /manga/tag` returns tag names and IDs (tags are filtered by ID)
- Adult titles are hidden by default
- (verify) Public catalog reads should not need an API key
- (verify) Rate limits: read the rate-limit section of the docs, cache responses, and add a small delay between calls

## Setup
- Python 3.10+, VS Code, a virtual environment, `pip install requests`
- Later: Ollama (pick model size by RAM: about 3B for 8 GB, about 7-8B for 16 GB), `rapidfuzz`, `openai` client, `sentence-transformers` if needed

## Open questions to answer from experiments
1. Does MangaDex expose a chapter count, or only a "last chapter" field that is sometimes empty? (Affects "under N chapters" constraints.)
2. Do 5 titles from my reading list resolve to the right entry when searched by English vs. romanized names?
3. How much text does one entry return, and which few fields will I show the model?
4. What does my local model actually do when asked for 10 lesser-known manhwa? Look up each title on MangaDex and count fakes and wrong details.
5. How many series have I rated? (Decides how solid the results can be.)
6. My RAM and OS (decides the Ollama model).

## Build order
1. Setup, first MangaDex calls (search, inspect an entry, tag filter)
2. Reading list as JSON with MangaDex IDs
3. Plain-LLM baseline and the hide-and-score script (test the script with fake recommendations first)
4. Tool functions with caching, retry, logging
5. Agent loop (step cap, structured output, retry on malformed output)
6. Taste profile, then verification, then critic (if time)
7. Run the evaluation, build the table and plot
8. Demo, presentation, code review prep (keep a pre-cached or recorded run as a backup for the live demo)

## Progress log
- Sep 21: Proposal submitted.
- Oct 18: Environment set up (.venv, requests). `explore_mangadex.py` ran search, full-entry dump, and tag/status filter. Findings:
  - No API key needed for catalog reads.
  - Title search ranks sequels/doujinshi above the original ("Solo Leveling" returned *Ragnarok* first), so `search_title` must return several candidates.
  - English name is sometimes only in `altTitles`; main title may be romanized (`ko-ro`).
  - Open Q1 answered: no chapter-count field. `lastChapter` is a string, empty for most ongoing/hiatus series, can be "222.5". `/manga/{id}/aggregate` only counts chapters uploaded to MangaDex (Solo Leveling: 25 of 200), so it is not used. Empty `lastChapter` = length unknown; the verifier treats it as "can't confirm".
  - Open Q3 answered: `mangadex.py` `summarize_manga()` keeps id, title, alt titles (en + romanized), status, year, language, last_chapter, genre/theme/content tags, English description cut to 300 chars.
- Oct 18 (later): Built full pipeline (build steps 2-6 code). All 8 tests pass without an LLM (`pytest`). See README for the file map.
  - Machine: Windows 11, 16 GB RAM, RTX 4060 laptop (8 GB VRAM) -> 7-8B model via Ollama (open Q6). Ollama not installed yet.
  - Design decisions to be able to explain:
    - The agent stops by calling `submit_recommendations`; verification runs inside that call, rejections go back as tool results. Accepted picks persist across submissions.
    - Constraints are extracted (1 LLM call) and validated BEFORE the agent runs, so the agent can't loosen them.
    - Search tools hide already-read titles and exclude Doujinshi (it's a MangaDex tag).
    - Eval: profile is rebuilt from the VISIBLE list only, so hidden favorites don't leak.
    - One title-matching rule (`titles.py`) for both "already read" and "hit". Loose match drops (...) so "X (Book Version)" = X; ID lookup prefers strict main-title match first.
    - Found while testing: MangaDex default search order buried "Monster" (Urasawa) behind "...Monster Girls" titles; all lookups now use `order[relevance]` via one shared `find_series`.
    - Scorer verified with the `fake` system: expected 0.40/0.33/0.33 on all 5 seeds.
  - `tests/sample_reading_list.csv` has MADE-UP ratings for testing only.
- Oct 19: Got a free Claude API key. Added `ClaudeLLM` in `llm.py` (official `anthropic` SDK), selected with `LLM_PROVIDER=claude`; default `claude-opus-5-5`, effort `medium`. It translates the agent's OpenAI-style messages to Claude's format and back, and replays Claude's original content blocks (incl. thinking blocks) unchanged on later turns, which the API requires. No temperature/seed on Claude (rejected); reproducibility comes from the response cache. Plan: report Claude as an extra model row next to the local model, not a replacement for it. 12 tests pass.
- Oct 19: Ollama 0.40.5 + qwen2.5:7b installed (fully on GPU, ~3 s/call). Context length must be set in the Ollama app's Settings (16k); the app ignores the OLLAMA_CONTEXT_LENGTH env var. First local run exposed two tool-design problems for small models: qwen passed all 8 liked tags as include_tags (AND -> 0 results), and the baseline repeated titles. Fixes: max 3 include_tags + hint on empty results; duplicate_rate metric.
- Oct 19-20: Extensions for "prove it's different":
  - `anilist.py`: second data source joined by the AniList id in MangaDex links. Adds official reading sites per language, chapter totals (fills empty lastChapter), reader recommendations. Rate limit 30/min -> 2.1 s delay + cache.
  - Availability is a field of get_details (not a new tool, to keep 5 tools). Verifier enforces `available_in` and `read_on`; site names match exactly ("Naver Webtoon" != "WEBTOON"). Verifier now separates violated from unknown.
  - `get_similar(series)`: AniList recommendations mapped back to MangaDex; a match only counts if the MangaDex entry links back to the same AniList id. Accepts titles from the reading list.
  - Found: titles are ambiguous ("Monster" = 3 MangaDex series). `find_series` returns "ambiguous" and build_reading_list lists candidates.
  - `benchmark.py` + `benchmark/requests.json`: 25 constrained requests with hand-written gold constraints; picks classified satisfied / violated / unverifiable / nonexistent / already_read / duplicate. All 25 checked satisfiable (k=5) against my list (r03 changed to Korean fantasy on WEBTOON).
  - `prices.py`: optional Vol. 1 ebook price via Google Books (needs free key). Informational only, not a constraint, because coverage is incomplete.
- Oct 20: Real reading list: 39 series, 18 rated 9+. Pinned ids for Overgeared (Team Argo), Villains Are Destined to Die, The Fragrant Flower Blooms with Dignity. Ratings are compressed (mean ~8.3), so tag weights are weak (max +0.5); get_similar matters more than tags.
- Oct 20-24: Local runs on qwen2.5:7b. Held-out benchmark (15 requests written before tuning, `benchmark/requests_test.json`): agent 64% satisfied, 0% violated, 0% invented; baseline 1% / 9% / 89%. `add_named_tags` fixed the extractor dropping the main genre. Streamlit demo (`app.py`) and `make_figures.py`. Hide-and-recover on my list (seeds 0-4): 0% hits for both; agent 0% invented vs baseline 98%.
- Nov 15: Repo cleanup. Project moved to `csc_4700\manga-agent`; switched the folder from the old `master` line to `main` without touching files; committed and pushed (private repo). `.venv` was a damaged copy (broken pydantic_core/pyarrow), rebuilt on Python 3.14. `cache/` was lost; it rebuilds on its own (slower first runs).
- Nov 15: Why 0 hits. Hidden favorites ARE reachable: 13 of 25 appear in AniList recommendations of my other favorites, but almost all at the bottom of those lists, so even a perfect top-10 list built from them holds only 1-4 of 25 (a 4-16% ceiling). The agent called get_similar on 1 series per run and searched for rare profile tags (Time Travel + Gyaru + Harem gave 4 obscure series).
- Nov 15-16: Fixes, tested on dev seeds 0-4 only (v2-v5 in `results/results_v*_dev.jsonl`):
  - `get_similar` takes up to 5 series, merges them, ranks by how many favorites agree. `get_details` takes up to 4 ids.
  - Profile: a tag needs 3+ rated series; weights between -0.25 and +0.25 are not shown (noise; the agent hard-excluded "disliked" Magic, on 14 series I read).
  - Critic: a rejection must name a disliked tag the series really has, else code overrules it (it invented "Reincarnation, Gore" for a series with neither). Dropped picks stay dropped.
  - Verifier: duplicates by title too, across submissions (Dragon Ball Super + its colored edition).
  - Agent: only replies in a row without a tool call end a run; specific nudge after an empty reply.
  - Ollama bug found by replaying a cached conversation: qwen wrote a tool call missing its final "}", Ollama silently returned an EMPTY reply. The nudge recovers some cases, not all.
  - Dev seeds: runs finishing 3/5 -> 4/5; picks per run 8.4 -> 8.8; hit rate still 0%. 39 tests pass.
- Nov 16: Froze v5, ran held-out evaluations once:
  - Hide-and-recover, held-out seeds 5-9 (`results/results_heldout.jsonl`): agent 0% hits, 0% invented, 0% duplicates, 7.8 picks; baseline 0% hits, 82% invented, 42% duplicates.
  - Held-out benchmark (`results/benchmark_test_v5.jsonl`): agent 60% satisfied (v1: 64%), 0% violated, 0% invented; baseline 1% / 12% / 87%. Per request 5 better, 6 same, 4 worse: within noise. Worse cases: "start with get_similar" pulls unconstrained candidates into constrained requests (t05, t11); critic drops Tragedy in a thriller request (t10); empty-reply bug (t06, t12). Not fixed: that would be tuning on the test set.
- Nov 15-16: I committed and pushed the v2-v5 code (`eaeec82`, `ad38c25`). This NOTES.md was restored: `ed36c60` had accidentally committed the old September version from the `master` line.
- Next: see "Open items" in SESSION_HISTORY.md (commit notes + held-out results, figures, report, Claude/Fable model row, demo pre-runs).
