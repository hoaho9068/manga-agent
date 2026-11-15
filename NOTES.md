# Project Notes: Grounded Manga/Manhwa Recommendation Agent

> Handoff file. Paste or @-mention this at the start of a new chat or coding session so the assistant has the context. Update the "Progress log" as you go. Anything marked (verify) has not been confirmed yet.
>
> **See also `SESSION_HISTORY.md`**: what the Oct 18 - Nov 15 sessions built, decisions and reasons, results, repo state, and open items.

## How I want help (for any AI assistant)
- I am an undergrad. This is a graded course project with an in-person code review, so **I must be able to explain every line of my code.**
- Act like a tutor and pair programmer. Explain what code does and why. Do not silently write large files I have not seen.
- I am writing the **core agent loop myself in plain Python** (no LangChain/LlamaIndex or similar). Small helper libraries are fine (`requests`, `rapidfuzz`, `sentence-transformers`, `openai` client pointed at Ollama).
- **No paid API keys.** Use a local model through Ollama, and optionally a free-tier hosted model.
- The assistant cannot run my code. I will paste errors and output back.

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
1. ~~Does MangaDex expose a chapter count, or only a "last chapter" field that is sometimes empty?~~ **Answered:** only `lastChapter` (string). It can be a number-as-string ("200"), an empty string (""), or JSON `null`. There is no dedicated chapter-count field, and `lastVolume` has the same string/empty/null pattern. Any "under N chapters" constraint has to treat empty/null as "unknown," not zero.
2. ~~Do 5 titles from my reading list resolve to the right entry when searched by English vs. romanized names?~~ **Answered (important):** searching the well-known English alt title ("Solo Leveling") found the right entry in the top 3. Searching MangaDex's own primary romanized title for that same series ("Na Honjaman Level-Up") returned **three completely unrelated results**, with no sign of Solo Leveling at all. MangaDex's `title` search is not a reliable substring/exact match — it's some kind of relevance ranking that can miss the obvious answer. Implication: `search_title` cannot just return the #1 result and trust it. It should return several candidates (title + id) and either let the agent pick, or use `rapidfuzz` client-side to re-rank candidates against the query before deciding there's no match. This is now a concrete justification for the `rapidfuzz` dependency, not just a "might need it later."
3. ~~How much text does one entry return, and which few fields will I show the model?~~ **Answered:** `/manga/{id}` returns descriptions and alt titles in 20-30+ languages plus a big `links`/`relationships` block - most of it useless for the agent. Plan to show the model only: title (prefer `en`, fall back to first available), `description.en` (fall back to first available), `tags` (name + group), `status`, `year`, `lastChapter`/`lastVolume`. Everything else gets dropped before it reaches the LLM, both for token budget and to reduce hallucination surface.
   - Tag taxonomy (`GET /manga/tag`): 77 tags total, grouped into `genre`, `theme`, `format`, `content`. `search_by_filters` will need a name→id lookup table built from this endpoint (cache it, don't refetch every call).
4. What does my local model actually do when asked for 10 lesser-known manhwa? Look up each title on MangaDex and count fakes and wrong details. (Still open — needs Ollama installed first.)
5. How many series have I rated? (Decides how solid the results can be.) **Still open — need this from you.**
6. ~~My RAM and OS.~~ **Answered:** Windows 11, ~16 GB RAM. Per the setup guidance in this file, that puts us in the 7-8B Ollama model range (e.g. `qwen2.5:7b`, `llama3.1:8b`), not the 3B tier.

## Build order
1. ~~Setup, first MangaDex calls (search, inspect an entry, tag filter)~~ **Done.** `explore.py`, `explore_search.py`.
2. Reading list as JSON with MangaDex IDs — **schema + validating loader done** (`reading_list.py`, `data/reading_list.example.json`); **blocked on my real rated list** (`data/reading_list.json` doesn't exist yet).
3. Plain-LLM baseline and the hide-and-score script — **scoring half done and tested** (`evaluation.py`: `hide_favorites`, `hit_rate_at_k`, tested against fake data). Baseline LLM call itself **not started**; also blocked on the real reading list to run meaningfully.
4. ~~Tool functions with caching, retry, logging~~ **Done.** `mangadex_tools.py`: `search_title`, `get_details`, `search_by_filters`.
5. Agent loop (step cap, structured output, retry on malformed output) — **not started, on purpose.** This is the part I'm writing myself; assistant's role here is pairing/tutoring, not authoring it.
6. Taste profile, then verification, then critic (if time) — not started.
7. Run the evaluation, build the table and plot — not started.
8. Demo, presentation, code review prep (keep a pre-cached or recorded run as a backup for the live demo) — not started.

## Current project layout
```
manga-agent/
  explore.py                    # first MangaDex calls (search, get_details)
  explore_search.py             # title-search reliability + tag taxonomy probe
  mangadex_tools.py             # real tool layer: search_title, get_details, search_by_filters
                                 #   (shared caching/retry/logging via _get())
  reading_list.py                # schema + validating loader for the rated list
  evaluation.py                  # hide_favorites, hit_rate_at_k (hide-and-recover scoring)
  data/reading_list.example.json # template; real data/reading_list.json not created yet
  .cache/, logs/                 # gitignored: cached API responses, tool-call JSON logs
  NOTES.md                       # this file
```
Git repo initialized locally (not pushed anywhere). 4 commits so far, one per logical piece of work.

## Where we left off / next session
Just finished the tool layer. Immediate fork in the road, unresolved:
- **Option A:** pair on the agent loop (step 5) now — I write it, assistant helps design the tool-calling protocol/step cap and explains tradeoffs, doesn't author the loop.
- **Option B:** set up Ollama first (targeting a 7-8B model per the RAM check) so there's a model to actually call once the loop exists.
Also still waiting on: my real rated reading list (see build order step 2) — I said "not ready yet" when asked, so that's on me to bring next time.

## Progress log
- 2026-09-20: Project folder created, venv set up with `requests`. `explore.py` written (search + get_details against MangaDex, confirmed via Solo Leveling). Git repo initialized. Added `explore_search.py` to check title-search reliability and pull the tag taxonomy — found that MangaDex title search can miss obvious matches when queried by its own primary title (see open question 2). RAM/OS confirmed (16 GB, Windows 11) -> targeting a 7-8B Ollama model.
- 2026-09-20: Added `reading_list.py` (schema + loader with validation) and `data/reading_list.example.json` as a template — waiting on my real rated list. Installed `rapidfuzz` (justified by the title-search finding above) and wrote `evaluation.py` with `hide_favorites` and `hit_rate_at_k`, tested against fake data. `hit_rate_at_k` currently matches on recorded title only, not MangaDex ID/alt titles yet — needs `search_title` (build order step 4) to do that properly.
- 2026-09-20: Wrote the real tool layer, `mangadex_tools.py`: `search_title`, `get_details`, `search_by_filters`, all going through a shared `_get()` with file caching, retry-with-backoff, a small delay between live calls, and JSON-lines logging to `logs/tool_calls.jsonl`. Two nuances found while smoke-testing:
  - rapidfuzz re-ranking in `search_title` isn't a full fix for the MangaDex ranking problem — searching "Solo Leveling" now puts the real series in the top 2, but ranks the spin-off "Solo Leveling: Arise" #1 because it textually contains the query. Ambiguity between a series and its sequels/spin-offs needs more than string similarity (e.g. surfacing multiple candidates instead of auto-picking one, or using the `relationships` field). Worth mentioning honestly in the write-up.
  - `search_by_filters` has no explicit `order[...]` param yet, so MangaDex's default ordering can surface obscure/low-quality matches for a tag combination. Might want `order[followedCount]=desc` or similar later — not fixed yet, flagging as a follow-up rather than solving it silently.
  - Tool layer now matches NOTES.md's step 4 (caching, retry, logging). Agent loop (step 5) is intentionally left for the user to write.
