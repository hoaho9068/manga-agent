# Session history: Grounded Manga/Manhwa Recommendation Agent

> Handoff from the Claude Code sessions of Oct 18 to Nov 16, 2026, which ran in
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
- Windows 11, 16 GB RAM, RTX 4060 laptop GPU (8 GB VRAM), Python 3.14, venv in `.venv` (rebuilt Nov 15).
- `pip install -r requirements.txt`: requests, rapidfuzz, anthropic, streamlit, matplotlib, pytest.
- **Ollama** + `qwen2.5:7b`, fully on the GPU, about 3 s per call.
  - Start Ollama from the Start menu after every reboot. "cannot reach ... Is Ollama running?" means it isn't.
  - The context length must be set in the **Ollama app Settings (16k)**. The app ignores the `OLLAMA_CONTEXT_LENGTH` environment variable.
- **Claude API**: free key with $25 credit. `$env:ANTHROPIC_API_KEY = "..."` and `$env:LLM_PROVIDER = "claude"`, set again in each new terminal. Default model `claude-opus-5-5`; set `LLM_MODEL` for `claude-sonnet-5-5` or `claude-haiku-5-5`.
- `GOOGLE_BOOKS_API_KEY` for prices: set Nov 23 as a Windows user environment variable (free Google Cloud key, Books API only). Open a new terminal / restart VS Code before starting the app so it sees the key. Prices of the demo picks are cached. Fixed that day: prices now take English editions only and skip prose novels (Solo Leveling had matched a Russian edition, then a light novel).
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
| `tools.py` | `search_title`, `get_details` (up to 4 ids; adds availability), `search_by_filters` (max 3 include tags, `max_chapters`), `get_similar` (up to 5 series, merged and ranked by agreement), plus the `submit_recommendations` schema |
| `agent.py` | Loop: 20-step cap, nudge when the model replies without a tool call, tool calls written as text are accepted, verification runs inside submit, accepted picks kept across submissions |
| `verify.py` | Exists, title matches id, unread, not duplicate, constraints. Separates **violated** from **unknown** ("cannot confirm" is not "passes") |
| `constraints.py` | LLM extracts constraints, code validates them, then `add_named_tags` adds tags named in the request (with negation: "no romance" -> exclude) |
| `critic.py` | One LLM call: taste fit and explanations grounded in the retrieved tags and synopsis. A rejection must name a disliked tag the series really has, or code overrules it. If its output is malformed, all picks are kept |
| `taste_profile.py` | weight = sum(rating - mean) / (count + 2), only for tags on 3+ rated series; weights between -0.25 and +0.25 are not shown. Content warnings (Gore, Sexual Violence) never count as liked |
| `llm.py` | One `chat()` interface: Ollama (OpenAI-compatible, `max_tokens` 2048) or Claude (`anthropic` SDK; replays thinking blocks unchanged). Every reply cached on disk |
| `titles.py` | One title-matching rule shared by the verifier and the scorers |
| `baseline.py` | Plain LLM with the reading list pasted in |
| `evaluate.py` | Hide-and-recover (resumable; failed runs are skipped and retried later) |
| `benchmark.py` | Constrained-request benchmark (`--check` = feasibility, no LLM) |
| `build_reading_list.py` | CSV (`,` or `;`) -> `reading_list.json` with MangaDex ids; flags REVIEW and AMBIGUOUS matches |
| `app.py` | Streamlit demo: `.venv\Scripts\streamlit run app.py`. Live trace through a `RunLogger` subclass, pick cards, results tab |
| `make_figures.py` | PNG figures + printed tables from `results/` (colors checked with a colorblind validator) |
| `tests/` | 39 tests, run offline with fakes: `.venv\Scripts\python -m pytest` |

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
10. **Tools take several items per call** (`get_similar` up to 5 series, `get_details` up to 4 ids). A small model makes few calls, so one call should cover a lot. The caps keep results under the 6,000-character limit and keep the JSON short (long calls are where qwen breaks its JSON).
11. **The critic's rejections are checked by code**, the same "model proposes, code checks" idea as the verifier: a rejection stands only if the series has a tag the profile lists as disliked.
12. **Profile shows only tags with real evidence** (3+ series, |weight| >= 0.25). With ratings this bunched (sd 1.26), chance alone moves a weight by about 0.3, and the agent treats "disliked" as a hard exclude.

## Bugs and lessons found by testing (good code-review material)
- MangaDex search order buried "Monster" (Urasawa), so all lookups use `order[relevance]`.
- Edition entries ("Book Version", "Official Colored") list the plain title as an alt title. Lookups match the main title strictly first.
- "Sexual Violence" became a *liked* tag because Berserk carries it. Fixed: content warnings can only be dislikes.
- qwen put all 8 liked tags in `include_tags` (which means ALL of them), got 0 results, and settled for obscure series. Fixed: max 3 tags and a hint when nothing matches.
- No way to filter by length, so the agent kept picking 500-chapter series. Fixed: `max_chapters` on `search_by_filters`.
- Ollama had no output limit, so a runaway generation hit the 300 s timeout 3 times and crashed the run. Fixed: `max_tokens` 2048, and a failed run is skipped instead of crashing.
- Every remaining agent "violation" on the dev set was the extractor dropping the main genre. Fixed with `add_named_tags`, using the held-out method below.
- Nov 15-16, found on dev seeds 0-4 (fixes in v2-v5):
  - The agent called `get_similar` on 1 series per run and missed candidates; one 10/10 series made Sci-Fi and Military "liked" above Action (19 series).
  - "Disliked" tags were noise (Magic at -0.14, on 14 series I read) and were hard-excluded.
  - The critic invented reasons ("Reincarnation, Video Games, Gore" for The Way of the Househusband, which has none) and called Romance disliked when it was liked.
  - After the critic dropped 7 of 10 picks, qwen resubmitted the same 10 and all were accepted.
  - Dragon Ball Super and its "Digital Colored Comics" edition were both accepted (different ids, same series).
  - **Ollama silently drops broken tool calls.** qwen wrote a `get_details` call with 9 ids and left out the final `}`; Ollama returned an empty reply with no error, and the generic nudge got the same broken call 4 times. Found by replaying the cached conversation and asking Ollama for the raw completion. A specific nudge now recovers some cases, not all.
  - `get_details` used 10-12 of 20 steps (one id per call).

## Evaluation method (option A, chosen to avoid tuning on the test)
- `benchmark/requests.json`: **25 development requests**. Problems were found and fixed on these.
- `benchmark/requests_test.json`: **15 held-out requests**, written *before* the extraction fix and never used for tuning. The tag rule was audited on the dev set only (it matches gold on all 25). t09 was replaced before any run because the catalog had only 2 qualifying series; that is a catalog fact, not tuning.
- **Report the held-out numbers as the headline.**
- The same rule now applies to hide-and-recover: seeds **0-4 are development** (all v2-v5 fixes were found there), seeds **5-9 are held out**, run once with the frozen v5 agent.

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

The agent's grounding still holds; the baseline invents nearly everything and repeats itself.

**Why 0 hits (analysed Nov 15, no LLM):** 13 of the 25 hidden favorites appear in AniList reader recommendations of my other favorites, but almost always at the bottom of those lists. Even a perfect top-10 list built from them holds only 1-4 of 25, so the ceiling for this tool and list is about 4-16%. The hit-rate test cannot separate the systems on my list; state that as a finding. Do **not** change k or the hidden set now to raise the number (tuning after seeing results).

### After the Nov 15-16 fixes (v5, frozen), held-out runs
**Hide-and-recover, held-out seeds 5-9**, `results/results_heldout.jsonl`:

| | hit rate | invented | duplicate | avg picks |
|---|---|---|---|---|
| agent v5 | 0% | **0%** | **0%** | 7.8 |
| baseline | 0% | 82% | 42% | 10 |

**Held-out benchmark, v5**, `results/benchmark_test_v5.jsonl`:

| | satisfied | violated | invented |
|---|---|---|---|
| agent v5 | **60%** | **0%** | **0%** |
| agent v1 | 64% | 0% | 0% |
| baseline | 1% | 12% | 87% |

Per request vs v1: 5 better, 6 same, 4 worse, which is within noise for 15 requests. Finished runs got much shorter (t03, t08, t14, t15: 5-7 steps instead of 12-20). The 4 worse cases, explained but **not fixed** (that would be tuning on the test set):
- t05, t11: "start with get_similar" pulls my favorites' neighbors into constrained requests (Prison School, 277 chapters, for "at most 40 chapters"); the verifier rejects them and the steps run out.
- t10: the critic drops Sweet Home and Leviathan for Tragedy (disliked) in a "psychological thriller" request.
- t06, t12: the empty-reply bug, 4 in a row, 0 picks.

**Dev seeds 0-4 across versions** (`results/results.jsonl` = v1, `results/results_v2_dev.jsonl` ... `_v5_dev.jsonl`): runs finishing 3/5 -> 4/5, picks per run 8.4 -> 8.8, hit rate 0% throughout.

**Headline for the report:** across 15 held-out requests and 5 held-out seeds the agent never invents a title, never violates a hard constraint, and never repeats a pick; the baseline invents 82-87%. On constrained requests v5 is flat against v1; on open-ended recommendation it is more reliable.

**v6 (Nov 28): no invented constraints.** Found in the web app, not on either benchmark: for "a complete korean manwha with op protagonist" qwen added `available_in: English` and Action/Adventure/Fantasy/Isekai, none of which the request names; the verifier enforced them and the run ended with 0 picks (plus 4 empty replies). Fix: `constraints.drop_unnamed` keeps a tag, release language or reading site only if the request names it. A test checks that all 40 benchmark answer keys survive it unchanged. Held-out benchmark rerun once (`results/benchmark_test_v6.jsonl`, agent only; baseline unchanged): satisfied 60% (same as v5), violated 0%, invented 0%, **extraction exact 73% -> 93%**. Per request: t06 0 -> 0.4, t13 0.6 -> 1.0 better; t04 0.8 -> 0 worse (ended on the empty-reply bug, not a wrong constraint). 47 tests.

**v7 (Nov 28): recover tool calls Ollama drops.** Replaying the same failing request showed qwen's tool call was VALID JSON this time, and Ollama 0.40.6 still returned "" with no tool call (113 tokens generated). Fix in `llm.py`: when a tool request comes back empty although tokens were generated, ask again without the `tools` field, with the tool list in the system prompt in qwen's own `<tools>` wording; the model writes `<tool_call>{...}</tool_call>` as text, `agent.extract_tool_calls` reads it, and `parse_json` now closes a missing final bracket. Cached empty replies to tool requests are no longer replayed. The app shows "Ollama could not parse this tool call, so the harness asked again…". The failing request now gives 5 picks.
Held-out benchmark rerun once (`results/benchmark_test_v7.jsonl`, agent only): **satisfied 75%** (v5/v6: 60%), **violated 3%**, invented 0%, extraction exact 93%, picks never returned 40% -> 23%, runs finished 5 -> 9 of 15. Availability requests: 84% satisfied (v5: 56%), 0% violated. Per request vs v6: 6 better (t04, t05, t09, t10, t11, t12), 2 worse (t07 0.6 -> 0.4, t13 1.0 -> 0.6). The 3% violation is t13 "A finished Japanese music manga": the extractor dropped "completed" (same cached extraction as v6, where the picks happened to be completed), so 2 ongoing series passed. Found on the held-out set: documented, NOT fixed. Hide-and-recover was not rerun with v6/v7. 49 tests.

**Blind rating (Nov 23)**, `blind_rating.py`, `results/blind_ratings.json`: I rated all 37 real series from the held-out picks, without knowing the system. Agent: 30 series, 18 rated 4-5, average 3.57. Baseline: 7 real series, all famous hits rated 4-5 (average 4.57), plus 41 invented picks (average 0.67 counting those as unreadable). Honest reading: the baseline's few real picks are safe popular titles; the agent finds more series I'd read (18 vs 7) and never invents. One rater, one list.

Points that make the project different (for the report): code-enforced verification; joined MangaDex + AniList data; a constraint benchmark with a held-out set; measured against a plain-LLM baseline with the same model; small local model.

## Repo state (Nov 16)
- Work in `C:\Users\hoaho\Downloads\csc_4700\manga-agent` on branch `main`, linked to the **private** GitHub repo `hoaho9068/manga-agent`. I committed and pushed the v2-v5 code myself: `eaeec82` (Nov 15) and `ad38c25` (Nov 16). Commit messages must not include a Claude co-author line; I push myself.
- **Not committed yet (as of Nov 16):** these notes, the last 4 lines of `results/results_heldout.jsonl` (`ad38c25` was made while the held-out run was still going, so it has 6 of 10 runs), and `results/benchmark_test_v5.jsonl`.
- `ed36c60` accidentally committed the old September NOTES.md (from the `master` line). Restored on Nov 16 from `45314d4` plus the new progress; commit it with the rest.
- `master` = 5 commits from an older start of the project (Sep 20), local only, never pushed. Its files (`mangadex_tools.py`, `evaluation.py`, ...) were deleted from disk; they survive in `master`'s history. Keep the branch or delete it; it is harmless.
- The **nested `manga-agent\manga-agent\` folder** is a clean, outdated clone of GitHub (`first MVP`) and holds nothing unique. Delete it (and remove it from GitHub Desktop) when no Claude session runs inside it. Ignored by `.gitignore`.
- `.venv` rebuilt Nov 15 on **Python 3.14**. `cache/` was lost Nov 15; it rebuilds itself, so first runs are slower and the demo requests must be pre-run again.
- Ollama sometimes stops responding during long runs ("cannot reach"); restart the app and rerun the same command (runs are resumable).

## Live demo (pre-run Nov 23, cached)
Double-click `start_app.bat` (starts Ollama if needed, opens the app; added Nov 28). Keep the sidebar defaults
(Local model, 5 picks, critic on, `reading_list.json`) or the cache is not used.
Type the request exactly as below:
1. `Completed Korean monster or dungeon manhwa without harem`: 5 picks, 5 steps. Shows code adding a constraint tag, the critic dropping a pick for a real disliked tag (Video Games), and code overruling 2 critic rejections without evidence.
2. `Any completed Chinese manhua about martial arts?`: 5 picks; shows recovery from an empty (broken-JSON) reply.
3. `Something funny like Grand Blue Dreaming`: 5 picks, 7 steps (open-ended, uses get_similar).
4. `Fantasy manhwa I can read officially in English`: 5 picks, 4 steps (availability constraint).
"My taste" tab (added Nov 28): shows the reading list and liked/disliked tags; rate a series or type feedback ("less romance, more horror"). **Show it AFTER the recommendation demos:** a rating or feedback changes `reading_list.json` / `profile.json`, which are part of the agent's prompt, so the cached demo requests would then run fresh (slow, different picks). Undo afterwards: `git checkout reading_list.json` and delete `profile.json`.
Backup slide, not live: `A completed Korean action manhwa with no romance, under 150 chapters` gave 0 picks (step cap), but its trace shows the verifier rejecting 12 wrong candidates (Solo Leveling 200 chapters, Kill the Hero 153, ongoing or non-Korean series). A plain chatbot would have listed them.

## Open items (in order)
1. Commit the notes and the two finished held-out result files, then push.
2. Regenerate figures (`make_figures.py`) to include the held-out v5 results; write the report and slides.
3. Optional extra model row: Claude (Haiku 5.5 on everything is a few dollars; Fable 5.2 may be free for a while, check the Console usage page after one request). Run only the frozen v5 agent.
4. Optional: blind rating of agent vs baseline picks (measures quality directly, which hit rate cannot).
5. Test the web app with a real request; pre-run the demo requests so they are cached.
6. Ask the instructor: should AI use be disclosed, and may results include a paid model?
7. Optional: a Google Books key for prices.
8. Before the code review: read `agent.py`, `verify.py`, `tools.py`, `critic.py`, `benchmark.py`, and ask about anything unclear.

## Reading list
`reading_list.csv` (semicolon-separated): 39 series, 18 rated 9 or higher.
- IDs pinned by hand: Overgeared (Team Argo) `3fc308c9...`, Villains Are Destined to Die `14569f2f...`, The Fragrant Flower Blooms with Dignity `418791c0...`.
- Not yet confirmed by me: the generic titles Plaything, Meet in the Middle, Foam of the Sea, Three Days of Happiness. Check them on `https://mangadex.org/title/<id>`.
