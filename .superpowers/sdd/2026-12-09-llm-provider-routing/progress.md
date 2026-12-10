# SDD ledger — plan: docs/superpowers/plans/2026-12-09-llm-provider-routing.md

Pre-flight: Task1→Task2 ProviderRegistry.upsert/resolve/load consistent; Task2→Task3 endpoints+served_by consistent; Task3 and Task4 both touch Coach.jsx (T3: providers/UI, T4: buildEvidence extraction — disjoint regions); Task5 independent; no conflicts.
Ruling: branch is `main`, not `master` as the plan's Task 6 says — push `origin main`. Cost if wrong: none (remote default branch is main).
Ruling: no bash on host — sdd-workspace/task-start/task-done scripts emulated manually; workspace is this directory, briefs are the plan's task sections.
Ruling: work directly on `main` in this working tree — user approved the plan including commit+push+deploy of this tree; the 8010 deployment runs from this exact directory so a worktree would break Task 6.
Baseline: pre-existing verified Dec 7–8 work (12 modified + 7 new files, run_checks all green) committed before Task 1 so the review range starts clean (commit 3a2a35d).
Task 1: complete (commits 3a2a35d..09ca9c2, tests: unittest discover -p test_llm_registry.py → 11/11 OK; full suite 157/157 OK)
Ruling: direct `tests.test_llm_registry` module form fails without tests/__init__.py; repo convention is `unittest discover -s tests -p ...` — used throughout.
Ruling: upsert treats api_key None and "" as "no new key" (keeps existing blob); clearing a key = delete and re-add the provider. Plan was silent; matches "when necessary" UX.
Task 2: complete (commits 09ca9c2..7d91bad, tests: discover -p test_server.py -k ProviderRouting → 7/7 OK; full suite 164/164 OK)
Ruling: registry dropped its in-memory cache — reads from disk every load; a second instance's writes (launcher, tests) were invisible to the server with the cache. Cost if wrong: negligible (file is tiny; reads per request).
Ruling: llm_report keeps the pre-existing audit.record(...api_key=...) line so the [redacted] regression guard stays exercised; the chain loop records key-free per-attempt lines. Full-suite failure caught it (test_egress_denial_and_secret_redaction).
Task 3: complete (commits 7d91bad..243078f, tests: node --test llmProviders.test.js → 4/4 pass; build OK; python 164/164 OK)
Ruling: run_report falls back to the request's own provider when no registry candidates exist (legacy direct path, plan Global Constraint) — found while wiring the UI; cost if wrong: auto mode with exhausted chain retries the selected provider directly (user-initiated, acceptable).
Task 4: complete (commits 243078f..309b89a, tests: node --test evidence.test.js → 4/4 pass (8/8 with llmProviders), build OK, python 164/164 OK)
Ruling: evidence fixture needed frames for the coverage row (coverage is gated on sampled ticks) and an explicit frames:0 for the empty case — test bugs, not code bugs.
Task 5: complete (commits 309b89a..c88f2db, tests: launcher live run on :8012 → health "YOLO yolo11x-football.pt cuda:0"; synthetic job done with 8 tracked actors / 22 frames (HOG baseline: 0); instance stopped, smoke job deleted)
Ruling: start-studio.ps1 and stop-studio.ps1 were NEVER committed (data/ fully gitignored though README documents them) — added `data/*` + `!data/deploy/` exceptions and tracked both scripts; weights and jobs stay ignored (verified with git check-ignore).
Task 6 (gate+docs): complete — run_checks all six ok; verification-evidence.md appended (commit e1c79f2).
Final review: fresh subagent reviewer on the whole branch (ses_da2871e2cffeTl4E3GRJrubYsL), verdict fix-first.
Final: fixed #1 status-code classification — RealHttpFailureClassificationTests RED→GREEN (401→auth not quota), suite 179/179 py + 38/38 node.
Final: fixed #2 registry locking + unique temp names + merge-only replace_state — ProviderRegistryConcurrencyTests RED→GREEN.
Final: fixed #3 unreadable blob falls through — test_unreadable_stored_key_does_not_break_the_chain RED→GREEN.
Final: fixed #4 request provider as final fallback — test_request_provider_is_the_final_fallback_after_chain_failures RED→GREEN.
Final: fixed #5 evidence content (kind, from_block/to_block, note; proportional budgets) — evidence tests RED→GREEN. Ruling: plan's "team/line counts" content does not exist in the analyzer payload (blocks emit empty actors); rows carry every field the analyzer produces. Cost if wrong: LLM sees block kinds and transitions, not team attribution — acceptable until team classification improves.
Final: fixed #6 stored-key model listing — test_models_endpoint_resolves_the_stored_key RED→GREEN; Coach probe discipline included (key-requiring manual providers wait for a key).
Final: Ruling: test scaffolding reset p1's priority via full-entry upsert (found while fixing #3) — partial-update clobbering is reviewer #7 (Minor, deferred); the deployed UI always sends complete payloads.
Deferred minors (reviewer #7-#11): PUT over-long id → 500 not 422 and PUT resets status; landmarks truncation precedence no-op; auto-probe fires on keystrokes for remote bases; keyless remote entries pass empty keys (401 instead of the needs_key error). All low-impact on the deployed UI; partner decides.
