# SDD ledger — plan: docs/superpowers/plans/2026-12-09-llm-provider-routing.md

Pre-flight: Task1→Task2 ProviderRegistry.upsert/resolve/load consistent; Task2→Task3 endpoints+served_by consistent; Task3 and Task4 both touch Coach.jsx (T3: providers/UI, T4: buildEvidence extraction — disjoint regions); Task5 independent; no conflicts.
Ruling: branch is `main`, not `master` as the plan's Task 6 says — push `origin main`. Cost if wrong: none (remote default branch is main).
Ruling: no bash on host — sdd-workspace/task-start/task-done scripts emulated manually; workspace is this directory, briefs are the plan's task sections.
Ruling: work directly on `main` in this working tree — user approved the plan including commit+push+deploy of this tree; the 8010 deployment runs from this exact directory so a worktree would break Task 6.
Baseline: pre-existing verified Dec 7–8 work (12 modified + 7 new files, run_checks all green) committed before Task 1 so the review range starts clean.
