## Plan Complete: Document two memory settings and two qa_bench options

Atlas finished two doc issues on one branch. `docs/self-hosting.md` now names `MEMORY_EMBEDDING_CACHE_PATH` and `consolidationLookahead`. The QA section of `docs/benchmarks.md` now describes `--reuse` and `--embedding-cache`. Each entry copies facts from the README that the issue names, and links to it.

Issues: https://github.com/pythonlessons/memtrunk/issues/44 and https://github.com/pythonlessons/memtrunk/issues/45
Pull request: https://github.com/pythonlessons/memtrunk/pull/52

**Phases Completed:** 2 of 2
1. Phase 1: Document the two memory settings (issue 44). Reviewer verdict APPROVED.
2. Phase 2: Document the two qa_bench options (issue 45). Reviewer verdict APPROVED.
3. Final whole-task review of the integrated diff: APPROVED.

**All Files Created/Modified:**
- docs/self-hosting.md
- docs/benchmarks.md (one paragraph outside every `results:begin` and `results:end` block)
- CHANGELOG.md (two bullets under `## [Unreleased]`, `### Changed`)
- plans/20261221-165529-docs-settings-and-qa-flags-plan.md
- plans/20261221-165529-docs-settings-and-qa-flags-complete.md

**Key Functions/Classes Added:** none. The change is docs only.

**Test Coverage:**
- No new tests. The change is docs only.
- `tests/test_docs_contents.py` and `tests/test_gate_default_numbers.py` pass (45 tests).
- Both `render_results.py --check` runs exit 0.

Test gate: targeted (0 tests), full suite left to the MR pipeline. The selector found no test that covers a docs-only diff. The run still ran the two docs test files and both render checks as extra gates. Python code did not change, so ruff and mypy did not apply.

**Notes**
- The repository has no link checker. Reviewers opened each added link and anchor by hand.
- Changelog mode is `file`, so the change edits `CHANGELOG.md` and adds no fragment.
- `kb-maintain.sh` did not run. The project has no `.project/` folder.
- Skill candidate: none. Lessons candidate: none.

**Follow-ups:** none
