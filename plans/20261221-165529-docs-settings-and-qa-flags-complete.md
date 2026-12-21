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
- The task plan file in the `plans` folder
- This completion report in the `plans` folder

**Key Functions/Classes Added:** none. The change is docs only.

**Test Coverage:**
- No new tests. The change is docs only.
- `tests/test_docs_contents.py` and `tests/test_gate_default_numbers.py` pass (45 tests).
- Both `render_results.py --check` runs exit 0.

Test gate: targeted (0 tests), full suite left to the MR pipeline. The selector found no test that covers a docs-only diff. The first CI run then failed one hygiene test on the report text. Atlas fixed the text and ran that test locally. The run also ran the two docs test files and both render checks as extra gates. Python code did not change, so ruff and mypy did not apply.

**Notes**
- The repository has no link checker. Reviewers opened each added link and anchor by hand.
- Changelog mode is `file`, so the change edits `CHANGELOG.md` and adds no fragment.
- `kb-maintain.sh` did not run. The project has no internal knowledge-base folder.
- Skill candidate: none.
- Lessons candidate: the targeted selector picked no test, but `tests/test_public_surface_hygiene.py` scans every tracked file. It failed on the first CI run because the report named internal folder paths. A task that commits plan files must run that test locally. The report now avoids those names.

**Follow-ups:** none
