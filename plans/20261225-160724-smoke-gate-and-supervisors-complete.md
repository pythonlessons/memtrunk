## Plan Complete: Fix two benchmark test findings

Both findings are fixed. The change touches tests and the changelog only.

**Pull request:** https://github.com/pythonlessons/memtrunk/pull/223
**Issues:**
- https://github.com/pythonlessons/memtrunk/issues/145
- https://github.com/pythonlessons/memtrunk/issues/164

**Phases Completed:** 1 of 1
1. Phase 1: Fix both test findings. Risk LOW. Phase review APPROVED. Final review APPROVED.

**What changed**
- Issue 145: a smoke run has no local embedder, so the gate cannot run there. The fixture now runs one retrieval preset. The comparison test flips one abstention row in a copy of the QA run.
- Issue 164: the launcher returns before its supervisors end. A fixture now waits for the processes of the test folder. It ends a process that stays and fails the test.

**All Files Created/Modified:**
- `CHANGELOG.md`
- `memory/tests/test_longmemeval_benchmark.py` (1043 lines before and after)
- `memory/tests/test_public_qa_shards.py` (2007 to 1994 lines)
- `memory/tests/launcher_process_support.py` (new, 70 lines)
- `memory/tests/test_launcher_process_support.py` (new, 74 lines)

**Test Coverage:**
- 5 tests are new. 1 test is rewritten.
- The selected files pass on the merged tree: 279 passed, 1 skipped. No process of the test folder stayed.
- `ruff` and `mypy` pass.
- Controls: the comparison test fails without the `answerable` selector. The helper tests fail when the kill, the wait or the folder match is removed.
- Not checked: macOS and high CPU load.

Test gate: targeted (3 tests), full suite left to the MR pipeline. The selection covers the diff:
- `memory/tests/test_launcher_process_support.py`
- `memory/tests/test_longmemeval_benchmark.py`
- `memory/tests/test_public_qa_shards.py`

**Declined points**
- A failed `assert` with the `:=` operator in the comparison test prints a misleading value. This affects the failure message only.
- The new helper needs the `ps` command. The reviewer found no change necessary.

**Follow-ups:**
| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| Benchmarks: no test runs the retrieval runner end to end with the recall gate on | debt | LOW | guarded | `memtrunk_benchmarks/_qa_selection.py:382` | ghcp-dedupe-5b27d3d96bc2 | https://github.com/pythonlessons/memtrunk/issues/224 |

**Lesson candidate (not saved, unattended run)**
- A test that starts detached processes must wait for them. Some hosts delete the temp folder of a passed test at teardown.
