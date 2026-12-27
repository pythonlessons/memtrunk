## Plan Complete: Summarizer chain version check

A summarizer chain write can now name the version that it replaces. A stale write gets 409 and changes nothing. A stored endpoint key no longer follows a changed URL or provider, and such a write gets 422.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/221
**PR:** https://github.com/pythonlessons/memtrunk/pull/284
**Branch:** fix/summarizer-chain-version

**Phases Completed:** 2 of 2
1. Move of the summarizer wire models to `admin/wire_summarizer.py`. Review: APPROVED.
2. Version check and key rule. Review: NEEDS_REVISION once, then APPROVED.

The final whole-task review returned APPROVED. Small text and layout fixes followed, and the reviewer approved them.

**All Files Created/Modified:**
- `CHANGELOG.md`
- `docs/upgrading.md`
- `memory/README.md`
- `memory/memtrunk_memory/_facade/summarizer.py`
- `memory/memtrunk_memory/admin/summarizer.py`
- `memory/memtrunk_memory/admin/wire.py`
- `memory/memtrunk_memory/admin/wire_summarizer.py`
- `memory/memtrunk_memory/openapi.json`
- `memory/memtrunk_memory/repositories/summarizer_config.py`
- `memory/tests/test_summarizer_chain_version.py`
- the plan file and this report

**Key Functions/Classes Added:**
- `StaleChainVersion`, `EndpointKeyRequired`
- `_chain_version`, `list_chains_for_user`

**Fixed entries, with evidence from `origin/develop`**

Command: `git show origin/develop:memory/memtrunk_memory/repositories/summarizer_config.py`, run before the merge.
- A stored key followed a changed endpoint. Line 197 is `elif submitted is None and key_source == "raw" and prior and prior.keySource == "raw":`. Line 198 is `ciphertext = prior.apiKeyCiphertext`. No line compares the provider or the URL.
- A second writer replaced the first write. Lines 223 to 228 delete and add the task rows with no version compare.

**Test Coverage:**
- Run, in `memory/` with `MEMTRUNK_MEMORY_EXTENSIONS=off`: `python -m pytest -n 2 --dist=worksteal -p no:cacheprovider -q` on the selected files and two more: 4653 passed, 23 skipped, exit 0.
- Run: `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher`, exit 0.
- Run: `python -m mypy memtrunk_memory ../memtrunk_launcher`, no issues, exit 0.
- Run, in `embedder/`: `tests/test_public_surface_hygiene.py`: 31 passed, exit 0.
- Left to CI: the full memory and embedder suites, and the job `memory-postgres`.
- Not run: the new race tests on PostgreSQL.

Test gate: targeted (17 tests), full suite left to the MR pipeline

Reason: `CLAUDE.md` declares `Test gate: targeted` and a CI pipeline. The selector chose these files in `memory/tests/`:
- `test_archive_export.py`
- `test_content_settings_erase.py`
- `test_digest_summarizer_tail.py`
- `test_entity_browse_paging.py`
- `test_fallback_summarizer.py`
- `test_gateway_url.py`
- `test_mcp_selection.py`
- `test_memory_admin_dispatch.py`
- `test_memory_dedup_sweep_cursor.py`
- `test_memory_dedup_sweep_read_forms.py`
- `test_memory_dedup_sweep_report_reads.py`
- `test_own_rows_wire.py`
- `test_recall_raw_turns_setting.py`
- `test_summarizer_chain_version.py`
- `test_summarizer_owner_scoped_key.py`
- `test_usefulness_wire_judge_prompt_version.py`
- `test_user_summarizer_config_repo.py`

The run added `test_package_self_contained.py` and `test_docs_contents.py`.

The selector found no test for two changed files:
- `memory/memtrunk_memory/_facade/summarizer.py`: job `memory`, line 62 of `.github/workflows/ci.yml`: `python -m pytest -n "${PYTEST_WORKERS:-auto}" --dist=worksteal -p no:cacheprovider -q`. The tests import the file through `memtrunk_memory.api`. The final review checked this quote.
- `memory/memtrunk_memory/openapi.json`: no CI step compares it with the models. A local script compared the summarizer schemas with the wire models: no difference, exit 0.

Revision cycles: 1

Reflection rows written: 1

**Notes for the owner**
- A host that builds the put body must pass `expectedVersion`. Without it, the write has no version check.
- A host that calls `upsert_summarizer_chain` must handle `EndpointKeyRequired`.
- An empty chain always has the same version. So an old empty version works again when a chain is empty again.
- The worktree stays on the machine until the PR merges.
- The run summary for the owner holds one item that this public file leaves out. A local ignored file holds it too.

**Follow-ups:**

**For the owner:**
- A host that embeds the package must forward `expectedVersion` (`memory/memtrunk_memory/admin/wire_summarizer.py:47`). Recommendation: forward the field, because without it the host write has no version check.

| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| A host must forward `expectedVersion` | owner-action | LOW | owner | memory/memtrunk_memory/admin/wire_summarizer.py:47 | memory/memtrunk_memory/admin/wire_summarizer.py:47 | not filed: low risk |
| The PostgreSQL job does not run the new tests | debt | LOW | guarded | .github/workflows/ci.yml:122 | .github/workflows/ci.yml:122 | not filed: low risk |
| No CI step compares `openapi.json` with the models | debt | LOW | agent-ok | memory/memtrunk_memory/openapi.json:1 | memory/memtrunk_memory/openapi.json:1 | not filed: low risk |
| An empty chain repeats its version | debt | LOW | agent-ok | memory/memtrunk_memory/repositories/summarizer_config.py:83 | memory/memtrunk_memory/repositories/summarizer_config.py:83 | not filed: low risk |
| Framework gap: a loop had no test before the review | debt | LOW | guarded | skills/implementation-workflow/SKILL.md:1 | skills/implementation-workflow/SKILL.md:1 | not filed: low risk |
| README and docstring wording and line length from the reviews | doc | LOW | agent-ok | memory/README.md:536 | memory/README.md:536 | fixed in this run |

**Lessons and skill candidates** (unattended run, not written to any loaded file)
- Lesson candidate: a change of a wire docstring also changes `openapi.json`, and no CI step checks that file.
- Skill candidate: none.

**Git Commit Message:**
`fix(memory): check the version of a summarizer chain on write`
