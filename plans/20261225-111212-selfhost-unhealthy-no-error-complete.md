## Plan Complete: Next step for an unhealthy embedder with a silent log

The self-hosting page now says what to do when the embedder stays unhealthy and its log shows no error. The change is docs only.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/187
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/212

**Phases Completed:** 1 of 1
1. ✅ Phase 1: State the next step on the self-hosting page

**All Files Created/Modified:**
- `docs/self-hosting.md`
- `CHANGELOG.md`
- the plan file and this report under `plans/`

**What the page now covers**
- A container that became healthy after `docker compose up` failed.
- A restart loop. The page names a lack of memory only as a possible cause.
- A download that still runs.
- A load that does not end, with a recreate step and a link to open an issue.

**Review**
- The phase review asked for one revision and then approved. The download check could report a slow download as stopped.
- The final review asked for one more fix and then approved. A restart loop led to a command that Docker rejects during a restart.
- The final review also gave one minor wording point. The run fixed it, and the reviewer confirmed the fix.

**Test Coverage:**
- Tests written: 0 (docs only).
- `memory/tests/test_docs_contents.py` and `memory/tests/test_service_cli.py`: 61 passed on the final tree.
- `ruff` passed for both services. `mypy` passed for the memory service.

Test gate: targeted (0 tests), full suite left to the MR pipeline
- The selection chose no test, because the diff holds docs only.
- The run still ran the two files above as the `CHECK:` gate.

**Not verified**
- No one ran the new `docker compose` commands against a real stack.
- No one tested a real model download or a memory kill of the embedder.
- Small throwaway containers showed the restart count and the rejected `exec` during a restart. The run removed them.

**Process note**
- One agent wrote an empty file in the system temp folder by mistake and removed it. The run rule asks for `$TMPDIR` only.

**Follow-ups:**
| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| Framework gap: reviewer-rejection in skills/implementation-workflow/SKILL.md | debt | LOW | guarded | skills/implementation-workflow/SKILL.md:1 | ghcp-dedupe-8fc951d5e9c5 | https://github.com/pythonlessons/ghcp-agent/issues/987 |
