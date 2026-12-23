## Plan Complete: Project sharing needs an organization

People share project memory only inside one organization. The work is on the branch `fix/share-needs-org`.

**Pull request:** https://github.com/pythonlessons/memtrunk/pull/116

**Phases completed:** 2 of 2
1. Phase 1: code and tests
2. Phase 2: documentation

**What changed**
- The manual join answers a person without an organization with status 400 and the text `Project memory sharing needs an organization. You do not belong to one.` The automatic join answers `joined: false`. A leave always works.
- Recall compares the organizations of the mirrored principals for each request. A stored pool row of a person without an organization has no effect and refuses no other join.
- A manual leave stores a mark, and the automatic join skips that pool. A new manual join removes the mark. A project delete keeps it, and a user purge erases it.
- `projectShareMemberIds` names only members of the same organization. A caller with `can_read_all` gets every stored member.
- A principal push that takes a user out of their organization clears the saved recall blocks that hold rows of that user.
- `docs/upgrading.md` has three sections and a contents list, because the page passed the length limit of `test_docs_contents.py`.

**Decisions**
- The refusal has no exception for local mode. A person in local mode has no organization, so a manual join answers with the same error. Recall, capture and the MCP tools work as before.
- A stored row works again when the person joins an organization.

**Review**
- The first independent review returned NEEDS_REVISION. It asked for a test of the lock on a SQLite file and a test that a project delete is no manual leave.
- It also asked for a mark key with the user id, one more exact sentence in the docs and a changelog note. All five points are in the branch.
- The second review returned APPROVED.

**Verification**
- Python 3.14 on macOS, `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest <file> -p no:cacheprovider -q` in `memory/`, one file at a time:

| File | Result |
|---|---|
| `tests/test_share_needs_organization.py` | 29 passed |
| `tests/test_memory_project_share_repo.py` | 12 passed |
| `tests/test_project_share_pg.py` (PostgreSQL 18.3) | 3 passed |
| `tests/test_ledger_erase_forms.py` | 38 passed |
| `tests/test_share_scope.py` | 3 passed |
| `tests/test_memory_admin_dispatch.py` | 88 passed |
| `tests/test_agent_recall_isolation.py` | 35 passed |
| `tests/test_overview_fail_open.py` | 16 passed |
| `tests/test_principal_and_purge_erasure.py` | 10 passed |
| `tests/test_service_app.py` | 72 passed |
| `tests/test_docs_contents.py` | 14 passed |
| `tests/test_gate_default_numbers.py` | 31 passed |

- Red control: thirteen mutants, each with one guard removed, each made a test fail.
- `ruff check` passed for the package, and `mypy` passed for the changed modules.
- Test gate: targeted, full suite left to the pull request pipeline. The first pipeline run had one failure, the missing contents list. Every other job passed.

**Limits**
- The clear of saved blocks works in one process only, like the clear after an erase.
- A leave that an older version ran left no mark, so the automatic join can still undo that one.
- No test runs an older version against a database with leave marks.

**Counters**
- Revision cycles: 1
- Reflection rows written: 1
