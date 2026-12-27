## Plan: Summarizer chain version check

A summarizer chain write can name the version that it replaces. A stale write gets 409 and changes nothing. A stored endpoint key stays only when the provider and the URL of the row stay the same. Otherwise the write gets 422.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/221
**Worktree:** .claude/worktrees/summarizer-chain-version
**Branch:** fix/summarizer-chain-version

**Autonomy:** L3 (unattended policy `on`, `CLAUDE.md:25`)

**Assumptions**
- The owner comment on the issue adds acceptance criteria. This plan includes them.
- The issue risk is MEDIUM. Both phases rate at MEDIUM or lower. The change narrows when a stored key is kept. It has no schema migration and no encryption change.
- `expectedVersion` is optional. A write without it works as before, except for the new key rule.
- The key rule applies only when the row holds a stored key. A row with no key can change its URL with no key.
- An empty chain has a version too.
- The put answer does not change.

**Phases 2 phases**

1. **Phase 1: Move the summarizer wire models to their own module**
    - **Objective:** Pure move, so that `admin/wire.py` (579 lines) does not grow.
    - **Risk:** LOW
    - **Files-touched:**
      memory/memtrunk_memory/admin/wire.py
      memory/memtrunk_memory/admin/wire_summarizer.py
    - **Parallel-safe:** no, phase 2 depends on it
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - The moved models are the same text. Every old import from `admin.wire` still works.
        - The OpenAPI document does not change.
        - CHECK: the admin dispatch tests in `memory/`. EXPECT: exit 0.

2. **Phase 2: Version check and key rule**
    - **Objective:** Meet all acceptance criteria of the issue and of the owner comment.
    - **Risk:** MEDIUM
    - **Files-touched:**
      memory/memtrunk_memory/repositories/summarizer_config.py (394 lines)
      memory/memtrunk_memory/admin/summarizer.py (300 lines)
      memory/memtrunk_memory/admin/wire_summarizer.py
      memory/memtrunk_memory/_facade/summarizer.py (64 lines)
      memory/memtrunk_memory/openapi.json
      memory/tests/test_summarizer_chain_version.py
      memory/README.md
      docs/upgrading.md
      CHANGELOG.md
    - **Parallel-safe:** no, depends on phase 1
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - The list answer gives each chain a version. The version and the candidates come from one read.
        - A write with the current version works.
        - A write with an old version answers 409, and the stored chain does not change. This covers an edited row, an added row, a removed row and a new order.
        - Of two parallel writes with the same version, exactly one works.
        - A write without a version works as before.
        - An omitted key is kept only when the provider and the URL of the row stay the same. Otherwise the service answers 422 and changes nothing.
        - A test changes the URL and omits the key, and expects the refusal.
        - The README says that a client that changes the URL sends the key again.
    - **Tests to Write:** current version, old version, parallel writes, no version, empty chain, version change inside one millisecond, version change after materialise, changed URL, changed provider, same endpoint, new key with new URL, keyless row.

**Phase outcomes**
- Phase 1: APPROVED. Commit `81e5732`. `wire.py` went under 500 lines. No open issue.
- Phase 2: NEEDS_REVISION once, then APPROVED. A test for the second row and a stale description were missing. Commit `93b471d`.
- Sync: merge commit `7339fcb`. One `CHANGELOG.md` conflict, both sides kept.
- Final review: APPROVED. Small text and layout fixes followed, and the reviewer approved them.

**Risks/Followups**
- The PostgreSQL CI job does not list the new test file. The table lock that the check uses does not change.
- No test or CI step compares `memory/memtrunk_memory/openapi.json` with the wire models.

**Evidence for the Fixed entry** (from `origin/develop`)
- `git show origin/develop:memory/memtrunk_memory/repositories/summarizer_config.py`, lines 197-202: the keep branch reads `prior.keySource` only. It does not compare `provider` or `baseUrl`.
- The same file, lines 223-228: the write deletes and adds the task rows with no version compare.
