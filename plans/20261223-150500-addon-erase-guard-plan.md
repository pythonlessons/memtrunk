**Issue:** https://github.com/pythonlessons/memtrunk/issues/94
**Also:** https://github.com/pythonlessons/memtrunk/issues/93 (the race only, the rest is https://github.com/pythonlessons/memtrunk/issues/110)

## Plan: Name the erase guard in the extension contract, and check the known facts of a prompt

An add-on hook can wait for a model call and then write in its own transaction. An erase can commit in between. The guard in `repositories/erase_guard.py` closes this gap for the core. The extension contract does not name it, so an add-on author cannot know about it.

**Branch:** docs/addon-erase-guard

**Phases: 2**

1. **Phase 1: contract text and its proof**
    - **Risk:** LOW. Documentation and tests. No runtime change.
    - **Files-touched:**
      - `memory/memtrunk_memory/shared/extensions.py` (391 lines, docstrings and comments only)
      - `memory/tests/test_extension_erase_contract.py` (new)
      - `CHANGELOG.md`
    - **Parallel-safe:** yes
    - **Leaves system working:** YES
    - **Acceptance criteria:**
      - The contract tells an add-on to check its sources with `erase_guard.require_sources` or `surviving` in its write transaction, after its last slow call.
      - The contract names the two hooks that need it, the row fields that the check compares, the owner of a shared row, and what to do when a source is gone.
      - A test runs one `after_digest` hook and one `inblock_dropped` hook that follow the contract. An erase commits during their model call. Nothing of the erased text stays.
      - The same hook without the guard stores the erased text, so the test proves the need for the guard.
      - CHECK: `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest -p no:cacheprovider -q tests/test_extension_erase_contract.py` in `memory/`. EXPECT: exit 0.
      - CHECK: `ruff check --config pyproject.toml memtrunk_memory ../memtrunk_launcher` in `memory/`. EXPECT: exit 0.

2. **Phase 2: discard derived rows when an erase removed a fact that the prompt showed**
    - **Risk:** HIGH. Privacy erase and concurrency.
    - **Design:**
      - The three prompts (digest, report facts, turn facts) show stored facts of the user. The worker now also reads the identity columns of those rows before the model call.
      - A fact whose row is already gone at that read is not shown.
      - The write transaction passes these rows to the existing check `require_sources`, next to its own sources. One missing fact discards the derived rows.
      - The rows of the facts are not recorded in `sourceIds`. So a later erase does not refuse more often and deletes nothing extra.
      - No migration.
    - **Trade-off:** A discard costs one more digest call for each erase that hits the race. A report or a subagent run allows one paid attempt, so a discard loses the facts of that run. The alternative is to keep erased text, and that is worse. A row that committed before the erase keeps the text. Issue 110 holds that decision.
    - **Files-touched:**
      - `memory/memtrunk_memory/ingestion/consolidation.py` (2987 lines, a few lines only, no move of code)
      - `memory/memtrunk_memory/ingestion/agent_report_facts.py`, `subagent_turn_facts.py` (a few lines each)
      - `memory/memtrunk_memory/repositories/erase_guard.py` (161 lines)
      - `memory/tests/test_erase_of_a_shown_fact.py` (new), the reader census, one PostgreSQL case
      - `CHANGELOG.md`
    - **Parallel-safe:** no
    - **Leaves system working:** YES
    - **Acceptance criteria:**
      - An erase of the other session, of its project or of the user during the model call leaves no erased text, for each of the three writers.
      - A discarded digest charges its calls, and its job runs again one time without the erased fact. A second tick then finds no work.
      - A digest whose shown facts all remain stores the same rows as before.
      - A fact that is reinforced, superseded or decayed during the call does not discard the digest.
      - CHECK: `MEMTRUNK_MEMORY_EXTENSIONS=off python -m pytest -p no:cacheprovider -q tests/test_erase_of_a_shown_fact.py` in `memory/`. EXPECT: exit 0.

**Phase 1 outcome**
- The contract test failed on the unchanged code. 11 tests pass now. No runtime change.

**Phase 2 outcome**
- Approved after one revision. The check now covers exactly the facts that the prompt shows, and a fact that decay retires is not gone.
- `surviving` got a stricter rule: an id that two rows name must pass for both rows.
