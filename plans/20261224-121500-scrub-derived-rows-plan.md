## Plan: Hide more secret forms in derived memories

Digests, facts, decisions, procedures, roll-ups and graph names use a scrub that knows credential prefixes only. This change makes them use the storage scrub. It also teaches that scrub three more forms: temporary AWS access keys, quoted values and short values.

**Branch:** fix/scrub-derived-rows
**Autonomy:** L3 (the owner granted it before the start)
**Test gate:** targeted

**Phases: 2**

1. **Phase 1: the forms that the scrub knows**
    - **Objective:** `scrub_for_storage` hides `ASIA` keys, quoted values and short values of a secret key name.
    - **Risk:** MEDIUM
    - **Files-touched:** `memory/memtrunk_memory/shared/text_scrub.py` (208 lines), `memory/tests/test_text_scrub_shapes.py`
    - **Parallel-safe:** yes
    - **Leaves system working:** YES
    - **Acceptance criteria:** The table of forms below holds. The run time stays linear.
2. **Phase 2: the rows that use it**
    - **Objective:** Each write path of a derived row uses `scrub_for_storage` before the embedding, the duplicate check, the prompt and the insert.
    - **Risk:** HIGH. It decides which personal text is stored.
    - **Files-touched:** the files under `memory/memtrunk_memory/ingestion/` that write derived rows, their tests, `CHANGELOG.md`, `docs/`
    - **Parallel-safe:** no. It depends on phase 1 and on the branch `fix/calls-outside-transactions`
    - **Leaves system working:** YES
    - **Acceptance criteria:** A secret of each form in a model reply reaches no column of any table, for each writer. Normal text does not change.

**Decisions**

- **Quoted values:** hidden, in `KEY="value"` and in the JSON form `"key": "value"`. The quotes and the key name stay.
- **Short values:** hidden from 8 characters when the value is quoted or follows `=`, and only when it looks random. It then has an upper-case letter, a lower-case letter and a digit, or a letter, a digit and a strong symbol.
- **Shorter than 8 characters, or only words:** not hidden. `PASSWORD=required` and `TOKEN=abc` are normal text. The docs name this gap.
