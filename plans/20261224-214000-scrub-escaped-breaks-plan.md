## Plan: Find a secret after an escaped line break or tab

In JSON text a line break is the two characters `\` and `n`. The letter stands directly before the text of the next line. This change lets the scrub accept such an escape as the border of a secret.

**Branch:** fix/scrub-encoded-text
**Autonomy:** L3 (the owner granted it before the start)
**Test gate:** targeted

**Phases: 1**

1. **Phase 1: the escape as a border**
    - **Objective:** Each form of the scrub gives the same result after an escaped control character as after a real one.
    - **Risk:** HIGH. The scrub decides which text is stored.
    - **Files-touched:** `memory/memtrunk_memory/shared/text_scrub.py`, a new test file, `CHANGELOG.md`, `docs/how-it-works.md`
    - **Parallel-safe:** yes
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        1. Each form is hidden after `\n`, `\t`, `\r`, `\b`, `\f`, `\uXXXX` and their doubled form.
        2. The scrub keeps a JSON text valid and stays idempotent.
        3. Normal text stays, for example `C:\new\task`, `task-force` and a regular expression with `\b`.
        4. The run time grows in a straight line.
