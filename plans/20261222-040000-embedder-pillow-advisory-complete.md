# Complete: one dated audit exception for pillow

**Issue:** https://github.com/pythonlessons/memtrunk/issues/71

## Change

- `embedder/audit-exceptions.json` has one entry for `CVE-2026-137940` in `pillow`, with review date 2027-01-22.
- `embedder/tests/test_audit_gate.py`: one test changed. It asserted an empty list. It now asserts the exact reviewed list.
- `CHANGELOG.md` has a Security entry.
- `audit_gate.py` and `ci.yml` did not change.

## Why

- The advisory is new and `pillow` 13.0.0 is the latest release, so no fixed release exists.
- The flaw needs `ImageMath` divide or modulo on a crafted TIFF. The embedder takes text only and never calls `ImageMath`.
- `pillow` comes from `fastembed`.

## Checks

- The gate tests pass (39 of 39).
- The new test fails for a second entry, for a later review date and for an empty list.
- The gate passes with the entry and fails without it.

## Review

- An independent review approved head `f484e631` with confidence HIGH.
- All 11 CI checks passed on that head.
- Test gate: targeted. The local run covered the gate tests. CI runs the full suite.
