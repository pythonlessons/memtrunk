# Completion report: a wider margin for the run time tests

**Branch:** test/run-time-growth-margin (the PR of this branch holds the CI result and the review verdict)

## Result

- `memory/tests/test_text_scan_run_time.py` compares the CPU time of each text scan at two input sizes.
- Two cases use a long reply. Their large input leaves the CPU cache, so a linear scan cost 13 to 15 times more for 8 times the input. The limit of 24 left a small margin, and a busy host used it up.
- The large input is now 16 times the small one, and the limit is 80. A linear scan costs up to about 36 times more, and a quadratic scan about 250 times.
- The large input gets up to 5 samples in place of 3. The first sample at or under the limit ends the case, as before.

## Checks

- On the scan code before "perf(memory): scan long text in linear time", the old test and the new limits fail the same 13 of 14 cases. The other case was already linear there. Two of the 13 can also stop at the 120 s limit of a test.
- The run time cases passed 20 of 20 runs on a busy host. That run used the same sizes and the same limit, plus an early stop that the review removed.
- The final file: 89 passed.
- Test gate: targeted, full suite left to the PR pipeline.
- Review: NEEDS_REVISION once, because an early stop after one slow sample could fail correct code. The stop is gone.

Revision cycles: 1
Reflection rows written: 0
