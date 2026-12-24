# Completion report: an embedder test that got the model of an earlier test (issue 129)

**Issue:** https://github.com/pythonlessons/memtrunk/issues/129
**Branch:** test/embedder-late-load (the PR of this branch holds the CI result and the review verdict)

## Cause

- `test_a_cancelled_load_at_shutdown_reports_no_error` cancels a load. The cancel ends the task, but not the thread that builds the model.
- The thread can end after the fixture reset the models. It then stores its model for the next test.
- `test_a_loaded_embedder_starts_no_load` runs next. It found that model and never called its own stub: `assert 0 == 1`.

A temporary pytest plugin held that build thread for 50 ms after its release. The next test then failed with the same assertion. With the fix it passes.

## Result

- The new fixture `end_loads` waits for each load thread that the app started, and then resets the models. The shared fixture calls it after every test.
- A new test ends a cancelled load as late as possible, and checks that no model is left. Without the wait it fails.
- Test code only.

## The service itself

- The service can store a model after its shutdown began, because the load thread keeps running until the build ends.
- This has no effect on requests. The model lives in the process that is about to end, and no code of the running service resets the models.
- After `SIGINT`, or after `SIGTERM` when the service is PID 1 in a container, the process waits for that thread. Such a stop during a load can take as long as the rest of the build, up to the grace time of the container.
- In other cases `SIGTERM` ends the process and the thread at once.

## Checks

- Embedder suite: 380 passed, 5 skipped. `ruff check` and `ruff format --check` pass on the changed files.
- Test gate: targeted, full suite left to the PR pipeline.

Revision cycles: 1
Reflection rows written: 1

## Follow-ups

None.
