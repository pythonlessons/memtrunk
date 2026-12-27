## Plan: Load-safe and clock-safe memory tests

This plan makes some memory tests stop failing because of a busy machine or the clock. It changes tests only. It resolves four issues in one branch and one pull request.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/206
**Batch:** https://github.com/pythonlessons/memtrunk/issues/237, https://github.com/pythonlessons/memtrunk/issues/200, https://github.com/pythonlessons/memtrunk/issues/240, https://github.com/pythonlessons/memtrunk/issues/206
**Worktree:** `.claude/worktrees/load-safe-tests`
**Branch:** test/load-safe-tests

**Autonomy:** L3 (unattended policy on, CLAUDE.md:20)

**Batch risk and autonomy:** LOW, guarded (the label of issue 240).

**Discovery results**
- Issue 206: six wall clock checks in three files. The code under test is synchronous CPU work.
- Issue 240: a full garbage collection can fall inside one timed window. Its CPU time counts on the test thread. A forced reproduction passed the 0.1 s limit. The CI event itself is inferred.
- Issue 237: many hang guard waits in the benchmark tests are 10 to 60 s. One 3 s wait is part of the behaviour under test.
- Issue 200: no test fails only because a fixed date got old. Several tests can fail when midnight UTC or a 5 minute boundary falls between two clock reads, or on a stall of a few seconds. A draft repair exists in a scratch folder.

**Phases 2**

1. **Phase 1: Run time bounds and hang guard waits (issues 206, 240, 237)**
    - **Objective:** Run time checks use CPU time with the collector off. Hang guard waits are long enough for a loaded machine.
    - **Risk:** LOW
    - **Files-touched:**
        - `memory/tests/_cpu_ratio.py` (155 lines)
        - `memory/tests/test_agent_report_facts.py` (442 lines)
        - `memory/tests/test_home_paths.py` (250 lines)
        - `memory/tests/test_summarizer_xml_blocks.py` (35 lines)
        - `memory/tests/test_subagent_turn_facts.py` (1071 lines, must not grow)
        - `memory/tests/test_locomo_benchmark_hardening.py` (434 lines)
        - `memory/tests/test_locomo_benchmark_interrupt.py` (185 lines)
        - `memory/tests/test_public_qa_runner.py` (2200 lines, must not grow)
        - `memory/tests/test_public_qa_shards.py` (1993 lines, must not grow)
        - other benchmark test modules of the list in `memory/tests/conftest.py`, and their support modules, only where a hang guard wait is under 120 s
    - **Parallel-safe:** no (phase 2 edits one of the same files)
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - Issue 206: "Each run time check of these tests uses CPU time or a ratio, or states why a wall clock is correct."
        - Issue 240: "The cause of the slow run is known, and the test no longer fails on an unchanged tree."
        - Issue 237: "The waits that guard only against a hang are long enough for a loaded machine, or the issue is closed as wontfix with a reason."
        - Every hang guard wait of the benchmark tests is 120 s or more, or the report names why not.
    - **Tests to Write:** none new. Each changed check gets a red control on a scratch copy.
    - **Steps:**
        1. Add one public CPU time helper with the collector off to `_cpu_ratio.py`.
        2. Use it for the checks of the three files of issue 206 and for the window helper of issue 240.
        3. Raise the hang guard waits and polling deadlines. Leave behaviour waits and product deadlines.
        4. Run the targeted tests and the red controls.

2. **Phase 2: Clock boundary faults (issue 200)**
    - **Objective:** No suspect test depends on where a clock boundary falls, or on a margin of a few seconds.
    - **Risk:** LOW
    - **Files-touched:**
        - `memory/tests/conftest.py` (457 lines, ends at 500 or fewer)
        - `memory/tests/test_consolidation_lookahead.py` (767 lines, must not grow)
        - `memory/tests/test_lookahead_early_call.py` (655 lines, must not grow)
        - `memory/tests/test_lookahead_known_facts.py` (547 lines, must not grow)
        - `memory/tests/test_digest_summarizer_tail.py`
        - `memory/tests/test_failed_digest_spend.py`
        - `memory/tests/test_fallback_summarizer.py`
        - `memory/tests/test_hook_project_fold.py`
        - `memory/tests/test_local_service_launcher.py`
        - `memory/tests/test_mcp_and_hooks.py`
        - `memory/tests/test_memory_dedup_adjudicator.py`
        - `memory/tests/test_memory_dedup_sweep_cursor.py`
        - `memory/tests/test_memory_dedup_sweep_report_reads.py`
        - `memory/tests/test_memory_enrichment_lane_lookback.py`
        - `memory/tests/test_memory_outcome_instrument_v2.py`
        - `memory/tests/test_memory_recall_stat.py`
        - `memory/tests/test_recall_leg_bounds.py`
        - `memory/tests/test_subagent_turn_facts.py`
        - a new support module in `memory/tests`, if a size limit needs it
    - **Parallel-safe:** no (depends on phase 1)
    - **Leaves system working:** YES
    - **Acceptance criteria:**
        - "A list of each suspect test, with the reason why it is safe or how it was repaired."
        - "The repaired and the suspect tests pass with the clock at 12:30 UTC, at 14:01 UTC, at 23:59 UTC and on 2030-06-01."
    - **Tests to Write:** none new. Each repaired case gets a forced clock move that fails before and passes after.
    - **Steps:**
        1. Apply the draft repair and review each change.
        2. Run the forced clock moves before and after.
        3. Run the suspect tests at the four clock points with `TZ=UTC`.
        4. Try a second clock method for the tests that the first method cannot move.

**Risks/Followups**
- `assistant_text_turns` runs on the event loop and can block it for seconds on large input (`memory/memtrunk_memory/ingestion/subagent_turn_facts.py:529`). Product code is out of scope. File it.
- Two hostile input checks send more than the length limit, so they time only the refusal path (`memory/tests/test_agent_report_facts.py:386`).

## Phase outcomes

- **Phase 1:** APPROVED. CPU time helper, run time checks and hang guard waits. Small review findings went into phase 2.
- **Phase 2:** APPROVED after one revision. The first review found daily cap tests that the audit missed. A forced day change between two product reads found one more.
- **Sync:** `develop` moved during the run. Its new tests got the same clock check and repair.
- **Final review:** APPROVED after one revision. The new fixture broke the setup of the PostgreSQL CI job, which does not install the root package.
- **Differs from the plan:** a list in `memory/tests/pinned_day_support.py` registers the pinned tests, so most planned files need no edit.
