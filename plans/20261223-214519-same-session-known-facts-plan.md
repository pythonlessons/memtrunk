# Plan: prompts show facts of the same session only

**Issue:** https://github.com/pythonlessons/memtrunk/issues/110
**Refs:** #93
**Branch:** fix/same-session-known-facts
**Worktree:** a task worktree
**Autonomy:** L3. The owner approved the plan with the sweep change and with the conditions below.
**Risk:** HIGH, because the change writes to the erase path.
**Test gate:** targeted. CI runs the full suite and the PostgreSQL tests.

## Objective

The prompts of the digest, the report facts and the turn facts show only stored facts of the same session. An erase of one session keeps each fact that another session states itself, and it keeps no wording of the erased session.

## What the code does today

- A fold of a restated claim adds its source to the stored fact. The wording of the restated claim is lost.
- So the stored fact always has the wording of its first session, and no row holds the wording of the second one.
- An erase of either session then refuses, because the fact has a source outside the erased session.
- The duplicate sweep merges the sources of the rows that it folds. This gives the same conflict.

So a shared fact cannot take the wording of a remaining source later. The fold must store that wording.

## The rule

1. **One fact, one wording, one session.** A fold never adds the source of another session to a stored fact.
2. **A restatement keeps its own row.** When a session restates a fact of another session, the claim becomes a closed row with its own wording and its own source. The row has `isLatest` false, `supersededBy` set to the stored fact, and the new `tier` value `restated`. The stored fact still gets more confidence and importance.
3. **A restatement in the same session folds as today.** It adds its source and stores no row. A second restatement of one fact in one other session folds into the closed row of that session. So each fact has at most one closed row for each other session.
4. **An erase hands the fact over.** When an erase removes a fact that has restatements of other sessions, the oldest restatement takes its place. It gets `isLatest`, `supersededBy` and `tvalidEnd` of the removed fact, and the tier of its role. The other restatements then point to it.
5. **An erase of the restating session** removes only its closed row. The stored fact stays as it is.
6. **A source that is missing, or that has no session, counts as another session.**

A repeated text from a prompt cannot become a restatement, because no prompt shows a fact of another session. The adjudicator still sees stored facts of other sessions, but it returns only a verdict and never text for a row.

The rule needs no migration, because `tier` is a free text column. It deletes nothing that the user did not ask to erase.

### Cases

| Case | After an erase of session 1 | After an erase of session 2 |
|---|---|---|
| Session 1 states a fact, session 2 restates it | The wording of session 2 is the latest fact | The fact of session 1 stays |
| Only session 1 states it | The fact is gone | No change |
| Session 2 corrects a fact of session 1 | The correction stays | The old fact stays closed, as today |
| Session 2 restates a fact, then session 3 corrects it | The wording of session 2 stays closed behind the correction | The fact of session 1 stays closed |
| A fact with sources of two sessions from before this change | Refuses, as today | Refuses, as today |

### Why a new tier value

The searches of a recall read rows before they drop the closed ones. A closed near copy in the tier `semantic` would take a candidate place from another memory. A list of known tiers filters each search, so a row with `restated` is in no search, no duplicate check, no sweep and no decay.

### Accepted limits

- Rows that exist today do not change. A fact that already has sources of two sessions still refuses.
- A graph relation with sources of two sessions still refuses, as today. A new issue covers it.
- An assistant can repeat a recalled memory in its own answer. The answer is a turn of its session, so it counts as a statement of that session.
- The confidence and the importance that a restatement added stay after an erase of its session. They are numbers and hold no text.
- An erase does not undo a correction. This is the behavior of today.

## Conditions of the owner

1. **Other delete paths.** Each path that removes or hides a fact is checked: project delete, null-project delete, `delete_expired_in_scope`, `delete_subagent_hidden_rows`, the user purge and the principal delete. No path leaves a restatement that nobody can reach or erase. Each changed path has a test, and the report says why the others are safe.
2. **The handover respects a correction.** Session 2 restates a fact, session 3 corrects it, then session 1 is erased. The restatement stays closed. SQLite and PostgreSQL each have a test. This also holds when the erase removes the correction in the same call, because an erase does not undo a correction.
3. **The handover respects the scope.** A restatement keeps its own user and project. A fact can have restatements in other projects, because the duplicate check also reads rows with no project. So the oldest restatement of each project takes over in its own project only.
4. **Search data of the promoted row.** The report names the source of the vector, the chunk, concept, entity and lexical data. A test finds the promoted row through each search.
5. **Growth.** A synthetic set with 200 sessions measures the extra rows. Lists and counts hide the tier `restated`, unless the caller asks for that tier. An export keeps the rows.
6. **Shared graph relations.** A separate issue covers them.

### Details that follow from the conditions

- The unit of a session is the user, the project and the session id, because an erase is exact to the project. The same session id in another project counts as another session, also for the known facts of a prompt.
- When a removed row is itself a restatement, its restatements take over its target and stay restatements. A fold and a sweep that overlap can create such a chain.
- The term statistics of the SQLite full-text search leave out restatements. Many copies of one fact would otherwise make its words look common.

## Settings

`memoryKnownFactsEnabled`, `memoryKnownFactsK` and `memoryKnownFactsMaxChars` stay, with the same defaults and bounds. They now control the facts of the same session. The first digest of a session has no such facts, so it has no block and needs no embedding for the lookup.

`consolidationLookahead` keeps its behavior. The block no longer depends on other sessions, so a later change could allow the lookahead with known facts on. A new issue covers it.

## A correction across sessions

The duplicate check still finds the old fact and closes it, because the check compares each new claim with the facts of all sessions. A test proves the path from "the port is 4000" in session 1 to "the port is now 5000" in session 2.

The loss: the model no longer sees the old claim of the other session, so it cannot name that claim in the new fact. The correction then depends on the duplicate check alone. Both facts stay latest in these cases:

- The check is off, or no summarizer can serve it.
- The vectors are too far apart.
- The verdict is below the confidence bar.

## Phases

### Phase 1: restatements and the erase

- **Risk:** HIGH
- **Files-touched:** `memory/memtrunk_memory/repositories/restatement.py` (new), `ingestion/consolidation.py` (3075 lines, the fold only), `repositories/session_erasure.py` (489), `repositories/session_memory.py` (3295, the two project deletes and the chunk backfill filter only), `ingestion/agent_report_facts.py`, `ingestion/subagent_turn_facts.py`, `shared/models.py` (one constant), `repositories/stats.py`, `hooks_cli.py` (one count), `memory/tests/test_restated_facts.py` (new), `memory/tests/test_restated_facts_pg.py` (new), `memory/tests/test_memory_dedup_adjudicator.py`
- **Parallel-safe:** no
- **Leaves system working:** YES
- **Acceptance criteria:**
  - Each row of the case table has a test for both erase orders. Each test also checks that no text of the erased session stays in any table.
  - Three sessions state one fact. After the erase of session 1, one restatement is latest and the other one points to it.
  - An erase that commits during the adjudicator call leaves no closed row without a target. PostgreSQL and SQLite each have a test. The writer repeats the target check under its lock, after `require_sources`.
  - A project delete and a delete of the rows with no project hand facts over too.
  - A restatement is in no lexical, dense, concept or chunk search.
  - A handed-over fact starts its decay clock at the erase, and it has its concept rows.
  - Each guard has one mutant that makes a test fail.

### Phase 2: the duplicate sweep

- **Risk:** MEDIUM
- **Files-touched:** `memory/memtrunk_memory/ingestion/dedup_sweep.py` (933), `memory/tests/test_memory_dedup_sweep_cursor.py` and the other sweep tests that read the merged sources
- **Parallel-safe:** no, it needs `restatement.py`
- **Leaves system working:** YES
- **Acceptance criteria:**
  - A survivor keeps its own sources. A loser becomes a restatement of the survivor, and so do the restatements of the loser.
  - After a sweep, an erase of either session succeeds. Before the change the same test refuses.

### Phase 3: known facts of the same session

- **Risk:** MEDIUM
- **Files-touched:** `ingestion/consolidation.py`, `ingestion/agent_report_facts.py`, `ingestion/subagent_turn_facts.py`, `repositories/session_memory.py` (`top_known_facts`), `repositories/dense_query.py`, `repositories/erase_guard.py`, `memory/tests/test_same_session_known_facts.py` (new), `memory/tests/test_erase_of_a_shown_fact.py`, `memory/tests/erase_race_support.py`
- **Parallel-safe:** no
- **Leaves system working:** YES
- **Acceptance criteria:**
  - For each of the three writers, a fact of another session is not in the prompt, and a fact of the same session is.
  - A fact with sources of two sessions, or with a missing source, is not in the prompt.
  - A test proves the correction across sessions with a scripted verdict. A second test shows the loss with the duplicate check off.
  - The erase check of the shown facts still works.

### Phase 4: documents

- **Risk:** LOW
- **Files-touched:** `CHANGELOG.md`, `memory/README.md`, `memory/.env.example`, `docs/how-it-works.md`, `docs/upgrading.md`, comments in `shared/settings.py` and `shared/knob_registry.py`
- **Parallel-safe:** no
- **Leaves system working:** YES
- **Acceptance criteria:** the documents state the rule, the meaning of the settings, the accepted limits, and that existing rows do not change.

An independent reviewer then reads the whole diff. The offline smoke runs of both benchmarks run before and after the change, and the report says if the output changes. No paid run.

## What a host program notices

- `sourceIds` of a fact no longer lists sources of other sessions for new folds and new sweeps.
- An export can hold closed rows with the tier `restated`. A memory list shows them only on request, and no count includes them.
- An erase of a session can make a closed row of another session the latest fact.
- Fewer erases refuse.

## Options that this plan does not take

- **Remove the erased sources from the shared fact and keep its wording.** The wording can come from the erased session only.
- **Remove the shared fact.** This deletes what the other session states.
- **Digest the other session again.** Retention can have removed its turns, and a call costs money.
- **Store the wordings in a new column.** This needs a migration and gives the same result.

## Phase outcomes

- **Phases 1 and 2:** implemented in `8e2e8c0`, `88e37d4`, `558f3ff`, `ba74787` and `eb46ced`. The deep review runs on this state.
  - A fact that a person stored directly can have entity mentions. They go with the fact. A promoted claim of a digest has none, like each other fact of a digest.
  - Accepted limit: the two mining stages for old digests can still store a fact with sources of several sessions. They read only digests from before the current writer.
  - Growth, with 200 sessions that state the same 20 facts on SQLite: 3980 more rows and 9 MB more.
- **First deep review:** NEEDS_REVISION with six MAJOR findings. The fixes are in `c046192`, `8792ac1` and `699a7e6`.
  - The handover now reads and writes in bulk. Before, its time grew with the square of the number of facts.
  - When the target of a fold or of a correction is gone, the writer stores nothing. A discarded digest runs again. This replaces the promotion that phase 1 had for this race.
  - A fold and a sweep use one lock order. The chunk search, the counts and the session inventory leave restatements out.
  - Accepted limit: on PostgreSQL, an erase of a session with 4900 restated facts takes about 50 seconds, because each promoted row enters the vector indexes again. A new issue covers it.
- **Phases 3 and 4:** implemented in `3bfe60b`, `8146534`, `607f47d` and `6f2522d`. A prompt chooses from the newest 500 facts of its session.
- **Final review of the whole change:** NEEDS_REVISION with two findings, then APPROVED at `ecaf7d0`.
  - The lookup of the session facts took up to 13 seconds on PostgreSQL for a large user with a long session. It now compares integers and takes about 0.1 seconds.
  - The deadlock test now covers the write order of a fold too.
  - A session erase can end with a PostgreSQL deadlock while several writers fold facts. Issue 134 covers it.
