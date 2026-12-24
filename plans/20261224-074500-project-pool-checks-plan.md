# Plan: check the project pool at each use of shared memory

**Branch:** fix/project-pool-rule
**Risk:** HIGH, because project sharing decides who reads a memory.
**Test gate:** targeted. CI runs the full suite and the PostgreSQL tests.

## Objective

Memory applies one pool rule each time it sends shared memory: a new recall, a saved recall block and a hop. Project sharing is off by default.

## Rules

1. **A block with rows of another member needs a fresh check.** The check reads the pool, the principals and the project consent. It uses the same rule as a new recall.
2. **A saved block records where its shared rows come from:** the member, the pool project and the project of the row.
3. **When one record no longer holds, the whole block is dropped.** The request then runs its own recall.
4. **A check that fails to run drops the block too.** The next request runs a new recall.
5. **A block with only own rows needs no check and no extra statement.**
6. **A hop reads the pool of its request again.** The host sends the project of that pool. Without it, a hop shows only the rows of the caller. A hop can only make the list of members shorter.
7. **A join needs the organization of the caller.** The members of one project key can belong to several organizations. Each organization is its own group.
8. **A leave covers each key of the project** that the link map of the person joins.
9. **`memoryProjectSharingEnabled` is off by default.** A stored value keeps its effect.

## Phases

### Phase 1: the check

- **Risk:** HIGH
- **Files-touched:** `memory/memtrunk_memory/injection/` (`share_scope.py`, `recall_injection.py`, `ledger.py`, `ledger_erase.py`, `loop_reading.py`, a new module), tests
- **Parallel-safe:** no
- **Leaves system working:** YES
- **Acceptance criteria:**
  - Each kind of pool change has a test for each use of a block: the main request, a side request, the copy to a subagent, a hop, a new recall that is still running, and `memory_recall`.
  - Two processes on one PostgreSQL database give the same answer.
  - A session without shared rows sends the same statements as before.
  - The cost of the check is measured on PostgreSQL with pools of 20 and 200 members.
  - Each guard has a mutant that makes a test fail.

### Phase 2: the join and the default

- **Risk:** MEDIUM
- **Files-touched:** `repositories/memory_project_share.py`, `repositories/memory_ownership.py` (new), `admin/projects.py`, `admin/owned.py` (new), `_facade/projects.py`, `shared/knob_defaults_recall.py`, `shared/memory_service_wire.py`, tests, `CHANGELOG.md`, `memory/README.md`, `docs/upgrading.md`
- **Parallel-safe:** no
- **Leaves system working:** YES
- **Acceptance criteria:**
  - Two organizations with one project key each share inside their own group only.
  - The answer to a join depends only on the caller.
  - A recall item says if it belongs to another member, and a host can ask which memory ids the caller owns.
  - A host with a stored value of the setting sees no change. The upgrade notes name the setting that keeps sharing on.

A security review reads the whole change. It approved the change after one revision.
