# Entities and relations after a delete

**Issues:** #88, #90, #92, #91, #89
**Branch:** fix/entity-cleanup
**Autonomy:** L3 (the owner approved the run)
**Risk:** HIGH, because each delete path changes and a command deletes stored rows

## Goal

No delete path leaves the name of an entity that only deleted memories stated. A delete and an
entity writer of the same time both succeed.

## Phase 1: the delete paths, the lock and the command

- **Risk:** HIGH
- **Parallel-safe:** no
- **Leaves system working:** YES
- **Files-touched:**
  - `memory/memtrunk_memory/repositories/graph.py` (about 380 lines)
  - `memory/memtrunk_memory/repositories/session_memory.py` (3254 lines, must not grow)
  - `memory/memtrunk_memory/repositories/session_erasure.py`
  - `memory/memtrunk_memory/repositories/entity_cleanup.py` (new, the command)
  - `memory/memtrunk_memory/__main__.py` (the subcommand)
  - `memory/memtrunk_memory/ingestion/enrichment.py` (the mention pass only)
  - tests in `memory/tests/`, `memory/README.md`, `docs/`, `CHANGELOG.md`

### Rules

1. **Relations (#88).** Each path that deletes memory rows takes the deleted ids out of the
   relations, with the rule of the session erase. A relation with no remaining source goes.
2. **Kept entity (#90).** `firstSeenTs` and `lastSeenTs` become the earliest and the latest `ts` of
   the memories that still mention the entity. The name and the type stay, and the README states
   that limit.
3. **Tests (#92).** Retention and then a session erase with graph rows. Touched entities across the
   chunks of the hidden row delete.
4. **Command (#91).** One command counts the unused entity rows and the relations with no remaining
   source. A dry run is the default. Only an explicit option deletes.
5. **Lock (#89).** The graph lock covers one user, not all users. A wait for it has a limit of its
   own, longer than the default statement timeout. The mention pass of the enrichment writes in
   short transactions of one user, and it tries a failed one again a limited number of times.

### Acceptance criteria

- Each delete path removes the relations and the unused entities, on SQLite and on PostgreSQL.
- A large enrichment batch and a delete of the same user at the same time both succeed on PostgreSQL.
- A long transaction of one user does not make a delete of another user wait.
- The command deletes nothing without the option, and it never touches a used row.
- Each guard has a test that fails without it.

## Risks and follow-ups

- No migration.
- A process of the old version and one of the new version use different lock keys. Run one version.
