# Project sharing needs an organization: plan

**Autonomy:** L3
**Branch:** `fix/share-needs-org`
**Risk:** HIGH, because the change edits an access rule.

## Goal

Two people share project memory only when both belong to the same organization. A person without an organization shares with nobody.

## Rules

1. A person without an organization joins no pool, by hand or automatically. The manual join answers with an error text. A leave always works.
2. Recall adds no other person to the recall of a person without an organization, and adds that person to no other recall. A stored pool row changes nothing.
3. A manual leave lasts. The automatic join does not undo it. A manual join does.
4. Local mode with one user recalls as before.

## Design

- **One comparison.** `shared/principal.py` gets `same_organization`. It is true only for two equal organization ids that are set. The join check, the recall scope and the overview use it.
- **Stored rows of people without an organization.** The join check ignores them, so such a row does not keep an organization out of the pool. A member with no mirrored principal still refuses the join.
- **The leave mark.** A leave stores a row in `memory_project_share` for the same user. Its project key has a reserved prefix and the user id. The table, its unique index and the user purge stay as they are, and no migration is necessary.
  - An older version reads the mark as a pool of a project that does not exist. So a downgrade does not turn a leave into a membership. A flag in the `extra` column of a normal row would do that, so this plan does not use one.
  - Each membership read skips the marks.
  - A project delete keeps the mark and stores none.
- **Order of writes.** Join, leave and the automatic join of one user take a lock for that user. So an automatic join that runs at the same time as a leave cannot win against it.
- **Saved recall blocks.** When the organization of a person changes, the saved blocks that hold rows of that person clear, as they do after an erase.
- **Overview.** `projectShareMemberIds` names only members of the same organization. A caller with `can_read_all` still gets every stored member. `sharedProjects` still lists each stored row, so a person can leave.

## Phase 1: code and tests

- **Risk:** HIGH
- **Files-touched:**
  - `memory/memtrunk_memory/shared/principal.py`
  - `memory/memtrunk_memory/shared/models.py` (docstring)
  - `memory/memtrunk_memory/repositories/memory_project_share.py`
  - `memory/memtrunk_memory/injection/share_scope.py`
  - `memory/memtrunk_memory/admin/projects.py`
  - `memory/memtrunk_memory/admin/reads.py`
  - `memory/memtrunk_memory/_facade/principals.py`
  - `memory/tests/test_share_needs_organization.py` (new)
  - `memory/tests/test_project_share_pg.py` (new)
  - `memory/tests/test_ledger_erase_forms.py`
  - `memory/tests/test_memory_project_share_repo.py`
  - `.github/workflows/ci.yml` (one test file in the PostgreSQL job)
- **Parallel-safe:** no
- **Leaves system working:** YES
- **Acceptance criteria:** each rule above has a test that fails on the old code. The existing sharing tests pass.

## Phase 2: documentation

- **Risk:** LOW
- **Files-touched:** `CHANGELOG.md`, `memory/README.md`, `docs/how-it-works.md`, `docs/upgrading.md` (with a contents list, because the page passed the length limit)
- **Parallel-safe:** no, it describes phase 1
- **Leaves system working:** YES
- **Acceptance criteria:** the text names the rule, the error text, the leave mark and the clear of saved blocks.

## Out of scope

- A migration.
- The automatic join of a person with an organization, except for the lasting leave.
