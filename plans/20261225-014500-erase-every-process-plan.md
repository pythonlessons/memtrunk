# Plan: an erase reaches the saved recall blocks of every process

**Issues:** https://github.com/pythonlessons/memtrunk/issues/136 and https://github.com/pythonlessons/memtrunk/issues/143
**Autonomy:** L3 (approved by the owner)
**Risk:** MEDIUM
**Branch:** `fix/erase-every-process`

## Decision for 136: a mark in the database, not a message

A message between processes can get lost, and it arrives late. So the erase writes a mark in its own transaction, and each process reads the marks before it sends a saved block.

- **Write.** The transaction of an erase also stores a new random mark for each erased user. The mark and the erase commit together, or neither does. Each commit inside an erase writes the mark, so an erase in several steps is covered.
- **Place.** The marks are rows of the settings table with their own key prefix. There are at most 64 rows. A key holds a number from 0 to 63 that comes from a hash of the user id, so a mark names no user. This needs no migration.
- **Read.** A request that uses saved blocks reads the marks one time, before its first read of memory rows. The saved block keeps the marks of that read.
- **Compare.** Before a saved block goes out again, the marks of its owners must be the same. Else the process drops the block, and the request runs a new recall. A block with unknown owners compares all marks.
- **Failure.** A failed read sends and saves no block.
- **Where.** PostgreSQL only. With SQLite one process serves recall, and the present clear is enough.

Two users can share one number. An erase of one then also drops the saved blocks of the other. This costs one new recall and loses nothing.

## Phase 1: the marks (136)

- **Risk:** MEDIUM
- **Files-touched:** a new `memory/memtrunk_memory/injection/erase_marks.py`, `memory/memtrunk_memory/injection/ledger_erase.py`, `ledger.py`, `recall_injection.py` (must not grow), `loop_reading.py`, `memory/README.md`, `CHANGELOG.md`, tests
- **Parallel-safe:** no
- **Leaves system working:** YES
- **Acceptance criteria:**
  - After an erase in one process, no other process on the same PostgreSQL database sends a saved block with the erased rows. This holds for the main request, a side request, the copy of a parent block to a subagent and a block that a hop saved.
  - It holds for each erase of the README list, also for an erase in an admin script and for a function that takes the session of the host.
  - A crash after the commit of the erase, or a lost connection, cannot leave such a block in use.
  - A recall that reads its rows before the erase commits, and saves its block after it, sends that block one time at most.
  - An erase that rolls back writes no mark.
  - Two erases at the same time do not block each other for ever.
  - SQLite runs the same database statements as before.
  - Each guard has a mutant that makes a test fail.

## Phase 2: a home folder path in a shared note (143)

- **Risk:** LOW
- **Files-touched:** a new `memory/memtrunk_memory/shared/home_paths.py`, `memory/memtrunk_memory/retrieval/shared_rows.py`, `memory/README.md`, `CHANGELOG.md`, tests
- **Parallel-safe:** yes
- **Leaves system working:** YES
- **Acceptance criteria:**
  - In a shared note, a path below `/home/<name>`, `/Users/<name>` or `C:\Users\<name>` starts with `~` in the item, the block, a hop and the hook output.
  - A note of the caller and the stored text of each note do not change.
  - Other text and other paths of a shared note do not change.
  - The pattern is linear, and a test covers a long note.
