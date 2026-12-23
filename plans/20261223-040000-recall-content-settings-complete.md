# Completion report: settings for the content of the recall block

**Plan:** `20261222-213000-recall-content-settings-plan.md`
**Branch:** feat/recall-block-settings
**Risk:** HIGH. The owner merges the pull request.
**Test gate:** targeted. The full suite and the PostgreSQL tests are left to the CI of the pull request.

## Result

- Nine opt-in settings exist. With every default, the output stays the same.
- With the settings on, 19 recall blocks and the session cases equal fixed files byte for byte.
- An own-recall subagent leaves every shared ledger key when the request has a session id.
- In the live-sessions block, a scope that the caller sends only narrows the stored project switches.
- Four large files gave up code first. No large file grew.

## Decisions

- Recall of agent reports has its own setting. `memoryAgentReportedEnabled` still controls the ingest only.
- A teammate's report never shows, and the admin recall never returns reports.
- A report from before the consent start stays out. Recall uses the same start as the ingest.
- A report that the gate rejects takes no place of another row. Reports have their own searches when the setting is on.
- The same-project filter drops a session when one workspace key belongs to another project.
- Hop lines get the label of recalled conversations when the rules section ends the block.

## Evidence

- A comparison with `6b4a00f` over 300 random stores with default settings found no difference before the review fixes. A repeat over 120 stores on the reviewed code found no difference. Both covered the recall reply, hops, `memory_recall` and live sessions.
- The last targeted runs gave 3581 passed and 17 skipped in 25 files, and 209 passed in 7 files. Both ended with exit 0.
- `ruff` and `mypy` pass.
- Each guard has a mutant that makes a test fail.
- Three reviews covered the parts and the whole change. The fixes for their findings are in the change.

## Known limits

- With recall of agent reports on, a recall runs up to two more searches. The cost on PostgreSQL is not measured.
- Each report search holds at most `memoryRecallCandidates` hits. Reports from before the consent start can push a newer report out.
- Chunk rows of long reports take places in the dense search, as before.
- The label of the first section, the header sentence and the marker are outside the character budget.
- An unlinked second clone with the same repository identity stays in the same-project list.

## Update after the sync with develop

- The branch holds `origin/develop` at `bb7af7a`, with a merge commit. `run_hop` takes both `agent_reports` and `sources`.
- The hop rows and block helpers are in `injection/hop_render.py`. `loop_reading` keeps each public name.
- Each row that the settings add to a saved block names its owner. Tests run each erase form against these rows. More tests cover each kind of row alone in a block.
- A saved block with an agent report is not sent while the consent or the setting is off, or when the consent has a new start. The ledger records the consent start of each report.
- A subagent does not copy a parent ledger that fails this check. It creates no ledger for the copy, so no other session loses its ledger.
- A hop with `agent_reports=True` and no `sources` object returns no agent report.
- While recall of agent reports is on, `append_hop_entry` refuses a save without `sources`.
- With default settings, one difference with `bb7af7a` is known. A subagent with its own recall gets its own ledger key when the caller sends a shared key other than the session id.
- A probe on the tree of `b9a64c0` gave the same text and the same number of SQL statements as `bb7af7a`. It ran a first turn, three later turns, a seeded subagent and a hop, with authentication on.
- `ruff` and `mypy` pass. Each new guard has a mutant that makes a test fail.
- The full suite and the PostgreSQL tests are left to the CI of the pull request.

Limits:

- The consent or the setting can go off and on again with no normal request in between. If the consent keeps its start, the block is sent again. A new recall can give the same report.
- The setting comes from a settings cache in each process. A process that gets no change notice keeps the old value until it loads its settings again.
- A program can omit `sources` at `append_hop_entry` while the setting went off after its `run_hop` call. The ledger then saves the report without a record.
