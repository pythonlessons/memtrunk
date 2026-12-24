# Completion report: more secret forms stay out of derived memories

**Plan:** `20261224-121500-scrub-derived-rows-plan.md`
**Branch:** fix/scrub-derived-rows. It is stacked on `fix/calls-outside-transactions`.

Test gate: targeted (the files below), full suite left to the CI of the pull request. CI had no result when this report was written.

## Result

- Every derived row passes `scrub_for_storage` before the quality gate, the embedding, the duplicate check and the insert. This covers digests, roll-ups, facts, decisions, procedures, the two stages that mine old digests, agent reports, report facts, turn facts, graph names and types, and concepts.
- Stored text that goes into a prompt again passes the same scrub: known facts, earlier digests, mined digests and the candidates of the duplicate check.
- The scrub now also hides temporary AWS key ids (`ASIA`), quoted values, short values and long hex values of a secret key name. It knows three more key names: `PASSWD`, `PRIVATE_KEY` and `ACCESS_KEY`.
- A claim or a graph name that is only a redaction is dropped.
- There is no new setting and no migration.

## Decisions

- **Quoted values** are hidden, in `KEY="value"`, in single quotes, in backticks and in the JSON form `"key": "value"`. The key name and the quotes stay.
- **Short values** are hidden from 8 characters, after `=` or inside quotes, when they look random. A value looks random when it has an upper-case letter, a lower-case letter and a digit, or a letter, a digit and a strong symbol.
- **These stay visible:** values under 8 characters, values of letters only, placeholders such as `${NAME}`, and file paths.
- `PWD` is not a secret key name, because a shell uses it for the working directory.

## What a user can notice

- A memory that held such a secret now shows `***redacted***` in its place.
- Some normal text is hidden too. Examples are `api_key=base64Encode`, `TOKEN=v2build;` and `next_token=page2&limit=100`.
- Direct ingest and the stored recall query use the same patterns, so they hide the new forms too.
- Rows that are already stored do not change.

## Evidence

- `test_derived_row_scrub.py` and `test_derived_stage_scrub.py` send each secret form through the real entry point of each writer and read every column of every table. 31 of the 32 writer tests fail on the code from before. The other one checks normal text.
- The two new files, the scrub files, the direct ingest file and three hygiene files: 4007 passed, 21 skipped.
- 78 files that import a changed module: 6281 passed, 21 skipped. These runs came before the last change of one pattern. The files of that pattern passed again after it: 419 passed.
- After the merge of the branch below and of `develop`: 543 passed in the files of both changes.
- 43 mutants made a test fail, one for each write path and each pattern.
- The run time grows in a straight line. Four times the text takes 3.9 to 4.2 times the time.
- `gitleaks` finds nothing with the rules of the repository. `ruff check` and `mypy` pass.

Left to CI: the full suite and all PostgreSQL tests. The change writes no new statement.

## Known limits

- The digest and the agent report send captured turns to the model as they are. A model can repeat a secret without its key name, and no pattern finds that.
- Enrichment and the document sync apply no scrub. They store the text that a host passes.
- Old rows keep their text, also in recall. A second scrub of old rows is not part of this change.
- A password that starts like a file path stays visible.
- `consolidation.py` grew by 14 lines.

Revision cycles: 0

Reflection rows written: 0

## Follow-ups

| Title | Type | Risk | Evidence | Issue |
|---|---|---|---|---|
| Scrub captured turns before a digest or report prompt | bug | MEDIUM | `memory/memtrunk_memory/ingestion/summarizer.py` (`_render_turn`) | not filed: no issue writes from this session |
| Enrichment and document sync apply no scrub | decision | MEDIUM | `memory/memtrunk_memory/ingestion/enrichment.py` | not filed: no issue writes from this session |
| Old derived rows keep secrets | decision | MEDIUM | `memory/memtrunk_memory/shared/text_scrub.py` | not filed: no issue writes from this session |
| The release needs an entry in `WRITE_PATH_EPOCHS` | owner-action | LOW | `memtrunk_benchmarks/_qa_catalog.py` | not filed: no issue writes from this session |
