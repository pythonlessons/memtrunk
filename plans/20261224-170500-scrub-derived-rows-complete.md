# Completion report: more secret forms stay out of derived memories

**Plan:** `20261224-121500-scrub-derived-rows-plan.md`
**Branch:** fix/scrub-derived-rows. It was stacked on `fix/calls-outside-transactions`, which is now part of `develop`.

Test gate: targeted (the files below), full suite left to the CI of the pull request. CI had no result when this report was written.

## Result

- Every derived row passes `scrub_for_storage` before the quality gate, the embedding, the duplicate check and the insert. This covers digests, roll-ups, facts, decisions, procedures, the two stages that mine old digests, agent reports, report facts, turn facts, graph names and types, and concepts.
- Stored text that goes into a prompt again passes the same scrub: known facts, earlier digests, mined digests and the candidates of the duplicate check.
- The scrub now also hides temporary AWS key ids (`ASIA`), quoted values, short values and long hex values of a secret key name. It knows three more key names: `PASSWD`, `PRIVATE_KEY` and `ACCESS_KEY`.
- A short value after `:` without quotes is now hidden too, as in `password: <value>` in YAML or prose.
- A value longer than 256 characters is hidden to its end. A value ends before the name of the next assignment.
- The scrub keeps an encoded JSON text valid when a hidden value ends before a backslash.
- The two mining stages scrub the whole model reply before they split it into lines.
- The turn facts stage scrubs a bounded start of a long turn.
- A claim or a graph name that is only a redaction is dropped.
- There is no new setting and no migration.

## Decisions

- **Quoted values** are hidden, in `KEY="value"`, in single quotes, in backticks and in the JSON form `"key": "value"`. The key name and the quotes stay.
- **Short values** are hidden from 8 characters, after `=` or inside quotes, when they look random. A value looks random when it has an upper-case letter, a lower-case letter and a digit, or a letter, a digit and a strong symbol.
- **Short values after `:`** are hidden from 8 to 15 characters. Such a value looks random and holds at least 2 digits. The placeholder, path, bracket and call rules hold as for `=`. The rule also covers `X-API-Key`.
- **A name such as `Base64Url` stays after `:`.** It has 2 digits, so the digit rule alone would hide it. A name with one run of digits between words is exempt.
- **From 16 characters after `:`** the older gates apply. No rule changed there.
- **XML entities** are listed as a form that stays visible. An unescape would change the stored text, so the parser does not do it.
- **These stay visible:** values under 8 characters, values of letters only, placeholders such as `${NAME}`, and file paths. `docs/how-it-works.md` and the docstring of `scrub_secret_shapes` hold the full list.
- `PWD` is not a secret key name, because a shell uses it for the working directory.

## What a user can notice

- A memory that held such a secret now shows `***redacted***` in its place.
- Some normal text is hidden too. Examples are `api_key=base64Encode`, `TOKEN=v2build;`, `next_token=page2&limit=100`, `token: Req12345` and `token: v1.2.3+b12`.
- Direct ingest and the stored recall query use the same patterns, so they hide the new forms too.
- Rows that are already stored do not change.

## Evidence

- The two writer test files send each secret form through the real entry point of each writer and read every column of every table. 31 of the first 32 writer tests fail on the code from before. The other one checks normal text.
- After the review fixes: the scrub, writer, direct ingest and hygiene files (10 files) had 3852 passed and 21 skipped, exit 0.
- The run time files and their neighbors (4 files) had 508 passed, exit 0.
- 8 more files that call the changed stages had 408 passed, exit 0. This run came before the last one-line change for quoted values.
- Before the review, 78 files that import a changed module had 6281 passed and 21 skipped.
- 60 mutants made a test fail. 43 are from the first round and 17 are from the review fixes.
- The run time grows in a straight line. Four times the text takes about 4 times the time.
- A 1 MB turn costs 21 ms in the bounded scrub. The scrub of the full turn costs 310 ms on the same Mac.
- A fuzz run of 60,000 texts gives no invalid JSON. The previous head gave 1,074. A second pass changes 14 texts, and it changed 17 before.
- In the same run, 2 texts hide less than at the previous head. Both are random strings with one key name inside the value of another.
- `gitleaks` finds nothing with the rules of the repository. `ruff check` and `mypy` pass.

Left to CI: the full suite and all PostgreSQL tests. The change writes no new statement.

## Changed functions

Compared with `origin/develop`, in `repositories/`, `shared/` and `ingestion/summarizer_resolution.py`. `summarizer_resolution.py` did not change.

| Function | Change |
|---|---|
| `repositories.graph.upsert_entities` | Same signature. It skips a name that is only a redaction, so the returned dict has no entry for it. |
| `shared.text_scrub.scrub_secret_shapes` | Same signature. It hides more forms and keeps file paths. |
| `shared.text_scrub.scrub_for_storage` | Same signature. Its output changes with `scrub_secret_shapes`. |
| `shared.text_scrub.scrub_derived_text` | New. `(text: str) -> str`. It trims, and returns `""` for a bare redaction. |
| `shared.text_scrub.is_only_redaction` | New. `(text: str) -> bool`. |
| `shared.text_scrub._redact_shape_match` | Private. It returned `str` and now returns `tuple[str, int]`. |
| `shared.text_scrub._scan_shapes` | Private. Same signature, new body. |

New private helpers in `shared.text_scrub`: `_has_upper_lower_digit`, `_has_letter_and_digit`, `_looks_random`, `_looks_random_after_colon`, `_alnum_secret_length`, `_is_file_path`, `_short_value_length`, `_header_secret_length`, `_unquoted_secret_length`, `_is_quoted_secret`, `_secret_length` and `_before_next_key`. `scrub_secrets_text` did not change.

## Known limits

- The digest and the agent report send captured turns to the model as they are. A model can repeat a secret without its key name, and no pattern finds that.
- Enrichment and the document sync apply no scrub. They store the text that a host passes.
- Old rows keep their text, also in recall. A second scrub of old rows is not part of this change.
- A password that starts like a file path stays visible.
- After `:`, a value with fewer than 2 digits stays visible. So does a password shaped like a name, such as `Abc12Def`.
- After `:`, a value of 16 or more characters with a lower-case key and no upper-case letter stays visible. A value of 15 characters of the same kind is hidden.
- Quotes written as XML entities stay visible.
- A `KEY=value` that follows an AWS key id with no separator needs a second pass. A fix was not simple.
- A key block with no footer can still break an encoded JSON text. Direct ingest scrubs decoded strings, so it is not affected.
- `consolidation.py` grew by 14 lines.

Revision cycles: 1

Reflection rows written: 1

## Follow-ups

| Title | Type | Risk | Evidence | Issue |
|---|---|---|---|---|
| Scrub captured turns before a digest or report prompt | bug | MEDIUM | `memory/memtrunk_memory/ingestion/summarizer.py` (`_render_turn`) | not filed: no issue writes from this session |
| Enrichment and document sync apply no scrub | decision | MEDIUM | `memory/memtrunk_memory/ingestion/enrichment.py` | not filed: no issue writes from this session |
| Old derived rows keep secrets | decision | MEDIUM | `memory/memtrunk_memory/shared/text_scrub.py` | not filed: no issue writes from this session |
| The release needs an entry in `WRITE_PATH_EPOCHS` | owner-action | LOW | `memtrunk_benchmarks/_qa_catalog.py` | not filed: no issue writes from this session |

About old rows: a DUPLICATE verdict can strengthen an old row that holds a secret. The new claim is scrubbed, but the fold raises the confidence and the importance of the old row (`memory/memtrunk_memory/ingestion/ingest_apply.py`, `_fold_into_match`).
