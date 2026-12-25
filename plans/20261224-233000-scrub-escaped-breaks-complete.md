# Completion report: the scrub reads encoded text, and finds a PGP private key block

**Plan:** `20261224-214000-scrub-escaped-breaks-plan.md`
**Branch:** fix/scrub-encoded-text

Test gate: targeted (the files below), full suite left to the CI of the pull request. CI had no result when this report was written.

## Result

- A written escape is now a border for each form that has a left border. This covers `\n`, `\t`, `\r`, `\b`, `\f`, `\v`, `\a`, `\0`, `\xHH`, `\uXXXX` and `\UHHHHHHHH`.
- A percent-encoded byte and the end of a terminal color code are borders too.
- Only the last backslash counts, so this holds for JSON inside JSON and for `repr` output.
- The scrub keeps the sequence before a secret. Only the secret goes. A `Bearer` match hides the word and its gap.
- The scrub hides a PGP private key block with its header and footer. A block with no footer is hidden when a line break or the end of the text stands behind its header. It ends before a double quote.
- A token that holds a key name, as `Bearer token=<value>`, hides the rest of that value too.
- A token of a code host also hides the text that `=` joins to it.
- A value longer than 256 characters is read to its end before the scrub looks for a next key name.
- The white space behind `Bearer` is real white space, `%20`, `%09`, `%0A`, `%0D` or a written `\f`, `\n`, `\r`, `\t` or `\v`.
- An unquoted value and an `X-API-Key` value now end at a written line break or tab, as they end at a real one.
- Written breaks that stand before an unquoted value stay.
- A token segment of a proxy URL is found when an escape stands directly behind it.
- There is no new setting and no migration.

## Decisions

- **Both sides count.** A key form behind a written escape is hidden, also in a Windows path or in a regular expression.
- **The length rule of the prefix pass does not count backslashes.** So `Bearer\nscheme` stays.
- **Each border stands behind a test of the first letter**, so that the extra borders cost little time.
- **An unquoted value keeps the text behind a break** when a line there looks like a secret. So a secret that holds a backslash and a letter stays hidden as a whole.
- **A line with a key that a pattern reads** is read on its own. An `Authorization` header without `Basic` is no such line.
- **A second `Bearer` is read** when the first one takes no token, as in `Bearer Bearer <token>`.
- **A hidden part that ends in the word `Bearer`** takes the token behind the word too.
- **A long tail stays linear.** The scrub looks 1024 characters behind the 256-character bound of an unquoted value. It hides a longer tail whole.
- **A token match leaves what a later pattern needs** at its end: a key name, a key block header, a Basic header or a URL scheme.
- **The PEM pattern is unchanged.** A PEM header with no footer takes up to 4096 characters, quotes included.

## What a user can notice

- A text in JSON form can show `***redacted***` in more places.
- A path before a written break stays visible. An example is `PRIVATE_KEY=~/k\nTOKEN=<value>`, where only the token value is hidden.
- Rows that are already stored do not change.

## Changed constants and patterns

A host application that compares these with its own copy must follow.

| Name | Change |
|---|---|
| `_TOKEN_START` | It replaces `_LEFT_BOUNDARY`. It also accepts the position behind a written sequence. `_SECRET_TEXT_PATTERN` and `_VENDOR_TOKEN_PATTERN` hold it. |
| `_BEARER_GAP` | New. It replaces `\s+` after `bearer`. |
| `_SECRET_TEXT_PATTERN`, `_VENDOR_TOKEN_PATTERN` | A test of the first letter stands before each border. |
| The scan of both token patterns | `_scan_tokens` replaces `.sub`. A match that is not hidden takes no text. |
| The hidden part of a token match | `_token_mark`, `_redact_token`, `_next_bearer` and `_value_end` set it. |
| `_KEPT_END`, `_KEPT_END_LEN`, `_SCHEME_END` | New. The ends of a hidden part that a later pattern needs. |
| The length rule of the prefix pass | `_is_long_enough` does not count backslashes. |
| `_AFTER_ESCAPE`, `_KEY_BOUNDARY` | New. The borders behind a written sequence, and the left border of a key or header name. |
| `_HEX32` and the AWS key id alternative | They accept the position behind a written sequence. |
| `_PGP_HEADER`, `_PGP_FOOTER`, `_PGP_BLOCK`, `_PGP_CUT_BLOCK` | New. A PGP block with and without a footer, with a body bound of 16384. |
| The key, header and `Authorization` alternatives of `_SECRET_SHAPE_PATTERN` | They use `_KEY_BOUNDARY`. |
| The proxy token alternative | A backslash can end the segment. |
| `_NEXT_KEY` | It uses `_KEY_BOUNDARY` and also knows `Authorization`. |
| `_READ_KEY` | New. The key forms that a pattern reads behind a written break. |
| `_REDACTED_HEAD` | It accepts several marks in a row. |
| `_WRITTEN_BREAK`, `_LEADING_BREAKS`, `_TAIL_REACH` | New. The written breaks that end an unquoted value, and how far the scrub looks for one. |

`_SECRET_VALUE_PREFIXES`, `_TOKEN_BODY`, `_MIN_CREDENTIAL_LEN`, `_SECRET_FAST_MARKERS`, `_KV_KEY_NAMES`, `_PEM_HEADER`, `_PEM_FOOTER` and `REDACTED` did not change.

## Callers that can get JSON text

| Caller | What reaches it |
|---|---|
| `ingestion/direct_ingest.py` | Turn content, every string and key of the tool uses, entity and concept names. |
| `injection/recall_query_record.py` | The constructed recall query, which can quote a pasted JSON text. |
| `ingestion/summarizer.py`, `ingestion/subagent_turn_facts.py` | Captured turn text and model replies. |
| `ingestion/consolidation.py`, `ingest_plan.py`, `agent_report_facts.py`, `agent_report_prompt.py` | Model replies, stored digests, stored facts, graph names and types. |
| `ingestion/adjudicator.py`, `ingestion/dedup_sweep.py` | Claim texts and stored rows. |
| `owner_export.py` | Every string and key of an exported row. It runs the prefix pass only. |
| `ingestion/consolidation.py`, `ingestion/enrichment.py` log lines | Exception texts, which can hold a JSON error body. They run the prefix pass only. |
| `_facade/knobs.py` | It exports `scrub_secrets_text` to the host application. |

## Evidence

- After the merge of `develop`, the six scrub test files and `test_public_surface_hygiene.py` had 1418 passed and 1 failed, exit 1. These are the shapes, forms, colon, escapes, tokens and direct ingest files.
  - The failure is the 120 s limit of `pytest-timeout` in `test_widened_patterns_scale_linearly_on_100k_chars[upper-key-declined-value-resume-chain]`. Alone and with a limit of 500 s, it passes. The scrub takes about the same time for this input as on `develop`.
- After the merge, 16 files of scrub callers, digest runs, documents and package rules had 3909 passed and 21 skipped, exit 0.
- Before the merge, the six scrub test files had 1398 passed, exit 0.
- Before the merge, 13 files of scrub callers, documents and package rules had 3679 passed and 21 skipped, exit 0. The skips are designed exclusions of `test_package_self_contained.py`.
- 47 further test files call the changed code. 32 of them ran on the final code before the merge, in two groups of 16. The load on the computer was about 40 to 80.
  - The first group had 913 passed and 4 failed, exit 1. The 4 are in `test_benchmark_empty_store.py` (2) and `test_local_consolidation.py` (2). Each stopped at the 120 s limit of `pytest-timeout`.
  - The second group had 639 passed, 5 failed and 10 errors, exit 1. These are in `test_longmemeval_benchmark.py` (1 failed, 10 errors), `test_public_qa_consolidation.py` (2), `test_locomo_benchmark_history.py` (1) and `test_public_benchmarks.py` (1). Each stopped at a time limit: 13 at the 120 s limit and 2 at a 110 s limit of a child process.
  - No failure holds an `AssertionError`. A test that stopped at a limit proves nothing here, so it is left to CI.
  - The last 15 files did not run on the final code.
- Without the change, 469 tests of the escapes, tokens, forms and direct ingest files fail (410, 57, 1 and 1). The 2 cases of the cut PGP block bound came after that run.
- 55 mutants of the rules each make a test fail. They ran on a copy of the module outside the tree.

A comparison run reads random texts with the module of `develop` and with this one. It runs the prefix pass alone and the storage scrub. The pieces include `Bearer <name>=<value>` and `sk-...-<name>=<value>` with values that the gate declines. They include PGP and PEM headers with no footer, scanner source code, and each punctuation mark behind a token. The texts are plain or JSON at one or two levels.

| Result | Pieces with a separator (120,000 texts) | Joined pieces (28,000 texts) |
|---|---|---|
| Prefix pass alone: a text hides less than on `develop` | 0 | 0 |
| Storage scrub: a text hides less than on `develop`, also with real characters in place of the escapes | 3 | 2 |
| Storage scrub: a text hides less than on `develop`, and the same as there with real characters | 847 | 68 |
| Storage scrub: invalid JSON where the output on `develop` is valid | 329 | 170 |
| A second pass changes a text that is stable on `develop` | 10 | 102 |

- The 3 separated texts hold a literal backslash before `r`, `n` or `f` inside a value.
- The 2 joined texts hold a `KEY=value` with a token that holds a key name.
- Each invalid JSON text holds a PEM header with no footer. The known limits name this.
- The third row comes from the written line breaks. They end a value, as real line breaks do.

- The run time grows in a straight line. The run time cases are in the escapes and tokens test files.
- `ruff check`, `mypy` and `gitleaks` pass.

Left to CI: the full suite, all PostgreSQL tests, the last 15 further files and the tests that stopped at a time limit. The change writes no new statement.

## Known limits

- A secret behind an octal escape stays visible. So does one behind a byte that is percent-encoded two times.
- A terminal code that ends in another letter than `m` or `K` is no border.
- `Bearer\u00a0`, `Bearer\x0b` and `Bearer\u0020` before a token are no match.
- A PEM private key is hidden up to 4096 characters behind its header, and a PGP block up to 16384.
- A PGP header with no footer stays when no line break follows it. A cut block ends at a double quote, also one inside an armor comment.
- A PGP header and a footer in two strings of one JSON text are hidden as one block, with the text between them. When the two strings stand at different levels of the JSON, the text can become invalid.
- A PGP header that ends its line and has no footer hides up to 16384 characters behind it.
- `Bearer <name>=<value>` hides the text behind it up to the next space or quote. This includes further columns of a comma-separated line.
- With a written line break directly behind the separator, as in `Bearer access_token=\nUsage`, the scrub also hides the first word of the next line.
- A placeholder behind such a name is hidden in part, as in `Bearer access_token=${NAME}`.
- A PEM header with no footer can break an encoded JSON text, now in more texts than before.
- An unquoted value does not end at `%0A` or at a terminal code. The scrub hides the text behind them with the value.
- The text behind a written break in an unquoted value stays visible when it does not look like a secret. A literal backslash before `n`, `r`, `t`, `b` or `f` reads as such a break.
- A `KEY=value` can hold a token that holds a key name, as `token:<value>=Bearer -token=<value>!x`. The token hides `!x`, and the outer gate can then decline the rest of the outer value.
- A value of more than 256 characters is judged on its first 256. A key name further inside is then read on its own, so only its value can be hidden.
- A quoted value inside quotes that are escaped twice stays visible.
- Text that joins two items without a separator can hide less than before, and a second pass can hide more in it.
- `http://host:8080\n@name` in JSON text is read as a URL password.
- A turn without a turn id gets its key from the scrubbed text. A replay of such a turn after the upgrade can store it a second time.
- The owner export and the log lines run the prefix pass only.
- `text_scrub.py` has more than 500 lines. It stays under 800.
- The test of the first letter before each border changes only the run time. No test can fail on the other order.

Revision cycles: 2

Reflection rows written: 2

## Follow-ups

| Title | Type | Evidence | Issue |
|---|---|---|---|
| The release needs an entry in `WRITE_PATH_EPOCHS` | owner-action | `memtrunk_benchmarks/_qa_catalog.py` | not filed: no issue writes from this session |
| A host copy of the changed constants must follow | owner-action | `memory/memtrunk_memory/shared/text_scrub.py` | not filed: no issue writes from this session |
