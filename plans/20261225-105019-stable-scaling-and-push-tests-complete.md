## Plan Complete: Stable scaling tests and a push test that can fail

The no-endpoint push test now fails when an endpoint is configured. A run time test with a high ratio now gets more rounds before it fails. No production code changed.

**Issue:** https://github.com/pythonlessons/memtrunk/issues/198
**Batch:** https://github.com/pythonlessons/memtrunk/issues/198, https://github.com/pythonlessons/memtrunk/issues/201
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/205

**Phases Completed:** 1 of 1
1. Stabilize the scaling measurement and repair the push test

**Reviews:** the phase review and the final review ended APPROVED. The run fixed their minor wording findings and the missing floor test.

**Files Created or Modified:**
- `memory/tests/_cpu_ratio.py`
- `memory/tests/test_cpu_ratio.py` (new)
- `memory/tests/test_text_scrub_shapes.py`
- `memory/tests/test_reranker_switch_push.py`
- `CHANGELOG.md`
- The plan file and this report

**Key Functions Added:**
- `settle` in `memory/tests/_cpu_ratio.py`. Both timing helpers use it.

**Acceptance evidence:**
- `key-behind-escapes` is linear. No case showed a superlinear cost in the scrub.
- Fake timing tests show that a quadratic ratio still fails. The limit of 8.0 did not change.
- `key-behind-escapes` passed 50 times in a row under one busy process for each of 28 cores.
- With one endpoint configured, the old push test passed and the new test fails.

**Limits of the evidence:**
- The CI failure did not reproduce. The old code also passed 50 times in a row under load.
- The retry path ran only in the fake timing tests during the 50 runs.
- A regression with a true ratio just above 8.0 now has more chances to pass.
- A severe regression can reach the test time limit of 120 seconds before the ratio message shows. The test still fails.

**Test Coverage:**
- New test file: `memory/tests/test_cpu_ratio.py`. One push test changed.
- On the merged tree, the targeted files passed in two runs (676 and 683 tests). `ruff` and `mypy` passed.

Test gate: targeted (5 tests), full suite left to the MR pipeline
- Chosen: `test_content_filters.py`, `test_cpu_ratio.py`, `test_reranker_switch_push.py`, `test_skill_load_blocks.py`, `test_text_scrub_shapes.py`.
- Reason: the project declares `Test gate: targeted` and a CI pipeline.
- The run added by hand `test_text_scrub_escapes.py`, `test_text_scrub_tokens.py`, `test_memory_query_construction.py` and the two hygiene tests. The selection missed the first three, which import a changed test module.

**Knowledge base updates:** none. The project has no knowledge base folder.

**Lesson candidate (not saved, unattended run):** after a change of a test module, run the test files that import it. The local selection does not add them.

**Follow-ups:**
| Title | Type | Risk | Autonomy | Evidence (`path:line`) | Dedupe key | Issue |
|---|---|---|---|---|---|---|
| Some run time tests still use a wall clock bound | debt | LOW | guarded | `memory/tests/test_agent_report_facts.py:390` | ghcp-dedupe-3c68de8b1401 | https://github.com/pythonlessons/memtrunk/issues/206 |
| Many scaling cases run too fast for the ratio check to see growth | debt | LOW | guarded | `memory/tests/_cpu_ratio.py:17` | ghcp-dedupe-9c36d770568a | https://github.com/pythonlessons/memtrunk/issues/207 |
| Targeted test selection misses the tests that import a changed test module | bug | LOW | guarded | `scripts/targeted-tests.py:818` | ghcp-dedupe-1e2850eb1fbd | https://github.com/pythonlessons/ghcp-agent/issues/993 |

## Ratio table of the scaling cases

Python 3.14 measured the cases, one process at a time. The machine was not quiet. The load was 15 to 38 on 28 cores.

Each ratio is time(size) / time(size/4) at the sizes c, 2c and 4c. The value c is the calibrated count of the test. The prefix S is the shapes module, E the escapes module, T the tokens module and Q the query construction module.

| case | c | ratios |
|---|---|---|
| S x-api-key-then-whitespace | 1600000 | 4.0 4.0 4.0 |
| S x-api-key-long-value | 1600000 | 4.1 4.1 4.0 |
| S x-api-key-near-miss | 18000 | 4.0 4.0 4.1 |
| S x-api-key-repeated | 96000 | 3.9 3.9 4.1 |
| S authorization-then-whitespace | 1600000 | 4.0 4.0 3.9 |
| S basic-long-value | 200000 | 4.0 4.3 4.2 |
| S basic-long-padding | 200000 | 4.4 4.3 4.0 |
| S basic-near-miss | 12000 | 4.5 4.6 3.8 |
| S basic-prefix-repeated | 96000 | 4.5 4.0 3.8 |
| S authorization-repeated | 32000 | 4.0 4.2 4.5 |
| S lower-key-then-whitespace | 1600000 | 4.0 4.3 4.2 |
| S lower-key-long-value | 800000 | 4.2 4.2 4.2 |
| S lower-key-near-miss | 14000 | 4.2 4.6 4.3 |
| S aws-key-name-repeated | 28000 | 4.1 4.0 4.1 |
| S aws-key-name-repeated-with-sep | 7000 | 4.3 4.7 4.4 |
| S lower-key-bracket-run | 60000 | 4.2 5.0 4.3 |
| S declined-value-resume-chain | 20000 | 3.9 3.9 4.1 |
| S upper-key-declined-value-resume-chain | 20000 | 4.3 4.1 4.3 |
| S upper-key-short-value-chain | 56000 | 4.3 4.6 4.1 |
| S declined-value-nested-keys | 6000 | 5.0 4.8 4.1 |
| S mixed-gated-keys | 6000 | 4.2 5.5 4.5 |
| S quoted-unclosed | 200000 | 4.9 4.6 3.9 |
| S quoted-long-near-miss | 52 | 4.9 4.3 3.8 |
| S quoted-near-placeholder | 52 | 4.5 3.9 4.1 |
| S quoted-opener-repeated | 60000 | 3.8 4.0 3.8 |
| S json-opener-repeated | 32000 | 5.1 4.1 4.0 |
| S escaped-opener-repeated | 104000 | 3.9 4.6 4.2 |
| S quoted-overlapping-kinds | 10000 | 4.0 4.2 4.1 |
| S quoted-backslash-run | 1600000 | 4.1 3.9 4.0 |
| S quoted-declined-chain | 20000 | 4.1 4.0 3.9 |
| S short-value-chain | 48000 | 4.3 4.3 4.3 |
| S short-declined-chain | 24000 | 4.9 3.9 3.9 |
| S hex-19-near-miss | 8000 | 4.1 4.5 4.7 |
| S hex-digits-only | 800000 | 4.8 4.5 4.0 |
| S whitespace | 1600000 | 4.3 4.4 4.0 |
| S equals-run | 1600000 | 4.6 3.9 4.1 |
| S upper-run | 200000 | 4.6 4.4 3.9 |
| S hex-run | 400000 | 4.3 4.9 4.2 |
| S key-then-whitespace | 1600000 | 4.1 4.5 4.5 |
| S kv-then-whitespace | 1600000 | 4.9 4.3 3.9 |
| S pem-no-end | 5200 | 5.1 4.7 4.1 |
| S unterminated-pem-header | 200000 | 4.7 4.5 3.7 |
| S pem-header-repeated | 256000 | 4.4 4.9 4.2 |
| S many-scheme-separators | 528000 | 4.3 4.4 4.2 |
| S many-scheme-hosts | 100000 | 4.9 4.7 4.1 |
| S colon-run | 200000 | 3.6 4.4 4.2 |
| S at-run | 24000 | 4.0 4.4 4.3 |
| S jwt-near-miss | 448000 | 4.4 4.0 3.7 |
| S kv-near-miss | 14000 | 4.5 4.3 4.6 |
| S proxy-near-miss | 5000 | 4.5 4.4 4.0 |
| S long-host | 800000 | 4.4 4.0 4.0 |
| S vendor-prefix-repeated | 800000 | 4.2 4.2 4.0 |
| S vendor-long-body | 800000 | 4.7 4.2 4.3 |
| S prefix-pass-repeated | 264000 | 5.0 4.9 4.1 |
| S asia-repeated | 50000 | 4.5 4.2 4.1 |
| S asia-near-miss | 48000 | 4.7 3.5 4.0 |
| S private-key-repeated | 9000 | 5.7 5.8 4.3 |
| S access-key-repeated | 10000 | 5.0 4.4 3.5 |
| S passwd-repeated | 15000 | 3.9 4.5 4.5 |
| S guard-linear-upper | 6400000 | 1.3 2.5 4.1 |
| S guard-linear-sum | 6400000 | 3.8 4.4 4.4 |
| E escape-run | 400000 | 4.0 3.3 4.4 |
| E unicode-escape-run | 80000 | 3.9 4.6 4.2 |
| E backslash-run | 1600000 | 4.4 4.6 4.5 |
| E prefix-behind-escapes | 160000 | 4.0 4.1 4.4 |
| E host-prefix-behind-escapes | 160000 | 4.6 4.8 3.8 |
| E hex-near-miss | 12000 | 4.1 4.1 4.1 |
| E key-id-behind-escapes | 40000 | 4.7 3.9 4.4 |
| E key-behind-escapes | 13000 | 4.2 4.1 3.9 |
| E value-of-backslashes | 800000 | 3.7 3.7 4.1 |
| E value-of-double-backslashes | 800000 | 4.2 3.6 3.9 |
| E value-of-escapes | 800000 | 4.3 4.1 4.1 |
| E long-value-short-lines | 800000 | 4.4 3.8 3.9 |
| E long-values-joined-by-breaks | 12800 | 4.3 4.5 4.1 |
| E long-headers-joined-by-breaks | 12800 | 4.2 4.2 3.9 |
| E long-value-backslashes | 1600000 | 3.9 4.0 4.0 |
| E many-lines | 6000 | 4.1 4.0 4.0 |
| E value-chain-over-breaks | 14000 | 4.0 3.9 4.0 |
| E declined-chain-over-breaks | 7000 | 4.0 4.1 4.1 |
| E token-of-key-names | 272000 | 4.1 4.1 4.1 |
| E many-named-tokens | 8000 | 4.0 4.0 3.9 |
| E proxy-segments-before-breaks | 4000 | 4.1 4.0 4.1 |
| E block-words | 72000 | 4.1 4.0 4.0 |
| E pgp-header-repeated | 24000 | 4.1 3.9 4.0 |
| E percent-run | 136000 | 4.0 4.2 4.2 |
| E prefix-behind-percent | 136000 | 4.0 4.1 4.0 |
| E color-code-run | 80000 | 4.0 4.1 4.2 |
| E key-id-behind-color-codes | 60000 | 4.4 4.4 3.7 |
| E key-behind-hex-escapes | 40000 | 4.6 4.3 4.2 |
| E first-letter-of-a-prefix-run | 400000 | 3.8 3.9 4.1 |
| E first-letter-of-a-header-run | 400000 | 4.1 4.0 3.9 |
| E bearer-then-backslashes | 1600000 | 4.0 4.1 4.0 |
| E bearer-then-escapes | 400000 | 4.0 4.0 4.0 |
| E bearer-percent-repeated | 48000 | 3.9 4.2 4.1 |
| E bearer-escape-repeated | 104000 | 4.0 4.1 4.0 |
| E bearer-word-repeated | 60000 | 3.9 4.0 4.1 |
| E bearer-word-with-long-gaps | 32000 | 3.7 4.1 4.6 |
| E bearer-inside-short-matches | 48000 | 4.2 4.3 3.8 |
| E long-gaps-without-a-token | 16000 | 4.1 3.9 4.1 |
| E value-of-hex-escapes | 100000 | 3.9 4.1 3.9 |
| T pgp header-lines-50000 | 84224 | 4.5 5.0 4.3 |
| T pgp header-lines-100000 | 84224 | 5.3 3.7 3.7 |
| T pgp header-lines-200000 | 84224 | 5.1 4.8 4.8 |
| T pgp joined-headers-50000 | 10816 | 3.7 4.1 4.2 |
| T pgp joined-headers-100000 | 10812 | 3.9 5.0 4.1 |
| T pgp joined-headers-200000 | 21624 | 4.4 4.3 4.1 |
| T pgp headers-without-a-break | 21056 | 4.0 4.5 4.2 |
| T pgp cut-blocks | 6696 | 4.4 4.6 4.3 |
| T pgp cut-blocks-of-backslashes | 26784 | 4.5 3.8 4.5 |
| T pgp cut-blocks-of-dashes | 13392 | 3.3 4.0 4.7 |
| T one-long-value | 64000 | 3.9 4.4 4.0 |
| T many-short-values | 64000 | 4.4 4.7 4.9 |
| T many-spaced-values | 8000 | 4.7 4.6 4.0 |
| T chain-of-words | 16000 | 3.9 4.0 4.1 |
| T host-tokens-with-equals | 64000 | 4.0 4.2 4.6 |
| T host-tokens-named | 8000 | 4.7 4.3 3.8 |
| T punctuation-runs | 3840 | 4.6 4.3 4.0 |
| T names-at-the-bound | 12800 | 5.6 4.7 3.9 |
| T unread-keys | 32000 | 5.3 4.6 3.9 |
| Q span-scan | 320000 | 4.6 4.4 4.0 |

### Cases of `_cpu_ratio.py`

Most of these cases are too fast to time at the test size. So the sizes are 8, 16 and 32 times the test size. The ratio is large divided by small without the floor, for small runs of 0.5 ms or more. A loop test row shows the worst case of its group.

| case | ratios at 8x, 16x, 32x |
|---|---|
| filters unclosed system reminder | 4.1, 4.3, 5.9 |
| filters unclosed task notification | 3.6, 7.3, 3.7 |
| filters closed system reminder | too fast, too fast, 3.9 |
| filters closed task notification | 4.0, 4.9, 4.7 |
| filters entry points (worst of 63) | 8.9, 7.0, 6.6 |
| filters module scans (worst of 735) | 6.7, 6.9, 6.8 |
| blocks classify angle | 3.9, 4.1, 3.7 |
| blocks classify newlines | 3.2, 3.8, 4.6 |
| blocks classify prefix_repeat | 4.4, 4.8, 5.1 |
| blocks classify spaces | 4.1, 4.2, 5.2 |
| blocks classify tabs_and_spaces | 3.9, 4.0, 4.2 |
| blocks classify tag_open | 3.4, 5.1, 4.4 |
| blocks many small blocks (worst of 2) | 4.9, 3.9, 4.7 |
| blocks strip, 7 fillers, and skill body | no ratio, the time is below the timer range |

- The high values in the two loop tests are single noisy readings. A second measurement of each of the 798 combinations showed this.
- In the second measurement, six module scan combinations reached 5.5 or more at 8x only. All six gave 3.9 to 4.2 at 16x and 32x.
- The 7 strip cases take about 1.2 microseconds at 50,000, 200,000 and 800,000 characters.
