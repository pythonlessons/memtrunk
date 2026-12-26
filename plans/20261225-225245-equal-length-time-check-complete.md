## Plan Complete: Compare runs of equal length in the run time check

The run time check of the memory tests compares two sides that do the same work. Four small runs stand against one large run of four times the size, and the median of five rounds decides. A repair after review and after one red CI run gives the scrub cases a small run of 30 ms again. The change touches tests and the changelog only.

**Issues:** https://github.com/pythonlessons/memtrunk/issues/239, https://github.com/pythonlessons/memtrunk/issues/207

**The rule:**
- A round runs the small input twice, then the large input, then the small input twice.
- The ratio of a round is the large time over the sum of the small times. The median of five rounds must be under 2. No round runs again.
- Only `time.thread_time()` measures. A large run of 30 s fails at once.
- A short input doubles until a small run takes the wanted time: 30 ms for the scrub cases, 2 ms else.
- A str input does not grow past 1,000,000 characters. One run then calls the work more than one time, and both sides get the same number of calls.
- `fast_is_linear` counts only from a size of 50,000. Each call that sets it states why.

**All Files Created/Modified:**
- `memory/tests/_cpu_ratio.py`
- `memory/tests/test_cpu_ratio.py`
- `memory/tests/test_content_filters.py`
- `memory/tests/test_skill_load_blocks.py`
- `memory/tests/test_memory_query_construction.py`
- `memory/tests/test_text_scrub_shapes.py`
- `CHANGELOG.md`

`memory/tests/test_content_filters.py` is over 800 lines. It keeps the line count of `develop`.

**The red CI run.** The first CI run of the pull request was on `e4c5c7c`. One case failed on Python 3.12, `test_the_scaling_guard_passes_for_a_linear_scrub_even_when_it_is_fast`. `str.upper` took 0.0178 s for 4 runs at size 12,800,000 and 0.0375 s for one run at size 51,200,000, so the ratio was 2.11. Python 3.13 and 3.14 passed.

**Measurement on Linux.** A `python:3.12` container, aarch64, glibc 2.41, on a loaded host. Page faults are the minor faults of the thread. Time is the median CPU time.

The first table holds ns for each character, then page faults for each run. The second holds the median ratio of five rounds, then the faults of the four small runs and of the large run. M means 1,000,000 characters.

| Work | Bytes per character | 1M | 2M | 4M | 8M | 16M | 32M | 64M |
|---|---|---|---|---|---|---|---|---|
| `str.upper` | 1 | 0.32 / 0 | 0.55 / 0 | 0.74 / 0 | 0.56 / 0 | 0.74 / 0 | 0.37 / 0 | 0.88 / 15626 |
| `str.upper` | 2 | 6.05 / 0 | 6.65 / 0 | 6.26 / 3907 | 6.79 / 7813 | 7.98 / 15626 | 7.62 / 46877 | - |
| `str.upper` | 4 | 6.29 / 0 | 6.57 / 0 | 7.97 / 3907 | 7.09 / 7813 | 8.51 / 31252 | - | - |
| `str.casefold` | 1 | 0.30 / 0 | 0.37 / 0 | 0.30 / 0 | 0.59 / 0 | 0.47 / 0 | 0.40 / 0 | 0.68 / 15626 |
| `str.casefold` | 2 | 11.3 / 0 | 10.7 / 0 | 11.6 / 3907 | 12.8 / 7813 | 12.4 / 15626 | 12.5 / 46877 | - |
| `str.casefold` | 4 | 9.85 / 0 | 10.6 / 0 | 11.6 / 3907 | 11.5 / 7813 | 13.5 / 31252 | - | - |
| `sum(map(ord, text))` | 1 | 12.7 / 0 | 24.2 / 0 | 18.3 / 0 | 20.8 / 0 | 18.7 / 0 | 19.3 / 0 | 22.4 / 0 |
| `sum(map(ord, text))` | 2 | 21.4 / 0 | 19.9 / 0 | 24.2 / 0 | 25.4 / 0 | 24.6 / 0 | 23.5 / 0 | - |
| `sum(map(ord, text))` | 4 | 22.6 / 0 | 22.8 / 0 | 24.8 / 0 | 23.1 / 0 | 25.5 / 0 | - | - |
| the scrub | 1 | 1119.6 / 0 | 1165.4 / 0 | 1198.6 / 0 | 1172.9 / 0 | - | - | - |
| the scrub | 2 | 1441.2 / 0 | 1379.3 / 0 | 1306.9 / 3907 | 1373.3 / 7813 | - | - | - |
| the scrub | 4 | 1412.8 / 0 | 1262.9 / 0 | 1304.2 / 3907 | 1304.6 / 7813 | - | - | - |

| Work | Bytes per character | 0.25M against 1M | 1M against 4M | 4M against 16M | 12.8M against 51.2M |
|---|---|---|---|---|---|
| `str.upper` | 1 | 1.04 (0 / 0) | 0.95 (0 / 0) | 1.75 (0 / 0) | 1.42 (0 / 12501) |
| `str.upper` | 2 | 0.89 (0 / 0) | 1.02 (0 / 3907) | 1.08 (15628 / 15626) | - |
| `str.upper` | 4 | 0.81 (0 / 0) | 1.06 (0 / 3907) | 1.09 (15628 / 31252) | - |
| `str.casefold` | 1 | 0.99 (0 / 0) | 0.99 (0 / 0) | 0.88 (0 / 0) | - |
| `str.casefold` | 2 | 0.99 (0 / 0) | 1.11 (0 / 3907) | 0.97 (15628 / 15626) | - |
| `str.casefold` | 4 | 1.07 (0 / 0) | 1.21 (0 / 3907) | 1.11 (15628 / 31252) | - |
| `sum(map(ord, text))` | 1 | 1.12 (0 / 0) | 0.97 (0 / 0) | 0.99 (0 / 0) | - |
| `sum(map(ord, text))` | 2 | 1.02 (0 / 0) | 0.95 (0 / 0) | 0.95 (0 / 0) | - |
| `sum(map(ord, text))` | 4 | 1.05 (0 / 0) | 1.01 (0 / 0) | 0.95 (0 / 0) | - |
| the scrub | 1 | 1.03 (0 / 0) | 1.00 (0 / 0) | - | - |
| the scrub | 2 | 1.00 (0 / 0) | 0.96 (0 / 3907) | - | - |
| the scrub | 4 | 0.99 (0 / 0) | 0.95 (0 / 3907) | - | - |

- A copy of 1-byte text got no new pages up to 32,000,000 characters. At 64,000,000 characters each run got new pages.
- `str.upper` and `str.casefold` on text with 2 or 4 bytes for each character got new pages from 4,000,000 characters. They got none at 2,000,000.
- The likely cause of the red run is that only the large side paid page faults. A CPU cache effect is a second likely cause: 4,000,000 against 16,000,000 characters gave a ratio of 1.75 with no faults. Neither is proven for the CI machine, which is x86_64.
- At 1,000,000 against 4,000,000 characters the highest ratio of all works and kinds was 1.21.

**Upper size.** The numbers above support 1,000,000 characters. `str.upper` then passed 200 of 200 runs on Linux, with ratios from 0.86 to 1.12.

**Controls on a loaded macOS machine.** The load average was over 30 on 11 cores.

| Check | Runs | Verdict | Lowest ratio | Highest ratio |
|---|---|---|---|---|
| Quadratic `a*b` scan | 50 | failed 50 | 3.40 | 4.25 |
| Span scan with no bound | 50 | failed 50 | 3.42 | 4.46 |
| Linear `str.upper` | 50 | passed 50 | 1.08 | 1.31 |
| Linear `sum(map(ord, text))` | 50 | passed 50 | 0.85 | 1.16 |
| Linear scrub, `upper-run` | 50 | passed 50 | 0.95 | 1.07 |
| Linear scrub, `jwt-near-miss` | 50 | passed 50 | 0.93 | 1.06 |
| Linear scrub, `vendor-prefix-repeated` | 50 | passed 50 | 0.91 | 1.08 |
| Scrub plus partial scan, `jwt-near-miss` | 20 | failed 20 | 3.05 | 3.35 |
| Scrub plus partial scan, `vendor-prefix-repeated` | 20 | failed 20 | 2.88 | 3.10 |
| Scrub plus partial scan, `pem-header-repeated` | 20 | failed 20 | 2.85 | 3.68 |

On Linux (aarch64) the three partial scans also failed 20 of 20 times each, with ratios from 3.02 to 3.57, 2.77 to 3.32 and 2.82 to 3.95. Each partial scan searches once for each match.

**Model grids.** The host model is in `memory/tests/test_cpu_ratio.py`. A small run takes 30 ms of CPU time at the fast speed. The table has one row for each change of speed.
- One fast moment: 50 starts and 40 lengths, 2,000 models for each speed. The start is `n * gain * 30 ms` and the length is `m * 45 ms`.
- Repeating fast moments: periods of 1 to 40 times 30 ms, a fast part of 1 to 9 tenths of the period, and 24 starts, 8,640 models for each speed.

| Change of speed | One fast moment: linear failed, quadratic passed | Repeating: linear failed, quadratic passed |
|---|---|---|
| 1.9 times | 0, 0 | 0, 0 |
| 2.1 times | 0, 0 | 0, 0 |
| 2.65 times | 0, 0 | 12, 45 |
| 4 times | 0, 0 | 118, 211 |

**Limits of the rule:**
- A change of speed of less than 2 times cannot change the verdict of exactly linear or exactly quadratic work.
- The other limits of speed come from the model grids above. They are not measurements. The largest change of speed in the earlier failures was about 2.65 times.
- Work that costs more for each character at a larger size can fail. A CPU cache and new pages from the system are two such costs. The upper size of the input makes this less likely for str inputs. It does not apply to other inputs.
- Text with 2 or 4 bytes for each character still gets new pages at a large size of 4,000,000 characters. The highest measured ratio there was 1.21.
- A scan that is quadratic in a small part can pass, when that part costs under about half of the linear part at the small size. Growth with an exponent under 1.5 passes.
- `fast_is_linear` rests on an assumption about the input: a quadratic scan of it cannot run under 2 ms. It counts only from a size of 50,000. A scan that is quadratic in a rare part of the input can still pass.
- The three partial scans in the tests depend on the speed of the text search against the speed of the scrub. The lowest measured ratio was 2.77 with a limit of 2. On x86_64 their tests passed in CI, and the run records no ratios.

**Run time:**
CPU seconds, user plus system, on the same loaded macOS machine.

| Files | `develop` at `ef943d15a` | This head |
|---|---|---|
| rule, content filter, skill block and query files | 26 s (348 passed) | 31 s (443 passed) |
| `test_text_scrub_shapes.py` | 133 s (263 passed) | 159 s (266 passed) |
| `test_text_scrub_dots.py` | 52 s (697 passed) | 56 s (697 passed) |
| `test_text_scrub_escapes.py` | 85 s (532 passed) | 89 s (532 passed) |
| `test_text_scrub_tokens.py` | 41 s (151 passed) | 48 s (151 passed) |
| Total | 337 s | 384 s |

- The two sides do not hold the same tests in the first row and in the shapes row.
- The slowest case took 16.8 s of wall time under load: the partial scan test for `pem-header-repeated`. The limit for each test is 120 s.

**Test Coverage:**
- `memory/tests/test_cpu_ratio.py`, `test_content_filters.py`, `test_skill_load_blocks.py` and `test_memory_query_construction.py`: 443 passed.
- `memory/tests/test_text_scrub_shapes.py`: 266 passed. `test_text_scrub_dots.py`: 697 passed. `test_text_scrub_escapes.py`: 532 passed. `test_text_scrub_tokens.py`: 151 passed.
- These runs used the tree with `develop` at `ef943d15a`. The shapes file ran again after the partial scans changed to one search for each match.
- `ruff check`, `ruff format --check` and `mypy` pass.
- 14 changed copies of the helpers each fail at least one rule test. They are: the median becomes the lowest, the limit becomes 8, one small run, no growth, a floor of 0.2 ms, the wall clock, no upper size (two forms), an exclusive upper size, a scrub time of 2 ms, no lowest size for `fast_is_linear`, no limit on the calls, one call at the upper size, and no stop of a hung run.
- With a scrub time of 2 ms, the rule test of the scrub helper fails.

**CI.** The run on `9d72d17` used x86_64 machines. The commits after it change only this report.
- All run time checks passed on Python 3.12, 3.13 and 3.14. The run records no ratios.
- Python 3.12 and 3.13 passed 19,188 tests each. Python 3.14 passed 19,187 tests and failed 1.
- The failed test is `test_a_failed_or_slow_read_of_waiting_turns_keeps_the_project_counts[pass]` in `test_erase_of_loose_turns.py`. This change does not touch that test or its code. The read behind it has a limit of 2 s of wall time.

**Notes**
- The measurements of the earlier failed runs hold only the fastest times. One fast moment of the machine that helped only the short runs is a likely cause of those failures and not a proof.
- Commit `393520a` states that cause as a fact. Read it as likely.

**Follow-ups:**
None.
