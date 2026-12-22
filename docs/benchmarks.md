# Benchmarks

This page holds the benchmark results and the commands that reproduce them. It is for readers who want to check or repeat a number. The comparison with other systems has its own page: [Comparison with other systems](comparison.md).

Every number here comes from a command that you can run, or it says where it comes from. The
benchmark document [memtrunk_benchmarks/README.md](../memtrunk_benchmarks/README.md) holds the
metric definitions, the safety rules and every option. The offline smoke commands run in seconds
and prove that the pipeline works. Their numbers say nothing about accuracy.

The numbers in this section describe the local engine with the public gate and the settings that
each row names. A hosted service can pin other recall settings (the budget, the session cap, `k` and
the fusion constant) or use another selector. So these numbers say nothing about a deployment that
does. The keep floor acts only in the public local selection, and an add-on selector that holds the
selection seat makes it inert. The row limit, the excerpt and the exempt rows act in the block
packer for every selection provider.

To run the LoCoMo question answering benchmark with one command, and to read the committed
evidence of its runs, see [benchmarks/locomo/README.md](../benchmarks/locomo/README.md).

Run the benchmark commands in an environment that has the package:

```bash
git clone https://github.com/pythonlessons/memtrunk.git
cd memtrunk
uv venv --python 3.14 && source .venv/bin/activate
uv pip install -e .
```

```bash
python -m memtrunk_benchmarks.scale_bench --smoke
python -m memtrunk_benchmarks.locomo_bench --smoke
python -m memtrunk_benchmarks.longmemeval_bench --smoke
python -m memtrunk_benchmarks.qa_bench --benchmark longmemeval --smoke
```

## Contents

- [Recall speed against corpus size](#recall-speed-against-corpus-size)
- [Retrieval benchmarks](#retrieval-benchmarks)
- [End-to-end QA with `qa_bench`](#end-to-end-qa-with-qa_bench)
  - [The chat-history profile (opt-in)](#the-chat-history-profile-opt-in)
- [Reproduce the numbers and the gate grid](#reproduce-the-numbers-and-the-gate-grid)
- [What the gate grid measured](#what-the-gate-grid-measured)
- [What moved the score on LoCoMo](#what-moved-the-score-on-locomo)
- [How the benchmark differs from a real session](#how-the-benchmark-differs-from-a-real-session)
- [A hook-shaped ingest row](#a-hook-shaped-ingest-row)
- [Rows at the shipped local defaults](#rows-at-the-shipped-local-defaults)
- [Reader prompt v3](#reader-prompt-v3)
- [How much one run varies](#how-much-one-run-varies)
- [Oracle cells](#oracle-cells)
- [Reader rules 8 to 11 (benchmark method)](#reader-rules-8-to-11-benchmark-method)
- [What the failure analysis found](#what-the-failure-analysis-found)
- [Earlier MemTrunk results that you cannot reproduce here](#earlier-memtrunk-results-that-you-cannot-reproduce-here)
- [Comparison with other systems](#comparison-with-other-systems)

## Recall speed against corpus size

`scale_bench` makes no LLM call. It builds a seeded synthetic corpus and times `memory_recall`.
It has two kinds of probe. A keyed probe names the person and the system of one memory. A
paraphrase probe describes one memory with other words, so only dense search can find it.

Each size below is its own run, with 200 keyed probes and 150 paraphrase probes, and the reranker
off. The timer matches a long-lived `memtrunk mcp` server. It does not describe a hook, which starts
a new process for each call.

What the tables show, in short:

- **PostgreSQL with pgvector stays flat.** With the reranker off, the p50 is 128.04 ms at 1,000
  memories, 111.18 ms at 5,000 and 94.99 ms at 20,000. The tree does not record the host load of
  these runs.
- **SQLite was linear before this release and is now much faster.** The p50 at 20,000 memories fell
  from 2,228.1 ms to 67.4 ms with NumPy installed. It is 151.3 ms with the standard library only.
- **The SQLite fast path needs NumPy.** Without NumPy, the code falls back to a scorer in the
  standard library. That scorer is slower and is the last column of the table.
- **`memtrunk db upgrade` is one-way for SQLite.** It converts the stored vectors to float32 bytes.
  The previous release cannot read the converted file. See [Upgrade notes](upgrading.md#upgrade-notes).
- **Date and load.** The numbers entered this repository on 2026-11-20. The tree does not record the
  dates of the runs. The standard-library column ran on a loaded host. See the notes below the
  table.

**SQLite, local engine.** The dense search is an exact scan, so its cost grows with the number of
memories. This release stores each vector as float32 bytes and scores the rows in batches.

| Memories | p50 before this release | p50 now, NumPy installed | p50 now, standard library only | Paraphrase `recall_any@5`, before and now |
|----------|-------------------------|--------------------------|--------------------------------|------------------------------------------|
| 1,000 | 127.8 ms | 22.2 ms | 44.7 ms | 0.213 and 0.580 |
| 5,000 | 555.1 ms | 33.4 ms | 92.6 ms | 0.220 and 0.507 |
| 20,000 | 2,228.1 ms | 67.4 ms | 151.3 ms | 0.267 and 0.587 |
| 100,000 | 11,775.7 ms | 363.9 ms | 654.4 ms | 0.289 and 0.480 |

- Keyed `recall_any@5` is 1.000 at each size, before and now.
- Each "now" row used 200 keyed and 150 paraphrase probes, also at 100,000. Only the "before"
  run at 100,000 used 60 keyed and 45 paraphrase probes.
- The standard-library column ran on a loaded host with a load average of 11 to 30. Nobody measured
  it again on a quiet host. Treat it as an upper bound.
- The database file at 100,000 memories is 269 MB now. Before this release it was 951 MB.
- The root install of `memtrunk` gets NumPy through `fastembed`. A `memtrunk-memory` install alone
  uses the standard library.

**PostgreSQL with pgvector.** The reranker-off numbers are in the table above. Paraphrase
`recall_any@5` with the reranker off is 0.593, 0.547 and 0.360 at 1,000, 5,000 and 20,000
memories.

These commands reproduce the SQLite rows. The first needs the embedder service from
[Run the services](self-hosting.md#run-the-services). Replace `20000` with the size that you want.

```bash
MEMORY_EMBEDDER_URL=http://127.0.0.1:8082 \
  python -m memtrunk_benchmarks.scale_bench --database sqlite --reranker off --sizes 20000 \
  --probes 200 --paraphrase-probes 150 --out scale-sqlite-20000.json
```

The PostgreSQL run and the reranker arm need a local PostgreSQL with pgvector. The
[benchmark document](../memtrunk_benchmarks/README.md#scale-benchmark-recall-latency-against-corpus-size)
shows a Docker command and the settings for `--database postgresql` and `--reranker on`.

## Retrieval benchmarks

`locomo_bench` and `longmemeval_bench` measure retrieval only. No LLM is in the loop. You download
the dataset files yourself. The LoCoMo data is under CC BY-NC 4.0, and this repository ships no
dataset.

```bash
MEMORY_EMBEDDER_URL=http://127.0.0.1:8082 \
  python -m memtrunk_benchmarks.locomo_bench --dataset path/to/locomo10.json --json > locomo.json
MEMORY_EMBEDDER_URL=http://127.0.0.1:8082 \
  python -m memtrunk_benchmarks.longmemeval_bench --dataset path/to/longmemeval_s.json --json \
  > longmemeval.json
```

On SQLite, LoCoMo retrieval `recall_any@5` is 0.6393 now. It was 0.6113 before this release. Add
`--consolidate` to measure the consolidated corpus. That needs a summarizer, as the
[benchmark document](../memtrunk_benchmarks/README.md#reproducing-the-memtrunk-numbers) explains.

## End-to-end QA with `qa_bench`

`qa_bench` is the public QA runner. It ingests a dataset into a local store, recalls memories, lets
a reader model answer and lets a judge model grade. It is the source of the numbers that a reader
can reproduce with this repository.

Every result in this section follows the same method:

- The questions are the 1,540 LoCoMo questions of categories 1 to 4. The adversarial category 5 is
  left out, as in the public LoCoMo numbers. A row says so when it holds category 5.
- The reader and the judge are both `claude-haiku-5-5`. The judge prompt is the public judge prompt
  of the runner. The embeddings come from the in-process model and the reranker is off.
- The reader prompt is v3 in the rows D2v3, NZ, R3 and C2. Every row before D2v3 read with v2
  (A1 to A5, A7 to A10, H10-off, the grid, D1, D2 and C1). The default of the runner is now v3. Add
  `--reader-prompt v2` to a command to repeat a v2 row. The default
  changed from v2 to v3 in this benchmark only. The product header and every product setting stay
  as they were.
- Each cell is one run. It is not an average. A run in messages mode sends no sampling setting, so
  two runs of the same cell can differ. The cell A8 below shows the size of that difference.
  [How much one run varies](#how-much-one-run-varies) measures it for one cell.
- The interval of an accuracy is a Wilson 95 percent interval. The test of a paired difference is
  the exact McNemar test on the questions where two cells differ. The interval of a paired
  difference comes from 2,000 bootstrap resamples of the questions with seed 7. The script
  [`compare_runs.py`](../benchmarks/locomo/scripts/compare_runs.py) computes it.
- Every row names its settings. The setting names are `--k`, `--max-chars` (or the budget
  `MEMORY_INJECTION_MAX_CHARS`), the session cap `MEMORY_MAX_PER_SESSION`, the selection mode,
  `--speakers`, `--ingest`, `--reader-prompt` and the fusion constant `MEMORY_FUSION_RRF_K`.

Two options of `qa_bench` save work on a repeat run. The option `--reuse` loads a case from a finished store instead of building it again. It has the modes `auto`, `partial` and `never`. The default is `auto`. It loads each case that a compatible store holds, builds the other cases, and refuses to start on a near match. The option `--embedding-cache PATH` sets the SQLite file that holds the vectors of the local embedder. A repeat run then embeds only new texts. The cache is on by default for the local embedder. When you set no path, the runner takes the file from `MEMORY_EMBEDDING_CACHE_PATH`, or else uses `embeddings.sqlite3` in the bench cache directory. The value `off` turns the cache off for the run. The section [Reusing finished cases](../memtrunk_benchmarks/README.md#reusing-finished-cases) has the full rules for `--reuse`. The section [The embedding cache](../memtrunk_benchmarks/README.md#the-embedding-cache) has the full rules for the cache.

| Arm | Questions | Where the result is |
|-----|-----------|---------------------|
| LoCoMo, raw turns | 1,540 | The `grid-raw` rows in [the gate grid](#what-the-gate-grid-measured) and the cell A4 <!-- QA-RESULTS: locomo-raw --> |
| LoCoMo, consolidated | 1,540 | The `grid-cons` rows in [the gate grid](#what-the-gate-grid-measured) and the rows of [What moved the score on LoCoMo](#what-moved-the-score-on-locomo) <!-- QA-RESULTS: locomo-consolidated --> |
| LongMemEval_S, raw turns | 500 | 73.27% (mean of three runs: 369, 365 and 365 of 500) with the gate on and the score packer, and 80.53% (404, 399 and 405 of 500) with the gate off. These runs are from before the density default of memtrunk-memory 0.28.0. The opt-in chat-history profile is not the product default. It scored 82.27% (415, 411 and 408 of 500) with the gate on and 85.80% (426, 428 and 433 of 500) with the gate off. Product render. The tables below have the numbers. <!-- QA-RESULTS: longmemeval-s-raw --> |
| LongMemEval_S, consolidated, stratified subset of 210 questions (`--sample-per-type 30 --seed 0`) | 210 | not measured yet <!-- QA-RESULTS: longmemeval-s-consolidated-subset --> |
| LongMemEval_S, consolidated, stratified subset of 70 questions (`--sample-per-type 10 --seed 0`) | 70 | 56 of 70 correct (80.00%, 95% interval 69.2 to 87.7). Mode `llm`, two runs. The second run scored 59 of 70. Not comparable with the 500-question rows. See the [LongMemEval README](../benchmarks/longmemeval/README.md#qa-results-of-the-llm-mode-on-a-70-question-subset). <!-- QA-RESULTS: longmemeval-s-consolidated-subset-70 --> |
| LongMemEval_S, consolidated, all 500 questions | 500 | Density packer 402, 402 and 402 correct (80.40%). Score packer 401, 389 and 388 (mean 392.7, 78.53%). Mode `llm`, six runs. The paired tests do not show a difference at the 0.05 level for the majority of the three runs (p 0.071). See the [LongMemEval README](../benchmarks/longmemeval/README.md#packer-comparison-score-order-and-density-order). <!-- QA-RESULTS: longmemeval-s-consolidated-500 --> |

The consolidated LongMemEval_S arm has six runs on all 500 questions and two runs on a subset of 70 questions. One partial run covers 325 questions. The subset rows are not comparable with the rows on 500 questions.

The raw arm on 500 questions has twelve committed runs with the product render. Six use the default settings and the score packer, the shipped default before memtrunk-memory 0.28.0. They are the gate on three times (369, 365 and 365 of 500) and the gate off three times (404, 399 and 405 of 500). Six use the opt-in chat-history profile. They are the gate on three times (415, 411 and 408 of 500) and the gate off three times (426, 428 and 433 of 500). The tables show the first run of each arm.

Twelve more runs on 500 questions compare the score packer with the density packer. Six are of the raw arm and six are of the consolidated arm, with three runs for each packer. On the raw arm the packers show no difference in accuracy at the 0.05 level (p from 0.43 to 1 for each run). On the consolidated arm the density packer has 402 correct in all three runs, and the score packer has 401, 389 and 388.

On the consolidated arm the paired tests of the three runs have p 1, 0.053 and 0.034. The three tests use the same questions, and the score runs alone span 388 to 401 correct. The paired test of the majority of the three runs has p 0.071. So the data show a direction, and they do not show a difference at the 0.05 level. The [LongMemEval README](../benchmarks/longmemeval/README.md#packer-comparison-score-order-and-density-order) has the tables and the limits.

Twelve LoCoMo runs on 1,540 questions compare the two packers in the same way. In raw mode the density packer has 1,190, 1,201 and 1,197 correct, and the score packer has 1,237, 1,252 and 1,240. The paired p values are 0.0002, below 0.0001 and 0.0009. The majority of three runs has p below 0.0001. The density packer scores significantly lower on LoCoMo in raw mode.

In consolidated mode the density packer has 1,301, 1,301 and 1,307 correct, and the score packer has 1,311, 1,303 and 1,312. The paired p values are 0.38, 0.92 and 0.68, and the majority of three runs has p 0.59. The data show no difference at the 0.05 level. The [LoCoMo README](../benchmarks/locomo/README.md#packer-comparison-score-order-and-density-order) has the tables and the limits. The [benchmarks README](../benchmarks/README.md#packer-comparison-across-the-corpora) has the four results side by side.

The default settings with the score packer score 73.3 percent on LongMemEval_S with the gate on. The density packer became the default in memtrunk-memory 0.28.0. The packer comparison above found no proven gain for it. No committed raw run of LongMemEval_S measures the density packer with the default settings, because the raw density runs use the chat-history profile.

The gate is for the memories of coding sessions. On a chat-history benchmark it delivers few rows, about 11 for each question. A block with few rows can miss the row that holds the answer. The gate is MemTrunk's own layer. The gate alone decides the default size of the context.

The [LongMemEval README](../benchmarks/longmemeval/README.md#repeat-runs) lists the mean and the range of the runs. Its section [Stronger models](../benchmarks/longmemeval/README.md#stronger-models) pairs one run with a stronger reader and judge. That pair uses the default settings. The reader gets the block of the recall tool. The reader and the judge are `claude-haiku-5-5`.

| Arm | Preset | Runs | Mean | Range | All 500 questions, first run | Reader prompt tokens per question, mean of the runs | Total cost USD for the three runs |
|---|---|---|---|---|---|---|---|
| Shipped default, gate on | `raw-product-gate-on` | 3 | 73.27% | 365 to 369 of 500 | 369 of 500 | 4,675.4 | 1.12 |
| Shipped default, gate off | `raw-product-gate-off` | 3 | 80.53% | 399 to 405 of 500 | 404 of 500 | 8,996.1 | 1.80 |
| Chat-history profile (opt-in, not the product default), gate on | `raw-product-gate-on-chat` settings | 3 | 82.27% | 408 to 415 of 500 | 415 of 500 | 5,529.1 | 1.27 |
| Chat-history profile (opt-in, not the product default), gate off | `raw-product-gate-off-chat` settings | 3 | 85.80% | 426 to 433 of 500 | 426 of 500 | 9,399.1 | 1.87 |

The table takes every number from `metrics.json` of the committed runs. The mean and the range are
over the three runs of an arm. The reader prompt tokens are the mean of the three run means. The
cost is the sum of the three runs. The profile rows are not the product default.

The label shipped default in this table and in the tables below names the default settings of
memtrunk-memory 0.18.0 and 0.18.1. These runs packed in score order. The density packer became the
default in 0.28.0, so the label does not name the current default.

The reader prompt of the product render holds 4,692.5 tokens for each question in the first run of the shipped default with the gate on. A run of 500 questions costs 0.37 USD for the reader and the judge. Your cost depends on your memories and on the size of your prompts.

<!-- results:begin history benchmark=longmemeval table=pa-main -->
| Run | All 500 questions | Answerable, 470 questions | Reader prompt tokens per question, mean | Total cost USD | Write-path LLM calls |
|---|---|---|---|---|---|
| Shipped default, gate on (`raw-product-gate-on`) | 73.80% (369 of 500) [69.8, 77.5] | 72.77% (342 of 470) [68.6, 76.6] | 4,692.5 | 0.37 | 0 |
| Shipped default, gate off (`raw-product-gate-off`) | 80.80% (404 of 500) [77.1, 84.0] | 79.79% (375 of 470) [75.9, 83.2] | 8,996.6 | 0.60 | 0 |
| Chat-history profile (opt-in, not the product default), gate on | 83.00% (415 of 500) [79.5, 86.0] | 82.34% (387 of 470) [78.6, 85.5] | 5,529.6 | 0.42 | 0 |
| Chat-history profile (opt-in, not the product default), gate off | 85.20% (426 of 500) [81.8, 88.0] | 84.89% (399 of 470) [81.4, 87.8] | 9,399.1 | 0.62 | 0 |
<!-- results:end -->

<!-- results:begin history benchmark=longmemeval table=pa-main-paired -->
| Question type (questions) | Gate on % | Gate off % | Difference, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|
| All questions (500) | 73.80 | 80.80 | +7.00 [+3.80, +10.20] | 54 / 19 | < 0.0001 |
<!-- results:end -->

In this table, Difference is the Gate off column minus the Gate on column, in points. A positive value means the gate-off run scores higher. Gained counts the questions that only the gate-off run answers right. Lost counts the questions that only the gate-on run answers right.

In the local engine the gate is on by default. It needs the local embedder, the model in the cache,
NumPy and a verified weights file. The HTTP memory service and a lexical-only install run with the
gate off.

On LongMemEval_S the run with the gate on scores 73.80 percent and the
run with the gate off scores 80.80 percent. The runner set the gate explicitly in both runs, and both used a recall deadline of 60 seconds. The other runs of both arms did the same. The gate-on runs packed in score order.

The difference, gate off minus gate on, is +7.00 points
with a 95 percent interval of +3.80 to +10.20. The gate-off run is right alone on 54 questions. The
gate-on run is right alone on 19. The exact sign test gives p < 0.0001.

By question type, gate off minus gate on is, in points: knowledge-update +2.78,
multi-session +6.61, single-session-assistant +0.00, single-session-preference +3.33,
single-session-user +7.81 and temporal-reasoning +13.39. The 30 abstention questions are a separate
bucket: +6.67. The
[LongMemEval README](../benchmarks/longmemeval/README.md#qa-results-with-the-product-render) shows the
intervals.

The gate-on run recalls 10.6 rows for each question. The gate-off run recalls 151.3 rows.

The block of the recall tool has 13,164 characters on average over all 500 questions with the gate
on. The 21 empty blocks count as 0. The mean over the 479 blocks that are not empty is 13,741.5
characters. With the gate off, every block has 25,404 to 25,440 characters. The reader prompt has 4,692.5 tokens with the gate on and 8,996.6 with
the gate off. So the gate sends about half of the context.

### The chat-history profile (opt-in)

The chat-history profile is not the product default. It is opt-in and off unless you set it. It is not tuned for coding sessions. The four settings change the block of the local engine. The presets `raw-product-gate-on-chat` and `raw-product-gate-off-chat` of the [LongMemEval README](../benchmarks/longmemeval/README.md#the-chat-history-profile-opt-in) state them. The committed runs of the profile ran before these presets existed. Their manifests record the same settings.

Every benchmark run with the gate on names its packer mode with `--packer-mode score` or `--packer-mode density`, and the manifest records it as `packerMode`. The runs in this page ran before memtrunk-memory 0.28.0. They packed in score order, and their manifests have no `packerMode`. To repeat one of them, add `--packer-mode score` to the command.

1. **A floor of 30 rows** (`MEMORY_SELECTION_KEEP_FLOOR=30`). A gate may keep 1 to 29 rows. Then the
   next rows of the recall fill the block up to 30. A gate that keeps no row stays empty.

2. **A row limit of 500 characters** (`MEMORY_INJECTION_MAX_ROW_CHARS=500`). The limit applies to
   each captured turn. A digest, a fact and a document row keep the old limit. The first 3 turns of
   the block keep the old limit too (`MEMORY_INJECTION_ROW_CAP_EXEMPT_ROWS=3`).

3. **An excerpt** (`MEMORY_INJECTION_ROW_EXCERPT=true`). A turn that the limit cuts shows the part
   around the words of the question, not its first characters.

The settings are opt-in and off by default, also in the local engine. The gate alone decides how
many rows reach the block. A block that holds rows below the threshold of the gate is not the
behavior of the product.

The settings are one bundle for chat-history memories. They are not tuned
for coding sessions. To turn them on, set the four variables in the environment of the hook or the
`memtrunk mcp` command. `qa_bench` takes `--keep-floor`, `--max-row-chars`, `--row-excerpt` and
`--row-exempt-rows`. The HTTP memory service and the proxy keep the off values.

With the gate on, the profile scores 82.27 percent (the mean of 415, 411 and 408 of 500). The default settings with the score packer score 73.27 percent. With the gate off, the profile scores 85.80 percent (426, 428 and 433). The default settings with the score packer score 80.53 percent with the gate off.

The profile costs reader tokens. With the gate on, the reader prompt holds 5,529.6 tokens for each question in the first run. The shipped default held 4,692.5. That is 1.18 times as many, about 18 percent more. A run of 500 questions costs 0.42 USD for the reader and the judge. The shipped default cost 0.37 USD.

The first run of the profile with the gate on scores 83.00 percent. The first run with the gate off scores 85.20 percent. The difference, gate off minus gate on, is +2.20 points with a 95 percent interval of -0.40 to +5.00. The gate-off run is right alone on 30 questions. The gate-on run is right alone on 19. The exact sign test gives p = 0.15.

The gate-on run of the profile recalls 28.9 rows for each question. The block has 15,213 characters on average over all 500 questions. The [LongMemEval README](../benchmarks/longmemeval/README.md#the-chat-history-profile-opt-in) has the tables by question type.

The gate is for the memories of coding sessions. LoCoMo and LongMemEval measure recall from chat
histories. In these benchmarks the runner writes all rows of a case in one ingest, so the gate sees
almost no age difference between rows. The results are not what the gate sees in an install.

On LoCoMo, the committed gate grid compares the gate on and off at an 8,000-character budget with
reader prompt v2. The two canonical LoCoMo runs have the gate on, and the repository holds no canonical LoCoMo run with the gate off.

On the consolidated corpus, no pair differs at the 0.05 level. On the raw corpus, the
gate-on cell scores lower at `k` 10 and 25 and higher at `k` none. The pair at `k` 50 does not differ.
The p value of 0.045 at `none` is one of eight pairs, with no correction for that. See
[What the gate grid measured](#what-the-gate-grid-measured).

To turn the gate off, set `MEMORY_LOCAL_SELECTION=off` in the environment of the process that runs
the hooks and the MCP server. For example, run `export MEMORY_LOCAL_SELECTION=off` before you start Claude Code.

This page does not check how Claude Code passes the shell environment to a stdio MCP
server. Restart Claude Code after the change, so that the MCP server starts again. A stdio server
entry can carry the variable with `-e`: `claude mcp add NAME -e MEMORY_LOCAL_SELECTION=off -- COMMAND`.
That form comes from the help of `claude mcp add`. [Turn the gate on or off](relevance-gate.md#turn-the-gate-on-or-off) has the rules.

The LoCoMo cells in the sections below ran on earlier states of the runner. The runner now stores
the image captions of LoCoMo for each ingest. The option `--from-run` refuses a stored corpus
without captions. The cells `grid-raw`, `grid-cons`, A1, A2, A3 and A8 hold no captions, so you cannot
repeat them exactly. A new run gives other numbers. The commands show the options and the settings.

Set the endpoint and the models once. Keep the key in a file with mode `0600`. The runner never
accepts a key on the command line.

```bash
export MEMTRUNK_QA_PROTOCOL=anthropic
export MEMTRUNK_QA_BASE_URL=https://api.anthropic.com/v1
export MEMTRUNK_QA_AUTH_STYLE=x-api-key
export MEMTRUNK_QA_API_KEY_FILE=path/to/key-file
export MEMTRUNK_QA_READER_MODEL=<your-reader-model>
export MEMTRUNK_QA_JUDGE_MODEL=<your-judge-model>
export MEMORY_EMBEDDING_PROVIDER=local
export MEMORY_RERANKER_PROVIDER=none
```

The consolidated arms run `--preflight` first. Then each arm is one command. Use
`memtrunk_benchmarks/run_qa.sh` to start a run in its own session, as the
[benchmark document](../memtrunk_benchmarks/README.md#qa-accuracy-benchmark-qa_bench) describes.

```bash
python -m memtrunk_benchmarks.qa_bench --benchmark locomo --dataset locomo10.json \
  --out runs/locomo-raw --yes
python -m memtrunk_benchmarks.qa_bench --benchmark locomo --dataset locomo10.json \
  --consolidate --out runs/locomo-consolidated --yes
python -m memtrunk_benchmarks.qa_bench --benchmark longmemeval --dataset longmemeval_s.json \
  --out runs/longmemeval-raw --yes
python -m memtrunk_benchmarks.qa_bench --benchmark longmemeval --dataset longmemeval_s.json \
  --consolidate --sample-per-type 30 --seed 0 --out runs/longmemeval-consolidated --yes
```

## Reproduce the numbers and the gate grid

A real `qa_bench` run is paid. The reader, the judge and the optional summarizer call a model that
you pay for. Run the estimate first. It makes no network call and no model call.

1. Print the estimate for a dataset. The table lists the LLM calls, the input tokens and the output
   tokens of each stage. Add `--price-in` and `--price-out` to get a cost. The prices are USD for each
   million tokens, one flag for each role. The values below are examples.

   ```bash
   python -m memtrunk_benchmarks.qa_bench --benchmark locomo --dataset locomo10.json --estimate \
     --price-in reader=0.10 --price-in judge=0.10 --price-out reader=0.50 --price-out judge=0.50
   ```

   The estimate counts each call once and has no allowance for retries. The runner repeats a call that
   fails, so the real spend can be higher. The token counts rest on 4 characters for each token unless
   you pass `--chars-per-token`.

2. Set the endpoint and the models, as in the block above. Then check the endpoint with a few fixed
   calls. This step is paid, but small.

   ```bash
   python -m memtrunk_benchmarks.qa_bench --preflight --out runs/locomo-raw \
     --benchmark locomo --dataset locomo10.json
   ```

3. Start the run. `run_qa.sh` runs it in its own session. Run the same command again to resume.

   ```bash
   bash memtrunk_benchmarks/run_qa.sh runs/locomo-raw --benchmark locomo \
     --dataset locomo10.json --yes --require-preflight
   ```

4. To cap the spend, add `--max-total-tokens N`. The run stops cleanly when the replies report more
   than N tokens. To test a subset, add `--limit N` or `--sample-per-type N` with `--seed`.

The gate grid runs one corpus and several arms. Each arm differs in the recall stage only. The grid
sets the gate off and on for each count `k`. A real grid needs `--max-chars` and `--max-total-tokens`.
The cap applies to each cell.

```bash
# Free: print the table of cells and exit.
python -m memtrunk_benchmarks.qa_bench --benchmark locomo --dataset locomo10.json --grid \
  --grid-selector off,on --grid-k 10,25,50 --max-chars 8000 --out runs/locomo-grid --estimate
# Paid: read the table, then start the grid.
python -m memtrunk_benchmarks.qa_bench --benchmark locomo --dataset locomo10.json --grid \
  --grid-selector off,on --grid-k 10,25,50 --max-chars 8000 --max-total-tokens N \
  --out runs/locomo-grid --yes
```

The grid has six cells: `off-k10`, `on-k10`, `off-k25`, `on-k25`, `off-k50` and `on-k50`. Add `none`
to `--grid-k` for a cell `on-knone`, where the character budget is the only ceiling. A published
table must name `--k`, `--max-chars`, the selection mode and the hash of the weights file for each
arm. The [benchmark document](../memtrunk_benchmarks/README.md#the-selection-arm-and-the-grid) lists
every option and every field of the result.

## What the gate grid measured

The grid ran twice on LoCoMo: `grid-cons` on a consolidated corpus and `grid-raw` on raw turns.
Every cell used these settings:

- The budget was 8,000 characters (`--max-chars 8000`) and the session cap was 3.
- The fusion constant was 60. The reader prompt was v2.
- The runs stored no image captions. The speaker mode was `role` and the ingest mode was `bench`.
- The `on` cells used one weights file. Its SHA-256 starts with `490ea04ba831`.

This command reproduces the settings on the current runner. It sets the session cap and the fusion
constant, because the local engine defaults differ. It names `--reader-prompt v2`, because the
default is now v3. Leave out `--consolidate` for `grid-raw`.

```bash
MEMORY_MAX_PER_SESSION=3 MEMORY_FUSION_RRF_K=60 \
  python -m memtrunk_benchmarks.qa_bench --benchmark locomo --dataset locomo10.json --grid \
  --grid-selector off,on --grid-k 10,25,50,none --max-chars 8000 --max-total-tokens N \
  --consolidate --reader-prompt v2 --out runs/locomo-grid-cons --yes
```

The table gives the accuracy of each cell (correct answers of 1,540). The last columns compare the
`on` cell with the `off` cell at the same `k`. The row `none` compares `on-knone` with `off-k50`,
because the grid has no `off-knone` cell. "Gained" counts the questions that only the `on` cell
answered correctly. "Lost" counts the questions that only the `off` cell answered correctly.

<!-- results:begin history benchmark=locomo table=grid -->
| Corpus | `k` | `off` | `on` | `on` minus `off`, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|---|
| `grid-cons` | 10 | 68.12% (1,049) | 69.09% (1,064) | +0.97 [-0.97, +2.92] | 117 / 102 | 0.34 |
| `grid-cons` | 25 | 72.92% (1,123) | 73.38% (1,130) | +0.45 [-1.17, +2.01] | 83 / 76 | 0.63 |
| `grid-cons` | 50 | 73.51% (1,132) | 73.96% (1,139) | +0.45 [-1.04, +2.01] | 79 / 72 | 0.63 |
| `grid-cons` | none | (`off-k50`) | 73.77% (1,136) | +0.26 [-1.23, +1.75] | 70 / 66 | 0.8 |
| `grid-raw` | 10 | 63.25% (974) | 60.13% (926) | -3.12 [-4.81, -1.36] | 69 / 117 | 0.00053 |
| `grid-raw` | 25 | 67.47% (1,039) | 65.06% (1,002) | -2.40 [-3.83, -0.97] | 46 / 83 | 0.0014 |
| `grid-raw` | 50 | 66.62% (1,026) | 67.40% (1,038) | +0.78 [-0.65, +2.14] | 65 / 53 | 0.31 |
| `grid-raw` | none | (`off-k50`) | 68.18% (1,050) | +1.56 [+0.19, +3.05] | 78 / 54 | 0.045 |
<!-- results:end -->

What the grid shows:

- On the consolidated corpus, no pair of cells differs at the 0.05 level.
- On the raw corpus, the `on` cell scores lower than the `off` cell at `k` 10 and 25. It scores
  higher at `none` with p = 0.045. The `k` 50 pair does not differ at the 0.05 level.
- Each pair is one pair of runs. The table holds eight pairs, and the p values have no correction
  for that.

The grid measured these cells and nothing else. It is the only LoCoMo measurement of the gate that this
repository holds. It makes no claim about other budgets, other thresholds or other data. The gate
stays on by default for the local engine.

## What moved the score on LoCoMo

The table follows one consolidated corpus from the grid to the later cells. Every row uses
`--k 50`, the gate off, the ingest mode `bench`, reader prompt v2 and fusion constant 60. The column
"Settings" names the rest.

"No `--max-chars`" means that the manifest has no `maxChars`. The reader then gets every row that
recall returns. The manifests of these cells do not record the session cap. The cap in the table is
the value that the run set in `MEMORY_MAX_PER_SESSION`, or 3 when it set none.

<!-- results:begin history benchmark=locomo table=moved -->
| Cell | Settings | Accuracy and 95% interval | What changed | Compared with | Paired difference | Gained / lost | p |
|---|---|---|---|---|---|---|---|
| `grid-cons` `off-k50` | 8,000 chars, cap 3, no captions, `role` | 73.51% (1,132) [71.2, 75.7] | The start. One consolidated corpus from the grid. |  |  |  |  |
| A1 | no `--max-chars`, cap 3, no captions, `role` | 76.17% (1,173) [74.0, 78.2] | Same corpus. The `--max-chars` option is gone. | `grid-cons` `off-k50` | +2.66 [+1.49, +3.90] | 73 / 32 | < 0.0001 |
| A3 | no `--max-chars`, cap 0, no captions, `role` | 77.99% (1,201) [75.8, 80.0] | Same corpus. The session cap is 0. | A1 | +1.82 [+0.52, +3.12] | 66 / 38 | 0.0078 |
| A2 | 8,000 chars, cap 0, no captions, `role` | 74.68% (1,150) [72.4, 76.8] | Same corpus. A3 with `--max-chars 8000`. | A3 | -3.31 [-4.68, -1.88] | 37 / 88 | < 0.0001 |
| A5 | 8,000 chars, cap 3, captions, `role` | 75.97% (1,170) [73.8, 78.0] | A new ingest with image captions and new digests. | A3 | -2.01 [-4.03, -0.26] | 95 / 126 | 0.043 |
| A9 | no `--max-chars`, cap 0, captions, `role` | 79.87% (1,230) [77.8, 81.8] | The corpus of A5. The `--max-chars` option is gone and the cap is 0. | A5 | +3.90 [+2.40, +5.32] | 94 / 34 | < 0.0001 |
| A10 | no `--max-chars`, cap 0, captions, `--speakers name` | 80.45% (1,239) [78.4, 82.4] | A new ingest that captures both speakers by name. It has new digests. | A9 | +0.58 [-1.04, +2.21] | 77 / 68 | 0.51 |
| H10-off | no `--max-chars`, cap 0, captions, `role` | 79.35% (1,222) [77.3, 81.3] | The corpus of A5 in a store 10 times larger. The store holds the other nine conversations too. | A9 | -0.52 [-1.82, +0.78] | 51 / 59 | 0.5 |
| A8 | 8,000 chars, cap 3, no captions, `role` | 74.35% (1,145) [72.1, 76.5] | The settings of the start, with a fresh run of the digest writer. | `grid-cons` `off-k50` | +0.84 [-0.91, +2.60] | 100 / 87 | 0.38 |
<!-- results:end -->

In this table, Paired difference is the row minus the Compared with run, in points, and a positive value means the row scores higher.

What the rows show:

- On one corpus, A1 drops `--max-chars` and gains 2.66 points. A3 also drops the session cap and
  gains 1.82 more. A2 sets `--max-chars 8000` on A3 again and loses 3.31 points.
- A5 differs from A3 in four ways at once: captions, new digests, the 8,000-character budget and
  the cap 3. The pair cannot separate them. A9 reads the A5 corpus with the two settings of A3. It
  scores above A3. The table after the list gives the pair.
- The named speakers (A10) and the larger store (H10-off) do not differ from A9 at the 0.05 level.
  In H10-off, part of the delivered rows came from the other nine conversations. The share is not
  reproducible from this folder: the committed rows hold no map from a delivered row to its
  conversation.
- A8 repeats the settings of the start with a fresh run of the digest writer. It differs by +0.84
  points, which is not significant. It is one measurement of the run-to-run difference.

A9 against A3:

<!-- results:begin history benchmark=locomo table=a9-a3 -->
| Cell | Accuracy and 95% interval | Compared with | Paired difference | Gained / lost | p |
|---|---|---|---|---|---|
| A9 | 79.87% (1,230) [77.8, 81.8] | A3 | +1.88 [+0.26, +3.51] | 94 / 65 | 0.026 |
<!-- results:end -->

In this table, Paired difference is A9 minus A3, in points, and a positive value means A9 scores higher.

These commands repeat the cells that have captions. On the current runner, the budget without
`--max-chars` is 24,000 characters, and the reader still gets every row that recall returns. The
`--from-run` option copies a finished corpus, so the second command of A9 reads it again. No runner
option builds the larger store of H10-off. That cell used a copy of the A5 store in which all ten
conversations belong to one user.

```bash
# These rows read with reader prompt v2, so each command names it.
# A5: a consolidated ingest with image captions.
MEMORY_MAX_PER_SESSION=3 MEMORY_FUSION_RRF_K=60 \
  python -m memtrunk_benchmarks.qa_bench --benchmark locomo --dataset locomo10.json \
  --consolidate --k 50 --max-chars 8000 --reader-prompt v2 --out runs/a5 --yes
# A9: copy the corpus of A5, then read it again without --max-chars and with cap 0.
MEMORY_MAX_PER_SESSION=0 MEMORY_FUSION_RRF_K=60 \
  python -m memtrunk_benchmarks.qa_bench --benchmark locomo --dataset locomo10.json \
  --from-run runs/a5 --out runs/a9 --k 50 --reader-prompt v2
MEMORY_MAX_PER_SESSION=0 MEMORY_FUSION_RRF_K=60 \
  python -m memtrunk_benchmarks.qa_bench --benchmark locomo --dataset locomo10.json \
  --out runs/a9 --k 50 --reader-prompt v2 --resume --stages recall,read,judge,report --yes
# A10: a new consolidated ingest with both speakers named.
MEMORY_MAX_PER_SESSION=0 MEMORY_FUSION_RRF_K=60 \
  python -m memtrunk_benchmarks.qa_bench --benchmark locomo --dataset locomo10.json \
  --consolidate --speakers name --k 50 --reader-prompt v2 --out runs/a10 --yes
```

## How the benchmark differs from a real session

The runner ingests a conversation through the same tools as a client. Four things still differ from
a real session. Each one is a measured observation. It comes from the cells above or from the study
of the 339 questions that A3 answered wrongly. Some of the figures in this list
come from that study and from the memory text of the stores. The committed rows do not hold those, so
they are not reproducible from this folder. The mean delivered rows of A3 and A2 are in the table
after the list.

- **The reader sees more than the block.** With the gate off, the runner gives the reader every
  row that recall returns. The product block stops at the character budget. A2 has the same
  corpus as A3 and `--max-chars 8000`. It gave its reader fewer rows and scored 3.31 points lower.
- **A remembered turn has no timestamp.** `memory_remember` stores no timestamp, so the named copy
  of each turn gets the ingest time. In the replay, 200 of the 1,540 questions had a time window.
  The window filter applied to 164 of them. The named copies fell out of 2023 windows, and the
  filter dropped 23 evidence turns of the failed questions. The failure rate was 25.6 percent with
  the filter applied, 30.6 percent with the fallback and 21.3 percent with no window.
- **The store holds each turn twice.** `memory_remember` stores a named copy and
  `memory_capture_turn` stores a captured copy. Second copies of an already delivered turn were
  9.2 percent of the delivered rows.
- **The second speaker has the role `assistant`.** The digest writer reads lines of the form
  `[ts] role: content` with no speaker names. So it reads the second speaker as an AI persona. Of
  the 272 digests of A3, 58 hold "the assistant" or an assistant replied, and 29 hold "persona".
  With `--speakers name` (the A10 corpus), 1 of 272 digests holds "assistant" and 17 hold
  "persona". The A5 corpus has 82 and 39.

Mean delivered rows of A3 and A2:

<!-- results:begin history benchmark=locomo table=delivered -->
| Cell | Mean delivered rows | Accuracy and 95% interval |
|---|---|---|
| A3 (gate off, no `--max-chars`) | 51.16 | 77.99% (1,201) [75.8, 80.0] |
| A2 (gate off, `--max-chars 8000`) | 28.02 | 74.68% (1,150) [72.4, 76.8] |
<!-- results:end -->

## A hook-shaped ingest row

`--ingest hook` stores the turns through the hook capture path. The runner captures each turn and
enriches it in process, as a hook-only install does. The row A7 uses raw turns, `--k 50`,
`--max-chars 8000`, cap 3, captions, `role`, the gate off, reader prompt v2 and fusion constant 60.
A4 has the same settings with the benchmark ingest.

<!-- results:begin history benchmark=locomo table=hook -->
| Cell | Ingest | Accuracy and 95% interval | Compared with | Paired difference | Gained / lost | p |
|---|---|---|---|---|---|---|
| A4 | `bench` | 68.51% (1,055) [66.1, 70.8] |  |  |  |  |
| A7 | `hook` | 60.06% (925) [57.6, 62.5] | A4 | -8.44 [-10.71, -6.23] | 90 / 220 | < 0.0001 |
<!-- results:end -->

In this table, Paired difference is A7 minus A4, in points, and a positive value means A7 scores higher.

```bash
MEMORY_MAX_PER_SESSION=3 MEMORY_FUSION_RRF_K=60 \
  python -m memtrunk_benchmarks.qa_bench --benchmark locomo --dataset locomo10.json \
  --ingest hook --k 50 --max-chars 8000 --reader-prompt v2 --out runs/a7 --yes
```

A7 measures how well a recall answers questions about turns that came in through the hook capture
path. It does not measure real coding sessions. LoCoMo holds conversations between two people, and
its questions use the names of the speakers.

A7 differs from A4 in several ways at once. It stores no speaker names, only the role, and one copy
of each turn. It uses another timestamp format and order. It does not store the turns that are
shorter than the floor of 20 characters (`MEMORY_MIN_CONTENT_CHARS`). The two cells cannot separate these causes. Do not read A7 as the score of the product.

## Rows at the shipped local defaults

The headline row of MemTrunk on LoCoMo is D2v3. It scores 83.90 percent (1,292 of 1,540 questions,
Wilson interval 82.0 to 85.6). Its repeat scores 84.48 percent (1,301). About 79 of 1,540 questions
flip between two runs with the same settings, so the repeat differs by +0.58 points (44 gained, 35 lost,
p = 0.37). D2v3 uses the shipped local defaults: the gate on, `k` 150, a budget of 24,000
characters, session cap 0 and fusion constant 10. It reads a consolidated corpus with both speakers
named and with image captions. The reader prompt is v3. The reader and the judge are
`claude-haiku-5-5`, and the runner sets no effort. Reader prompt v3 answers more unsupported
questions. On the 446 category 5 questions, v3 refuses correctly in 72.65 percent (324), against
82.29 percent (367) for v2. Over categories 1 to 5 together, the two prompts score the same, 80.51
against 80.41 percent. We measured these category 5 figures on the A9 recall (gate off, `k` 50). No
category 5 run exists on the recall of D2v3. Public LoCoMo numbers leave out category 5, and so
does this headline.

The row D2, with reader prompt v2, stays in the table as the v2 row.

These rows use the defaults of the local engine: a budget of 24,000 characters, a session cap of 0
and the gate on. The default fusion constant is 10, and the default `k` is 150. The runner default
for `--k` was 50 when D1 and C1 ran, so those two cells name `k` 50.

D1 ran before the fusion setting existed, so it used fusion constant 60. D2 and C1 used constant 10.
So D1 and D2 differ in the fusion constant as well as in `k`. Every row reads with reader prompt v2,
except the rows D2v3 and NZ, which read with v3. The column "Cell" names the prompt. See
[Reader prompt v3](#reader-prompt-v3).

<!-- results:begin history benchmark=locomo table=defaults -->
| Cell | Corpus | Settings | Accuracy and 95% interval | Compared with | Paired difference | Gained / lost | p |
|---|---|---|---|---|---|---|---|
| D1 (v2) | A5 | `--selection on`, `k` 50, constant 60, `role` | 79.16% (1,219) [77.1, 81.1] | A9 | -0.71 [-2.21, +0.78] | 62 / 73 | 0.39 |
| D2 (v2) | A10 | `--speakers name --selection on`, `k` 150 | 80.84% (1,245) [78.8, 82.7] | A10 | +0.39 [-1.04, +1.75] | 59 / 53 | 0.64 |
| D2 (v2) | A10 | as above | as above | C1 | +1.04 [-0.39, +2.40] | 70 / 54 | 0.18 |
| C1 (v2) | A10 | `--speakers name --selection off`, `k` 50 | 79.81% (1,229) [77.7, 81.7] | A10 | -0.65 [-1.82, +0.52] | 36 / 46 | 0.32 |
| **D2v3 (v3, headline)** | A10 | as D2, with reader prompt v3 | 83.90% (1,292) [82.0, 85.6] | D2 | +3.05 [+1.69, +4.29] | 75 / 28 | < 0.0001 |
| NZ (v3, repeat of D2v3) | A10 | as D2v3 | 84.48% (1,301) [82.6, 86.2] | D2v3 | +0.58 [-0.52, +1.69] | 44 / 35 | 0.37 |
<!-- results:end -->

In this table, Paired difference is the row minus the Compared with run, in points, and a positive value means the row scores higher.

The gate weights of D1 and D2 are the file that the package ships (its SHA-256 starts with
`490ea04ba831`). A9 and A10 are the older cells of the table above. They have the gate off, no
`--max-chars` and fusion constant 60. C1 differs from A10 in the fusion constant only, 10 against
60.

- **Same number, different runs.** D2 scores 80.84 percent (1,245 of 1,540 questions). The block
  "Earlier MemTrunk results that you cannot reproduce here" holds a row with the same number from an
  external evaluation. The two numbers match by coincidence. They come from different runs.
- **The fusion constant.** In a replay, constant 10 raised evidence-turn recall in the top 50. See
  [What the failure analysis found](#what-the-failure-analysis-found). The replay figures are not
  reproducible from this folder. The reader accuracy of C1
  shows no gain over A10 in this run. The pair differs by -0.65 points, with p = 0.32.
- **What D2 delivered.** The table after this list gives the pool, the kept and delivered rows, the
  characters and the tokens of the reader and the judge. The maximum of the block is the budget of
  24,000 characters plus the header of about 1,440.
- **Other deployments.** The HTTP memory service keeps the class defaults: budget 8000, session cap
  3, default `k` 10, maximum `k` 50 and fusion constant 60. Only the local engine changed.

The sizes of D2, from `metrics.json` of `historical-d2`:

<!-- results:begin metrics run=historical-d2 section=size -->
| Metric | Value |
|---|---|
| `poolRows` | n=1540 mean=141.184 p50=155.000 p90=155.000 p95=160.000 p99=160.000 max=170.000 |
| `keptRows` | n=1540 mean=101.799 p50=111.000 p90=136.000 p95=142.000 p99=148.000 max=155.000 |
| `deliveredRows` | n=1540 mean=77.533 p50=85.000 p90=103.000 p95=109.000 p99=120.000 max=146.000 |
| `deliveredChars` | n=1540 mean=22332.779 p50=25439.000 p90=25440.000 p95=25440.000 p99=25440.000 max=25440.000 |
| `readerChars` | n=1540 mean=19145.018 p50=21883.000 p90=22557.000 p95=22804.000 p99=23349.000 max=23871.000 |
| `readerPromptTokens` | n=1540 mean=7076.089 p50=7966.000 p90=8465.000 p95=8590.000 p99=8760.000 max=8966.000 |
| `readerCompletionTokens` | n=1540 mean=271.838 p50=221.000 p90=496.000 p95=608.000 p99=908.000 max=1869.000 |
| `readerThinkingTokens` | n=1540 mean=208.442 p50=165.000 p90=399.000 p95=503.000 p99=720.000 max=1594.000 |
| `judgePromptTokens` | n=1540 mean=649.042 p50=639.000 p90=695.000 p95=725.000 p99=826.000 max=1132.000 |
| `judgeCompletionTokens` | n=1540 mean=240.082 p50=215.000 p90=358.000 p95=434.000 p99=551.000 max=770.000 |
| `judgeThinkingTokens` | n=1540 mean=176.258 p50=150.000 p90=286.000 p95=362.000 p99=477.000 max=671.000 |
<!-- results:end -->

```bash
qa() { python -m memtrunk_benchmarks.qa_bench --benchmark locomo --dataset locomo10.json "$@"; }
# D1, D2 and C1 read with reader prompt v2, so each command names it.
# D1: read the corpus of A5 with the local defaults, fusion constant 60 and the gate on.
MEMORY_FUSION_RRF_K=60 qa --from-run runs/a5 --out runs/d1 --selection on --k 50 --reader-prompt v2
MEMORY_FUSION_RRF_K=60 qa --out runs/d1 --selection on --k 50 --reader-prompt v2 --resume \
  --stages recall,read,judge,report --yes
# D2: read the corpus of A10 with the shipped defaults, named speakers and the gate on.
qa --from-run runs/a10 --out runs/d2 --speakers name --selection on --reader-prompt v2
qa --out runs/d2 --speakers name --selection on --reader-prompt v2 --resume \
  --stages recall,read,judge,report --yes
# C1: the same corpus with the gate off and `k` 50.
qa --from-run runs/a10 --out runs/c1 --speakers name --selection off --k 50 --reader-prompt v2
qa --out runs/c1 --speakers name --selection off --k 50 --reader-prompt v2 --resume \
  --stages recall,read,judge,report --yes
```

## Reader prompt v3

`--reader-prompt` sets the instruction that the reader gets in the benchmark. The default is v3.
Pass `--reader-prompt v2` to get the older instruction. The change of the default is a
benchmark-method change, not a product change. The product header and every product setting stay as
they were. A new run with no option reads with v3, so its score for the same corpus can differ from
an old run. The text of v2 does not change.

The manifest of each v3 cell holds `prompt_version` 3. The SHA-256 of the v3 prompt starts with
`045beace194f2c26`. The SHA-256 of the v2 prompt starts with `bfa67e118369a505`. Each v3 cell reads
the corpus and the recall settings of a v2 cell. A reader request of D2v3 holds about 3 percent more
prompt tokens than one of D2, because the instruction text of v3 is longer. The recalled memories
are the same. The size tables of D2 and D2v3 hold the token statistics.

<!-- results:begin history benchmark=locomo table=v3rows -->
| Cell | Corpus and settings | Accuracy and 95% interval | Compared with | Paired difference | Gained / lost | p |
|---|---|---|---|---|---|---|
| R3 | As A9, with v3 | 82.79% (1,275) [80.8, 84.6] | A9 | +2.92 [+1.75, +4.09] | 66 / 21 | < 0.0001 |
| C2 | As C1, with v3 | 82.86% (1,276) [80.9, 84.7] | C1 | +3.05 [+1.95, +4.29] | 64 / 17 | < 0.0001 |
| D2v3 | As D2, with v3 | 83.90% (1,292) [82.0, 85.6] | D2 | +3.05 [+1.69, +4.29] | 75 / 28 | < 0.0001 |
<!-- results:end -->

In this table, Paired difference is the row minus the Compared with run, in points, and a positive value means the row scores higher.

D2v3 has the settings of D2: the gate on, `k` 150, fusion constant 10 and named speakers. D2v3
against C2 and against R3:

<!-- results:begin history benchmark=locomo table=v3other -->
| Pair | Paired difference | Gained / lost | p |
|---|---|---|---|
| D2v3 against C2 | +1.04 [-0.32, +2.47] | 66 / 50 | 0.16 |
| D2v3 against R3 | +1.10 [-0.45, +2.60] | 85 / 68 | 0.2 |
<!-- results:end -->

In this table, Paired difference is D2v3 minus the second run of each pair, in points, and a positive value means D2v3 scores higher.

The sizes of D2v3, from `metrics.json` of `historical-d2v3`:

<!-- results:begin metrics run=historical-d2v3 section=size -->
| Metric | Value |
|---|---|
| `poolRows` | n=1540 mean=141.184 p50=155.000 p90=155.000 p95=160.000 p99=160.000 max=170.000 |
| `keptRows` | n=1540 mean=101.788 p50=111.000 p90=136.000 p95=142.000 p99=148.000 max=155.000 |
| `deliveredRows` | n=1540 mean=77.523 p50=85.000 p90=103.000 p95=109.000 p99=120.000 max=146.000 |
| `deliveredChars` | n=1540 mean=22331.856 p50=25439.000 p90=25440.000 p95=25440.000 p99=25440.000 max=25440.000 |
| `readerChars` | n=1540 mean=19145.442 p50=21883.000 p90=22553.000 p95=22813.000 p99=23393.000 max=23871.000 |
| `readerPromptTokens` | n=1540 mean=7277.120 p50=8167.000 p90=8666.000 p95=8793.000 p99=8965.000 max=9167.000 |
| `readerCompletionTokens` | n=1540 mean=306.445 p50=252.000 p90=546.000 p95=670.000 p99=996.000 max=2005.000 |
| `readerThinkingTokens` | n=1540 mean=223.840 p50=181.000 p90=413.000 p95=529.000 p99=769.000 max=1718.000 |
| `judgePromptTokens` | n=1540 mean=668.252 p50=655.000 p90=717.000 p95=763.000 p99=888.000 max=1264.000 |
| `judgeCompletionTokens` | n=1540 mean=242.482 p50=216.000 p90=358.000 p95=440.000 p99=522.000 max=643.000 |
| `judgeThinkingTokens` | n=1540 mean=178.805 p50=153.000 p90=289.000 p95=357.000 p99=454.000 max=571.000 |
<!-- results:end -->

<!-- results:begin history benchmark=locomo table=v3cats -->
| Category (questions) | A9 (v2) | R3 (v3) | C1 (v2) | C2 (v3) | D2 (v2) | D2v3 (v3) |
|---|---|---|---|---|---|---|
| Multi-hop (282) | 65.25 | 69.86 | 67.73 | 70.92 | 72.34 | 78.01 |
| Temporal (321) | 81.00 | 82.24 | 79.13 | 81.93 | 78.50 | 82.24 |
| Open-domain (96) | 38.54 | 55.21 | 34.38 | 48.96 | 41.67 | 52.08 |
| Single-hop (841) | 89.06 | 90.49 | 89.30 | 91.08 | 89.06 | 90.13 |
<!-- results:end -->

Read all v3 rows, C2 and D2v3 too, with two caveats.

- **The open-domain gain is consistent with the judge accepting inferred answers.** No cell
  separates the cause. Rule 6 of the v3 prompt asks the reader to answer from stated facts when they
  lead to an answer. The adversarial check below shows that v3 gives more specific answers.
- **v3 answers more questions that the conversation cannot answer.** The adversarial check used
  LoCoMo category 5, which has 446 questions. It used the store and the recall of A9, both prompts,
  one run each, with `claude-haiku-5-5` as reader and judge. The gold answer of these questions is
  that the conversation cannot answer them. A correct refusal is the right reply.

<!-- results:begin history benchmark=locomo table=refusals-v3 -->
| Prompt | Correct refusals of 446 | 95% interval |
|---|---|---|
| v2 | 82.29% (367) | [78.5, 85.6] |
| v3 | 72.65% (324) | [68.3, 76.6] |
<!-- results:end -->

The table of refusal pairs in the section [Reader rules 8 to 11](#reader-rules-8-to-11-benchmark-method)
gives the exact McNemar test for v3 against v2. The counts of replies that refuse and of replies that
answer come from a pattern match on the reply text. The committed rows hold no reply text, so those
counts, and the hand check of the rule, are not reproducible from this folder. They are not in the
table.

Over all 1,986 questions of categories 1 to 5, the two prompts score the same. The table of
categories 1 to 5 together in the section on reader rules gives the counts. So the gain in categories
1 to 4 and the loss in category 5 almost cancel. In plain words, v3 answers more unsupported
questions.

Public LoCoMo numbers leave out category 5, and so do the headline rows here. v3 is the default
of the benchmark runner. The default is not a product setting.

**The shipped header scores about the same as v3.** The product injects the recalled memories under
a header text of its own. We rendered the memories as the real injected block of the product, with
the shipped header, and read them with the recall of D2v3. The table gives that run, its repeat and
their pairs with D2v3. The differences lie near the noise of two runs with the same settings.

<!-- results:begin history benchmark=locomo table=header -->
| Cell | Accuracy and 95% interval | Compared with | Paired difference | Gained / lost | p |
|---|---|---|---|---|---|
| The shipped header | 83.25% (1,282) [81.3, 85.0] | D2v3 | -0.65 [-1.88, +0.58] | 43 / 53 | 0.36 |
| The shipped header, repeat | 82.92% (1,277) [81.0, 84.7] | D2v3 | -0.97 [-2.34, +0.39] | 47 / 62 | 0.18 |
<!-- results:end -->

In this table, Paired difference is the row minus D2v3, in points, and a positive value means the row scores higher.

 So the real injected block of the product is already close to the
benchmark reader. This is one run each, and not a measurement of a coding agent. We measured it
with a scratch runner option that is not in this repository.

These commands name `--reader-prompt v3`. That is the default, so you can leave it out.

```bash
qa --from-run runs/a9 --out runs/r3 --k 50 --reader-prompt v3
qa --out runs/r3 --k 50 --reader-prompt v3 --resume --stages recall,read,judge,report --yes
qa --from-run runs/a10 --out runs/c2 --speakers name --selection off --k 50 --reader-prompt v3
qa --out runs/c2 --speakers name --selection off --k 50 --reader-prompt v3 --resume \
  --stages recall,read,judge,report --yes
qa --from-run runs/a10 --out runs/d2v3 --speakers name --selection on --reader-prompt v3
qa --out runs/d2v3 --speakers name --selection on --reader-prompt v3 --resume \
  --stages recall,read,judge,report --yes
```

Set `MEMORY_MAX_PER_SESSION=0` and `MEMORY_FUSION_RRF_K=60` for R3, as for A9. The adversarial
check needs `--include-adversarial`. The option `--from-run` refuses a change of that option, so
the check called the runner functions on the store of A9. A new run with `--include-adversarial`
repeats it on a new ingest.

## How much one run varies

Two runs with the same settings give different answers. The cell NZ repeats D2v3. It runs recall,
read and judge again with the same settings and reader prompt v3. The cost of the run is not
reproducible from this folder, because the meter ledger is not committed.

The recalled rows of D2v3 and NZ differ for some questions, because the gate reads the age of rows.
The table after the pairs counts them and the flips among them.

Dev and held-out are two halves of LoCoMo. Dev holds the five conversations at odd positions of the
sorted ids (788 questions). Held-out holds the other five (752 questions).

<!-- results:begin history benchmark=locomo table=noise -->
| Cell | Settings | Accuracy and 95% interval | Compared with | Paired difference | Gained / lost | p |
|---|---|---|---|---|---|---|
| D2v3 | gate on, `k` 150, cap 0, constant 10, `--speakers name`, captions, v3 | 83.90% (1,292) [82.0, 85.6] |  |  |  |  |
| NZ (repeat of D2v3) | as D2v3 | 84.48% (1,301) [82.6, 86.2] | D2v3 | +0.58 [-0.52, +1.69] | 44 / 35 | 0.37 |
<!-- results:end -->

In this table, Paired difference is NZ minus D2v3, in points, and a positive value means NZ scores higher.

Both runs, by split, and without the ids of the gold notes:

<!-- results:begin history benchmark=locomo table=noise-scopes -->
| Scope (questions) | D2v3 % | NZ % | Difference, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|
| All (1,540) | 83.90 | 84.48 | +0.58 [-0.52, +1.69] | 44 / 35 | 0.37 |
| Dev (788) | 82.99 | 83.76 | +0.76 [-0.89, +2.41] | 25 / 19 | 0.45 |
| Held-out (752) | 84.84 | 85.24 | +0.40 [-1.06, +1.99] | 19 / 16 | 0.74 |
| All, without the 79 ids of the gold notes (1,461) | 88.43 | 88.43 | +0.00 [-1.03, +1.10] | 35 / 35 | 1 |
<!-- results:end -->

In this table, Difference is the NZ column minus the D2v3 column, in points, and a positive value means NZ scores higher.

The recalled rows of the two runs:

<!-- results:begin history benchmark=locomo table=noise-recall -->
| Pair | Questions | Same recalled rows | Different recalled rows | Flips among the different |
|---|---|---|---|---|
| D2v3 and NZ | 1540 | 1,405 | 135 | 3 |
<!-- results:end -->

- Gained plus lost is the number of questions that flip between the two runs, in both directions.
- The paired interval of two runs with the same settings is about 1.1 points wide on each side on
  all questions. On dev it is about 1.6 points.
- The ids of the gold notes have an unreliable gold answer. The list is in
  [`locomo_label_notes.csv`](../benchmarks/locomo/results/locomo_label_notes.csv). The set of these ids
  and the set of the flips are different sets.
- Of the questions that D2v3 answered wrongly, the gained count is right in NZ. Of the questions that
  D2v3 answered correctly, the lost count is wrong in NZ.

What this means for every row on this page:

- A difference of less than about 1 point on all questions cannot be told from run-to-run noise.
  For example, A9 to A10 (+0.58) and A10 to C1 (-0.65) are inside it.
- Read a difference on dev alone with a margin of about 1.6 points.
- The measurement is one pair of runs of one cell. It does not give the noise of another cell.
- The larger differences stay clear of this margin. D2 to D2v3 is +3.05.

The command is the one of D2v3. Run it twice with different output directories.

## Oracle cells

The oracle cells are benchmark diagnostics. They are not product measures. Each cell keeps the
questions, the reader prompt v3 and the judge of D2v3. It uses no recall. The memory block of the
reader holds text that the gold evidence turns of the question give. The dataset supplies those turns.

Both models are `claude-haiku-5-5`. The runner has no option for these cells. The script that builds
the block is not in this repository. The cost of the three cells is not reproducible from this folder.

- O1 gives the evidence turns only.
- O2 gives the evidence turns and two neighbour turns on each side.
- O3 gives the whole sessions that hold the evidence.

Four questions have no evidence turn. They get an empty block and are wrong in all three cells.
In two more questions, one evidence reference is not in the dataset.

<!-- results:begin history benchmark=locomo table=oracle -->
| Cell | Block | Accuracy and 95% interval | Compared with | Paired difference | Gained / lost | p |
|---|---|---|---|---|---|---|
| D2v3 | recalled rows | 83.90% (1,292) [82.0, 85.6] |  |  |  |  |
| O1 | evidence only | 82.99% (1,278) [81.0, 84.8] | D2v3 | -0.91 [-2.73, +0.97] | 104 / 118 | 0.38 |
| O2 | evidence and 2 neighbours on each side | 87.53% (1,348) [85.8, 89.1] | D2v3 | +3.64 [+2.01, +5.26] | 108 / 52 | < 0.0001 |
| O3 | whole sessions of the evidence | 87.99% (1,355) [86.3, 89.5] | D2v3 | +4.09 [+2.53, +5.71] | 112 / 49 | < 0.0001 |
<!-- results:end -->

In this table, Paired difference is the row minus D2v3, in points, and a positive value means the row scores higher.

<!-- results:begin history benchmark=locomo table=oracle-scopes -->
| Accuracy (questions) | D2v3 | O1 | O2 | O3 |
|---|---|---|---|---|
| All (1,540) | 83.90 | 82.99 | 87.53 | 87.99 |
| Dev (788) | 82.99 | 82.11 | 86.55 | 86.93 |
| Held-out (752) | 84.84 | 83.91 | 88.56 | 89.10 |
| Multi-hop (282) | 78.01 | 75.89 | 81.21 | 82.27 |
| Temporal (321) | 82.24 | 81.93 | 84.11 | 87.23 |
| Open-domain (96) | 52.08 | 51.04 | 53.12 | 51.04 |
| Single-hop (841) | 90.13 | 89.42 | 94.89 | 94.41 |
<!-- results:end -->

What the cells show:

- The whole evidence sessions are worth about 4 points to the reader. O3 scores 4.09 points above
  D2v3. The bare evidence turns are not worth it (O1).
- The reader and the gold answers limit the rest. With the whole evidence sessions in front of the
  reader, most of the questions that D2v3 answered wrongly stay wrong. The gained count of O3 against
  D2v3 is the number that turn right.
- Open-domain scores 52.08, 53.12 and 51.04. More memory does not move it.
- O1 is not an upper bound. A bare evidence turn gives the reader less than the consolidated block
  does, and O1 scores 0.91 points below D2v3. The block of D2v3 can hold consolidated facts and
  other turns that a bare evidence turn lacks.
- The difference of O2 and O3 against D2v3 is larger than the noise margin of
  [the repeat](#how-much-one-run-varies). The difference of O1 is not.

## Reader rules 8 to 11 (benchmark method)

These rows test two longer reader prompts. They are benchmark-method rows. They are not product
settings and not defaults. The runner has no option for them. Do not read them as headline rows.

The score depends on the reader and the judge. Both are `claude-haiku-5-5`.

Dev and held-out are the halves that [the noise section](#how-much-one-run-varies) defines. We wrote
rules 8 to 11 after we read the failures of both halves. So held-out is not a clean confirmation
for these rules.

Reader prompt V1 is the v3 prompt plus rules 8 and 9. V2 is V1 plus rules 10 and 11. The added rules
are these:

```text
8. For a question about what a person would likely do, feel, choose or be, give the most likely
answer that the stated facts support, and say it plainly. Do not say that you lack information
when the stated facts point one way.
9. When a memory describes a place, a work, a person or a thing without naming it, and you know its
common name, give the name.
10. For a question that asks for all items of a kind, collect the items from every memory and every
date, and list each one once.
11. Treat a caption in a memory as part of what the speaker showed. Link memories of the same
conversation when they refer to the same person, place or event.
```

To reproduce them, change `memtrunk_benchmarks/_qa_llm.py` in a copy of the repository. Copy
`READER_PROMPT_V3` and insert the added rules after rule 7. Join each wrapped rule into one line
before you hash the prompt. Keep one empty line before the rules and one before the line
`{date_line}Question: {question}`.

The SHA-256 of the V1 prompt then starts with `e518453f38d8bbca`. The SHA-256 of the V2 prompt
starts with `47e548285443f5c3`. Add each text as a new entry of `READER_PROMPTS`. Then run the
command of D2v3 with that `--reader-prompt` entry.

Every row below has the settings of D2v3. These are the A10 corpus, the gate on, `k` 150, session
cap 0, fusion constant 10, `--speakers name`, captions and 24,000 characters. Each row is one run of
1,540 questions. The runs recall again. The table of recalled rows below counts the questions whose recalled rows
match those of D2v3. The gate reads the age of rows. The cost of V1 and V2 is not reproducible from
this folder.

<!-- results:begin history benchmark=locomo table=rules -->
| Cell | Reader prompt | Accuracy and 95% interval | Compared with | Paired difference | Gained / lost | p |
|---|---|---|---|---|---|---|
| V1 | v3 and rules 8, 9 | 85.19% (1,312) [83.3, 86.9] | D2v3 | +1.30 [+0.19, +2.47] | 51 / 31 | 0.035 |
| V1 | as above | as above | NZ (repeat) | +0.71 [-0.39, +1.82] | 45 / 34 | 0.26 |
| V2 | v3 and rules 8 to 11 | 86.10% (1,326) [84.3, 87.7] | D2v3 | +2.21 [+1.04, +3.38] | 58 / 24 | 0.00022 |
| V2 | as above | as above | NZ (repeat) | +1.62 [+0.58, +2.73] | 46 / 21 | 0.0031 |
<!-- results:end -->

In this table, Paired difference is the row minus the Compared with run, in points, and a positive value means the row scores higher.

<!-- results:begin history benchmark=locomo table=rules-v1 -->
| Scope (questions) | D2v3 % | V1 % | Difference, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|
| All (1,540) | 83.90 | 85.19 | +1.30 [+0.19, +2.47] | 51 / 31 | 0.035 |
| Dev (788) | 82.99 | 85.41 | +2.41 [+0.76, +4.19] | 34 / 15 | 0.0094 |
| Held-out (752) | 84.84 | 84.97 | +0.13 [-1.33, +1.60] | 17 / 16 | 1 |
| All, without the 79 ids of the gold notes (1,461) | 88.43 | 89.12 | +0.68 [-0.48, +1.85] | 41 / 31 | 0.29 |
| Multi-hop (282) | 78.01 | 78.01 | +0.00 [-3.55, +3.19] | 12 / 12 | 1 |
| Temporal (321) | 82.24 | 84.11 | +1.87 [-0.62, +4.36] | 12 / 6 | 0.24 |
| Open-domain (96) | 52.08 | 63.54 | +11.46 [+4.17, +20.83] | 14 / 3 | 0.013 |
| Single-hop (841) | 90.13 | 90.49 | +0.36 [-0.71, +1.43] | 13 / 10 | 0.68 |
<!-- results:end -->

In this table, Difference is the V1 column minus the D2v3 column, in points, and a positive value means V1 scores higher.

<!-- results:begin history benchmark=locomo table=rules-v2 -->
| Scope (questions) | D2v3 % | V2 % | Difference, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|
| All (1,540) | 83.90 | 86.10 | +2.21 [+1.04, +3.38] | 58 / 24 | 0.00022 |
| Dev (788) | 82.99 | 86.42 | +3.43 [+1.65, +5.20] | 38 / 11 | 0.00014 |
| Held-out (752) | 84.84 | 85.77 | +0.93 [-0.53, +2.39] | 20 / 13 | 0.3 |
| All, without the 79 ids of the gold notes (1,461) | 88.43 | 90.08 | +1.64 [+0.55, +2.81] | 48 / 24 | 0.0063 |
| Multi-hop (282) | 78.01 | 80.50 | +2.48 [-1.06, +6.03] | 17 / 10 | 0.25 |
| Temporal (321) | 82.24 | 84.42 | +2.18 [+0.00, +4.67] | 11 / 4 | 0.12 |
| Open-domain (96) | 52.08 | 61.46 | +9.38 [+3.12, +16.67] | 11 / 2 | 0.022 |
| Single-hop (841) | 90.13 | 91.44 | +1.31 [+0.12, +2.50] | 19 / 8 | 0.052 |
<!-- results:end -->

In this table, Difference is the V2 column minus the D2v3 column, in points, and a positive value means V2 scores higher.

The recalled rows of V1 and V2 against D2v3:

<!-- results:begin history benchmark=locomo table=rules-recall -->
| Pair | Questions | Same recalled rows | Different recalled rows | Flips among the different |
|---|---|---|---|---|
| D2v3 and V1 | 1540 | 1,383 | 157 | 10 |
| D2v3 and V2 | 1540 | 1,353 | 187 | 10 |
<!-- results:end -->

- V1 is not distinguishable from run-to-run noise on all questions. Its difference against the
  repeat is +0.71 with p = 0.26.
- V2 stays clear of the noise margin on all questions. Its held-out gain is small and not
  significant alone.
- Open-domain moves most: 52.08 to 63.54 (V1) and 61.46 (V2). The category has 96 questions.
- The held-out gain of V1 (+0.13) and V2 (+0.93) is small. The dev gain is larger.

**Adversarial caveat.** In these rows, the rules that raise accuracy on answerable questions lower
the correct refusals on unanswerable ones. The check used the 446 questions of LoCoMo category 5.
They have no answer in the conversation. It used the store and the recall of A9 (`k` 50, gate off),
not the settings of D2v3.

Each row of the table is one run. The first v3 run is the earlier check. The v3 rerun, V2 and V1
are new runs. Their cost is not reproducible from this folder.

<!-- results:begin history benchmark=locomo table=refusals-rules -->
| Prompt | Correct refusals of 446 | 95% interval |
|---|---|---|
| v3, first run | 72.65% (324) | [68.3, 76.6] |
| v3, second run | 73.77% (329) | [69.5, 77.6] |
| V1 | 69.96% (312) | [65.5, 74.0] |
| V2 | 67.71% (302) | [63.2, 71.9] |
<!-- results:end -->

- We set a floor before the run. Correct refusals must not fall below 69.65 percent (311
  questions), which is 3 points under the first v3 run. V2 is below the floor. V1 is one question
  above it.
The pairs of the refusal runs. "Gained" counts the questions that only the first-named run refused
correctly:

<!-- results:begin history benchmark=locomo table=refusal-pairs -->
| Pair | Gained / lost | p |
|---|---|---|
| v3 against v2 | 12 / 55 | < 0.0001 |
| V2 against the first v3 run | 24 / 46 | 0.012 |
| V2 against the second v3 run | 22 / 49 | 0.0018 |
| V1 against the first v3 run | 22 / 34 | 0.14 |
| V1 against the second v3 run | 27 / 44 | 0.057 |
| The second v3 run against the first | 34 / 29 | 0.61 |
<!-- results:end -->

Categories 1 to 5 together score about the same. Each row joins categories 1 to 4 of a run with
category 5 of a run on the A9 recall.

<!-- results:begin history benchmark=locomo table=union5 -->
| Prompt and recall | Categories 1 to 5 together |
|---|---|
| v2 on the recall of A9 | 80.41% (1,597) |
| v3 on the recall of A9 (R3) | 80.51% (1,599) |
| D2v3 with the first v3 category 5 result | 81.37% (1,616) |
| V2 on the recall of D2, with category 5 on the recall of A9 | 81.97% (1,628) |
<!-- results:end -->

- Against the first v3 run, V1 gains 1.30 points on categories 1 to 4 and loses 2.69 points of
  correct refusals. V2 gains 2.21 points and loses 4.94 points of correct refusals.
- V2 fails the floor, which we set before the run. V1 clears the floor by one question. It is not
  the default. Neither is a headline row.

## What the failure analysis found

A study of the 339 questions that A3 answered wrongly gave these retrieval findings. The figures in
this section come from replays of the recall and from a subset of LongMemEval_S. The replay scripts
and their outputs are not in this repository, so the figures are not reproducible from this
folder. LoCoMo
contains ten conversations. The five at odd positions of the sorted ids are the dev set (788
questions). The other five are the held-out set (752 questions). We picked each rule on dev and then
checked it on held-out. The figures below are evidence-turn recall in the top 50 rows (R@50), not
answer accuracy.

- **Adopted: fusion constant 10.** R@50 rose from 61.40 to 64.41 on dev (+3.01) and from 61.24 to
  63.98 on held-out (+2.74). On a 40-question LongMemEval_S subset (38 scored), `recall_all@5` rose
  from 86.84 to 92.11. One question is 2.63 points. At the answer level, C1 shows no gain.

Tested and not adopted:

- Dense search first (weights 0, 1, 0): it lost 2.31 points on dev single-hop questions.
- Weights 0.5, 1, 0.5: the same +3.01 on dev as constant 10, with a smaller worst-category margin.
- A reserve of 10 dense slots in the top 50: -0.16 on dev and +1.77 on held-out. It failed the dev rule.
- A wider pool of 300 or 500 per search: R@50 fell 1.8 and 2.7 on dev, and mean latency rose about 16
  and 28 percent.
- An extra lexical search from the entity names of the question: R@50 fell 7.8 on dev and 6.3 on held-out.
- A soft time window (rows outside it keep half their score): +0.81 on dev, below the 1.0 the rule asks for.
- The session time for the named copy of each turn: R@50 fell 3.9 on dev and 3.5 on held-out.
- Neighbour turns next to the top 5 rows (R7): +1.63 on dev and +2.21 on held-out. On the LongMemEval_S
  subset, `recall_any@5` fell from 100.00 to 97.37 and `recall_all@5` from 92.11 to 86.84.
- Context added at ingest, four variants (R8): +1.06 to +3.09 on dev. Each lost up to 5.29 points in
  the temporal or multi-hop category, or gained under 1.0 on the failed questions. None passed the rule.

## Earlier MemTrunk results that you cannot reproduce here

These QA numbers come from an evaluation that is not in this repository. You cannot reproduce them
with this repository. Use `qa_bench` for numbers that you can reproduce.

The first row has the same number as the cell D2 in [the defaults rows](#rows-at-the-shipped-local-defaults),
80.84 percent (1,245 of 1,540 questions). The match is a coincidence. The two numbers come from
different runs.

- **LoCoMo, consolidated corpus, `k=50`, reranker off:** 80.84% (1,245 of 1,540 questions, strict
  judge). Multi-hop: 66.67% (188 of 282).
- **LoCoMo, raw turns only, `k=50`, reranker off:** 69.87%. A fresh install holds raw turns until
  a session has a digest. So this row shows what to expect without an LLM summarizer. The digests
  come from consolidation, which calls an LLM.
- **The same configuration on a later code state, reranker off:** 78.96% (1,216 of 1,540).
- **LoCoMo, consolidated corpus, `k=25`, reranker off:** 77.08%. A smaller retrieval depth loses
  significantly.
- **LoCoMo, consolidated corpus, `k=50`, reranker on:** 82.01% (1,263 of 1,540). That is +1.17
  percentage points over the first arm, with p = 0.1326, which is not significant.
- **LongMemEval_S:** QA accuracy 79.8% (375 of 470 answerable questions). Retrieval:
  `Recall_any@5` 97.87%, `NDCG@10` 93.08%, `MRR` 95.02% and `Recall_all@5` 89.36%. These figures are
  not reproducible here. The runs of this repository are in the table of the section
  [End-to-end QA with `qa_bench`](#end-to-end-qa-with-qa_bench).
- **LongMemEval_S, paired probe on a stratified 100 questions:** with the same reader and judge,
  78.0% against 39.0% for the full 115k-token haystack. That is +39.0pp.

## Comparison with other systems

The comparison with other systems moved to its own page: [Comparison with other systems](comparison.md).
It holds the scores, the features and the source of each number.
