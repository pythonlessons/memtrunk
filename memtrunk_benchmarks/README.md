# MemTrunk public benchmarks

Reproducible LoCoMo and LongMemEval runners that drive MemTrunk **only through its public MCP
tools** (`memory_capture_turn`, `memory_remember`, `memory_consolidate`, `memory_recall`). From
`memtrunk_memory`, `locomo_bench`, `longmemeval_bench` and `qa_bench` import only
`memtrunk_memory.hooks_cli`, the same in-process transport `memtrunk mcp` uses. `qa_bench` also
uses `httpx`. `scale_bench` also reads `memtrunk_memory.shared.recall_timing`. So a number printed
here is what a coding agent calling MemTrunk would get. This file is for readers who run the benchmarks and for developers who change the runners.

```bash
python -m memtrunk_benchmarks.locomo_bench --smoke            # 2 conversations, 10 questions, offline
python -m memtrunk_benchmarks.longmemeval_bench --smoke       # 7 questions, one per ability, offline
python -m memtrunk_benchmarks.locomo_bench --smoke --json     # the same report as JSON
python -m memtrunk_benchmarks.scale_bench --smoke             # recall latency against corpus size, offline

python -m memtrunk_benchmarks.locomo_bench --dataset path/to/locomo10.json
python -m memtrunk_benchmarks.longmemeval_bench --dataset path/to/longmemeval_s.json
python -m memtrunk_benchmarks.longmemeval_bench --dataset path/to/longmemeval_s.json --consolidate
```

Run them from an install of the repository root (`pip install memtrunk`, or `uv pip install -e .`
from a clone), which installs the `memtrunk_benchmarks` package next to `memtrunk_memory`.

## Contents

- [What a run does](#what-a-run-does)
- [Metrics](#metrics)
- [Results and comparison](#results-and-comparison)
  - [Table 1: LoCoMo (1,540 QA pairs) and LongMemEval_S (500 questions, about 115k-token haystacks)](#table-1-locomo-1540-qa-pairs-and-longmemeval_s-500-questions-about-115k-token-haystacks)
  - [Table 2: architecture](#table-2-architecture)
- [Reproducing the MemTrunk numbers](#reproducing-the-memtrunk-numbers)
- [Scale benchmark: recall latency against corpus size](#scale-benchmark-recall-latency-against-corpus-size)
  - [What it does](#what-it-does)
  - [What the timer covers](#what-the-timer-covers)
  - [The stage split](#the-stage-split)
  - [The reranker arm](#the-reranker-arm)
  - [Settings that still apply](#settings-that-still-apply)
  - [Safety rules](#safety-rules)
  - [Reading the percentiles](#reading-the-percentiles)
  - [Results](#results)
- [QA accuracy benchmark: `qa_bench`](#qa-accuracy-benchmark-qa_bench)
  - [Commands](#commands)
  - [Environment variables](#environment-variables)
  - [The two protocols](#the-two-protocols)
  - [Current Claude models, sampling and thinking](#current-claude-models-sampling-and-thinking)
  - [Extra headers](#extra-headers)
  - [The served-model check](#the-served-model-check)
  - [The preflight](#the-preflight)
  - [The keyed fingerprints and `resume.key`](#the-keyed-fingerprints-and-resumekey)
  - [The two arms](#the-two-arms)
  - [The hook-shaped ingest](#the-hook-shaped-ingest)
  - [Named speakers](#named-speakers)
  - [The selection arm and the grid](#the-selection-arm-and-the-grid)
  - [A subset and a token ceiling](#a-subset-and-a-token-ceiling)
  - [Stages](#stages)
  - [The product render](#the-product-render)
  - [A stronger reader and judge](#a-stronger-reader-and-judge)
  - [Retrieval settings](#retrieval-settings)
  - [The embedding cache](#the-embedding-cache)
  - [Reusing finished cases](#reusing-finished-cases)
  - [The run directory and resume](#the-run-directory-and-resume)
  - [Shards](#shards)
  - [What a run measures](#what-a-run-measures)
  - [The write path of a run](#the-write-path-of-a-run)
  - [What the judges are](#what-the-judges-are)
  - [Dataset licenses](#dataset-licenses)
  - [What you can compare](#what-you-can-compare)
  - [Results](#results-1)

## What a run does

Each LoCoMo conversation, and each LongMemEval question's haystack, is a case run as its own user
against a throwaway SQLite database, so one case never sees another's memories and your own memory
is never touched. Per session the runner:

1. captures the turns with `memory_capture_turn` (the zero-LLM-cost inbox);
2. stores every turn verbatim as an episodic memory with `memory_remember` (the raw-turn floor, so
   recall works with consolidation off);
3. calls `memory_consolidate`. A default run sends `wait=false`, so the call only queues the session
   and the run measures the unconsolidated corpus, whatever the service default is. With
   `--consolidate` the call sends `wait=true` and waits on consolidation.

The runner cuts the text of each turn to 60,000 bytes before it sends the turn. This is the bound
of the capture hook, and it is below the cap of 65,536 bytes of the memory package. A tool that
refuses a turn stops the run with the case, the session, the tool and the message of the tool. The
runner labels each cut: see `corpus.truncated_turns` in the table of the run files. LongMemEval_S
holds one turn above the cap. A run made before this change dropped that turn without a message.

A LoCoMo turn that has an image carries the caption of the dataset after its text, as
`[image: <caption>]`. Both the captured copy and the stored copy hold it. A run directory with no
`settings.captions` in its manifest holds no captions, so ingest the dataset again. The retrieval
numbers of `locomo_bench` that were measured before this change used turn text with no caption. A
new run gives other numbers.

Then each question is one `memory_recall` (`k=10`, set by the runner and not by the service default)
scored against the gold evidence turn (`dia_id` in LoCoMo) or gold session (`answer_session_ids` in
LongMemEval).

A consolidated run needs more than the flag. It needs the per-project consolidation gate and a
summarizer in the memory settings. The waiting call also runs the enrichment tick, and that tick
adds each captured turn as an extra `working` row. The extra rows take per-session slots in the
ranking, so a consolidated run is not comparable with a default run. LoCoMo credits an extra row to
its session and not to a `dia_id`.

| Mode | Retrieval | Use it for |
|------|-----------|------------|
| `--smoke` | Lexical only (FTS5), no embedder, no reranker, no network, no LLM. No wait on consolidation | A deterministic regression check that finishes in seconds |
| `--dataset` | Whatever your memory configuration provides (`MEMORY_EMBEDDER_URL`, the reranker setting, ...). No wait on consolidation | Real retrieval numbers; the full LongMemEval_S set is ~115k tokens of haystack per question, so expect hours |
| `--selection on` or `--selection off` | The gate of the local engine. Without the option the environment decides | The gate arm of the retrieval bench |
| `--packer-mode score` or `--packer-mode density` | The order in which the gate hands its rows to the block packer. Required with `--selection on`. Refused otherwise | The packer arm of the retrieval bench. The order changes the rank of the sessions |
| `--smoke --consolidate` or `--dataset ... --consolidate` | The same retrieval as the mode it is combined with, over a corpus that waits on consolidation | The consolidated corpus. Needs the per-project consolidation gate and a summarizer |

`locomo_bench` and `longmemeval_bench` apply the recall defaults of the local engine (24,000 characters,
no per-session cap, fusion constant 10), as `qa_bench` does. The keep floor is opt-in and off by default.
With `--selection on` and `MEMORY_SELECTION_KEEP_FLOOR` above 0, the manifest records `selectionKeepFloor`. The recall still asks for 10 memories.
With `--selection on` the manifest always records `packerMode`. The runs before memtrunk-memory 0.28.0 packed in score order, and their manifests have no `packerMode`.
The retrieval benches use two exit codes. A store error (a store in the wrong place or an empty store) prints `error:` and returns 1, as `qa_bench` does. A refused setting prints `refused:` and returns 2.
`--selection on` stops a run that has no embedder, such as `--smoke`, because the gate would not run.
`longmemeval_bench --out RUN_DIR [--resume]` writes the evidence files of a run: `manifest.json`,
`ingest.jsonl`, `recall.jsonl`, `retrieval.jsonl`, `stages.json`, `summary.json` and `DONE`. The
files hold ids, flags and numbers and no dataset text. The manifest names the hash of the embedding
model file and, with the gate on, the hash of the gate weights file. `benchmarks/longmemeval/run.sh`
drives this path.

The smoke dataset is a handful of hand-written conversations. It proves the pipeline end to end and
catches regressions; it says nothing about quality on the public datasets.

## Metrics

`locomo_bench` and `longmemeval_bench` have no reader LLM, so their numbers are retrieval-side and reported as `null` when a
question group has nothing to measure them on.

| Metric | Definition |
|--------|------------|
| `recall_any@5`, `recall_all@5` | Share of answerable questions with any / all gold evidence in the top five recalled memories |
| `ndcg@10`, `mrr` | Binary-relevance NDCG over the ranked, de-duplicated evidence refs; mean reciprocal rank of the first gold hit |
| `token_f1` | Best token F1 between the gold answer and any answer-sized window of the top five memories: an extractive upper bound, not a generated-answer score |
| `abstention_accuracy` | Over unanswerable questions (LoCoMo category 5, LongMemEval `_abs`), the share for which no top-five memory covers at least 60% of the question's content terms. A support proxy, not a judged refusal |
| `context_token_reduction_pct` | How much smaller the recalled memory payload (whitespace tokens, without the fixed instruction preamble) is than the whole haystack |
| `avg_recalled_tokens` | Mean whitespace tokens of recalled memory per question |
| `p50_latency_ms`, `p95_latency_ms` | Wall-clock `memory_recall` call latency, nearest-rank percentiles |

LoCoMo reports `by_category` (`multi-hop`, `temporal`, `open-domain`, `single-hop`, `adversarial`);
LongMemEval reports `by_question_type` (`single-session-user`, `single-session-assistant`,
`single-session-preference`, `multi-session`, `knowledge-update`, `temporal-reasoning`,
`abstention`).

## Results and comparison

QA accuracy below comes from a reader LLM plus an LLM judge. `qa_bench` is the runner here that
has a reader and a judge. `locomo_bench` and `longmemeval_bench` measure retrieval only. Every
competitor number is as the linked source reports it, and we fetched each source page again on 2026-11-21 and matched each number in it.
The sources use **different readers, judges, retrieval budgets and harnesses**, so read the columns as orders of
magnitude, not a leaderboard. Where a vendor reports several numbers, the table keeps the one
closest to the benchmark's official setup and names the rest. The docs page
[Comparison with other systems](../docs/comparison.md) holds a version of these tables for readers of the docs.

### Table 1: LoCoMo (1,540 QA pairs) and LongMemEval_S (500 questions, about 115k-token haystacks)

| System | LoCoMo QA accuracy | LongMemEval_S | Source, retrieved 2026-11-21 |
|--------|--------------------|---------------|------------------------------|
| **MemTrunk** | 83.90% (1,292/1,540, cell D2v3, `claude-haiku-5-5` reader and judge, reader prompt v3, categories 1 to 4). The repeat run, cell NZ, scores 84.48% (1,301/1,540). | 73.27% (mean of three runs: 369, 365 and 365 of 500) with the gate on and the score packer, and 80.53% (404, 399 and 405 of 500) with the gate off. Product render, `claude-haiku-5-5` reader and judge, raw mode with no write-path LLM call. These runs packed in score order, before the density default of memtrunk-memory 0.28.0. The opt-in chat-history profile is not the product default. It scored 82.27% (415, 411 and 408 of 500) with the gate on and 85.80% (426, 428 and 433 of 500) with the gate off. | The [LongMemEval README](../benchmarks/longmemeval/README.md#qa-results-with-the-product-render) for LongMemEval_S. The [defaults rows](../docs/benchmarks.md#rows-at-the-shipped-local-defaults) of the [benchmark page](../docs/benchmarks.md). The earlier results below come from outside this repository. |
| **Mem0**, paper | 66.88% base, 68.44% graph variant, multi-hop 51.15% | not reported | [arXiv:2504.19413](https://arxiv.org/html/2504.19413) |
| **Mem0**, vendor page | 92.5% (1,425/1,540, top 200 memories) | 94.4% | [memory-benchmarks README](https://raw.githubusercontent.com/mem0ai/memory-benchmarks/main/README.md) for LoCoMo and the [Mem0 evaluation page](https://docs.mem0.ai/core-concepts/memory-evaluation) for LongMemEval |
| **Zep / Graphiti**, paper and rebuttal | 75.14% in the vendor rebuttal. Mem0's re-run measured 58.44%. | 71.2% (GPT-4o), 63.8% (GPT-4o-mini) | [arXiv:2501.13956](https://arxiv.org/html/2501.13956), the [Zep blog](https://blog.getzep.com/lies-damn-lies-statistics-is-mem0-really-sota-in-agent-memory/) and the [re-run issue](https://api.github.com/repos/getzep/zep-papers/issues/5) |
| **Zep**, vendor page | 94.7% (1,459/1,540, GPT-5.4 reader and judge) | 90.2% (451/500) | [getzep.com/research/memory-benchmarks](https://www.getzep.com/research/memory-benchmarks/) |
| **Letta** | 74.0% (`gpt-4o-mini`, files and search) | not reported | [Letta blog](https://www.letta.com/blog/benchmarking-ai-agent-memory/) |
| **Caura** | 77.9% (1,199/1,540, `gemini-3.8-flash` reader and judge) | 92.2% (461/500, GPT-4o judge), 90.2% (Flash-Lite judge) | [caura.ai/evidence](https://caura.ai/evidence) and [caura-longmemeval README](https://raw.githubusercontent.com/caura-ai/caura-longmemeval/main/README.md) |
| **agentmemory** | not reported | Retrieval only: `Recall_any@5` 95.2%, `NDCG@10` 87.9%, `MRR` 88.2% (an older run). Keyless BM25: any-hit@5 96.2%, recall-all@5 84.7% (measured on 2026-10-28). | [LONGMEMEVAL.md](https://raw.githubusercontent.com/rohitg00/agentmemory/main/benchmark/LONGMEMEVAL.md) and [README](https://raw.githubusercontent.com/rohitg00/agentmemory/main/README.md) |
| **Full context, no memory** | 72.90% (`gpt-4o-mini`, 26,031 tokens) | 0.606 (GPT-4o) | [arXiv:2504.19413](https://arxiv.org/html/2504.19413) and [arXiv:2410.10813](https://arxiv.org/html/2410.10813) |

About the MemTrunk row. The LoCoMo number is the cell D2v3 of the [benchmark page](../docs/benchmarks.md). It is one run
with `claude-haiku-5-5` as reader and judge and reader prompt v3, so it is not comparable with the
rows of other evaluations without that note. The repeat of D2v3, cell NZ, scores 84.48%. The cell
D2 scores 80.84% (1,245/1,540) with reader prompt v2. The benchmark page holds its settings. The LongMemEval_S
raw arm has twelve committed `qa_bench` runs with the product render. See the table in the section
"Results" of `qa_bench` below. The consolidated arm has two runs on a 70-question subset. The 210-question subset is not measured yet.

Earlier MemTrunk results. They come from an evaluation with a reader LLM and a strict judge. That
evaluation is not part of this repository, and `qa_bench` is not that evaluation. You cannot
reproduce them with this repository.

- **LoCoMo, consolidated corpus, `k=50`, reranker off:** 80.84% (1,245/1,540, strict judge).
  Multi-hop: 66.67% (188/282).
- **LoCoMo, raw turns only, `k=50`, reranker off:** 69.87%. A fresh install holds raw turns until a
  session has a digest.
- **LoCoMo, consolidated corpus, `k=25`, reranker off:** 77.08%.
- **The same configuration as the first on a later code state, reranker off:** 78.96% (1,216/1,540).
- **LoCoMo, consolidated corpus, `k=50`, reranker on:** 82.01% (1,263/1,540): +1.17pp, p = 0.1326,
  not significant. About 606 ms more CPU for each query.
- **LongMemEval_S:** QA 79.8% (375/470 answerable). Retrieval: `Recall_any@5` 97.87%, `NDCG@10`
  93.08%, `MRR` 95.02%, `Recall_all@5` 89.36%. These figures are not reproducible here. On a paired probe of a stratified 100 questions,
  78.0% against 39.0% for the full 115k-token haystack (+39.0pp).

Notes on the competitor rows.

- The Mem0 vendor numbers come from a managed platform. The vendor says that it includes proprietary
  optimizations that the open-source SDK does not have. The page does not name the reader or the
  judge.
- The Zep vendor page links no harness for its runs.
- The [Caura evidence page](https://caura.ai/evidence) says that Caura iterated its reader
  prompts against failures on LongMemEval. So that number is not a held-out result.
- LoCoMo has no official LLM judge. Each reporter chooses the judge prompt.

### Table 2: architecture

| | **MemTrunk** | **Mem0** | **Zep / Graphiti** | **Letta** | **agentmemory** |
|--|--|--|--|--|--|
| Storage | PostgreSQL + pgvector + FTS, or zero-config SQLite + FTS5 | not assessed | not assessed | not assessed | not assessed |
| Retrieval | Dense (384 dimensions), lexical and entity graph, fused with RRF | Semantic, BM25 and entity signals | Cosine, BM25 and graph search | An agent searches files | BM25, vectors and a graph, fused with RRF |
| Reranker | None by default. A cross-encoder reranker is opt-in on the embedder. | Optional, off by default | Several options, including a cross-encoder | None stated | None found in the README |
| LLM call on write | None on capture. Consolidation uses your summarizer. | One call for each `add` | not assessed | not assessed | not assessed |

"Not assessed" means this comparison did not establish the property. It does not mean that the
project lacks it. Check each project's documentation before you rely on a cell.

The MemTrunk column comes from the code in this repository. We retrieved the sources of the other
columns on 2026-11-21:

- **Mem0.** Retrieval and the write call: the [Mem0 README](https://raw.githubusercontent.com/mem0ai/mem0/main/README.md)
  says "semantic, BM25 keyword, and entity matching scored in parallel and fused" and "one LLM call".
  Reranker: the [v3 migration page](https://docs.mem0.ai/migration/platform-v2-to-v3) says reranking
  is false by default.
- **Zep / Graphiti.** Retrieval: the [Zep paper](https://arxiv.org/html/2501.13956) names cosine
  similarity, Okapi BM25 and breadth-first search. Reranker: the same paper names cross-encoders, and
  the [Graphiti README](https://raw.githubusercontent.com/getzep/graphiti/main/README.md) has a
  cross-encoder client.
- **Letta.** Retrieval: the [Letta blog](https://www.letta.com/blog/benchmarking-ai-agent-memory/)
  names the tools `search_files` and `grep`. The blog states no reranker.
- **agentmemory.** Retrieval: the [README](https://raw.githubusercontent.com/rohitg00/agentmemory/main/README.md)
  names BM25, vectors, a graph and RRF with k=60. The README has no word about a reranker.

## Reproducing the MemTrunk numbers

The QA accuracies above come from an evaluation setup that is not part of this repository. It has
its own reader and judge prompts. The retrieval-side runners in this directory
cover the same datasets without any LLM in the loop:

```bash
MEMORY_EMBEDDER_URL=http://127.0.0.1:8082 \
  python -m memtrunk_benchmarks.longmemeval_bench --dataset longmemeval_s.json --json > longmemeval.json
```

Start the embedder first (`memtrunk-embedder`, see [../docs/self-hosting.md](../docs/self-hosting.md)). To measure the
consolidated corpus, add `--consolidate`, enable the per-project consolidation gate and configure a
summarizer in the memory service settings before the run. `memory_consolidate` then waits on
consolidation for each session.

## Scale benchmark: recall latency against corpus size

`scale_bench` measures how `memory_recall` latency changes with corpus size. It makes no LLM call.
Two facts shape the result:

- On SQLite the dense search is an exact scan over every row of the user. Its cost grows
  linearly with the corpus. The scan runs in a worker thread, so the event loop stays free. It
  scores each batch with NumPy when NumPy imports, and with the standard library otherwise.
- On PostgreSQL the dense search uses the pgvector index.

```bash
python -m memtrunk_benchmarks.scale_bench --smoke                 # offline, stub embedder, under a minute

MEMORY_EMBEDDER_URL=http://127.0.0.1:8082 \
  python -m memtrunk_benchmarks.scale_bench --sizes 1000,10000,50000 --out scale-sqlite.json
```

The second command runs on a throwaway SQLite file. It needs the embedder service
(`memtrunk-embedder`) at `MEMORY_EMBEDDER_URL`. For PostgreSQL with pgvector, start a local
container and point `MEMORY_DATABASE_URL` at it:

```bash
docker run -d --rm --name memtrunk-scale-pg -e POSTGRES_DB=scale -e POSTGRES_USER=scale \
  -e POSTGRES_PASSWORD=scale-local -p 127.0.0.1:55440:5432 pgvector/pgvector:pg16
MEMORY_EMBEDDER_URL=http://127.0.0.1:8082 \
MEMORY_DATABASE_URL=postgresql+asyncpg://scale:scale-local@127.0.0.1:55440/scale \
  python -m memtrunk_benchmarks.scale_bench --database postgresql --sizes 1000,10000,50000 \
  --out scale-pg.json
docker rm -f memtrunk-scale-pg
```

The PostgreSQL run migrates the database with `memtrunk db upgrade` after it checks that the
database holds no memories.

### What it does

1. It builds a seeded synthetic corpus for one user with `memory_remember`. The generator uses
   only the standard library and gives the same corpus for the same `--seed` and sizes.
2. Each size reuses the smaller corpus. A ladder such as `1000,10000,50000` never embeds the same
   text twice. The build time in the result is the total time to reach that size.
3. After each build slice it checks that the rows of this run all hold a vector. Recall fails
   open, so a failed embed during the build would store a row with no vector. Recall would then
   search fewer rows and run faster. The run stops if any row has no vector. On PostgreSQL it then
   runs `ANALYZE`, outside the timer.
4. It runs sequential `memory_recall` probes (`k=10`) in two classes. Three untimed warm-up
   recalls come first. The result holds the percentiles and `recall_any@5` for each class and for
   all probes together.

| Class | The question | Who can find the target |
|-------|--------------|-------------------------|
| `keyed` (`--probes`, default 200) | Names the person and the system of one memory. It shares no verb or value with it. | Lexical search alone, on SQLite. This class is a sanity check. |
| `paraphrase` (`--paraphrase-probes`, default 60) | Describes one memory with other words. It shares no content word with it. | Only the dense leg. |

Each probe has one known target. Distractors share the vocabulary of each class. A `keyed`
distractor shares a first name or a system word. Each `paraphrase` target has three decoys that
differ from it in one concept. The value of `recall_any@5` for the `paraphrase` class is whatever
the embedding model gives. The generator is not tuned for it. Neither class is a quality
benchmark. The LoCoMo and LongMemEval runners are. `--lexical-only` runs the corpus with no
embedder. On SQLite it shows that lexical search solves `keyed` and not `paraphrase`.

The lexical leg differs by database. On PostgreSQL it uses `websearch_to_tsquery`. Every query
word that is not an English stop word must match, after stemming. A question rarely matches that
way, and a `--lexical-only` run on PostgreSQL finds neither class. On PostgreSQL the `keyed`
result therefore also comes from the dense leg.

On SQLite the lexical leg uses FTS5. It drops English stop words from the query and matches a
memory that holds any other word of the query. It then keeps a hit only when the words that it
holds carry at least a fifth of the weight of all query words. A word weighs more when fewer
memories hold it. A word that no memory holds still counts in the total. A hit also stays when it
holds a word that at most three memories hold. A `paraphrase` question
shares no content word with its target, so it gets almost no lexical hit that competes with the
dense hits in the fusion. The two databases can still differ in `recall_any@5`. Compare them only
with the same probe counts and the same `--seed`.

The value of `recall_any@5` for the `paraphrase` class depends on the probe layout. Quote it with
its probe counts (`--probes` and `--paraphrase-probes`) and the `--seed`.

### What the timer covers

The timer wraps one `memory_recall` call over the in-process MCP transport, the same entry point as
`locomo_bench`. It covers the query embedding, the retrieval, the fusion, the MCP request and
response handling and, in the `on` arm, the rerank. It does not cover the build, the background
writes that recall queues or the warm-up calls.

Process start, engine start and settings load happen once, outside the timer. This matches a
long-lived `memtrunk mcp` server. The numbers do not describe `memtrunk hook`, which starts a
process for each call.

The embedder service must serve only this run. Another client would add queue time to the embed
and rerank stages.

### The stage split

Each result row holds `stages_ms`: the p50 and mean of each stage that the package reports for
the recall call, read from the package's own per-call collector. `recall()` opens that collector
itself on every call. The benchmark's outer collector only reuses it, so it adds no stage work.

The stages do not all add up. `gather_wall` is the wall time of the block that runs the lexical
search and the dense search together. `lexical`, `query_embed`, `dense_parent` and `dense_chunk`
happen inside it, and each is its elapsed time in flight, so they overlap. Only `gather_wall` and
the sequential stages after it (`concept`, `fusion`, `fetch_memories`, `rerank`,
`reselect_embeddings`, `finalize`, `session_vote`, `temporal_boost`) add up.
`other_ms` is the timer total minus those additive stages. It holds the scope-resolution queries
(several SQL round trips on PostgreSQL), the rendering of the result and the MCP call handling. It
is not protocol overhead alone. The stdout table shows the p50 of `embed`, `dense`, `lexical`, `rerank` and
`other`.

### The reranker arm

`--reranker off` is the default and the main arm. `--reranker on` adds the cross-encoder rerank
through the embedder service `/rerank` endpoint. Run one arm per process. The benchmark sets the
reranker setting for each arm and never relies on the package default.

Recall fails open, so a dead embedder or reranker would give a fast and wrong result. The `on` arm
needs a working `/rerank` before it starts. The embedder serves `/rerank` only when you start it
with `MEMORY_RERANKER_PROVIDER=onnx`. The benchmark then checks the stage record of each
recall. A recall stops the run if its dense leg was skipped, if its rerank failed, if the `on` arm
spent under 10 ms in the rerank stage or if the `off` arm spent 10 ms or more there. A real
rerank of about 10 candidates takes tens of milliseconds. A pass-through takes well under one.
The 10 ms bound assumes about 10 or more rerank candidates. A real rerank of 1 or 2 candidates can
fall under it. `--smoke` and `--lexical-only` skip only the duration check, because no real reranker can run
there. The run never falls back to the other arm.

### Settings that still apply

The benchmark pins the database URLs, the config folder and the two provider settings. Every other
`MEMORY_*` variable still applies, and the result does not record it. These change recall, for
example: `MEMORY_RECALL_CANDIDATES`, `MEMORY_RECALL_K`, `MEMORY_RECALL_OVERFETCH`,
`MEMORY_RERANK_TOP_N`, `MEMORY_RERANK_MAX_CHARS`, `MEMORY_MAX_PER_SESSION`,
`MEMORY_HNSW_EF_SEARCH`, `MEMORY_FUSION_WEIGHTS`, `MEMORY_FUSION_RRF_K`, `MEMORY_TEMPORAL_FILTER`,
`MEMORY_RECENCY_WEIGHT` and `MEMORY_RECALL_EXECUTOR_WORKERS`. Unset them for a reproducible run.

### Safety rules

- PostgreSQL runs only against a local database. The benchmark refuses each host except
  `localhost`, `127.0.0.1`, `::1` and a Unix socket. It matches the host by its exact lower-case
  spelling. It refuses a list of hosts and the `hostaddr` option. It reads `MEMORY_DATABASE_URL`
  and no other database setting.
- It refuses a database that already holds memories unless you pass `--allow-nonempty`. The check
  runs before the migration, so a refused database gets no schema change. The run never deletes a
  row that it did not create.
- A run writes `--out` under a temporary name and renames it when the run ends. A killed run leaves
  no result file.
- The JSON holds the seed, sizes, probe counts, arm, database kind, embedding model, reranker
  model, package versions, Python version, platform and CPU count. Each row also holds
  `null_vectors`, `analyzed`, `classes`, `stages_ms` and `other_ms`. It holds no host name, user
  name or path.
- `--smoke` replaces the embedder and reranker with deterministic in-process stubs and runs on
  SQLite. Its output marks the timings as not meaningful.

### Reading the percentiles

The p95 and p99 values use the nearest-rank method. They need at least 100 probes to mean
anything. A class with fewer probes, such as the default 60 `paraphrase` probes, gives rough
percentiles. Use the all-probe percentiles.

### Results

Each size is its own run, with 200 keyed probes and 150 paraphrase probes, the default `--seed` and
the reranker off. The runs used an Apple M3 Pro laptop on a shared host.

**SQLite.** This release stores each vector as float32 bytes and scores the rows in batches. The
column "before" is the previous release.

| Memories | p50 before | p50 now, NumPy installed | p50 now, standard library only | Paraphrase `recall_any@5`, before and now |
|----------|------------|--------------------------|--------------------------------|------------------------------------------|
| 1,000 | 127.8 ms | 22.2 ms | 44.7 ms | 0.213 and 0.580 |
| 5,000 | 555.1 ms | 33.4 ms | 92.6 ms | 0.220 and 0.507 |
| 20,000 | 2,228.1 ms | 67.4 ms | 151.3 ms | 0.267 and 0.587 |
| 100,000 | 11,775.7 ms | 363.9 ms | 654.4 ms | 0.289 and 0.480 |

- Keyed `recall_any@5` is 1.000 at each size, before and now.
- Each "now" row used 200 keyed and 150 paraphrase probes, also at 100,000. Only the "before"
  run at 100,000 used 60 keyed and 45 paraphrase probes.
- The standard-library column ran on a loaded host with a load average of 11 to 30. Nobody measured
  it again on a quiet host. Treat it as an upper bound.
- The database file at 100,000 memories is 269 MB now. Before the release it was 951 MB.
- `memtrunk db upgrade` converts the stored vectors of an older SQLite file. The change is
  one-way, so an older version cannot read the converted file. Copy the file first. The command
  has no `--data-dir` option. Set `MEMTRUNK_CONFIG_DIR` to choose the directory.

LoCoMo retrieval on SQLite (`locomo_bench`), `recall_any@5`: 0.6113 before the release and 0.6393
now.

**PostgreSQL with pgvector.** p50 with the reranker off and on. The paraphrase `recall_any@5` with
the reranker off is 0.593, 0.547 and 0.360 at 1,000, 5,000 and 20,000 memories.

| Memories | Reranker off | Reranker on (opt-in) |
|----------|--------------|----------------------|
| 1,000 | 128.04 ms | 334.72 ms |
| 5,000 | 111.18 ms | 375.43 ms |
| 20,000 | 94.99 ms | 281.02 ms |

To reproduce one SQLite row, run this command with the size of the row.

```bash
MEMORY_EMBEDDER_URL=http://127.0.0.1:8082 \
  python -m memtrunk_benchmarks.scale_bench --database sqlite --reranker off --sizes 20000 \
  --probes 200 --paraphrase-probes 150 --out scale-sqlite-20000.json
```

The PostgreSQL rows use the Docker command above with `--database postgresql` and `--reranker off`
or `--reranker on`. The p95 and p99 values, and the reranker-on `recall_any@5`, are not in this
table. The result file of a run holds them.

## QA accuracy benchmark: `qa_bench`

`qa_bench` measures end-to-end question answering on LongMemEval and on LoCoMo. It ingests the
dataset into a local MemTrunk store. It recalls memories for each question. A reader model answers
from those memories. A judge model grades each answer. You give it an endpoint that speaks the
OpenAI chat completions protocol or the Anthropic messages protocol. The package calls no model on
its own, except the summarizer of the consolidated arm, which uses your endpoint too.

The runner never ships or downloads a dataset. You give the path of a local file. The LoCoMo
dataset is under CC BY-NC 4.0, which allows non-commercial use only. This repository ships no
LoCoMo data. Download `locomo10.json` from the
[`snap-research/locomo`](https://github.com/snap-research/locomo) repository yourself and keep it
outside this repository. The LongMemEval repository is under the MIT license. Check the license of
the dataset file that you download.

A `--smoke` run uses a fake reader and a fake judge. It proves that the pipeline works. Its
numbers say nothing about accuracy.

### Commands

```bash
# Offline smoke run: fake reader and judge, no network, under a minute.
# Without --out, a smoke run uses a temporary run directory and removes it at the end.
python -m memtrunk_benchmarks.qa_bench --benchmark longmemeval --smoke
python -m memtrunk_benchmarks.qa_bench --benchmark locomo --smoke --out runs/smoke-locomo
python -m memtrunk_benchmarks.qa_bench --benchmark locomo --smoke --consolidate

# Estimate calls, tokens and cost. It makes no network call. The prices are examples.
python -m memtrunk_benchmarks.qa_bench --benchmark longmemeval --dataset longmemeval_s.json \
  --estimate --price-in 0.10 --price-out 0.50
python -m memtrunk_benchmarks.qa_bench --benchmark longmemeval --dataset longmemeval_s.json \
  --estimate --consolidate --price-in 0.10 --price-out 0.50
# The same estimate for a model with a measured ratio and a long-prompt tier.
python -m memtrunk_benchmarks.qa_bench --benchmark longmemeval --dataset longmemeval_s.json \
  --estimate --chars-per-token 2.8 --price-in 0.10 --price-out 0.50 \
  --long-prompt-tokens 100000 --price-in-long 0.50 --price-out-long 2.50

# Check the endpoint with a few fixed calls before a paid run. It writes preflight.json.
python -m memtrunk_benchmarks.qa_bench --preflight --out runs/lme --consolidate \
  --benchmark longmemeval --dataset longmemeval_s.json

# Real run. It prints the estimate first and needs --yes (or MEMTRUNK_QA_ASSUME_YES=1).
python -m memtrunk_benchmarks.qa_bench --benchmark longmemeval --dataset longmemeval_s.json \
  --out runs/lme --yes

# The same run in a new session, so that it outlives your terminal. Run it again to resume.
bash memtrunk_benchmarks/run_qa.sh runs/lme --benchmark longmemeval \
  --dataset longmemeval_s.json --yes --consolidate --require-preflight
```

`--benchmark` is `longmemeval` or `locomo`. `--k` is the count that `memory_recall` is asked
for (default 150). With `--selection off` the delivered count can exceed it: see the section on the
selection arm. `--selection`, `--max-chars`, `--k none`, `--from-run` and `--grid` belong to the
selection arm: see the section on it. `--stages` takes a comma list of the stages below. `--json`
prints JSON. The next sections describe the other options.

`--estimate` prints the calls, the tokens and the cost of each stage, and the role of each stage:
reader, judge or summarizer. It adds a cost for each role. A price without a role applies to every
role. Use `--price-in summarizer=USD` and `--price-out summarizer=USD` to price the summarizer
apart. A price is in USD for each million tokens. The estimate lists its assumptions, and its
token ranges have no allowance for retries. A digest call counts 400 to 2,048 output tokens. The
memory package reserves 2,048 and lets a call return up to 4,096. A digest call that is cut there
splits its chunk, with at most 8 requests for a chunk. Another cut call is sent once more with up to
8,192. The estimate counts the reserve and no further request.

The estimate turns characters into tokens with a ratio. It assumes 4 characters for each token and
says that the value is an assumption. A current Claude model can give about 2.8. Use
`--chars-per-token X` to set the ratio. When `--out` names a run directory with a passed
`preflight.json`, the estimate uses the ratio and the constant overhead that the preflight
measured, and it says so. An option wins over a measured value. These options change the numbers
further:

- `--call-overhead-tokens N` adds N input tokens to each call, for example the constant that a
  gateway adds. The default is the measured overhead, or 0.
- `--thinking-output-share X` (from 0 up to below 1, default 0) says that thinking is the share X of
  the output tokens. The output of each call grows by the factor 1 / (1 - X), up to the output limit
  of the call. The value is an assumption. When the preflight measured a share, the estimate prints
  it as a hint.
- `--long-prompt-tokens N` counts the calls with more than N input tokens, for the low end and for
  the high end of each range. A provider can charge a higher price for such a call.
  `--price-in-long` and `--price-out-long` set that price, for every role or with `ROLE=USD` for one
  role. A call above the size then pays the long price for its input and its output. Without a long
  price the estimate prints the number of calls above the size and warns that the cost can be too
  low.

The estimate also prints the lower bounds of the ingest stage. `memory_remember` embeds each turn
inline. With an embedder URL set, the raw arm of LongMemEval_S therefore makes about 246,750 embed
calls, one after the other. The consolidated arm adds one enrichment embed call for each batch of
16 turns and more for the digests and the facts. It also makes 23,869 digest round trips one
after the other, and the memory package starts at most 60 digest calls a minute. That pace alone
needs at least 6.6 hours. The estimate says "at least" for both, because it counts no time for a
reply and makes no claim about the wall-clock time of a run.

`run_qa.sh` runs the stages one after the other. It starts itself in a new session, writes
`run_qa.log` in the run directory and creates `DONE` only when every stage ends well. It holds no
secret and no git command. It passes `--consolidate`, `--sample-per-type`, `--max-total-tokens`,
`--require-preflight`, `--selection`, `--max-chars` and `--k` to each stage. It refuses
`--preflight` and `--estimate`, because they run no stage. It refuses `--from-run` and `--grid`,
because they make their own run directories. The script sets `MEMTRUNK_QA_VIA_SHELL=1`, so the
runner also refuses them in a shortened form such as `--from`. A stage that fails stops the chain. Run the same command again to resume. The `report`
stage fails, and `DONE` stays absent, while a call that returned no answer text has an error record
(see the section on current Claude models).

The lock of a run directory is a symbolic link, `.run_qa.lock`, whose target is the process id of
the chain. The script prints one of these messages and exits with a non-zero status:

- `another chain (process N) holds this run directory`. The process N is alive. Wait for it, or
  stop it. If N is not a chain of this run, remove the lock link and run the command again.
- `a chain that died left <link>`. A starter claimed the lock of a dead chain and died too. Remove
  the named link and run the command again.
- `<link> does not name a process`. Someone changed the lock. Remove it and run the command again.
- `could not take the lock on this run directory`. Three tries failed. Run the command again.

### Environment variables

| Variable | Meaning |
|----------|---------|
| `MEMTRUNK_QA_BASE_URL` | Base URL of the endpoint. The runner posts to `<base>/chat/completions` for the `openai` protocol and to `<base>/messages` for the `anthropic` protocol, so an Anthropic base URL ends with `/v1`. It refuses `http://` unless the host is `localhost`, `127.0.0.1` or `::1`, or you set `MEMTRUNK_QA_ALLOW_HTTP=1`. The key would cross the network in clear text. |
| `MEMTRUNK_QA_API_KEY` | The key. |
| `MEMTRUNK_QA_API_KEY_FILE` | A file that holds the key, in place of `MEMTRUNK_QA_API_KEY`. The runner reads the file itself and refuses a file with a mode wider than `0600`. |
| `MEMTRUNK_QA_READER_MODEL` | The reader model name. |
| `MEMTRUNK_QA_JUDGE_MODEL` | The judge model name. |
| `MEMTRUNK_QA_PROTOCOL` | `openai` (default) or `anthropic`. |
| `MEMTRUNK_QA_AUTH_STYLE` | `bearer` (default) sends `Authorization: Bearer <key>`. `x-api-key` sends `x-api-key: <key>`. |
| `MEMTRUNK_QA_EXTRA_HEADERS` | Optional. A JSON object of extra request headers, for example a routing header of a gateway. See the section on extra headers. |
| `MEMTRUNK_QA_JUDGE_BASE_URL`, `MEMTRUNK_QA_JUDGE_API_KEY`, `MEMTRUNK_QA_JUDGE_API_KEY_FILE` | Optional. A separate endpoint and key for the judge. A judge URL that differs from the reader URL needs its own key. The runner never sends the reader key there. |
| `MEMTRUNK_QA_JUDGE_PROTOCOL`, `MEMTRUNK_QA_JUDGE_AUTH_STYLE`, `MEMTRUNK_QA_JUDGE_EXTRA_HEADERS` | Optional. The judge takes the protocol and the auth style of the reader when you leave them unset. It takes the extra headers of the reader only for the same URL. |
| `MEMTRUNK_QA_TEMPERATURE`, `MEMTRUNK_QA_JUDGE_TEMPERATURE` | Optional. The sampling temperature of the reader and of the judge, a number of 0 or more, or `none`. With no setting, the `openai` protocol sends `0` and the `anthropic` protocol sends no temperature. `none` sends none. The judge takes the reader setting when you leave its own unset. A current Claude model refuses the field. |
| `MEMTRUNK_QA_REQUEST_EXTRA`, `MEMTRUNK_QA_JUDGE_REQUEST_EXTRA` | Optional. A JSON object that the runner merges into the body of each request of the role. The runner refuses `model`, `messages`, `max_tokens`, `stream`, `system`, `tools` and `temperature`. The judge takes the reader object only for the same URL, model and protocol. See the section on current Claude models. |
| `MEMTRUNK_QA_READER_MAX_TOKENS`, `MEMTRUNK_QA_JUDGE_MAX_TOKENS` | Optional. The output limit of each call of the reader and of the judge, in tokens. The default is 1024 for both. The option `--reader-max-tokens` wins over the reader variable. |
| `MEMTRUNK_QA_ALLOW_HTTP` | Set to `1` to allow `http://` to a host that is not loopback. |
| `MEMTRUNK_QA_ASSUME_YES` | Set to `1` to start a real run without `--yes`. |
| `MEMTRUNK_QA_VIA_SHELL` | `run_qa.sh` sets it to `1`. The runner then refuses `--from-run` and `--grid`, even when you shorten the option name. Do not set it yourself. |

There is no option for the key on the command line. The key never goes to a log line, an error
message, a row, the manifest or a child process. The runner scrubs a key before it cuts a text, and
it replaces every key and every long header value that it holds with `[redacted]` in a reply before
it keeps the reply or sends it to the judge. It does not follow a redirect. The `openai` protocol
runs at temperature 0 by default, and the `anthropic` protocol sends no temperature (see the section
on current Claude models). The runner honors `Retry-After` (in seconds). It retries a `429`, a `5xx`
and a transport error with bounded exponential backoff and jitter, up to 5 times for each call. A
`4xx` status other than `429` stops the run at once. `--rpm` (default 60) is a ceiling on requests
per minute, and every retry counts against it. A run of 8 consecutive failed attempts stops the
dispatch with an error.

The judge key rule: when the judge URL differs from the reader URL, the judge needs its own key,
and the runner stops at the start without one. The judge never gets the reader key, and never the
reader extra headers, on another URL.

### The two protocols

With `MEMTRUNK_QA_PROTOCOL=anthropic` the runner sends `POST <base>/messages` with the header
`anthropic-version: 2023-06-01`. It reads the text blocks of the reply and counts the input tokens,
the cache read tokens and the cache creation tokens as prompt tokens. With `openai` it sends
`POST <base>/chat/completions` and reads `choices[0].message.content` and `usage`. The manifest
records the protocol, the auth style and the served-model check of each role. `--resume` stops when
one of them differs.

### Current Claude models, sampling and thinking

A current Claude model on the messages protocol differs from older models in three ways. It refuses
the request field `temperature` with HTTP 400. It thinks by default, and the thinking tokens count
as output tokens against `max_tokens`. A reply can hold only a `thinking` block when the limit is
small. The runner handles these cases as follows.

- **Sampling.** The `anthropic` protocol sends no temperature by default. The `openai` protocol
  sends `0`. `MEMTRUNK_QA_TEMPERATURE` (and `MEMTRUNK_QA_JUDGE_TEMPERATURE`, which falls back to it)
  sends a number, or `none` sends no temperature. The manifest records the value that each role
  sent, or `not sent`.
- **Request extras.** `MEMTRUNK_QA_REQUEST_EXTRA` holds a JSON object that the runner merges into
  the body of each reader request. `MEMTRUNK_QA_JUDGE_REQUEST_EXTRA` does the same for the judge.
  The judge takes the reader object only for the same base URL, model and protocol. The runner
  refuses `model`, `messages`, `max_tokens`, `stream`, `system`, `tools` and `temperature`, and on
  the `openai` protocol also `max_completion_tokens` and `n`, because they change the limit or the
  number of choices that the runner reads. It names the variable in the message. The runner sends
  the fields as given, so a field such as `metadata` reaches the gateway. The manifest records the
  whole object of each role. Never put a key or personal data in the extras. The runner refuses a
  value that holds the API key of either role or the value of an extra request header, and the
  message prints no value. The runner sorts the keys, so the same object in another key order is the
  same setting. Two examples:

  ```bash
  export MEMTRUNK_QA_REQUEST_EXTRA='{"thinking": {"type": "disabled"}}'
  export MEMTRUNK_QA_REQUEST_EXTRA='{"output_config": {"effort": "low"}}'
  ```

- **Effort options.** `--reader-effort` and `--judge-effort` send `output_config.effort` with each
  request of one role. The levels are `low`, `medium`, `high`, `xhigh` and `max`. A higher level
  lets the model think more, and the thinking counts as output tokens against the output limit of
  the role. Unset, the runner does not send the field, and the model uses its own default. The
  vendor page names `medium` as that default for `claude-haiku-5-5`. The runner does not know the
  default of a model. It only forwards the level. A model without this field can refuse the
  request. The options need the `anthropic` protocol, and the runner refuses them on the `openai`
  protocol. The runner also refuses an option when the extras of that role already set
  `output_config.effort`, and it keeps the other keys of `output_config` that the extras set. The
  manifest records the level as `reader.effort` or `judge.effort`, only when it is set, and
  `--estimate` does not model it. `--resume` refuses a run that used another level, and
  `--from-run` lets each level differ.

- **Output limits.** The reader sends up to 1024 output tokens and the judge sends up to 1024. A
  short answer needs far fewer, but the limit includes the thinking. A test on a small reasoning
  question used 47 thinking tokens of 59 output tokens, so a limit of 40 left no answer text. A
  limit that is too large costs nothing, because the model stops at the end of its answer. Change
  the limits with `MEMTRUNK_QA_READER_MAX_TOKENS` and `MEMTRUNK_QA_JUDGE_MAX_TOKENS`. The
  preflight sends 1024 on its fixed prompts, and 4096 on the call that is like a summarizer call.
  The manifest records both limits.
- **A reply with no answer text.** The parser joins the `text` blocks and skips the others. A reply
  with no text, for any stop reason, is a failed call. It is never an answer. When the stop reason
  is `max_tokens`, the message says that the output limit was reached before any answer text. It
  names the two remedies: a larger limit, or thinking turned off in the request extras.
  The client retries such a call as it retries a `5xx`. After the last retry, the question gets an
  error record in `errors.jsonl`. It gets no row in `read.jsonl` or `judge.jsonl`. A judge never
  grades an empty answer, and a verdict is never empty. If 8 attempts fail in a row, the dispatch
  stops with the message instead.
  A run with error records writes `summary.json` with `"complete": false` and the count of each
  kind. It prints the number of questions that the numbers leave out. It exits with status 1 and
  creates no `DONE`. Run the same command again: a resume asks the failed questions again.
  The provider bills the tokens of the empty replies. The summary counts them as
  `discarded_tokens`, and they count against `--max-total-tokens`.
- **A cut reader answer.** The runner keeps a reader reply with text and the stop reason
  `max_tokens`, and the judge grades it. Its row says `"truncated": true`. The summary counts such
  rows in `overall.truncated_answers`, and the first lines of the text summary print the count.
  Read the accuracy next to that count. A reader reply with the stop reason `refusal` is kept and
  judged in the same way. Its row says `"refused": true`, and `overall.refused_answers` counts such
  rows. The score rule does not change.
- **A cut or refused judge reply.** A judge reply that the limit cut, or that has the stop reason
  `refusal`, is an error like an empty reply. The runner never scores it. A cut reply is retried as
  the retry policy allows. A refusal is not retried, because a retry cannot change it, and an empty
  reply with the stop reason `refusal` is not retried either. The question gets an error record.
  The message names `MEMTRUNK_QA_JUDGE_MAX_TOKENS`.
- **A partial run.** While a question has an error record, `summary.json` has `"complete": false`
  and `overall.partial: true`, and the first line of the text summary says `PARTIAL`. The accuracy
  then covers only the answered questions. Do not publish it.
- **An ambiguous LongMemEval verdict.** The score of a LongMemEval verdict keeps the upstream rule
  that the word "yes" occurs anywhere in the reply, so the number stays comparable. With a limit of
  1024 tokens, a judge can reason in text, and then the rule can score a reply such as "No. I would
  not say yes here." as correct. A `judge` row has `"ambiguous": true` when the reply has more than
  three words, or holds both the word "yes" and the word "no". The summary counts such rows in
  `overall.judge_ambiguous` and prints the count in its first lines. If the count is not 0, set
  `MEMTRUNK_QA_JUDGE_MAX_TOKENS=10` and turn thinking off for the judge through
  `MEMTRUNK_QA_JUDGE_REQUEST_EXTRA`. At a limit of 10, a reply that is longer than the limit is an
  error and the run stops after 8 in a row. The judge must answer with one word at that limit.
  If it reasons in text, use a judge that answers bare, or keep the larger limit and read
  `overall.judge_ambiguous`. The preflight sends one judge-shaped prompt with the judge
  settings and gives a WARN line when the reply is not a bare verdict. `preflight.json` keeps the
  warning in the `warn` field of the check. The LoCoMo judge answers in
  JSON, so its rows are never flagged.
- **Thinking tokens.** A reply of the messages protocol reports `thinking_tokens` in
  `output_tokens_details`. A `read` or `judge` row records the number when the reply reports it,
  and the summary sums it for each role.

The consolidated arm uses the memory package for its digests. That package sends no `temperature`,
has no public setting for `thinking` or effort, and sends a `max_tokens` of at least 4096 for a
digest. A digest from a reply with only a thinking block is empty, and the memory package then
falls back to an extractive digest, which stops the run after that case. The consolidated arm
needs a model, or a route, that answers these calls with text. The preflight with `--consolidate`
sends a call that is like a summarizer call. It gives a STOP line when the reply has no answer
text.

### Extra headers

`MEMTRUNK_QA_EXTRA_HEADERS` holds a JSON object, for example `{"x-route": "benchmark"}`. The runner
sends each pair on every call of its role. It refuses a name that is not a valid header name, a name
that it gets twice, and a value that is not plain ASCII text without control characters. It also
refuses these names, because the runner sets them or they carry a credential: `authorization`,
`proxy-authorization`, `x-api-key`, `api-key`, `x-goog-api-key`, `cookie`, `host`,
`content-length`, `content-type`, `transfer-encoding`, `te`, `upgrade`, `expect`, `connection` and
`anthropic-version`. A header value is a secret. The manifest
holds the header names only, and a reply that repeats a value of 6 characters or more shows
`[redacted]`. The runner does not send the extra headers on the consolidation calls, because the
memory package sends none.

### The served-model check

A reply of the messages protocol names the model that served it. The runner stops the dispatch
unless that name is the exact model that you asked for, the name plus a dash and 8 digits (a dated
snapshot), or the name plus `-latest`. A name such as `claude-haiku-5-50` or
`claude-haiku-5-5-mini` for the request `claude-haiku-5-5` stops the run. The preflight uses the
same rule. `--warn-on-model-mismatch` prints one warning for each name and goes on. Every `read`
and `judge` row records `served_model`. The limit: a chat completions route can echo the name of
the request, so with the `openai` protocol the runner records the name and never checks it. The
manifest says `recorded only` for such a role, and the preflight calls the name an echo, not
proof. A gateway that rewrites the model after it checks the name is also out of reach.

### The preflight

`--preflight` needs `--out` and a real endpoint. It makes a few fixed calls with the same client and
key as a run. It checks that the route answers, that the reply names the requested model (messages
protocol), that two identical prompts cost the same prompt tokens, that prompt tokens grow on a
straight line with the prompt size, and that the shortest prompt carries no large fixed overhead. It
sends the sampling field and the request extras of the real run, and a refusal of `temperature`,
`top_p` or `top_k` gives a STOP line that names the field and the setting that removes it. A small
reasoning question with the output limit of the real run must return answer text, and a reply with
only thinking gives a STOP line with the two remedies. The straight-line fit gives the characters
for each token and the constant overhead. `preflight.json` records them, with the share of the
output tokens that the probe replies spent on thinking, and `--estimate --out` uses them. The fixed
probes use the larger of 1024 and the output limit of the role, so raising the limit clears a STOP
line from them. With `--consolidate` it also puts one synthetic session through consolidation in a
throwaway store, and sends one call with the key in the `x-api-key` header, no other header, no
sampling field, no request extra and an output limit of 4096, because the memory package sends its
summarizer key and calls that way. It stops with a clear message when the route refuses that call or
when the reply holds no answer text. The report never holds a key, a header value or a URL. It
writes `preflight.json` in the run directory.

`--require-preflight` refuses to start unless the run directory holds a passed preflight for the
same endpoints, models, protocols, key, headers, request fields and output limits. A consolidated
run needs a preflight that covered consolidation.

What the preflight cannot prove:

- That no later prompt gets added context. A gateway can add context that depends on the question
  text. The preflight only sends its own fixed prompts.
- That the gateway stores no request text. Read the stored records of the gateway before and after
  the run.
- The state of the gateway: counters, stored text and logs. Compare them yourself.
- The served model on a route that echoes the name of the request.
- That the served model stays the same. A routing rule can change later. The run records the served
  model of every reply.
- What the model provider keeps or logs.
- Added context below the allowed fixed overhead of the shortest prompt.
- With `--consolidate`: the token counts of the consolidation calls. They come from the memory
  package, and neither the runner nor `--max-total-tokens` sees them.

### The keyed fingerprints and `resume.key`

A preflight, or a first run with an embedder URL set, creates `resume.key` in the run directory. It
is a random key with mode `0600`. Two 16-character keyed hashes use it. The manifest holds the hash
of the embedder URL variables. `preflight.json` holds the hash of the endpoints, models, protocols,
auth styles, keys and header values. Without the key, nobody can confirm a guessed URL or header
against a hash. Never publish `resume.key` with a run, and never copy it into a report. A resume
stops when the file is gone and the manifest holds a hash.

### The two arms

A default run is the raw arm. It measures the corpus of raw turns: no digest is built and the
memory package makes no LLM call. The memory package turns consolidation on by default, so the
raw arm keeps the Deep memory gate of its store closed and queues each session without waiting. The
runner reads each case after the ingest and stops when the store holds a digest, a semantic row or
a procedural row. A raw arm number
is not comparable with a consolidated arm number.

`--consolidate` is the consolidated arm. It means what it means for `locomo_bench` and
`longmemeval_bench`: the runner waits on consolidation after each session, so LLM digests, facts and
procedures join the pool of recall. Before each wait the runner enriches every captured turn of the
session, so a digest covers the whole session. The summarizer is the reader endpoint and model. It
needs `MEMTRUNK_QA_PROTOCOL=anthropic` and a base URL that ends with `/v1`, because the memory
package posts to `<base>/v1/messages` with the key in `x-api-key`. The key reaches the memory
package through the environment of the runner process while the store is open and goes back out
after it closes. It goes to no argument vector, file, log line or child process. The runner also
sets `MEMORY_GATEWAY_URL` to a URL that no summarizer uses for that time. The memory package adds a
usage accounting header to a call whose base URL equals that URL, and an empty URL falls back to the
loopback address of the memory process. The summarizer must send no extra header. When the store
closes, the runner restores every variable, even after an error, and drops the cached memory
settings and the cached summarizer, because both hold the key.

After each case the runner stops the run, with a message that names the case, when:

- the store has no LLM summarizer, or a digest came from the extractive fallback;
- captured turns are still in the working tier;
- captured turns still wait in the capture inbox after the enrichment, for example after a failed
  database write;
- a session has no digest and holds a captured turn of at least the memory floor of characters
  (`memoryMinContentChars`, 20 by default);
- a session has a digest and holds no such turn.

The memory package enriches no captured turn below that floor. A session whose turns are all below
it has no working turn, so its consolidation job ends with no summarizer call and no digest. The
package gives such a session raw rows only, and the runner accepts it. The rule is exact: a session
has a digest if and only if it holds one captured turn of at least the floor. The runner reads the
floor from the memory package and measures the captured text, which the package strips, with the
speaker name in front when `--speakers name` is set. A score on such a corpus is still a
consolidated score. The `corpus` block of the `ingest` row holds `undigested_sessions` with the
`count`, the `session_ids` and the `reason`, and `corpus_result` in the manifest holds the total
and the ids of each case.

Each stop protects the score from a corpus that is not the consolidated one. The most likely cause
is a spend cap of the memory package. The runner prints one line about it before a run and in the
estimate, and the preflight prints it when you pass `--benchmark` and `--dataset`.

What can stop a consolidated run. The runner makes one memory user for each case, so each limit
below applies to one case alone:

| Limit | Default | What happens past it | Raised by |
|-------|---------|----------------------|-----------|
| Estimated spend of the env summarizer for one user in one UTC day | 1.00 USD | Digests come from the extractive summarizer with no error. The runner stops after the case. | A stored fallback summarizer row with its own `dailyCapUsd`. That row carries its own endpoint key, so the runner does not set it. |
| `dailyDigestSpendCapUsd`, estimated spend for one user in one UTC day | 100.0 USD | A session gets no digest until the next UTC day. The adjudicator then treats each fact as distinct, which the runner cannot see. | The memory setting `dailyDigestSpendCapUsd`. The runner leaves it at the default. |
| `consolidationMaxRequestsPerMinute` | 60 | Digest calls start at least one second apart in the process. This slows the ingest stage and stops nothing. | The memory setting. The runner leaves it at the default. |
| `consolidationLookahead` | 1 | With 1, the digest calls of a user run one after the other. Above 1, up to that many calls of one user run together, and the memory package still stores the results in session order. The stored result is the same for every value. A value above 1 can cost a few more calls while known facts are on. | The runner option `--consolidation-lookahead N` sets it in the store of each case. It needs known facts off, and the run stops while they are on. |
| `consolidationStallTimeoutSec` and `consolidationItemDeadlineMaxSec` | 300 s and 2400 s | The memory package cancels a session that makes no progress for 300 s, or that runs longer than 2400 s. The session has no digest, so the runner stops. | The memory settings. |

The estimate of the memory package for a digest is its own number, not your invoice. It uses the
catalog price of the model, and a floor of 0.005 USD for each digest or adjudicator call when the
model has no price. `--estimate --consolidate` and `--preflight --consolidate` print `note:` when
the largest case stays under the 1.00 USD cap and `warning:` when it can pass it. Set
`MEMTRUNK_QA_READER_MODEL` for the estimate, so that it knows the model.

The recalled digest gets a date. The reader prompt says that a memory from one conversation starts
with the date of that conversation in square brackets, and that a memory with no date is a general
fact. A raw turn already starts with its date. The runner puts the date of the covered session in
front of a digest. A digest that covers more than one session gets the first and the last date. A
fact or a procedure with no session gets no date. Both arms use the same prompt. Each `read` row
records `dated_from_mapping`, the number of rendered rows that got a date from the mapping. Both
reader prompts say this. `--resume` refuses a run directory that read with the other prompt.

The manifest records the arm in `memory.corpus` and `memory.consolidation`. Each `ingest` row holds a
`corpus` block with the corpus that the store held, and the final manifest holds `corpus_result`.
`--resume` stops on a mix of the two arms.

### The hook-shaped ingest

`--ingest hook` is a diagnostic. It builds the corpus of a hook-only install. The runner calls
`memory_capture_turn` for each turn with its real role. It never calls `memory_remember`. It then
enriches the captured turns in process and reads the store back. The default is `--ingest bench`.

- The reader sees each memory as the product renders it: `[ISO ts] role: text`, in timestamp order. The runner does not map session dates in this mode.
- The store holds the role of a turn and not the speaker name. A LoCoMo score from this arm is lower for a reason that is not retrieval quality.
- A turn under 20 characters is not stored. The count includes the image caption. LoCoMo has 60 such turns, and 1 of them is a gold turn. Each `ingest` row lists them in `unstored`.
- The row timestamp is the session date of the dataset. The arm simulates use on that day. A real hook stamps the capture time.
- All turns of one session share one timestamp. Within a session, the order of the rows follows the recall rank and not the order of the conversation. A real hook gives each turn its own capture time.
- Enrichment runs to the end here. A real hook enriches up to 4 batches of 16 rows for each call, within 2.5 s of its 5 s limit. Later calls drain the rest.
- The runner checks that each stored memory holds the role and the text of its turn, and writes the gold map from that join. A mismatch stops the run.
- The runner line does not escape forged tag shapes as the product block does. LoCoMo has no such shape. Four LongMemEval turns hold one.

`--resume` and `--from-run` refuse a run that used the other mode. `--ingest hook` does not
combine with `--consolidate`: the consolidated hook arm is not decided yet. The manifest records
`settings.ingest`, and `--estimate` counts no per-turn ingest call in this mode.

### Named speakers

`--speakers name` is a diagnostic for LoCoMo. LoCoMo has two human speakers. The loader gives the
second one the role `assistant`, and the digest writer reads that role as an AI persona. With the
option the runner captures both speakers as `user` turns with the text `Speaker: text`. The
remembered copy of each turn does not change. The enrichment keeps 36 more short turns in this
mode, because the speaker name lifts them over the 20-character floor.

The default is `--speakers role`, and a default run does not change. The option does not combine
with `--ingest hook` or with LongMemEval. The manifest records `settings.speakers` only in this
mode. `--resume` and `--from-run` refuse the other mode.

### The selection arm and the grid

A selection arm lets the local gate choose the memories that the reader sees. The gate scores each
recalled memory with an installed selection artifact. It keeps each memory whose score reaches the
threshold of the artifact. The count of kept memories differs from question to question. For the
on arm, `--k` and `--max-chars` are ceilings on that count. For the off arm, `--k` is the base count,
and the original recall can add joined rows after the cut. So the off arm can deliver more than `k`
items. In a smoke run of LoCoMo, `--k 2` delivered up to 4 items. `--max-chars` still bounds the
rendered text of both arms. A selector-off arm and a selector-on arm share one corpus and differ only
in the recall stage.

| Option | Default | Meaning |
|--------|---------|---------|
| `--selection off` or `on` | `off` | `on` turns the gate on for the recall stage. |
| `--consolidation-lookahead N` | `1` | Needs `--consolidate`. `N` is from 1 to 8. Above 1, `ingest` queues every session of a case. It then calls consolidation until one call consolidates no session. The memory package runs `N` digest calls of the case together. The stored result is the same for every `N`. The option needs known facts off (`MEMORY_KNOWN_FACTS_ENABLED=false` or `MEMORY_KNOWN_FACTS_K=0`). With known facts on, the run stops before any call. |
| `--max-chars N` | none | The character budget of the recall result, from 200 to 8000. It applies to both arms and only lowers the budget of the setting `MEMORY_INJECTION_MAX_CHARS`. Without it, the budget is that setting, which is 24,000 in the runner. `--grid` needs `--max-chars`, so grid cells do not run at the 24,000 default. Without it, the off arm is unchanged. |
| `--max-row-chars N` | none | Caps each row of the product block at `N` characters for each captured turn, with the same `...` marker as the shipped cut. It only lowers the ceiling of a quarter of the budget, so more rows fit in the same budget. It sets `MEMORY_INJECTION_MAX_ROW_CHARS` for the run. The manifest records `injectionMaxRowChars` only when the value is above 0, and `metrics.json` records `reproducibility.injectionMaxRowChars` the same way. It needs `--render product`. The runner refuses it with the reader render, also when the variable `MEMORY_INJECTION_MAX_ROW_CHARS` sets it. `--from-run` accepts it as a settings difference, and a resume needs the same value. Without it, the environment value applies. The default is off, also in the local engine. |
| `--k N` or `none` | `150` | With `--selection on`, a hard ceiling on the delivered items. `none` removes it, so the character budget is the only ceiling. `none` needs `--selection on`. With `--selection off`, the base count: more items can arrive. The tool refuses a value above the setting `MEMORY_MCP_MAX_K`, which is 150 in the runner, so a higher value needs that setting. A value above the rows that the pool holds changes nothing: see [How a recall works](../docs/how-it-works.md#how-a-recall-works). |
| `--row-excerpt` | off | Shows a row that the per-row ceiling cuts as the text around the words of the question, not as its start. A row that the remaining budget cuts keeps its start. It sets `MEMORY_INJECTION_ROW_EXCERPT` for the run. The product render passes the question to the packer as the query. The manifest records `injectionRowExcerpt: true` only when it is on, and `metrics.json` records `reproducibility.injectionRowExcerpt` the same way. It needs `--render product`. The runner refuses it with the reader render, also when the variable `MEMORY_INJECTION_ROW_EXCERPT` sets it. `--from-run` accepts it as a settings difference, and a resume needs the same value. Without it, the environment value applies. The default is off, also in the local engine. |
| `--row-exempt-rows K` | none | Lets the first `K` captured turns of the product block keep the shipped ceiling of a quarter of the budget, so that `--max-row-chars` cuts only the later rows. `K` is at least 1. It needs `--render product` and a row cap, from `--max-row-chars` or `MEMORY_INJECTION_MAX_ROW_CHARS`. It sets `MEMORY_INJECTION_ROW_CAP_EXEMPT_ROWS` for the run. The manifest records `injectionRowCapExemptRows` only when `K` is above 0, and `metrics.json` records `reproducibility.injectionRowCapExemptRows` the same way. The runner refuses it with the reader render and without a row cap, also when the variable sets it. `--from-run` accepts it as a settings difference, and a resume needs the same value. Without it, the environment value applies. The default is off, also in the local engine. |
| `--packer-mode score` or `density` | none | The order in which the local gate hands its rows to the block packer. `score` keeps the gate order. `density` puts the rows with the most gate probability per charged character first. It is required with `--selection on`, so a run never reads the shipped default (`density` since memtrunk-memory 0.28.0). The runner refuses it without `--selection on`. It overrides `MEMORY_PACKER_MODE` for the run. The manifest records `packerMode` when the gate is on, and `metrics.json` records `reproducibility.packerMode` the same way. A run before memtrunk-memory 0.28.0 packed in score order and has no `packerMode`. A `--from-run` copy may differ from its source in `packerMode`. With `--grid` the option goes to the cells with the gate on, and it is required when the grid has such a cell. The product render lists the rows in the packer order. |
| `--keep-floor N` | none | Lets the local gate deliver at least `N` rows when it keeps one row or more. The rows that the gate dropped fill the rest in recall order. A gate that keeps no row stays empty. `N` is at least 1. It needs `--selection on`, and it sets `MEMORY_SELECTION_KEEP_FLOOR` for the run. The manifest records `selectionKeepFloor` only when `N` is above 0, and `metrics.json` records `reproducibility.selectionKeepFloor` the same way. The runner refuses it without `--selection on`, also when the variable sets it. `--from-run` accepts it as a settings difference, and a resume needs the same value. In a run with a floor, `keptCount` counts the filled rows too. Without it, the environment value applies. The default is off, also in the local engine. |
| `--from-run DIR` | none | Copies the corpus of the finished run `DIR` into the new run directory `--out`, and stops. `--k`, `--selection`, `--packer-mode`, `--max-chars`, `--reader-prompt`, `--render`, `--reader-effort`, `--judge-effort` and the recall settings below may differ from that run. The copy reads with the reader prompt that this command names, v3 by default, also when the source run read with v2. A source that is shard I of N needs `--shard I/N`, and the copy is that shard too (see [Shards](#shards)). |
| `--allow-model-difference` | off | Needs `--from-run`. Lets the model name and the output limit (`max_tokens`) of the reader and the judge differ from the source run, and no other model setting. The copy refuses when both model names equal those of the source run. The manifest then holds `modelDifference: true` beside `from_run`. It does not combine with `--only-gate-differs`. See [A stronger reader and judge](#a-stronger-reader-and-judge). |
| `--render reader` or `product` | `reader` | `reader` sends the benchmark reader prompt. `product` sends the block that the product injects, then the question and one wrapper sentence. See [The product render](#the-product-render). Not with `--reader-prompt`. |
| `--grid`, `--grid-selector LIST`, `--grid-k LIST` | off | One corpus and several arms. `--grid-selector` defaults to `off,on` and `--grid-k` to `10,25,50`. |

The runner recalls with the recall depth of the local engine. Without other settings it uses a
24,000 character budget, no per-session cap and the fusion constant 10, as the hooks do. The
manifest records the budget as `injectionMaxChars`, the cap as `maxPerSession` and the constant as
`fusionRrfK`, and only when the value differs from the settings class (8000, 3 and 60). To
reproduce a run that was made before this default, pass `--k 10` and set
`MEMORY_INJECTION_MAX_CHARS=8000`, `MEMORY_MAX_PER_SESSION=3` and `MEMORY_FUSION_RRF_K=60`. A
`--resume` that differs in one of these settings names the variable in its refusal. A `--from-run`
arm can change them.

A run with the gate on that was made before memtrunk-memory 0.28.0 has no stored `packerMode`. This runner cannot resume it. Start a new `--out`, or copy its corpus with `--from-run`.

`--selection on` needs three things: the selection artifact, the `numpy` package and the local
embedder. The package ships the artifact in `memtrunk_memory/selection_data/`, so you download
nothing. An operator file in the model cache can replace it, when its hash is registered in this
build. The `local` extra (`memtrunk-memory[local]`) brings `numpy` and the local embedder. Before any
model call, the runner checks the three and makes one probe recall on a throwaway store. It refuses
with one message that says what is missing and how to fix it. The
runner sets the gate for the recall stage itself. The off arm stays off, even when
`MEMORY_LOCAL_SELECTION` is on in your environment.

Every recall of an on arm must use the gate. When one does not, the runner stops, names the question
and keeps the rows so far. Run the same command again to ask that question again. An empty pool is no
failure. A recall of an off arm must hold no selection record.

A run that uses `--selection on`, `--max-chars`, `--k none` or `--from-run` adds these fields to each
`recall` row. They hold ids and numbers, and no text of the dataset.

| Field | Meaning |
|-------|---------|
| `poolSize`, `keptCount`, `scorerMs` | The rows that the gate scored, the rows that it kept before `--k` and `--max-chars`, and the time of the scorer. `null` in an off arm. |
| `selectionApplied`, `selectionReason` | Whether the gate chose the rows, and the reason when it kept nothing (`gate_empty`). `null` in an off arm. |
| `deliveredCount`, `deliveredIds` | The count and the memory ids of the items that the recall returned. |
| `formattedChars`, `readerChars` | The characters of the formatted result, and of the context that the reader sees. |
| `goldTotal`, `goldKept` | The gold references of the question, and the ones that appear among the delivered items. |
| `deliveredNotGold`, `deliveredUnmapped` | The delivered items that map to a turn or session outside the gold, and the items that map to none. |

The gold references of LoCoMo are the evidence turn ids of the question. The gold references of
LongMemEval are the answer session ids, so the match is at session level. The ingest stage keeps the
map from memory id to turn reference in `gold.jsonl`, with one row for each ingested case. A digest
of a consolidated store maps to no turn, so it counts as `deliveredUnmapped`. The gold share of an
arm on a consolidated store is thus a lower bound.

`summary.json` gains a `delivery` key. It holds the `arm`: the selection mode, the artifact hash,
`k` and `maxChars`. It also holds numbers for `overall` and for each group of the benchmark:

- The mean, median, p10 and p90 of `keptCount`, `deliveredCount` and `readerChars`.
- The share of questions where the gate kept nothing, and the count of each reason.
- `gold_share_kept`, the share of the gold references that the recall delivered, over the
  questions that have gold references.
- `delivered_not_gold_share` and `delivered_unmapped_share`, the shares of the delivered items that
  are not gold or that map to nothing, over the same questions.
- The p50 and p95 of the scorer time.

No key of the earlier summary changes.

The manifest records `settings.selection` (the mode and the artifact hash), `settings.maxChars` and
`settings.k` (`null` for `none`). A run that leaves them at their defaults has no such key, so its
manifest and its fingerprint stay as before. `--resume` stops when one of the three differs.

`--from-run` copies these files and no other: `store/benchmark.db` with its `-wal` and `-shm` files
when they exist, `ingest.jsonl`, `gold.jsonl`, `resume.key` and `preflight.json`. It writes a new
`manifest.json` that names the SHA-256 of each corpus file. It never copies a result file, `DONE` or
a lock file. It refuses unless all of these hold:

- The source has `DONE`, the run lock is free and the ingest holds every case of the plan.
- The dataset options and every setting except `--k`, `--selection`, `--packer-mode`, `--max-chars` and the recall
  depth settings of the next paragraph equal those of the source.
- The target does not exist or is an empty directory.

The runner builds the copy in a temporary directory beside the target and renames it in one step.
It never opens the source with SQLite and never changes it. The run lock proves that no runner has
the store open, so the files are plain files. A `-wal` file can hold committed frames that no
checkpoint has moved into the database yet. After a kill it can also hold the frames of a
transaction that never finished. SQLite applies the committed frames when it opens the copy and
ignores the others. So the copy takes the database file and its `-wal` and `-shm` files together.
Each copied file keeps the permission bits of its source, and the umask can only narrow them. The
runner refuses a target inside the source and a source inside the target. Each arm gets its own
copy, because the recall stage writes telemetry into the store.

```bash
# Copy the corpus of the ingest-only master of a grid, then run an arm over it.
python -m memtrunk_benchmarks.qa_bench --benchmark locomo --dataset locomo10.json \
  --from-run runs/locomo-grid/master --out runs/locomo-on --selection on --max-chars 8000
python -m memtrunk_benchmarks.qa_bench --benchmark locomo --dataset locomo10.json --yes \
  --out runs/locomo-on --selection on --max-chars 8000 --resume --stages recall,read,judge,report

# One corpus and every arm: estimate first, then run.
python -m memtrunk_benchmarks.qa_bench --benchmark locomo --dataset locomo10.json --grid \
  --grid-selector off,on --grid-k 10,25,50 --max-chars 8000 --out runs/locomo-grid --estimate
python -m memtrunk_benchmarks.qa_bench --benchmark locomo --dataset locomo10.json --grid \
  --grid-selector off,on --grid-k 10,25,50 --max-chars 8000 --max-total-tokens 20000000 \
  --out runs/locomo-grid --yes
```

`--grid` runs the cells in this order: each count with each selector, then `none` for the on
selector. The example gives `off-k10`, `on-k10`, `off-k25`, `on-k25`, `off-k50` and `on-k50`.
`--grid-k` also takes `none`, which adds `on-knone` at the end. `--grid-selector` and `--grid-k`
need `--grid`.

The master has run no recall stage, so its copies hold no recall telemetry. A copy of an arm that
did run the recall stage carries the recall telemetry rows of that arm in its store.

The grid prints the estimate table first. The table assumes exactly `k` memories for each question
(50 for `none`). So it is an upper bound for the on cells. It may undercount the off cells, because
the original recall can add joined rows beyond `k`.
`--grid --estimate` prints the table and exits with no model call.

A real grid needs `--max-chars` and `--max-total-tokens`. The ceiling applies to each cell, and the
grid prints the sum as the worst case. The grid sets `--k`, `--selection` and `--stages` itself, and
it refuses them.

The grid builds the corpus once in `OUT/master`. It writes `OUT/master/DONE` when the ingest ends.
Each cell is then a `--from-run` copy of the master in `OUT/<cell>`, followed by the stages
`recall`, `read`, `judge` and `report`. Each step runs in a process of its own.

A cell that fails does not stop the others. `OUT/grid.json` and the table at the end list the state
and the path of each cell. The file holds absolute local paths. Run the same command again to resume.
The grid skips each cell that has a `DONE` file, and it keeps the state `done` of such a cell, even
when the corpus step of the rerun fails. The grid does not detach itself. Start it in a session of your own, as in the section
on `run_qa.sh`.

A published table must name the settings of each arm: `--k`, `--max-chars`, the selection mode and
the artifact hash. The numbers depend on them. The `delivery.arm` key of each `summary.json` holds
them.

### A subset and a token ceiling

`--limit N` asks a seeded sample of N questions (`--seed`, default 0). `--sample-per-type N` asks a
seeded sample of up to N questions of each question type (LongMemEval) or category (LoCoMo), and all
questions of a smaller type. The runner then ingests only the cases of the sample. The two options
exclude each other. The manifest records the rule, the seed and the sample, and `--resume` stops
when one differs.

`--max-total-tokens N` stops the dispatch cleanly when the replies of the reader and the judge,
over all stages and all earlier runs of the directory, report N tokens or more. It exits with
status 1 and says how many questions it did not start. Run the same command again, with a higher
ceiling, to resume. A resume that changes or drops the ceiling prints a note, and the manifest
lists the ceiling of each launch in `throughput.ceiling_history`. Up to `--concurrency` calls in
flight can add tokens past the ceiling. The
ceiling does not count the consolidation calls: set a limit on the key too.

### Stages

| Stage | What it does |
|-------|--------------|
| `ingest` | Loads each case into a store in the run directory, with the ingestion of the retrieval runners. With `--consolidate` it waits on consolidation and checks each case. With `--consolidation-lookahead` above 1 it queues every session first. It then calls consolidation until one call consolidates no session. |
| `recall` | One `memory_recall` for each question. |
| `read` | The reader answers each question from the recalled memories. With `--render product` it answers from the block of the product. |
| `judge` | The judge grades each answer against the gold answer. |
| `report` | Writes `summary.json` and prints it. |

There is no separate `consolidate` stage. The raw arm calls `memory_consolidate` with `wait=false`
for each session, so it only queues the session. The consolidated arm waits.

The default reader prompt is v3, the constant `READER_PROMPT_V3` in `_qa_llm.py`. The option
`--reader-prompt` below selects the other one. The manifest holds the version and the sha256 of the
chosen prompt. The reader gets the question, the question date when the dataset has one (LongMemEval)
and the memories that `memory_recall` returned, in the relevance order of the recall. Each memory is
its stored text, which can run over several lines. The production injection block differs: it puts
each memory on one line, adds a header and lists the memories by time. With the density packer the
block lists them in pack order. The reader does not get the
`The current date` line of that block. The line holds the clock of the ingest run, not a date of
the dataset.

`--reader-prompt {v2,v3}` selects the reader instruction. The default is `v3`. `v2` is the constant
`READER_PROMPT`. Its text does not change, so `--reader-prompt v2` repeats a run that read with v2.
The default changed from `v2` to `v3`. This is a change of the benchmark runner, never of a
product setting. A run with no option reads with v3, so its score for the same corpus can differ from
the score of an older run. The option changes the reader instruction only. The judge prompt, the
judge model, `--k` and `--max-chars` stay as they are. Rule 5 of v3 assumes a transcript that has
speaker names, as the `--speakers name` ingest gives for LoCoMo. The default is `--speakers role`,
so pass `--speakers name` to match the headline row D2v3.

The manifest holds the version and the sha256 of the chosen prompt, and `summary.json` does not
name it. A published row must quote both values. `--resume` refuses a run that used the other
prompt. The message names the option to pass. A run directory made with v2 and resumed with no
option stops with `Pass --reader-prompt v2 to continue this run`. `--from-run` lets the reader
prompt differ, and no other reader setting. So the other prompt can read and judge an earlier
corpus again, and a corpus of a v2 run reads with v3 when you pass no option. The effort options of
the section "Current Claude models, sampling and thinking" can differ in the same way. Rules 6 and
7 of v3 can cost correct refusals. That cost shows only in `by_category.adversarial` (LoCoMo, with
`--include-adversarial`) or in `by_question_type.abstention` (LongMemEval). `refused_answers` counts
API refusals only.

### The product render

`--render product` sends the block that the product injects, not the benchmark reader prompt. The
default is `--render reader`, and a default run does not change: the manifest, the recall rows, the
read rows and the reader message stay as they were.

With `--render product` the recall stage keeps one extra field in each recall row: `block`. The field
holds the block of the MCP recall tool for the recalled rows. The runner renders it with the real
injection renderer, the same one that gives the `formatted` field of the recall tool. The hook path
of the product adds a few rules that the block of the recall tool does not have: a cap of 650 rows,
`synthesized_only`, the abstention on low confidence and the in-block dedup. They are inert or off
for a raw store, so the block is the one that a hook gives for such a store. The character budget is
the one of the run. The line `The current date is ...` of the block holds the
question date of the dataset (LongMemEval). LoCoMo questions have no date, so that line is absent.
A recall with no rows has no block, and the reader gets the question alone.

The runner stores each turn with the time of the ingest, because `memory_remember` has no time
argument, and an install stores the time of the turn. So the runner gives each recalled row the time
of its session before it renders the block. The row keeps its text, which still starts with the
date of the session. The product orders the lines by that time, oldest first, and writes it in the
prefix of each line in its own form, for example `[2023-05-20T02:21:00Z] user: ...`. Rows of one
session keep their order of storage: the first row gets the time of the session and each next row
one second more. A row is never earlier than the row before it in the order of the sessions. A row
that covers several sessions gets the time of the latest one. A row with no session that has a time
keeps its own time. A run that ingested with `--ingest hook` stores the real time of each turn, and
the runner does not change it.

The reader message is the block, a blank line, `Question: {question}`, a new line and one wrapper
sentence:

```
Think as the block says. Put the final answer on the last line, starting with "Answer:". Keep the final answer short.
```

The reader gets no rule of a reader prompt and no system prompt. The request holds one user message.
The limit of output tokens is the one of the other renders (`MEMTRUNK_QA_READER_MAX_TOKENS`, default
1024). The header asks the reader to note the relevant lines before it answers, so a reply is longer
than a reply to the reader prompt. A reply that the limit cuts has no `Answer:` line. The summary
prints the count of such replies as `unmarked_replies`, and the count of cut replies as before.

The judge reads the text after the last `Answer:` that starts a line of the reply. Spaces, quote
or list marks and emphasis marks may come before it, as in `**Answer:** 42`. An `Answer:` inside a
line is part of the text. When the reply has no such line, the judge reads the whole reply. The read row keeps this text as `answer`, the whole reply as `reply`
and whether the marker was found as `marked`.

The header of the block is the text that the product sends today. The runner does not edit it. The
character budget of the run is the ceiling of the block. Without `--max-chars`, it is the setting
`MEMORY_INJECTION_MAX_CHARS`, which is 24,000 characters in the runner. `--max-chars` (200 to 8,000)
can only lower this budget with `--render product`, never raise it. The header lies outside that
budget. `--max-row-chars` can lower the share of each row. `--row-excerpt` shows a row that this
ceiling cuts as the text around the words of the question. `--row-exempt-rows` spares the first turns
from the row cap. The three flags apply to captured turns only. These settings and the keep floor
are opt-in. They are off by default, also in the local engine, so a product render uses none of them
without a flag or a variable. `memory/README.md` has the details. The manifest names a setting only
when it is on, the row settings only in the product render and the keep floor only with `--selection on`. The product orders the rows in the block
as it does for a client. With `--packer-mode score` or with the gate off, the rows are by time, with
the newest last. With `--packer-mode density` they are in pack order. The runner does not reorder them.

The manifest records `settings.render` only for `product`. For `product`, the version of the reader
prompt in the manifest is `product`, and the sha256 is the one of the message template.
`--resume` refuses a run with another render. `--from-run` lets the render differ from the corpus
run, because it only changes the read stage. `--reader-prompt` does not apply with
`--render product`, so the runner refuses that combination.

The option measures the block of the product as a reader model reads it, with one question and one
wrapper sentence. It does not measure a coding agent, which reads the block with its own system
prompt, its tools and the files of a project. A cost estimate with `--estimate --render product`
counts the frame of the block and the wrapper, and it still takes the reader output from the gold
answer up to the limit of output tokens. It does not model the notes of the reader.

### A stronger reader and judge

`--from-run DIR --allow-model-difference` copies a corpus and then reads and judges it with other
models than the source run. The environment or the config of the new command names the models and
their output limits. The option lets the model name and `max_tokens` of the reader and the judge
differ, and it lets the settings that `--from-run` already frees differ. Every other setting must
still equal the source run, and the copy names the first setting that differs. The copy refuses to
start when both model names equal those of the source run, so the label is true by construction.
The manifest then holds `modelDifference: true` beside `from_run`, and the models and their
settings as in every run. `--resume` compares the models with the manifest as always, so a resume
with another model is refused. Without the option, a model that differs stops the copy as before.
The option is for a paired comparison of the same corpus under two models. Publish the pair, and
never a stronger-model score beside a score of the source models without that note.

### Retrieval settings

`qa_bench` honours the memory settings of your environment. Set `MEMORY_EMBEDDER_URL` and the
reranker setting (`MEMORY_RERANKER_PROVIDER`) once, and keep them for every stage and every
`--resume`. The manifest records the embedding provider, the reranker provider, whether an embedder
URL is set (a boolean, never the URL) and the retrieval mode. `--resume` stops when one differs.
With no embedder URL, or with the provider `none`, recall is lexical only. With a URL that does not
answer, recall fails open to lexical only and the run goes on. The runner does not check that the
embedder answers. Start the embedder first, as for the retrieval runners.

### The embedding cache

`qa_bench` keeps the vectors of the local embedder in one SQLite file. A later run takes the vector
of a known text from the file and embeds only the new texts. A repeat run needs less time for the
ingest and the recall.

The cache is on by default. Only `MEMORY_EMBEDDING_PROVIDER=local` uses it. For the providers
`fake`, `none` and `remote`, and for `--smoke`, the runner sets nothing. The runner takes the file
from the first of these:

1. `--embedding-cache PATH`. The value `off` turns the cache off for the run. It also removes an
   exported `MEMORY_EMBEDDING_CACHE_PATH` for that run.
2. The variable `MEMORY_EMBEDDING_CACHE_PATH`, when you export it. A preset run keeps this variable,
   as it keeps `MEMORY_LOCAL_EMBEDDER_CACHE_DIR`, and the result lists it as `<set>`.
3. The file `embeddings.sqlite3` in the bench cache directory. The directory is
   `$MEMTRUNK_BENCH_CACHE`, or `~/.memtrunk/bench-cache` when that variable is unset or empty.
   When the home directory is unknown, the cache is off and the runner logs one warning.

A preset needs no new variable, so a preset run uses the file of step 2 or step 3. The preset
script `run.sh` of a benchmark also takes `--embedding-cache PATH|off` and gives it to `qa_bench`.
The retrieval presets refuse it. A path must be absolute or start with `~`. The record
`run_env.json` lists the option under `forwarded_options` as `off` or `<set>`, never as a path.
The embedder creates the directory with mode `0700` and the file with mode `0600` when it first writes. Keep the file on the
host that runs the benchmark, because SQLite locking is not safe on a network file system.

The file holds one row for each distinct text: a hash of the model identity and the text, and the
vector as float32 bytes. It grows by about 1.6 KB for each text. Delete the file at any time. The
next run builds it again from the model. The vectors derive from the text of your
benchmark data, so treat the file as data of that host. Do not copy it to a place that the data may
not go to. Deleting a user in a store does not delete these vectors.

A run with the cache embeds each text alone. A run with `--embedding-cache off` embeds the turns in
batches, and the vector of a text then depends on the other texts of its batch. In tests with 16
and 32 short texts, the cosine between the text alone and the text in a batch of 8 was 0.980 to
0.997 (see the docstring of `memtrunk_memory/clients/embedding_cache.py`). The two kinds of vector
differ a little, so the recall of a run with the cache can differ from the recall of a run without it
(see `memory/README.md`). Compare two runs only when `embedding_cache.enabled` and the
reuse set (`reuse.reused` in the manifest) match.

The manifest records the setting and the counters in the key `embedding_cache`. It never records the
path.

```json
"embedding_cache": {
  "enabled": true,
  "provider": "local",
  "pathSet": true,
  "mode": "single-text",
  "hits": 1534,
  "misses": 220,
  "errors": 0,
  "stored": 220
}
```

- `enabled` is true when the cache was on. `pathSet` is true when a file was chosen. A chosen file
  with a provider other than `local` reads `pathSet` true and `enabled` false. The two
  values are true when any launch of the run had them.
  A resume with `--embedding-cache off` on a corpus that the cache built still reads
  `enabled: true`. Such a corpus can then mix single-text vectors and batched vectors.
- `mode` names the cache mode, not the run. It reads `single-text` also when `enabled` is false.
- `hits` and `misses` count texts. `stored` counts the rows that the run added. `errors` counts the
  cache failures. The run goes on without the cache after a failure.
- The counters are the sums over all launches of the run. A killed launch loses its own counters,
  so the sum can be too low. It is never counted twice. The key does not take part in the checks of `--resume` and `--from-run`, so you may change
  `--embedding-cache` on a resume. `merge_shards` adds the counters of the shards. A shard from an
  older version counts as zero.
- `stages.json` holds the counters of each stage in `embeddingCache`. Only `ingest` and `recall`
  embed texts. The other stages read zeros.

### Reusing finished cases

A build of a consolidated corpus is the largest cost of a QA run. Each case costs summarizer calls
and embedding time. `qa_bench` can load a case from a finished store instead of building it again.
A finished store is a run directory of an earlier build. It holds a `DONE` file and a `manifest.json`.

The catalog finds a finished case by its case id, not by the flags of the run that built it. So a
build with `--sample-per-type 70` can supply cases to a build with `--sample-per-type 100`, to a
full build, and to a build that uses other shard numbers.

**Where the catalog looks.** The catalog reads the stores directory. It takes the directory from
the first of these:

1. `--stores-dir DIR`.
2. The variable `MEMTRUNK_BENCH_STORES`.
3. The default `~/memtrunk-bench/stores`.

The catalog scans the finished run directories at depth 0, 1 and 2 below that directory. A finished
directory that the catalog cannot read is listed as unreadable and is not used. The catalog never
writes under the stores directory. The import opens the source database read-only.

To see what the catalog holds, run:

```sh
python -m memtrunk_benchmarks.catalog list [--stores-dir DIR] [--json]
```

**When a store can supply a case.** The store must hold the same stored corpus as the new run would
build. The catalog compares these facts of the two manifests:

- the benchmark and the SHA-256 of the dataset file,
- the write mode (`llm` or `raw`) and, for `llm`, the consolidation switches and the summarizer
  provider, model and protocol,
- the embedder provider, the embedder name and the SHA-256 of the ONNX file,
- the settings `ingest`, `speakers` and `captions`, and the corpus key,
- the write-path epoch of the `memtrunk-memory` version of each manifest.

The catalog does not compare the reader, the judge, the reranker, `k`, the render, the packer, the
launcher version, the Python version or the lookahead. They act after the ingest, or they do not
change the stored rows. A manifest that lacks the write mode or the ONNX hash is refused. A `memtrunk-memory`
version that is not in `WRITE_PATH_EPOCHS` has no epoch and is never reused.

`WRITE_PATH_EPOCHS` is in `memtrunk_benchmarks/_qa_catalog.py`. It maps a version to an epoch
number. Two versions with the same epoch store the same rows. A release that changes what a build
stores (the digest prompt, the schema or the stored columns) must get a new epoch. To allow a new
version that stores the same rows, add it to the table with the epoch of the last version.

**A near match.** A near match is a finished store, or a shard store, that has the same benchmark
and the same dataset SHA-256 as the request and holds a requested case, but cannot supply it. One
or more of these differences cause it:

- a key of the write-path profile: the write mode, a consolidation switch (synthesis, digest
  pitfall check, dedup adjudicator, fact quality gate, known facts and their count and size limit),
  a threshold or size (the dedup adjudicator confidence bar, the dedup candidate floor, the digest
  chunk size, the consolidation window size), the summarizer provider, model or protocol, the
  embedder provider or name, the settings `ingest`, `speakers` or `captions`, or the stored corpus
  (`memory.corpus`),
- the SHA-256 of the embedder ONNX file,
- the write-path epoch of the `memtrunk-memory` version.

Source: `_PROFILE_WORDS` in `_qa_reuse_run.py` and `profile` in `_qa_catalog.py`.

**The guard.** The default is `--reuse auto`. The run loads each case that a compatible store
holds. It builds a case itself only when no finished store of the same dataset holds that case.
When it would build a case that a near match holds, it refuses to start. The estimate and the run
print how many cases load from which store. The default is `auto` because a build that repeats a
finished build only costs money and gives the same rows.

Before the refusal existed, `auto` printed one line about the store that it did not reuse, and then
it built every case. A full 500-case build ran on that line. A mismatch is now a refusal.

The three modes:

- `auto` (default) loads the cases that match, builds the others, and refuses on a near match.
- `partial` loads the cases that match and builds the others. It never refuses. It is the earlier
  `auto`. The manifest block `reuse` records `mode: "partial"`.
- `never` builds every case again. It is a deliberate choice. Before any work the estimate and the
  run print a banner with `FRESH BUILD REQUESTED`. The banner appears whenever a finished store of
  the dataset holds a case that the request would build. Such a store can be compatible or a near
  match. The banner names these cases and the cost of paying for them a second time (summarizer
  calls, USD and ingest hours).

**The refusal.** The refusal exits with code 20. It happens before any ingest and before any model
call. A `run.sh` start runs the check before the estimate, before the confirmation prompt and before
the paid preflight (see the launchers below). It prints to stderr:

- the stores that it found, each with the number of requested cases that it holds and the reason
  that it cannot supply them, in plain words,
- the cases that a fresh build would repeat,
- about how many summarizer calls, USD and ingest hours the stores would repay,
- the ways out: `--reuse never` (a fresh build on purpose), `--reuse partial` (load what matches
  and build the rest) and a change of the request. The text names the settings that differ.

The text offers `--reuse partial` only when some cases load. A partial match refuses too. Then the
text says how many cases load, and it names the cases that a build would add. This example is the
real output of `refusal_lines` for a test store. The test store holds four cases, and the case ids
are placeholders. The text of your run names your stores. A single finished run is a "Store". A
shard store is a "Shard", and its name has a slash (`parent/s1`). The text lists the differences in
the order of the sorted profile keys, so the summarizer model comes before the known facts.

```text
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
REFUSED: --reuse auto does not build cases that a finished store of this dataset holds.
A fresh build would repeat 4 cases that these stores already hold: c1, c2, c3, c4.
These stores cannot supply them:
  Store longmemeval-llm500-memory-0.28.0-f27d66f holds 4 cases of these. Summarizer model: haiku in the store, other in the request. Known facts: on in the store, off in the request.
The stores would repay about 20 summarizer calls, USD 2.00, 4.0 ingest hours.
Choose one way out:
  --reuse never: build every case fresh on purpose. This pays for these cases again.
  Change the request to match a store. These settings differ: summarizer model, known facts.
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
```

When no finished store of the same benchmark and dataset exists, `auto` has nothing to refuse. It
builds every case and prints one line: `No finished store of this dataset exists: building every
case fresh.` When only unreadable stores exist, the line says `No readable finished store of this
dataset exists` and adds that an unreadable store may hold the dataset.

**The tiny build.** A build is tiny, and does not refuse, when all three limits hold:

- fewer than 10 cases (`TINY_CASES`),
- under 1.0 USD of estimated summarizer cost (`TINY_USD`),
- under 0.25 hours of recorded ingest time of the stores that would be repaid (`TINY_HOURS`).

An unknown ingest time, or an unknown price, counts as not tiny. The three limits are chosen. We did
not measure them. Below them, a mistaken rebuild costs less than the time to read a refusal.
Hours count too, because a raw build makes no model call and still wastes embedding time. We read
the four finished stores that we built with `memtrunk-memory` 0.28.0. The look was read only, on the
fields `ingestWallS` and `summarizer_calls` of `ingest.jsonl`. These are the figures:

| Arm and benchmark | Cases | Ingest time of a case, median | Ingest time of a case, mean | Summarizer calls of a case, mean |
|---|---|---|---|---|
| LLM, LoCoMo | 10 | 564 s | 616 s | 42.7 |
| LLM, LongMemEval | 500 | 850 s | 1,081 s | 49.3 |
| Raw, LongMemEval | 500 | 21 s | 27.5 s | 0 |

So 0.25 hours (900 s) is about one LLM-arm case. The raw LongMemEval build of 500 cases is 3.81
hours in total: that is the sum of the 500 recorded rows, and it needs the mean per case, not the
median. At the mean of 27.5 s, ten raw cases are about 0.076 hours, so the case limit binds. A full
raw LongMemEval build of 500 cases refuses. The module constants set the limits. They are not
options.

**What does not refuse.** The refusal does not apply to:

- `--reuse never` and `--reuse partial`,
- `--estimate`, which prints the refusal text as a notice and exits 0. With `--json`, the block
  `reuse` gets the optional key `refusal`, a list of the lines. The key exists only when a refusal
  would happen,
- a run directory that already decided (a stored `reuse` block, or ingest rows), so a resume
  proceeds,
- a run with `--from-run`, which skips reuse by design and records `mode: skipped` with the reason,
- a run with no ingest stage,
- `--smoke`,
- a tiny build.

`--grid` is not covered by reuse: the grid estimate counts every case.

**The preflight.** `--reuse-preflight` runs the same check that an ingest start runs, and then it
stops. It writes nothing and calls no model. It exits 0 and prints nothing when the run may build.
It exits 20 and prints the refusal to stderr when `auto` refuses. It does not combine with
`--estimate`, `--grid` or `--preflight`.

**The launchers.** A launcher does not hide the refusal.

- `run_qa.sh` runs `--reuse-preflight` in the foreground before it detaches the chain. A direct
  caller sees exit code 20 at once, and no chain starts. The script also writes the message to the
  marker file `REUSE_REFUSED` in the run directory. A stage of the chain that exits with 20 writes
  the marker too, and the chain ends with 20. A later start that passes the check removes the
  marker.
- `run.sh` of a benchmark (`bench_run.py`) runs the same check first. It runs it after the run
  directory exists and before the estimate, before the confirmation prompt and before the paid
  preflight. A refused request prints the refusal and returns 20, and it makes no model call. It
  also writes the message to `REUSE_REFUSED` in the run directory. The check is skipped for a
  retrieval preset. A smoke run and a resume of a decided run pass it.
- `run.sh --reuse-check` runs only that check and stops. It returns 0 when the request may start
  and 20 when `--reuse auto` refuses it, with the refusal on stderr. It prints no estimate, asks
  nothing, and writes no run file: no run directory, no lock and no log. The launcher still
  fetches a missing dataset first. A QA preset needs it, and a retrieval preset refuses it.
- `run_sharded.sh` checks every shard before it starts anything. The start form runs
  `run.sh --shard I/N --reuse-check` for each shard in the foreground and in order. When at least
  one shard would be refused, it prints the refusal of the first refused shard once and the line
  `N of M shards would be refused by the reuse guard: nothing was started`, and it exits 20. It
  starts no watcher, no supervisor and no run. When a check fails in another way, it prints the
  failure and exits 1 and starts nothing.
- When a shard is refused during a run, `run_sharded.sh` writes `shard-N.refused`, never retries
  it, and the supervisor prints the first lines of the refusal. The `--merge` form prints the
  reason of each refused shard and the line `N of M shards refused`. It exits 20 when at least one
  shard was refused and no shard failed. A failure keeps exit code 1. The other shards keep running
  after one shard is refused. One refusal usually repeats in every shard. Whether a refusal should
  stop the sibling shards is not decided yet.
- A script that calls `run_qa.sh` in a retry loop and ignores the exit code must check
  `REUSE_REFUSED` and stop.

A run directory decides once. The launchers pass `--resume` on every stage, so `--resume` does not
tell a first launch from a later one. The run prints the guard whenever the decision is new in this
launch: the run directory holds no `reuse` block and no ingest rows. That includes the first stage
of a launcher run, with `--reuse never` and its banner too.

A launch that finds a stored decision keeps it and ignores `--reuse`. It prints one line: `Reuse: the
first decision of this run directory stays: N cases loaded from finished stores, M built.` It loads
the cases of that decision that have no ingest row yet. If no store holds a usable copy of such a
case any more, it stops and names the case. A stage after the ingest prints no reuse line.

The estimate and the confirmation count the ingest stages for the cases that remain to build. They
still count every question for the read and judge stages.

**How cases are selected.** `--sample-per-type N --seed S` ranks the questions of each type by a
hash of the seed and the question id. It keeps the first N of each type. So the set for a larger N
contains the set for a smaller N, with the same seed. The index of a shard is a position in the
selected list, so it changes when the plan changes. The catalog uses case ids, so the shard
numbers of the earlier build do not matter.

**The integrity check.** The import copies the rows of one case into the new store. It computes a
digest of every copied table inside the transaction. It compares each digest with the digest of the
source rows. It also compares the count of full-text entries. A difference rolls the transaction
back and leaves the new store unchanged. The run tries the next compatible store. When none is
left, the run stops and builds nothing. `--reuse never` pays for a fresh build.

A source that recorded a `corpusSha256` for the case must match it. An older store has no recorded
digest. It gets only a check of the copy against the source. That check cannot find a source that
was already wrong.

The digest covers every column of every copied table, with ids replaced by their rank. It leaves out
the state that recall writes after the ingest: the columns `accessCount` and `lastAccessedAt` of
`session_memory` and the table `memory_recall_stat`. Without this rule, a recall in a store would
make a later copy of its cases fail, and a chain of copies would break.

The copy still carries those counters of the source unchanged, and the row counts of the import list
`memory_recall_stat`. The counters change the ranking only when `memory_access_weight` is above 0.
Its default is 0.0.

**What a copy keeps.** The copy keeps the rows of the case and the summarizer call rows of the
case. It remaps the gold references to the new row ids. It writes the ingest row of the case with
two added keys: `reusedFrom` (the source run, the SHA-256 of its manifest and the store user) and
`corpusSha256`.

**The manifest block `reuse`.** The runner writes the block. `merge_shards` joins the blocks of the
shards. The joined block has `mode: mixed` when the modes of the shards differ, and a `shards`
count. The sums of its `requested`, `summarizerCallsCarried` and `saving` add up the shards. The
values in the example below are an illustration. The case ids, the hashes and the counts are
placeholders.

```json
"reuse": {
  "mode": "auto",
  "reason": null,
  "storesDir": "stores",
  "requested": 500,
  "reused": [
    {
      "case": "longmemeval-e47becba",
      "storeUser": "longmemeval-e47becba~ba5fdedb",
      "source": "longmemeval-llm500-memory-0.28.0-f27d66f/s1",
      "sourceManifestSha256": "<hex>",
      "digest": "<hex>",
      "lookahead": 1,
      "summarizerCalls": 54,
      "sourceMemoryVersion": "0.28.0"
    }
  ],
  "built": ["longmemeval-9f8e7d6c"],
  "rejected": [{"source": "<run>", "reasons": ["<why>"], "cases": 3}],
  "summarizerCallsCarried": 54,
  "saving": {"summarizerCalls": 54, "usd": [0.41, 0.93], "ingestSeconds": 40.0}
}
```

`storesDir` is the base name of the stores directory, never a full path. `source` is the name of
the run directory, or `parent/name` for a shard. `saving` is an estimate that the runner makes when
it decides. `usd` is a list `[low, high]`. It is `null` when the run has no price for the
summarizer, so pass `--price-in` and `--price-out` to get it. `ingestSeconds` is the sum of the
ingest times of the reused cases. It is not wall time, because shards run in parallel.

With `--reuse never` the block has `"reused": []`, a zero `saving` and a key `available`. `available`
holds the saving that loading would have given. A joined block also has `"shards": 10`. A
`--from-run` run has `"mode": "skipped"` and a `reason`. A `--reuse partial` run has
`"mode": "partial"` and the same keys as `auto`. A `--estimate --json` run adds the optional key
`refusal` to the block when `auto` would refuse. The runner never writes that key to a manifest,
because a refused run starts no ingest.

The list `reused` is sorted by case id, and so is `built`. The list `rejected` names each source
that held requested cases but that the catalog refused, with the reasons.

**How verify and metrics treat the block.** `metrics.json` says in the reason text of
`reproducibility.sourceRunId` and `sourceManifestSha256` how many cases the run loaded:
`this run loads N of M cases from finished stores: manifest.json lists them in reuse`. N is the
count of loaded cases and M is the count of requested cases. The Corpus column of a repeats table
then shows `reused cases (N of M)`.

`verify_results.py` checks a run that has the block. It refuses the run when:

- a case is in `reused` and in `built`, or twice in one list,
- `reused` and `built` do not hold the requested cases once each (mode `auto`, `partial` or `never`),
- the mode is unknown, or the mode is `never` or `skipped` with reused cases,
- `summarizerCallsCarried` differs from the sum of `summarizerCalls` of the reused cases,
- the reason text does not name the field `reuse`,
- the folder holds `ingest.jsonl` and a reused case has no `reusedFrom` in its row, or its `digest`
  differs from the `corpusSha256` of its row, or the rows and the block name other cases.

A committed result folder has no `ingest.jsonl`, so only the checks of the block and the reason text
run on it. A run without the block is not affected.

**The honest limits.**

- The BM25 statistics of the lexical leg depend on the cases that share a store. A reused case
  lives in a store with other cases than a fresh build would give it. So the recall order can differ
  between a reused store and a fresh store, even when the rows are identical.
- The vectors of a reused case come from the build of the source. The vectors of a built case follow
  the embedding cache mode of the new run.
- The import copies the rows. It does not prove that the source build was correct.
- The guard cannot see these stores: a store that it cannot read, a store outside the stores
  directory, a store without a `DONE` file, a store deeper than depth 2 below the stores directory,
  and a dataset that was exported again with another SHA-256.

**Commands.**

```sh
# (a) List the finished stores and the cases that they hold.
python -m memtrunk_benchmarks.catalog list

# (b) Estimate a full consolidated LongMemEval build. The estimate shows how many cases it loads.
python -m memtrunk_benchmarks.qa_bench --benchmark longmemeval --dataset longmemeval_s.json \
  --consolidate --seed 0 --selection on --render product --estimate

# (c) Build all 500 cases in 10 shards. Each shard loads the cases that a store holds.
# The start checks all 10 shards first. A near match ends the start with exit code 20.
# Nothing has started then.
bash benchmarks/longmemeval/run_sharded.sh --config benchmarks/longmemeval/config/llms.toml \
  --preset llm-all-score --runs-dir benchmarks/longmemeval/runs --shards 10 --yes \
  --cost-ceiling-usd 150 --max-total-tokens 20000000 --auto-merge \
  --reuse auto --stores-dir ~/memtrunk-bench/stores

# (d) Build every case again on purpose.
bash benchmarks/longmemeval/run_sharded.sh --config benchmarks/longmemeval/config/llms.toml \
  --preset llm-all-score --runs-dir benchmarks/longmemeval/runs --shards 10 --yes \
  --cost-ceiling-usd 150 --max-total-tokens 20000000 --auto-merge --reuse never

# (e) Check a request against the stores. Exit 0 and no output: the run may build.
# Exit 20: the refusal is on stderr.
python -m memtrunk_benchmarks.qa_bench --benchmark longmemeval --dataset longmemeval_s.json \
  --consolidate --seed 0 --selection on --render product --reuse-preflight
```

The two ceilings in (c) and (d) are examples. The launcher passes `--reuse` and `--stores-dir` to
each shard, to the spend watcher and to the merge. `run.sh` of a benchmark takes the same two
options and gives them to `qa_bench`. The retrieval presets refuse them. The launcher accepts the values `auto`,
`partial` and `never` of `--reuse`.

### The run directory and resume

A run directory holds `manifest.json`, one `<stage>.jsonl` file for each stage, `summary.json`,
`DONE`, `resume.key`, `preflight.json` when you ran a preflight, `gold.jsonl` when the run uses a
selection option, `stages.json`, `summarizer_calls.jsonl` and the `store/` folder. The
manifest holds the package versions, the model names, the protocols, the header names, the settings,
the dataset file name and sha256, the sha256 of the judge templates and of the reader prompt, and
the seed. It holds no key, no header value, no host name, user name or path.

- Each stage appends one JSON row for each question with one `write` call, then `flush` and
  `os.fsync`. The `ingest` stage writes one row for each case.
- `--resume` skips every complete row. Without it, a directory that holds a run is refused.
- `--resume` stops when a setting differs from the stored manifest.
- A row that is not valid JSON, a last line with no newline and a repeated id stop the run. The
  error names the file and the line. The runner never drops or repairs a row.
- A killed run repeats at most the calls that were in flight, which is `--concurrency` (default 4)
  at the most. It never repeats a call whose row is on disk. A killed consolidated ingest repeats the
  case that it was in, with a new store user, so it pays for that case again.
- `summary.json` does not depend on the order in which calls finish.

### Shards

`--shard I/N` runs a part of one LongMemEval run in its own run directory. The shard keeps the
selected questions whose position in the plan, counted from 0, gives I-1 when divided by N. The
plan is the order of the dataset after `--limit` or `--sample-per-type`. The N shards are disjoint
and together hold every question once. `--shard 1/1` is the whole run, with a `shard` key in the
manifest. A shard needs one selected question for each case, so the runner refuses a LoCoMo shard.
It also refuses `--shard` with `--grid`.

`--from-run SRC --shard I/N` copies one shard of a sharded run. SRC must be shard I of N of the same
plan, with the same questions, seed, limit, sample per type and dataset. The copy is shard I of N
too, so `--resume --shard I/N` runs its stages. The runner refuses a source with another shard, a
shard source without `--shard`, and a source that is no shard with `--shard`. The other settings
follow the rules of `--from-run`. Copy every shard of the run, then join the N copies with
`merge_shards`.

- The manifest of a shard holds `shard: {index, count}`. A run that is no shard has no such key.
- The `selection` block of a shard describes the questions of that shard, so its
  `question_ids_sha256` differs for each shard. `--resume` stops when the stored run is another
  shard, or a shard when the new run is not.
- `export_run.py` and `verify_results.py` refuse a shard and name the merge tool. A shard holds
  part of the questions, so it is no result.
- Each shard has its own `--rpm` limit and `--max-total-tokens` ceiling.
- N shards send up to N times the requests of one run.
- The ceiling does not count the summarizer calls of the ingest.

`python -m memtrunk_benchmarks.merge_shards --out RUN --shards DIR1 DIR2 ... --dataset FILE` joins
the shards into one new run directory. Pass `--smoke` in place of `--dataset` for smoke shards. The
command only reads the shard directories. It refuses in these cases:

- A shard is missing, given twice, of another count, or not finished. Not finished means no `DONE`
  file, an incomplete summary, or a stage with no completed run.
- Two shards differ in the dataset hash, a setting, a prompt hash, a package version or
  `run_env.json`. That file holds the tree when `run.sh` made the shard. The embedder URL
  fingerprint is the one exception. It depends on the key of each run directory. So the merge
  compares only that an embedder URL is set in every shard or in none.
- A shard holds other questions than the plan gives it, or a question that belongs to another
  shard.
- Some shards are `--from-run` copies and others are not. A copy has no `ingest` stage in
  `stages.json`, so the stage check skips it for a copy.
- `--out` holds files.

The merge writes the rows of every stage in the order of the plan. It runs the normal report stage
on them, so `summary.json` comes from the same code as in any run and equals the summary of one
process. The manifest of the joined run is the manifest of shard 1 with `shards: N`,
`shard_run_ids` (the names of the shard directories) and the first start and the last finish of
the shards. When the shards are copies, the key `from_run` of shard 1 does not carry over, and
`from_run_shards` lists the `from_run` blocks of the shards in shard order.
`throughput.max_total_tokens` is the sum of the ceilings. `stages.json` holds the runs
of every shard. For each stage `wallSeconds` is the sum over the shards, as `ingestWallSeconds` is
in `metrics.json`, and `elapsedWallSeconds` is the longest shard. The joined run has more than one
concurrent runner while the shards overlap, so `metrics.json` reports `quietHost: false` for such
a run. The key `shards` in `manifest.json` is the one place that names the shards.

### What a run measures

Every run records the numbers below. The scores do not change. `--no-timings` leaves out the
timing keys and `stages.json` only. The store facts (`dbBytes`, `rowsByTier`, `rowsByRole`,
`digestRows`, `factRows`, `procedureRows`, `embedding` and `summarizer_calls` on the `ingest` row,
and `llm_summarizer_configured` in its `corpus`), `summarizer_calls.jsonl` and `write_path` stay.

Latencies are measured in process on your machine, with no network in the memory path. Reader, judge
and summarizer latencies are dominated by the LLM host. The latencies of a recall measure the memory
package only. Two numbers about the host help to read them: the load average and the count of other
runners in `stages.json`.

Old runs lack these keys. No command needs them, and `--resume` accepts a run that has none.

| File | Key | Unit | Meaning |
|------|-----|------|---------|
| `recall.jsonl` | `timings` | ms | One number for each recall stage: `total`, `gather_wall`, `lexical`, `query_embed`, `dense_parent`, `dense_chunk`, `concept`, `fusion`, `fetch_memories`, `rerank`, `reselect_embeddings`, `finalize`, `session_vote`, `temporal_boost`, `gate_score` and `render`. A stage that did not run reads 0. |
| `recall.jsonl` | `recallMs` | ms | The wall time of the `memory_recall` call, with the MCP request and response. |
| `recall.jsonl` | `denseSkipped`, `rerankFailed` | boolean | The recall had no dense search, or its rerank failed. The timing of such a question is not the timing of the full path. |
| `read.jsonl`, `judge.jsonl` | `ms` | ms | The time of the HTTP call that gave the answer. |
| `read.jsonl`, `judge.jsonl` | `attempts` | count | The calls that the answer took. |
| `read.jsonl`, `judge.jsonl` | `wait_ms` | ms | The time that the rate limit and the pauses between attempts took. |
| `ingest.jsonl` | `timings` | ms | For `capture`, `remember` and `consolidate`: `count`, `mean`, `p50`, `p90`, `p95`, `p99` and `max`. `capture` and `remember` take one sample for each turn. `consolidate` takes one for each session and includes the wait on consolidation. The row holds the figures and not the samples. |
| `ingest.jsonl` | `timingHistograms` | ms | For each step of `timings`: a sparse log-bucket histogram of the same samples. The row holds `ratio` (1.05), `floorMs` (0.01) and, for each step, the count in each bucket index. The index of a time is `floor(log(ms / 0.01) / log(1.05))`, at most 330, so a step holds at most 331 entries. Histograms of several cases add up. A reader pools them for the percentiles of a whole run to a resolution of 5 percent. |
| `ingest.jsonl` | `embedRowsPerSec` | rows per second | The turns that `memory_remember` stored in each second of its calls. It is `null` when no embedding provider is set. A rate of a case with `embeddingCache.hits` above zero is not a model speed, because a text that the cache holds needs no model run. `manifest.embedding_cache.hits` tells whether the run had hits. |
| `ingest.jsonl` | `embeddingCache` | texts, rows | `hits`, `misses`, `errors` and `stored` of the embedding cache for the ingest of the case. All are 0 when the cache is off. See the section on the embedding cache. |
| `ingest.jsonl` | `ingestWallS`, `consolidateWallS` | s | The wall time of the ingest of the case, and the part of it in `memory_consolidate`. |
| `ingest.jsonl` | `dbBytes` | bytes | The size of the shared store file and its write-ahead log after the case. |
| `ingest.jsonl` | `rowsByTier`, `rowsByRole` | rows | The memory rows of the case, by tier and by role. |
| `ingest.jsonl` | `digestRows`, `factRows`, `procedureRows` | rows | The digests, the rows of the semantic tier and the rows of the procedural tier. |
| `ingest.jsonl` | `corpus.undigested_sessions` | sessions | A consolidated run only: the `count`, the `session_ids` and the `reason` of the sessions that have no digest because they hold no turn at or above the memory floor. `metrics.json` shows the sum as `store.undigestedSessions`, which is `null` with a reason for a raw run and for a run that did not record it. |
| `ingest.jsonl` | `corpus.truncated_turns` | turns | Only a case that has a turn above the bound of the capture hook (60,000 bytes): the `count`, the `refs` (the session id and the index of the turn in the session, never the text) and the `reason`. The runner cut each such turn to the bound. The key is absent when no turn was cut. `corpus_result` in the manifest of `qa_bench` holds the total and the refs of each case. `metrics.json` does not show it. |
| `ingest.jsonl` | `embedding` | none | The provider, and for the local provider the dimension and the first 16 characters of the hash of the model file. The other providers give `null` and a `nullReason`. |
| `ingest.jsonl` | `summarizer_calls` | count | The summarizer calls of the case. |
| `summarizer_calls.jsonl` | `id`, `case`, `role` | none | One row for each call. The role is `consolidation`, `synthesis` or `adjudicator`. |
| `summarizer_calls.jsonl` | `ms`, `prompt_tokens`, `completion_tokens`, `attempts`, `truncated`, `ok` | ms, tokens, count | The time of the call, the tokens that the reply reports, the position of the call in a retry (2 for the call after a cut reply), a cut reply, and a call that gave a reply. The file holds no prompt, no reply and no query. A case that a stop interrupts has no rows. |
| `stages.json` | `environment` | none | The CPU count, the CPU model, the system, the Python version and the package versions of the last launch. |
| `stages.json` | `stages.<name>.runs[]` | s, bytes | For `ingest`, `consolidate`, `recall`, `read`, `judge` and `report`: `startUtc`, `endUtc`, `wallSeconds`, `loadAverageStart`, `loadAverageEnd`, `peakRssBytes`, `concurrentRunners` and `embeddingCache` (the `hits`, `misses`, `errors` and `stored` of the embedding cache during the stage). Each launch adds one entry. `consolidate` runs inside `ingest`, so it has no start and no end. `peakRssBytes` is the peak of the whole process up to the end of the stage. The runner writes the entry when the stage starts, with `completed` set to `false` and no `endUtc`, and replaces it when the stage ends. A run that a SIGTERM or a SIGKILL stopped keeps its open entry. |
| `manifest.json` | `embedding_cache` | none | `enabled`, `provider`, `pathSet`, `mode` and the counters `hits`, `misses`, `errors` and `stored`. It holds no path. See the section on the embedding cache. |
| `manifest.json` | `write_path` | none | `mode` (`raw` or `llm`), the five `switches` of an `llm` run, `consolidationLookahead` of an `llm` run, `summarizerEnv` of a `raw` run and `summarizerCalls`, the count of rows in `summarizer_calls.jsonl`. |

A value that a host cannot give is `{"value": null, "nullReason": "..."}`. A probe never stops a run.

### The write path of a run

A run without `--consolidate` is a `raw` run. It captures and stores the turns, and no LLM writes
the corpus. It stops at the start when a `MEMORY_SUMMARIZER_*` variable is set, because such a
variable could make the memory package call a summarizer. Pass `--allow-summarizer-env` to start
anyway. The run is raw only when `summarizerCalls` in `manifest.json` is 0. The message names the
variables and never their values.

A run with `--consolidate` is an `llm` run. It stops at the start when one of these switches is off:
`MEMORY_SYNTHESIS_ENABLED`, `MEMORY_DIGEST_PITFALL_ENABLED`, `MEMORY_DEDUP_ADJUDICATOR_ENABLED`,
`MEMORY_KNOWN_FACTS_ENABLED` and `MEMORY_FACT_QUALITY_GATE_ENABLED`. The message names each switch
that is off. The manifest records the five values. The check does not compare numeric settings with
their defaults. The manifest records them in `memory.consolidation_switches`.

The retry after a cut summarizer reply shows as `attempts` 2 in `summarizer_calls.jsonl`. It has no
switch and no check.

`--consolidation-lookahead N` (1 to 8, default 1) changes how the run builds the corpus and never
what it stores. With `N` above 1 the run needs known facts off, so it replaces the check of
`MEMORY_KNOWN_FACTS_ENABLED` with a check that known facts are off. It stops before any call when
`MEMORY_KNOWN_FACTS_ENABLED` is true and `MEMORY_KNOWN_FACTS_K` is above 0. The other four switches
stay on. The manifest records the value as `write_path.consolidationLookahead`, also when it is 1.
The value is the one of the launch that writes the report. A `--from-run` copy keeps the value of its
source. A lookahead build is a known-facts-off profile, and `memory.consolidation_switches` records
that. So a `--from-run` copy, a `--resume` and a merge of shards accept other values only between
values above 1. A mix of 1 and a value above 1 is refused. A merge records one number, or the sorted
numbers when the shards differ. Give the option to every command of one run, because known facts
must be off for the stages after `ingest` as well. The option does not change
`consolidationMaxRequestsPerMinute`.

### What the judges are

| Benchmark | Metric and label | Prompt source |
|-----------|------------------|---------------|
| LongMemEval | LLM judge accuracy (LongMemEval upstream prompts) | The templates of `get_anscheck_prompt`, one for each question type and one for abstention, copied word for word from [`evaluate_qa.py`](https://github.com/xiaowu0162/LongMemEval/blob/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/evaluation/evaluate_qa.py) of `xiaowu0162/LongMemEval`, commit `9e0b455f4ef0e2ab8f2e582289761153549043fc`, MIT License. |
| LoCoMo | LLM judge accuracy (Mem0 harness prompt) | `ACCURACY_PROMPT`, copied word for word from [`evaluation/metrics/llm_judge.py`](https://github.com/mem0ai/mem0/blob/aae5989e78a6188b3b047c104d960c9ad0927e75/evaluation/metrics/llm_judge.py) of `mem0ai/mem0`, commit `aae5989e78a6188b3b047c104d960c9ad0927e75`, Apache License 2.0. |
| LoCoMo | token F1 (MemTrunk implementation of the standard definition) | MemTrunk code. It lower-cases, deletes punctuation, drops `a`, `an` and `the`, splits on white space and computes F1 over the token multisets. |

The notices are in [../NOTICE](../NOTICE). A test pins the sha256 of each copied template.

- LongMemEval: a reply is correct when `yes` occurs in it, in any letter case. This is the rule of
  the upstream script. Upstream runs the judge at temperature 0 with at most 10 reply tokens. The
  runner allows 1024 reply tokens and sends no temperature to a messages route by default, because
  a current Claude model refuses it and counts its thinking against the limit. To match upstream
  with a model that does not think, or with thinking turned off in the request extras, set
  `MEMTRUNK_QA_JUDGE_MAX_TOKENS=10` and `MEMTRUNK_QA_JUDGE_TEMPERATURE=0`. At that limit the judge
  must answer with one word. The manifest records the limit and the sampling value of the judge.
  The upstream script offers three judge models: `gpt-4o-2024-08-06`, `gpt-4o-mini-2024-07-18`
  and a local `Meta-Llama-3.1-70B-Instruct`.
- LoCoMo: the judge must answer with a JSON object that holds the key `label`. `CORRECT` is
  correct and `WRONG` is wrong. The runner counts any other reply as wrong and reports how many
  there were in `judge_unparsed`. A comparable number needs `judge_unparsed` near 0. The upstream
  script asks for a JSON-mode reply from `gpt-4o-mini` and sets no reply cap. The runner sends no
  JSON-mode request, so the endpoint does not need to support it. It caps the judge reply at
  `MEMTRUNK_QA_JUDGE_MAX_TOKENS` tokens (default 1024), and the manifest records the limit under
  `judge.max_tokens`. The manifest lists the first two facts under `judge.notes`.
- LoCoMo category 5 (adversarial) is excluded by default, as in the Mem0 harness. `--include-adversarial`
  adds it. The gold answer of those questions is a fixed text of MemTrunk, not a dataset field.

### Dataset licenses

The LoCoMo dataset and repository are under CC BY-NC 4.0, which allows non-commercial use only. This
repository ships no LoCoMo data: you download the file yourself. The LongMemEval repository is under
the MIT license. Check the license of the dataset file that you download from the source of your
choice.

### What you can compare

A run in messages mode sends no `temperature`, so the model uses its own sampling and two runs can
differ. A published number must say so. A number from `qa_bench` is comparable with a published
number only when all of these match: the reader model, the reader prompt (the manifest holds its
version and sha256), the judge model and its prompt, `judge_unparsed`, the sampling value of each
role (or `not sent`), the request extras of each role (thinking on or off, effort), the effort level
of each role (`reader.effort` and `judge.effort`, or none), the output limit
of each role, `overall.judge_ambiguous`, `overall.truncated_answers`, the question set (a `--limit`
or `--sample-per-type` subset is not the full set), the corpus (the raw arm scores the raw turns,
the consolidated arm scores the raw turns with digests, facts and procedures) and the retrieval
budget (`--k`). A change in any one of them moves the result. The earlier MemTrunk results of
Table 1 come from another evaluation. Do not put a `qa_bench` number beside them without that note.
The `summary.json` file names the label of each metric, and the manifest records the models and
the settings.

### Results

The measured LoCoMo rows are in the [benchmark page](../docs/benchmarks.md#end-to-end-qa-with-qa_bench).
They use `claude-haiku-5-5` as reader and judge, the 1,540 questions of categories 1 to 4 and one
run for each cell. Each row names its `--k`, its budget, its session cap, its fusion constant and
its reader prompt. Embeddings come from the in-process model
(`MEMORY_EMBEDDING_PROVIDER=local`) and the reranker is off (`MEMORY_RERANKER_PROVIDER=none`). A run
in messages mode sends no sampling setting, so two runs of the same cell can differ. The benchmark
page measures that difference for one cell ([How much one run varies](../docs/benchmarks.md#how-much-one-run-varies)).
It also holds the oracle cells and two longer reader prompts. Those rows are benchmark methods and
not product settings.

The LongMemEval_S raw arm has twelve committed `qa_bench` runs with the product render. The consolidated arm has two runs on a 70-question subset. The 210-question subset has no result yet.

| Arm | Questions | `--k` | LLM judge accuracy |
|-----|-----------|-------|--------------------|
| LongMemEval_S, raw turns | 500 | default | 73.27% (mean of three runs: 369, 365 and 365 of 500) with the gate on and the score packer, and 80.53% (404, 399 and 405 of 500) with the gate off. Product render. These runs packed in score order, before the density default of memtrunk-memory 0.28.0. The opt-in chat-history profile is not the product default. It scored 82.27% (415, 411 and 408 of 500) with the gate on and 85.80% (426, 428 and 433 of 500) with the gate off. <!-- QA-RESULTS: longmemeval-s-raw --> |
| LongMemEval_S, consolidated, stratified subset (`--sample-per-type 30 --seed 0`) | 210 | default | not measured yet <!-- QA-RESULTS: longmemeval-s-consolidated-subset --> |
| LongMemEval_S, consolidated, stratified subset (`--sample-per-type 10 --seed 0`) | 70 | default | 56 of 70 correct (80.00%). Mode `llm`, two runs. The second run scored 59 of 70. Not comparable with the 500-question rows. <!-- QA-RESULTS: longmemeval-s-consolidated-subset-70 --> |
