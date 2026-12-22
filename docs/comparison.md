# Comparison with other systems

This page compares MemTrunk with other agent memory systems on benchmark scores and on design.
The first table gives the LoCoMo and LongMemEval_S scores. The second table gives storage,
retrieval, reranker and LLM calls on write. The MemTrunk row links to its runs,
and each other number is the number that the source in its row reports. For the cases where a different
tool fits better, see [When another tool may fit better](why-memtrunk.md#when-another-tool-may-fit-better).

The systems below use **different readers, judges, retrieval budgets and harnesses**. Read the
table as orders of magnitude, not as a leaderboard. Every competitor number is as the linked source
reports it. We fetched each source page again on 2026-11-21 and matched each number in it. A vendor
page can change after that date, so check the link before you rely on a number. A number that we
could not match again is not in the table.

| System | LoCoMo QA accuracy (1,540 questions) | LongMemEval_S (500 questions) | Source, retrieved 2026-11-21 |
|--------|--------------------------------------|-------------------------------|------------------------------|
| **MemTrunk** | 83.90% (1,292 of 1,540, cell D2v3, reader prompt v3, `claude-haiku-5-5` reader and judge, one run). Its repeat scores 84.48% (1,301). With reader prompt v2, cell D2 scores 80.84% (1,245). In raw mode, with no write-path LLM call, the canonical run scores 80.78% (1,244 of 1,540). That run packed in score order, before the density default of memtrunk-memory 0.28.0. With the opt-in chat-history profile, which is not the product default, the raw run `20261128-b772bf6-d2v3-raw` scores 81.95% (1,262 of 1,540). Categories 1 to 4. | 73.27% (mean of three runs: 369, 365 and 365 of 500) with the gate on and the score packer, and 80.53% (404, 399 and 405 of 500) with the gate off. Product render, `claude-haiku-5-5` reader and judge, raw mode with no write-path LLM call. These runs packed in score order, before the density default of memtrunk-memory 0.28.0. The opt-in chat-history profile is not the product default. It scored 82.27% (415, 411 and 408 of 500) with the gate on and 85.80% (426, 428 and 433 of 500) with the gate off. | The [defaults rows](benchmarks.md#rows-at-the-shipped-local-defaults) of the benchmark page. The [earlier results](benchmarks.md#earlier-memtrunk-results-that-you-cannot-reproduce-here) come from outside this repository. The [LongMemEval README](../benchmarks/longmemeval/README.md#qa-results-with-the-product-render) holds the LongMemEval_S rows. |
| **Mem0**, paper | 66.88% base, 68.44% graph variant, multi-hop 51.15% | not reported | [arXiv:2504.19413](https://arxiv.org/html/2504.19413) |
| **Mem0**, vendor page | 92.5% (1,425 of 1,540, top 200 memories) | 94.4% | [memory-benchmarks README](https://raw.githubusercontent.com/mem0ai/memory-benchmarks/main/README.md) for LoCoMo and the [Mem0 evaluation page](https://docs.mem0.ai/core-concepts/memory-evaluation) for LongMemEval |
| **Zep / Graphiti**, paper and rebuttal | 75.14% in the vendor rebuttal. Mem0's re-run measured 58.44%. | 71.2% (GPT-4o), 63.8% (GPT-4o-mini) | [arXiv:2501.13956](https://arxiv.org/html/2501.13956), the [Zep blog](https://blog.getzep.com/lies-damn-lies-statistics-is-mem0-really-sota-in-agent-memory/) and the [re-run issue](https://api.github.com/repos/getzep/zep-papers/issues/5) |
| **Zep**, vendor page | 94.7% (1,459 of 1,540, GPT-5.4 reader and judge) | 90.2% (451 of 500) | [getzep.com/research/memory-benchmarks](https://www.getzep.com/research/memory-benchmarks/) |
| **Letta** | 74.0% (`gpt-4o-mini`, files and search) | not reported | [Letta blog](https://www.letta.com/blog/benchmarking-ai-agent-memory/) |
| **Caura** | 77.9% (1,199 of 1,540, `gemini-3.8-flash` reader and judge) | 92.2% (461 of 500, GPT-4o judge), 90.2% (Flash-Lite judge) | [caura.ai/evidence](https://caura.ai/evidence) and [caura-longmemeval README](https://raw.githubusercontent.com/caura-ai/caura-longmemeval/main/README.md) |
| **agentmemory** | not reported | retrieval only: `Recall_any@5` 95.2%, `NDCG@10` 87.9%, `MRR` 88.2% (an older run). Keyless BM25: any-hit@5 96.2%, recall-all@5 84.7% (measured on 2026-10-28). | [LONGMEMEVAL.md](https://raw.githubusercontent.com/rohitg00/agentmemory/main/benchmark/LONGMEMEVAL.md) and [README](https://raw.githubusercontent.com/rohitg00/agentmemory/main/README.md) |
| **Full context, no memory** | 72.90% (`gpt-4o-mini`, 26,031 tokens) | 0.606 (GPT-4o) | [arXiv:2504.19413](https://arxiv.org/html/2504.19413) and [arXiv:2410.10813](https://arxiv.org/html/2410.10813) |

- The Mem0 vendor numbers come from a managed platform. The vendor says that it includes
  proprietary optimizations that the open-source SDK does not have. The page does not name the
  reader or the judge.
- The Zep vendor page links no harness for its runs. Treat both vendor rows as vendor claims.
- The [Caura evidence page](https://caura.ai/evidence) says that Caura iterated its reader
  prompts against failures on LongMemEval. So that number is not a held-out result.
- LoCoMo has no official LLM judge. Each reporter chooses the judge prompt.

An LLM write path is part of the cost. MemTrunk makes no LLM call when it captures a turn.
Consolidation calls the LLM that you configure.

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
