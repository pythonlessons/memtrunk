# How MemTrunk differs

This page explains three design choices of MemTrunk recall. They are no reranker on the default path, a relevance gate and a design that lets the store grow. It states what each choice costs and what the repository measured. It claims no speed win over any named tool, because the repository holds no measured comparison. It is for readers who weigh MemTrunk against other memory tools.

## Contents

- [In short](#in-short)
- [No reranker on the default path](#no-reranker-on-the-default-path)
- [The relevance gate](#the-relevance-gate)
- [Why the store can grow without a longer recall](#why-the-store-can-grow-without-a-longer-recall)
- [Speed](#speed)
- [When another tool may fit better](#when-another-tool-may-fit-better)

## In short

- **No reranker on the default path.** The default settings do not call a cross-encoder reranker. In the measured PostgreSQL runs, the reranker added 186.03 to 264.25 ms to the p50 of a recall on a synthetic `scale_bench` corpus.
- **A relevance gate.** For each row of a pool of about 150 rows, the gate decides keep or drop. It can keep zero rows. It runs on your machine with the local embedding model, NumPy and one weights file.
- **A context that does not grow with the store.** This is a design property. No measurement shows it for a growing store.
- **Speed.** A `hook recall` call took a median of 61 ms with the warm service running. The setup was an Apple M3 Pro laptop, 400 stored turns and 50 runs, timed for the whole process. No measurement compares this with another tool.
- **The cost.** On the chat-history benchmark LongMemEval_S, the gate-off arm scored higher than the gate-on arm.

## No reranker on the default path

A reranker re-scores the top candidates of a search with a cross-encoder model. MemTrunk does not call one with the default settings.

**The exact condition.** Recall calls the reranker only when all four statements hold:

1. The memory process resolves the reranker provider to `remote`. This happens when `MEMORY_RERANKER_PROVIDER` is `remote`, or when the stored setting `memoryRerankerEnabled` is on. The default is `none`, and the setting is unset.
2. `MEMORY_EMBEDDER_URL` names an embedder service.
3. The embedder runs its reranker. The embedder default is `none`. `MEMORY_RERANKER_PROVIDER=onnx` turns it on, and so does a `POST /config` override with `rerankerEnabled` on. See [the embedder README](../embedder/README.md#reranker).
4. The relevance gate does not select. When the gate is on, recall runs with the reranker off.

The `--reranker on` arm of `scale_bench` sets the first value and needs the third. The memory package has an opt-in path to the reranker. The default path does not use it.

**Why the default has none.** Two measurements explain the choice. Read [Why no reranker](how-it-works.md#why-no-reranker) for the full text.

- **Latency.** On PostgreSQL with pgvector, `scale_bench` measured the p50 of `memory_recall` with the reranker off and on. Each size is its own run.

  | Memories | Reranker off | Reranker on | Added by the reranker |
  |----------|--------------|-------------|-----------------------|
  | 1,000 | 128.04 ms | 334.72 ms | 206.68 ms |
  | 5,000 | 111.18 ms | 375.43 ms | 264.25 ms |
  | 20,000 | 94.99 ms | 281.02 ms | 186.03 ms |

- **Accuracy.** In a QA evaluation that is not in this repository, the reranker raised accuracy from 80.84% to 82.01%. That is +1.17 percentage points, with p = 0.1326. The test did not show a significant gain. You cannot reproduce that result here.

**What is not measured yet.** The `qa_bench` runner runs with the reranker off. A reproducible QA comparison of reranker on against reranker off is not measured yet.

**Other tools.** A reranker is an option in other memory tools too. We fetched these sources on 2026-12-04.

- The Mem0 [migration page](https://docs.mem0.ai/migration/platform-v2-to-v3) says "Reranking is false by default, the same as on v2." It also says that reranking "adds latency (~200-400ms)".
- The [Graphiti README](https://raw.githubusercontent.com/getzep/graphiti/HEAD/README.md) names "the cross-encoder" as a client that you configure, with the words "cross-encoding/reranking".

So the difference is not that MemTrunk lacks a reranker. The reranker is off by default, and the relevance gate does the job of choosing rows.

## The relevance gate

The gate is a keep-or-drop decision for each recalled row. The [relevance gate page](relevance-gate.md) holds the full text.

**What it classifies.** Each row of the pool gets one of two labels: keep or drop. The gate scores the row against your prompt. It keeps the row when the score reaches a threshold.

**Where it sits.** A recall runs in seven steps. See [How a recall works](how-it-works.md#how-a-recall-works).

1. Steps 1 to 5 run three searches and fuse the lists with reciprocal rank fusion. They skip the reranker by default, apply the session cap and take a pool.
2. Step 6 is the gate. With the gate on, the pool holds about 150 rows. The gate keeps the rows at or above the threshold, ordered by probability per charged character (best score first with `MEMORY_PACKER_MODE=score`).
3. Step 7 cuts the list with `k` and with the character budget.

**What it decides.** The count of kept rows changes from prompt to prompt. It can be zero. When it is zero, the recall hook adds nothing to the prompt.

**What it needs.** The gate needs the local embedding model, NumPy and one weights file that ships with the package. The file holds numbers only, and the code uses a file only when its SHA-256 is on a list inside the package. The gate also needs a character budget of 8000 or more.

**When it runs.** The gate stops after 0.75 seconds at the most. It is on by default for the local engine when the model is in the cache, NumPy imports and the weights file verifies. It is off for the HTTP memory service until you set `MEMORY_LOCAL_SELECTION=on`. The load time of the weights and the NumPy import time are not measured yet.

## Why the store can grow without a longer recall

This section separates what the repository measured from what the design intends.

**What was measured.** `scale_bench` builds a seeded synthetic corpus and times `memory_recall` with the reranker off. Each size is its own run, with 200 keyed probes and 150 paraphrase probes. The timer matches a long-lived `memtrunk mcp` server. The runs used an Apple M3 Pro laptop on a shared host. `scale_bench` does not turn the gate on, and the settings default is `off`. So the runs do not measure the gate, unless `MEMORY_LOCAL_SELECTION=on` was in the environment. The results do not record the environment.

| Memories | PostgreSQL with pgvector, p50 | SQLite with NumPy, p50 |
|----------|-------------------------------|------------------------|
| 1,000 | 128.04 ms | 22.2 ms |
| 5,000 | 111.18 ms | 33.4 ms |
| 20,000 | 94.99 ms | 67.4 ms |
| 100,000 | not measured yet | 363.9 ms |

- On PostgreSQL the dense search uses the pgvector index. The p50 did not grow from 1,000 to 20,000 memories. The repository does not record the host load of these runs.
- On SQLite the dense search is an exact scan, so the cost grows with the number of memories. The p50 grew from 22.2 ms to 363.9 ms.
- Keyed `recall_any@5` is 1.000 at each size. Paraphrase `recall_any@5` is a different matter. On PostgreSQL it fell from 0.593 to 0.547 and then to 0.360. On SQLite it was 0.580, 0.507, 0.587 and 0.480. Neither class is a quality benchmark. These numbers do not show that recall stays as accurate as the store grows.

See [Recall speed against corpus size](benchmarks.md#recall-speed-against-corpus-size) for the commands and the notes.

**What the design intends.** With the gate on, recall takes a pool of about 150 rows, whatever the size of the store. The gate drops the rows below the threshold, so the block that the client receives depends on the kept rows and the character budget. It does not depend on the size of the store. This is a design statement. No measurement shows it for a growing store.

**What was measured about the size of the context.** On LongMemEval_S with the default settings and the score packer, the reader prompt held 4,675.4 tokens for each question with the gate on. It held 8,996.1 tokens with the gate off. Each value is the mean of three runs on one fixed benchmark. The runs are from before the density default of memtrunk-memory 0.28.0. The values say nothing about a growing store.

**What the gate costs.** A fair reading includes the loss.

- On LongMemEval_S, a chat-history benchmark, the gate on scored 73.80, 73.00 and 73.00 percent with the default settings and the score packer. The gate off scored 80.80, 79.80 and 81.00 percent. The default packer is now the density packer, and the paired comparison of the two packers found no proven gain for it.
- In the diagnostic runs, 72 of the 470 answerable questions lost a gold session between the gate-off arm and the gate-on arm. That is 102 of 890 gold sessions.
- On that benchmark, the gate delivers few rows, about 11 for each question. The gate is for the memories of coding sessions.

The gate stays on by default for the local engine. See [What the gate costs and what we measured](relevance-gate.md#what-the-gate-costs-and-what-we-measured).

## Speed

The numbers below come from the repository. Each row names its setup.

| Measurement | Result | Setup |
|-------------|--------|-------|
| `hook recall`, warm service running | median 61 ms, 95th percentile 135 ms | 50 runs, Apple M3 Pro laptop, load average 5.5 to 6.3, 400 stored turns |
| `hook capture-turn`, warm service running | median 34 ms, 95th percentile 60 ms | the same runs |
| `hook recall`, first call after idle (starts the service) | median 1.91 s, 95th percentile 2.39 s | the same runs |
| `hook recall`, service off | median 1.86 s, 95th percentile 2.16 s | the same runs |
| `memtrunk mcp`, tenth `memory_recall` | median 0.011 s, maximum 0.016 s | one call in a live server, Apple M3 Pro laptop, load average 5.7 to 10.7, model in the cache |

See [What the hooks cost](how-it-works.md#what-the-hooks-cost) for every row and the notes.

**The design reasons.** These are design statements. The repository does not measure each reason alone.

- With the default settings, recall makes no reranker pass. The PostgreSQL runs above show that a pass adds 186.03 to 264.25 ms to the p50.
- In the local engine, the store is a local SQLite file, so a recall makes no network call to a database.
- In the local engine, the embedding runs locally with an ONNX model, so a recall makes no network call to an embedding API.
- The warm service keeps the model, the gate and the database engine in one process. A hook call then becomes a short request.

**What is not measured yet.** The repository has no measurement of the speed of MemTrunk against any named tool. It has no timing of the gate on its own.

## When another tool may fit better

Each point follows from a limit that MemTrunk documents.

- You want a hosted, managed service. This repository ships no hosted service, and you run MemTrunk yourself. MemTrunk Proxy is a separate closed product. See [Is there a hosted version?](faq.md#is-there-a-hosted-version)
- You want memory for a chat assistant more than for a coding agent. The gate is for the memories of coding sessions, and the benchmark above shows what it costs on chat history.
- You need a stable public interface. MemTrunk is alpha software, and the public surface of the memory package is not stable yet. See the [FAQ](faq.md#is-memtrunk-ready-for-production).

The [comparison with other systems](comparison.md) lists the sources of the claims about other tools.
