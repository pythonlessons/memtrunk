# LongMemEval benchmark

This folder lets you run the LongMemEval benchmark of MemTrunk with one command. The run writes
evidence that anyone can check without a model and without a network. The aim is evidence. A reader
should see how the MemTrunk package scores on LongMemEval and should be able to repeat the run.
Thirty-four runs are committed: two of the retrieval arm and thirty-two of the question answering arm. Twenty-three
of the question answering runs are in the mode `raw`. Nine runs are in the mode `llm`. Two of them
use a subset of 70 questions. One is a partial run of 325 questions. Six use all 500 questions.
Those six runs compare the score packer with the density packer. The section
[Packer comparison](#packer-comparison-score-order-and-density-order) has the numbers.

**The result in short.** The runs behind the first two paragraphs packed in score order. They ran
with memtrunk-memory 0.18.0 and 0.18.1. The density packer became the default in 0.28.0. With
the gate on and the default settings, the score packer scores 73.3 percent on LongMemEval-S
(369, 365 and 365 of 500). The gate is for the memories of coding sessions. On a chat-history
benchmark it delivers few rows, about 11 for each question. The gate off with the same settings
scores 80.5 percent (404, 399 and 405 of 500).

The opt-in chat-history profile scores 82.3 percent with the gate on (415, 411 and 408 of 500). The
profile scores 85.8 percent with the gate off (426, 428 and 433 of 500). The profile sets a keep floor of 30 rows,
a row limit of 500 characters, an excerpt and 3 exempt rows. With the gate on, it costs about 18 percent more reader
tokens. It is not the product default, and it is not tuned for coding sessions.

The paired comparison of the two packers found no proven gain for the density packer. On
LongMemEval-S the majority-of-three test shows no difference at the 0.05 level (p 0.5966 in raw
mode, p 0.0708 in consolidated mode). On LoCoMo in raw mode the density packer scores significantly
lower. The raw density runs use the chat-history profile. No committed raw run measures the density
packer on LongMemEval_S with the default settings. So this README has no score for the current default on the raw corpus. The section
[Packer comparison](#packer-comparison-score-order-and-density-order) has the numbers.

The gate is MemTrunk's own layer. The gate alone decides the default size of the context. To turn
the profile on, set the four variables or use the presets `raw-product-gate-on-chat` and
`raw-product-gate-off-chat`. The section [The chat-history profile (opt-in)](#the-chat-history-profile-opt-in)
has the details.

## Contents

- [Quick start](#quick-start)
- [What LongMemEval is](#what-longmemeval-is)
- [The protocol](#the-protocol)
  - [Differences from the official evaluation](#differences-from-the-official-evaluation)
- [Modes and presets](#modes-and-presets)
- [The gate-off twin](#the-gate-off-twin)
- [The product arms](#the-product-arms)
- [The stronger-model arms](#the-stronger-model-arms)
- [How the score is computed](#how-the-score-is-computed)
- [Results](#results)
  - [QA results with the product render](#qa-results-with-the-product-render)
  - [Retrieval results](#retrieval-results)
  - [QA results of the `llm` mode on a 70-question subset](#qa-results-of-the-llm-mode-on-a-70-question-subset)
  - [Diagnostic arms: the reader reads every delivered row](#diagnostic-arms-the-reader-reads-every-delivered-row)
  - [The earlier closed-harness record, which cannot be reproduced here](#the-earlier-closed-harness-record-which-cannot-be-reproduced-here)
  - [An earlier run of the raw arm, as a labelled historical run](#an-earlier-run-of-the-raw-arm-as-a-labelled-historical-run)
  - [What the gate does on this benchmark](#what-the-gate-does-on-this-benchmark)
- [Recall deadline](#recall-deadline)
- [Cost and time](#cost-and-time)
- [Shards: a large `llm` run in about a day](#shards-a-large-llm-run-in-about-a-day)
  - [Spend limits](#spend-limits)
  - [A partial run](#a-partial-run)
  - [Commands](#commands)
- [Repeat runs](#repeat-runs)
  - [Product render, gate on, shipped default](#product-render-gate-on-shipped-default)
  - [Product render, gate on, chat-history profile (opt-in)](#product-render-gate-on-chat-history-profile-opt-in)
  - [Product render, gate off, shipped default](#product-render-gate-off-shipped-default)
  - [Product render, gate off, chat-history profile (opt-in)](#product-render-gate-off-chat-history-profile-opt-in)
  - [Diagnostic render, `raw`](#diagnostic-render-raw)
  - [The `llm` subset](#the-llm-subset)
  - [Packer comparison: score order and density order](#packer-comparison-score-order-and-density-order)
- [Large llm run (partial)](#large-llm-run-partial)
- [Stronger models](#stronger-models)
- [Statistics and noise](#statistics-and-noise)
- [One turn above the memory cap](#one-turn-above-the-memory-cap)
- [Limitations](#limitations)
- [Troubleshooting](#troubleshooting)
- [Submit a run](#submit-a-run)
- [Files in this folder](#files-in-this-folder)

## Quick start

1. Install MemTrunk with the local extra into a virtual environment. Run this in the repository root.

   ```bash
   python3 -m venv .venv && . .venv/bin/activate
   pip install -e 'memory[local]' && pip install -e . --no-deps
   memtrunk model fetch
   ```

   The last command downloads the embedding model once. The benchmark needs Python 3.12 or newer.

2. Check the whole flow offline. This needs no key and no network. It takes a few seconds.

   ```bash
   benchmarks/longmemeval/run.sh --smoke --yes
   benchmarks/longmemeval/run.sh --smoke --yes --preset raw
   ```

3. Run the retrieval arm. It makes no LLM call and costs nothing. It takes about 2.5 hours.
   The script downloads the dataset (277 MB) and checks its size and its SHA-256 first.

   ```bash
   benchmarks/longmemeval/run.sh --preset retrieval-gate-on --yes
   ```

4. Run the question answering arm. This calls a reader and a judge model and costs money.
   Copy the config example of the LoCoMo folder, add your endpoint and key, then start the run.
   The run prints an estimate and asks before it spends anything.

   ```bash
   cp benchmarks/longmemeval/config/llms.example.toml benchmarks/longmemeval/config/llms.toml
   benchmarks/longmemeval/run.sh --config benchmarks/longmemeval/config/llms.toml --preset raw
   ```

A run goes on after you close the terminal. Run the same command again to resume it. The command
`run.sh --status` shows the progress and `run.sh --stop` stops the chain.

## What LongMemEval is

LongMemEval tests long-term memory of a chat assistant. Each question comes with a long history of
chat sessions. The setting `S` that this folder uses has about 48 sessions for each question and
about 115,000 tokens of history. The assistant must find the evidence in the history and answer.

| Fact | Value |
|---|---|
| File | `longmemeval_s_cleaned.json` from the Hugging Face dataset `xiaowu0162/longmemeval-cleaned` |
| Size | 277,383,467 bytes |
| SHA-256 | pinned in `scripts/longmemeval_s.sha256` |
| Questions | 500: 470 answerable questions and 30 abstention questions |
| Question types | single-session-user 70, single-session-assistant 56, single-session-preference 30, multi-session 133, knowledge-update 78, temporal-reasoning 133 |
| Abstention | 30 questions, whose ids end with `_abs`: 6 single-session-user, 12 multi-session, 6 temporal-reasoning, 6 knowledge-update |
| Sessions | 23,867 in total. Only 19,195 are unique, because questions share sessions. |
| Turns | about 246,700 in total, about 10.3 a session |
| Gold evidence | `answer_session_ids`, at session level |

The upstream project is `xiaowu0162/LongMemEval` (Wu et al., ICLR 2025, arXiv 2410.10813). The
judge prompts in this folder are the official templates of the commit that `_qa_judge.py` names.

**License.** The dataset card and the code repository declare the MIT license. The history sessions
also hold filler text from ShareGPT and UltraChat. The MIT label does not state the terms of those
sources. Check them before you share the dataset. This is not legal advice.

**The dataset is not in this repository.** `scripts/fetch_dataset.sh` downloads it into
`benchmarks/longmemeval/data`, which git ignores. The script writes the file only when the size and
the SHA-256 match the pins. A committed result holds ids, flags, numbers and hashes only. It holds no
question text, no session text, no recalled memory text and no answer text.

## The protocol

The folder has two arms. Both ingest the 500 histories into a throwaway MemTrunk store, one user for
each question, and recall from that store.

**The retrieval arm** (`memtrunk_benchmarks/longmemeval_bench.py`). It ingests the raw turns and
asks `memory_recall` for 10 memories for each question. The ranking is the list of recalled sessions
with duplicates removed. A hit means that a gold session is among the first 5. It makes no LLM call.
It scores the 470 questions that name gold evidence. The 30 abstention questions have no gold, so
they get a separate proxy row.

**The question answering arm** (`memtrunk_benchmarks/qa_bench.py`). It ingests the same turns and recalls with the settings below. A reader model answers from the
recalled memories. A judge model grades each answer. All 500 questions count.

Both arms use the shipped local defaults. We tune no setting on LongMemEval. The opt-in chat-history profile is a separate set of runs.

| Setting | Value |
|---|---|
| Embedding model | the bundled local model `hotchpotch/bekko-embedding-v1-a25m-quint8`, file hash prefix `0048a14dfdc9adc1` |
| Reranker | none |
| Recall gate | on, with the weights file of hash prefix `490ea04ba831bc98` (off in the gate-off presets) |
| Recall depth | up to 150 memories inside 24,000 characters (the retrieval arm asks for 10) |
| Per-session cap | 0 (no cap) |
| Fusion constant | 10 |
| Reader prompt | version 3 |
| Reader output limit | 4,096 tokens, from `max_tokens` in the config, as in the LoCoMo runs |
| Judge output limit | 1,024 tokens, from `max_tokens` in the config |

The manifest of each run records the hash of the embedding model file and, with the gate on, the
hash of the gate weights file.

### Differences from the official evaluation

Our numbers are not official LongMemEval scores. No leaderboard compares them. Read them with these
points in mind.

- The judge prompts are the official per-type templates. The judge model is a Claude model, not the
  official `gpt-4o`. The judge model changes the score a little. No LongMemEval measure of that
  change exists.
- The reader and the judge are the same model. A model can grade its own family kindly.
- The reader prompt is the prompt of this repository, not the official prompt. This is the largest
  unknown. No measure of its effect on LongMemEval exists.
- The official reader sees the top 50 items, close to the whole history. Our reader sees at most 150
  memories inside 24,000 characters. So retrieval quality matters more here.
- Our memories come in relevance order, one line each, with a date prefix. The official history is
  sorted by date and grouped by session. This can move temporal-reasoning and knowledge-update.
- The official retrieval metrics use `k` in 1, 3, 5, 10, 30 and 50. Ours use one `k` of 10 and a hit
  at 5.
- Each preset runs at one seed. The section Repeat runs lists the presets that have more than one run.
- LoCoMo accuracy and LongMemEval accuracy are different measurements. One does not predict the other.

The reader output limit of the QA runs is 4,096 tokens, as in the LoCoMo runs. The config sets it in
`max_tokens`. The environment variable `MEMTRUNK_QA_READER_MAX_TOKENS` can override it. The runner
uses 1,024 tokens only when the config has no `max_tokens`. The judge output limit of the QA runs is
1,024 tokens. An answer that reaches the limit counts as truncated. None of the five QA runs has a truncated
answer. A reader that spends its limit on thinking can return no answer text. See the diagnostic arms.

## Modes and presets

The two modes have the same meaning as on LoCoMo.

- **raw** captures each turn and calls no LLM in the write path.
- **llm** consolidates the sessions and turns on every LLM call of the write path.

| Preset | Mode | Gate | LLM calls | What it does |
|---|---|---|---|---|
| `retrieval-gate-on` | raw | on | none | The retrieval arm on 470 questions, plus the abstention proxy. Free. About 2.5 hours. |
| `retrieval-gate-off` | raw | off | none | The same with the gate off. A diagnostic twin. Free. |
| `raw` | raw | on | reader, judge | The question answering arm on all 500 questions. |
| `raw-gate-off` | raw | off | reader, judge | The diagnostic twin of `raw`. It copies the corpus of the newest finished `raw` run. |
| `raw-product-gate-on` | raw | on | reader, judge | A product arm of `raw`: the reader gets the block that the product injects. It names the density packer and sets none of the four opt-in chat-history settings. It copies the corpus of the newest finished `raw` run. |
| `raw-product-gate-on-score` | raw | on | reader, judge | The arm `raw-product-gate-on` with the score packer (`--packer-mode score`). It is the twin of `raw-product-gate-on-density`, and the two differ in the packer mode only. |
| `raw-product-gate-on-density` | raw | on | reader, judge | The arm `raw-product-gate-on` with the density packer (`--packer-mode density`). It is the twin of `raw-product-gate-on-score`. |
| `raw-product-gate-off` | raw | off | reader, judge | The same arm with the gate off. It runs the shipped default. |
| `raw-product-gate-on-chat` | raw | on | reader, judge | The chat-history profile of `raw-product-gate-on`. It is opt-in and not the product default. It sets the keep floor of 30, the row limit of 500, the excerpt and 3 exempt rows. See [The chat-history profile (opt-in)](#the-chat-history-profile-opt-in). |
| `raw-product-gate-off-chat` | raw | off | reader, judge | The chat-history profile of `raw-product-gate-off`. It sets the row limit of 500, the excerpt and 3 exempt rows. The keep floor does not act with the gate off. |
| `raw-product-gate-on-stronger` | raw | on | reader, judge | The arm `raw-product-gate-on` with the reader and the judge of your config. See [The stronger-model arms](#the-stronger-model-arms). |
| `raw-product-gate-off-stronger` | raw | off | reader, judge | The arm `raw-product-gate-off` with the reader and the judge of your config. |
| `llm` | llm | on | summarizer, reader, judge | The question answering arm on a subset, with consolidation. |
| `llm-large` | llm | on | summarizer, reader, judge | The same arm on a larger stratified sample of 390 of the 500 questions. It is meant for the sharded runner. |
| `llm-all-score` | llm | on | summarizer, reader, judge | The `llm` mode on all 500 questions, with the product render and the score packer (`--packer-mode score`). It is the twin of `llm-all-density`, and the two differ in the packer mode only. It is meant for the sharded runner with 10 shards. |
| `llm-all-density` | llm | on | summarizer, reader, judge | The `llm` mode on all 500 questions, with the product render and the density packer (`--packer-mode density`). It is the twin of `llm-all-score`. It is meant for the sharded runner with 10 shards. |

The committed runs of the two raw packer presets also used the chat-history settings. These presets do not set them. See Packer comparison.

Every preset with the gate on names its packer mode, so a run never reads the shipped default. The presets `raw`, `retrieval-gate-on`, `llm`, `llm-large` and the product arms with the gate on pass `--packer-mode density`. The presets `llm-all-score` and `llm-all-density` name one packer mode each. A run with the gate on names its packer mode with `--packer-mode score` or `--packer-mode density`. The manifest records it as `packerMode`. The runs before memtrunk-memory 0.28.0 packed in score order. Their manifests have no `packerMode`, and the tools read a missing key as "not recorded". To repeat such a score-order run, use the preset `raw-product-gate-on-score` or pass `--packer-mode score`.

The presets are the files in `config/presets`. A preset names a runner, the options of the runner
and the environment variables. The `llm` preset takes 10 questions of each of the seven buckets with
seed 0. That is 70 questions. The subset is a part of the 500 questions of `raw`, so `llm` and `raw` pair on the same ids.
The `llm-large` preset takes up to 70 questions of each bucket with seed 0. Four buckets hold fewer than 70
questions, so the sample has 390 of the 500 questions. It holds the 70 ids of `llm`, and it is a part of the
500 questions of `raw`, so it pairs with `raw` on the same ids. It is a stratified sample. It is not comparable with
the 500-question rows.
The presets `llm-all-score` and `llm-all-density` cover all 500 questions. Their ids equal the ids of `raw`.
Run `llm-all-score` with `run_sharded.sh` and 10 shards. Make the density arm from the shards of the
score arm. Run `qa_bench --from-run SHARD --shard I/N` for every shard, then join the copies with
`merge_shards`. The joined run has no `from_run`. Its manifest lists the sources in `from_run_shards`.
In `metrics.json`, the reason text of `reproducibility.sourceRunId` names that field, and the Corpus
column of a repeats table says `source shards`.
The size of 10 questions for each bucket is a placeholder. The owner confirms it after the pilot run.
The pilot with one question for each bucket sets the size by the 12 USD ceiling rule.

The `llm` minus `raw` difference has more causes than the LLM calls. A `raw` corpus holds one row
for each turn. An `llm` corpus holds two raw rows for each turn plus the digests, the facts and the
procedures. Read the gap with that in mind.

A session whose turns are all shorter than the memory floor of 20 characters gets raw rows and no
digest, as in the shipped product. A few LongMemEval cases hold such a session. The `llm` run
accepts it, and a score on that corpus is still a consolidated score. The manifest lists these
sessions in `corpus_result.undigested_sessions`, and `metrics.json` counts them in
`store.undigestedSessions`. Any other session without a digest still stops the run.

The runner stops when a `raw` preset sets a `MEMORY_SUMMARIZER_*` variable. It also drops every
`MEMORY_*` and `MEMTRUNK_QA_*` variable of your shell that the preset and the config do not name, except `MEMORY_LOCAL_EMBEDDER_CACHE_DIR` and `MEMORY_EMBEDDING_CACHE_PATH`. The runner uses an embedding cache file by default. Pass `--embedding-cache off` to `run.sh` to turn it off (see the embedding cache section of `memtrunk_benchmarks/README.md`). Compare two runs only when `embedding_cache.enabled` and `reuse` in their manifests match. See [How to read a result](../README.md#how-to-read-a-result).

The QA presets also load a case from a finished store when one holds the same corpus. Pass `--reuse never` to `run.sh` or `run_sharded.sh` to build every case again, or `--stores-dir DIR` to name the stores directory. When a finished store of the same dataset holds a case that it cannot supply, the default `--reuse auto` refuses and exits with code 20, and `run_sharded.sh` marks such a shard `shard-N.refused`. The ways out are `--reuse never`, `--reuse partial` (load the cases that match and build the rest) and a request that matches a store. See "Reusing finished cases" in `memtrunk_benchmarks/README.md`.

## The gate-off twin

The twin is a diagnostic. It makes no claim that one gate setting is better. This is the reading that
we register before any run.

- The twin has the same corpus, the same settings and the same reader prompt as `raw`. Only the
  gate differs. The runner enforces this: the copy stops and names each setting that differs.
- The twin manifest names the run id and the manifest hash of its source run. `metrics.json` holds
  both in `reproducibility.sourceRunId` and `reproducibility.sourceManifestSha256`.
- We report the paired difference of the accuracy with its 95 percent interval.
- We report the gained and the lost questions and the exact sign test.
- We report the same numbers for each question type.
- We report a difference that is not significant as not significant.
- The result does not change the shipped default. The owner decides that on other evidence.

`compare_runs.py` prints these numbers. The retrieval pair `retrieval-gate-on` and `retrieval-gate-off`
is read the same way.

```bash
python benchmarks/longmemeval/scripts/compare_runs.py RESULT_GATE_ON RESULT_GATE_OFF
```

## The product arms

The presets `raw-product-gate-on` and `raw-product-gate-off` run the question answering arm with
`--render product`. The reader gets the block that the product injects,
then the question and one wrapper sentence. The block is rendered with the real injection renderer
and the question date of LongMemEval, so its header and its row order are those of the product.
Each recalled row gets the date of its session as its time, because the ingest of the runner cannot
set the time of a turn. With `--packer-mode score` or with the gate off, the lines are then oldest
first by session date, as in an install. With `--packer-mode density` they are in pack order. Turns of one session keep their order of storage. The character budget of the block is the shipped
24,000 characters, and `--max-chars` can only lower it. The reader gets no reader
prompt and no system prompt, and the judge reads the text after the last `Answer:` of the reply. The
option `--reader-prompt` does not apply to these presets, and the runner refuses it with
`--render product`. The reader limit of output tokens comes from `max_tokens` in your config. The
other settings are those of `raw`: the shipped local defaults k 150, no session cap and the fusion
constant 10.

Both presets copy the corpus of the newest finished `raw` run. Unlike the twin, an arm may differ
from that run in the render and in the reader fields as well as in the gate, so the copy does not
pass `--only-gate-differs`. The preset key `only_gate_differs = false` states this. `raw-product-gate-on`
keeps the gate of `raw` and changes the render only. `raw-product-gate-off` changes the render and
the gate. Both make no LLM call in the write path.

The arms have no smoke path. A smoke copy needs the gold map of a `raw` run that used the gate, and
the offline run does not use the gate. The test suite runs the copy with the offline stubs instead.
The manifest records `settings.render` as `product` and holds the sha256 of the message template as
the hash of the reader prompt. `metrics.json` records `reproducibility.render` the same way.
Both arms are measurements on the store of this benchmark. They make no claim about the default of
the gate or of the render.

To run the two arms on the existing `raw` run, use the same `--runs-dir` and config as for `raw`:

```bash
bash benchmarks/longmemeval/run.sh --config benchmarks/longmemeval/config/llms.toml --runs-dir RUNS --preset raw-product-gate-on
bash benchmarks/longmemeval/run.sh --config benchmarks/longmemeval/config/llms.toml --runs-dir RUNS --preset raw-product-gate-off
```

## The stronger-model arms

The presets `raw-product-gate-on-stronger` and `raw-product-gate-off-stronger` are the two product
arms with another reader and judge model. Each one copies the corpus of the newest finished `raw`
run. It then reads and judges with the models of the `--config` file that you pass. Copy
`config/llms.example.toml` to `config/llms-stronger.toml`. Edit the model names, for example
`claude-sonnet-5-5`, and the prices from the vendor pricing page. Git ignores every
`config/llms*.toml` file except the example, so the file cannot reach a commit. The presets name no
model and no price. The preset key `allow_model_difference = true` makes the
runner pass `--allow-model-difference`. The runner then accepts a difference in the reader and judge
model names and their output limits, and in no other setting. It refuses the copy when both models
equal those of the source run. The manifest records `modelDifference`, and `metrics.json` holds
`reproducibility.modelDifference`. A generated table never shows such a run as the newest run of a
preset. A table shows it only when `history.toml` pins it. The mode table of this README and
`results/RESULTS.md` then label the row with the difference from the source. `results/INDEX.md`
lists every run with its reader and judge model. The score is a paired comparison with the arm of the same gate and not a
new headline.

```bash
bash benchmarks/longmemeval/run.sh --config benchmarks/longmemeval/config/llms-stronger.toml --runs-dir RUNS --preset raw-product-gate-on-stronger
bash benchmarks/longmemeval/run.sh --config benchmarks/longmemeval/config/llms-stronger.toml --runs-dir RUNS --preset raw-product-gate-off-stronger
```

## How the score is computed

**The buckets.** The runner puts each question in the bucket of its question type. A question whose
id ends with `_abs` goes to the bucket `abstention`. The export maps each question id to its bucket
and to its original question type with the dataset.

**Question answering.** The judge grades each answer with the official template of its question type.
The verdict is "yes" when the reply contains "yes". The tables show these scopes:

- `overall`: all 500 questions.
- `answerable`: the 470 questions that are not in the abstention bucket.
- each of the six types and `abstention`.
- `task-averaged`: the mean of the accuracy of each question type, with every abstention question
  counted inside its original type. This is the headline of the official evaluation.

**Retrieval.** The tables show these scopes for the 470 questions that name gold evidence:

- `overall`: Recall_any@5, the share of questions with a gold session in the first 5 sessions.
- `recall_all@5`: the share of questions with all gold sessions in the first 5.
- `ndcg@10` and `mrr`: the ranking quality of the first 10 sessions.
- `abstention proxy`: the share of the 30 abstention questions where no recalled passage covers
  enough of the question words. It is a support proxy. It is not a judged refusal.

A Wilson interval of 95 percent goes with each share. The numbers of `ndcg@10`, `mrr` and
`task-averaged` have no interval.

## Results

The table shows one committed run of each preset. For the retrieval presets, the Accuracy
column is Recall_any@5 on 470 questions. For the QA presets it is the judged accuracy over 500
questions. A row that says `no run yet` has no committed run. A preset with more than one run shows
the run that `history.toml` pins. The row `raw` shows the run `20261125-8b11a44-raw`. The section
Diagnostic arms lists the older runs of `raw`. The row `raw-product-gate-on` shows the first run of
that preset, which `history.toml` pins. That run packed in score order and has no `packerMode`. The preset now names the density packer. The row `raw-product-gate-off` and the row `llm` show their
first runs. The four rows of the packer presets show their first runs too. The two raw packer rows ran with the chat-history settings. Their presets do not set them. Do not compare these rows with the row `raw-product-gate-on`, which has the default settings. The section Repeat runs lists every run of these presets. The row `raw-product-gate-on-stronger` shows a run with the default settings. The presets
`raw-product-gate-on-chat` and `raw-product-gate-off-chat` have no run under their own name. The
committed runs of the profile ran before these presets existed, and their manifests record the
names `raw-product-gate-on` and `raw-product-gate-off`. So the rows of these two presets say `no run yet`. The tables of the section
[The chat-history profile (opt-in)](#the-chat-history-profile-opt-in) show the runs. The row `llm` covers 70
questions, 10 for each type. The row `llm-large` shows a partial run. It covers 325 of the 390
questions of a stratified sample. See the section Large llm run (partial). Neither row is
comparable with the 500-question rows. A row on a sample shows its size in
the Questions column, as `(subset: per_type N, seed S)`.

<!-- results:begin modes benchmark=longmemeval presets=retrieval-gate-on,retrieval-gate-off,raw,raw-gate-off,raw-product-gate-on,raw-product-gate-on-score,raw-product-gate-on-density,raw-product-gate-off,raw-product-gate-on-chat,raw-product-gate-off-chat,raw-product-gate-on-stronger,raw-product-gate-off-stronger,llm,llm-large,llm-all-score,llm-all-density -->
| Mode | Preset | Questions | Accuracy % | 95 percent interval | Write-path LLM calls | Write-path cost USD | Reader and judge cost USD | Total cost USD | Recall p50 / p95 ms | Run |
|---|---|---|---|---|---|---|---|---|---|---|
| raw | `retrieval-gate-on` | 470 | 94.04 | 91.5 to 95.8 | 0 | 0.00 | n/a | n/a | 1053.8 / 3386.3 (host not quiet) | `20261124-a986e17-retrieval-gate-on` |
| raw | `retrieval-gate-off` | 470 | 98.09 | 96.4 to 99.0 | 0 | 0.00 | n/a | n/a | 1111.3 / 2672.8 (host not quiet) | `20261124-a986e17-retrieval-gate-off` |
| raw | `raw` | 500 | 71.40 | 67.3 to 75.2 | 0 | 0.00 | 0.36 | 0.36 | 378.0 / 1232.7 (host not quiet) | `20261125-8b11a44-raw` |
| raw | `raw-gate-off` | 500 | 86.60 | 83.3 to 89.3 | 0 | 0.00 | 2.66 | 2.66 | 1106.3 / 4535.2 (host not quiet) | `20261125-a986e17-raw-gate-off` |
| raw | `raw-product-gate-on` | 500 | 73.80 | 69.8 to 77.5 | 0 | 0.00 | 0.37 | 0.37 | 426.9 / 1382.2 | `20261125-49e7431-raw-product-gate-on` |
| raw | `raw-product-gate-on-score` | 500 | 81.20 | 77.5 to 84.4 | 0 | 0.00 | 0.42 | 0.42 | 2920.6 / 6348.4 (host not quiet) | `20261208-50f156b-raw-product-gate-on-score` |
| raw | `raw-product-gate-on-density` | 500 | 81.20 | 77.5 to 84.4 | 0 | 0.00 | 0.40 | 0.40 | 597.6 / 5927.0 | `20261208-50f156b-raw-product-gate-on-density` |
| raw | `raw-product-gate-off` | 500 | 80.80 | 77.1 to 84.0 | 0 | 0.00 | 0.60 | 0.60 | 398.0 / 1384.4 | `20261125-49e7431-raw-product-gate-off` |
| raw | `raw-product-gate-on-chat` | no run yet | - | - | - | - | - | - | - | - |
| raw | `raw-product-gate-off-chat` | no run yet | - | - | - | - | - | - | - | - |
| raw | `raw-product-gate-on-stronger` (other models than its source) | 500 | 75.40 | 71.4 to 79.0 | 0 | 0.00 | 6.47 | 6.47 | 381.4 / 1754.8 (host not quiet) | `20261128-4d6e0bc-raw-product-gate-on-stronger` |
| raw | `raw-product-gate-off-stronger` | no run yet | - | - | - | - | - | - | - | - |
| llm | `llm` | 70 (subset: per_type 10, seed 0) | 80.00 | 69.2 to 87.7 | n/a | n/a | 0.07 | n/a | 87.2 / 204.0 (host not quiet) | `20261125-4c2758d-llm` |
| llm | `llm-large` | 325 (subset: per_type 70, seed 0, partial: 5 of 6 shards, 325 of 390 questions) | 79.38 | 74.7 to 83.4 | n/a | n/a | 0.30 | n/a | 90.6 / 154.5 (host not quiet) | `20261128-3b282b4-llm-large-partial` |
| llm | `llm-all-score` | 500 | 80.20 | 76.5 to 83.5 | n/a | n/a | 0.48 | n/a | 120.2 / 466.6 (host not quiet) | `20261209-f27d66f-llm-all-score` |
| llm | `llm-all-density` | 500 | 80.40 | 76.7 to 83.6 | 0 | 0.00 | 0.48 | 0.48 | 177.8 / 516.1 (host not quiet) | `20261210-f27d66f-llm-all-density` |
<!-- results:end -->

The file [`results/RESULTS.md`](results/RESULTS.md) holds the same table. The file
[`results/INDEX.md`](results/INDEX.md) lists every committed run.

### QA results with the product render

Nineteen runs of the mode `raw` use the product render. Six of them use the default
settings and the score packer, the shipped default before memtrunk-memory 0.28.0. They are the gate on three times (369, 365 and 365 of 500) and the
gate off three times (404, 399 and 405 of 500). Six use the opt-in chat-history profile. They are
the gate on three times (415, 411 and 408 of 500) and the gate off three times (426, 428 and 433 of
500).

One more run uses the stronger models of the section Stronger models, with the default
settings. The section The shipped default comes first. The section The chat-history profile
(opt-in) follows it. Six further runs of the mode `raw` use the product render, the chat-history settings and the packer
modes `score` and `density`. The section [Packer comparison](#packer-comparison-score-order-and-density-order) lists them.

| Arm | Preset | Runs | Mean | Range | All 500 questions, first run | Reader prompt tokens per question, mean of the runs | Total cost USD for the three runs |
|---|---|---|---|---|---|---|---|
| Shipped default, gate on | `raw-product-gate-on` | 3 | 73.27% | 365 to 369 of 500 | 369 of 500 | 4,675.4 | 1.12 |
| Shipped default, gate off | `raw-product-gate-off` | 3 | 80.53% | 399 to 405 of 500 | 404 of 500 | 8,996.1 | 1.80 |
| Chat-history profile (opt-in, not the product default), gate on | `raw-product-gate-on-chat` settings | 3 | 82.27% | 408 to 415 of 500 | 415 of 500 | 5,529.1 | 1.27 |
| Chat-history profile (opt-in, not the product default), gate off | `raw-product-gate-off-chat` settings | 3 | 85.80% | 426 to 433 of 500 | 426 of 500 | 9,399.1 | 1.87 |

The table takes every number from `metrics.json` of the committed runs. The mean and the range are
over the three runs of an arm. The reader prompt tokens are the mean of the three run means. The
cost is the sum of the three runs. The section Repeat runs lists the runs. The profile rows are not
the product default.

The label shipped default in this table and in the sections below names the default settings of
memtrunk-memory 0.18.0 and 0.18.1. These runs packed in score order and have no `packerMode` in
their manifests. They also used a recall deadline of 60 seconds, and the shipped deadline is 6
seconds. The density packer became the default in 0.28.0, so the label does not name the
current default. No committed raw run of LongMemEval_S measures the density packer with these settings.

#### The shipped default

The sections up to the section One repeat of the product gate-on run hold the runs with the default
settings. They packed in score order, the shipped default before memtrunk-memory 0.28.0. The gate is on. The keep floor, the row limit, the excerpt and the
exempt turns are off. The presets `raw-product-gate-on` and `raw-product-gate-off` stand for these
runs. The section [The chat-history profile (opt-in)](#the-chat-history-profile-opt-in) holds the
runs with the four settings on. Those runs are not the product default.

The tables below quote the first run of the gate on and the first run of the gate off. Both runs cover all 500 questions: 470 answerable questions and 30 abstention questions.
The section One repeat of the product gate-on run has the first repeat. The section Repeat runs has
the later runs.

The reader and the judge are the same model, `claude-haiku-5-5`. Both runs are measurements on the
store of this benchmark.

The reader gets the block of the recall tool, then the question and one wrapper sentence. The block
has a budget of 24,000 characters, a header and an order by time. The reader gets no reader prompt
and no system prompt, so the reader prompt version 3 does not apply. The judge reads the text after
the last `Answer:` line of the reply.

The runner uses the session dates of the dataset as the times of the rows, so the block is in
chronological order. These runs packed in score order. The stored content of a row still starts with the dataset prefix
`[date] speaker:`. The prefix takes 31 characters for a user turn and 36 for an assistant turn. It
takes that much of the budget for each row. A row in an install has no such prefix.

Both runs copied the store of the run `20261125-8b11a44-raw` with `--from-run`. So the two product
runs and that run share one store.

The gate is for the memories of coding sessions. These benchmarks measure something else. In this benchmark the runner writes all rows of a case in one ingest, and
`memory_remember` has no timestamp argument. So the gate sees almost no age difference between
rows. The results of the gate here are not what the gate of an install would see. The section What
the gate does on this benchmark has the numbers.

The next table shows the scores. The column Answerable counts the 470 questions that are not in the
abstention bucket. The column Reader prompt tokens is the mean of the prompt tokens that the reader
endpoint counted for one question.

<!-- results:begin history benchmark=longmemeval table=pa-metrics -->
| Run | All 500 questions | Answerable, 470 questions | Abstention, 30 questions, % | Task-averaged accuracy % | Reader prompt tokens per question, mean | Total cost USD | Write-path LLM calls | Quiet host | Recall deadline ms |
|---|---|---|---|---|---|---|---|---|---|
| Shipped default, gate on (`raw-product-gate-on`) | 73.80% (369 of 500) [69.8, 77.5] | 72.77% (342 of 470) [68.6, 76.6] | 90.00 | 76.02 | 4,692.5 | 0.37 | 0 | True | 60,000 |
| Shipped default, gate off (`raw-product-gate-off`) | 80.80% (404 of 500) [77.1, 84.0] | 79.79% (375 of 470) [75.9, 83.2] | 96.67 | 81.66 | 8,996.6 | 0.60 | 0 | True | 60,000 |
<!-- results:end -->

In 21 questions the gate-on run kept no row, so the block is empty. The reader got only the question
and the wrapper sentence. The section What the gate does on this benchmark has the column Kept 0 rows. It
shows the same count for the diagnostic `raw` run of the older store.

The next table shows the scores for each question type and the abstention row of 30 questions. The
third run is the diagnostic render of the same store. It is in the section Diagnostic arms.

<!-- results:begin history benchmark=longmemeval table=pa-types -->
| Question type | Questions | Product render, gate on: accuracy, correct, 95% interval | Product render, gate off: accuracy, correct, 95% interval | Diagnostic render, gate on: accuracy, correct, 95% interval |
|---|---|---|---|---|
| All questions | 500 | 73.80% (369) [69.8, 77.5] | 80.80% (404) [77.1, 84.0] | 71.40% (357) [67.3, 75.2] |
| single-session-user | 64 | 85.94% (55) [75.4, 92.4] | 93.75% (60) [85.0, 97.5] | 87.50% (56) [77.2, 93.5] |
| single-session-assistant | 56 | 100.00% (56) [93.6, 100.0] | 100.00% (56) [93.6, 100.0] | 98.21% (55) [90.6, 99.7] |
| single-session-preference | 30 | 53.33% (16) [36.1, 69.8] | 56.67% (17) [39.2, 72.6] | 50.00% (15) [33.2, 66.8] |
| multi-session | 121 | 52.89% (64) [44.0, 61.6] | 59.50% (72) [50.6, 67.8] | 54.55% (66) [45.7, 63.1] |
| knowledge-update | 72 | 93.06% (67) [84.8, 97.0] | 95.83% (69) [88.5, 98.6] | 70.83% (51) [59.5, 80.1] |
| temporal-reasoning | 127 | 66.14% (84) [57.5, 73.8] | 79.53% (101) [71.7, 85.6] | 68.50% (87) [60.0, 75.9] |
| abstention | 30 | 90.00% (27) [74.4, 96.5] | 96.67% (29) [83.3, 99.4] | 90.00% (27) [74.4, 96.5] |
<!-- results:end -->

The next table pairs the two product runs on the same 500 questions. The difference is the gate-off
run minus the gate-on run. A question counts as gained when only the gate-off run is correct. It
counts as lost when only the gate-on run is correct.

The column p is the exact sign test on the gained and lost questions. The interval comes from 2,000
bootstrap resamples with seed 7. The table makes no claim about why the runs differ. It makes no
claim to adopt a gate setting, and it changes no default.

<!-- results:begin history benchmark=longmemeval table=pa-paired -->
| Question type (questions) | Product, gate on % | Product, gate off % | Difference, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|
| All questions (500) | 73.80 | 80.80 | +7.00 [+3.80, +10.20] | 54 / 19 | < 0.0001 |
| single-session-user (64) | 85.94 | 93.75 | +7.81 [+0.00, +15.62] | 6 / 1 | 0.12 |
| single-session-assistant (56) | 100.00 | 100.00 | +0.00 [+0.00, +0.00] | 0 / 0 | 1 |
| single-session-preference (30) | 53.33 | 56.67 | +3.33 [-16.67, +23.33] | 5 / 4 | 1 |
| multi-session (121) | 52.89 | 59.50 | +6.61 [-1.65, +15.70] | 18 / 10 | 0.18 |
| knowledge-update (72) | 93.06 | 95.83 | +2.78 [-4.17, +9.72] | 4 / 2 | 0.69 |
| temporal-reasoning (127) | 66.14 | 79.53 | +13.39 [+7.09, +20.47] | 19 / 2 | 0.00022 |
| abstention (30) | 90.00 | 96.67 | +6.67 [+0.00, +16.67] | 2 / 0 | 0.5 |
<!-- results:end -->

#### The gate at the shipped default

In the local engine the gate is on by default. It needs the local embedder, the model in the cache,
NumPy and a verified weights file. The HTTP memory service and a lexical-only install run with the
gate off.

The runner set the gate explicitly in both runs. Both used a recall deadline of 60 seconds.

Both runs ran with memtrunk-memory 0.18.0. The gate-on run packed in score order.

The gate-on run scores 73.80 percent and the gate-off run scores 80.80
percent. Both ran on the same 500 questions. The gate on has a repeat run, which scores 73.00 percent. The section One repeat of the product gate-on run shows it. The difference, gate off
minus gate on, is +7.00 points with a 95 percent interval of +3.80 to +10.20. The gate-off run is
right alone on 54 questions. The gate-on run is right alone on 19.

By question type, the difference in points is: knowledge-update +2.78, multi-session +6.61,
single-session-assistant +0.00, single-session-preference +3.33, single-session-user +7.81 and temporal-reasoning +13.39. The 30 abstention questions are a separate bucket: +6.67. The table above shows the intervals.

The gate-on run recalls 10.6 rows for each question. The gate-off run recalls 151.3 rows.

The block of the recall tool has 13,164 characters on average over all 500 questions with the gate on. The 21 empty blocks count as 0. The mean over the 479 blocks that are not empty is 13,741.5 characters. With the gate off, every block has 25,404 to 25,440 characters. The reader prompt has 4,692.5 tokens with the gate on and 8,996.6
with the gate off. So the gate sends about half of the context.

To turn the gate off, set `MEMORY_LOCAL_SELECTION=off` in the environment of the process that runs
the hooks and the MCP server. For example, run `export MEMORY_LOCAL_SELECTION=off` before you start Claude Code.

This README does not check how Claude Code passes the shell environment to a stdio MCP server. Restart Claude Code after the change, so that the MCP server starts again. A stdio server entry can carry the variable with `-e`: `claude mcp add NAME -e MEMORY_LOCAL_SELECTION=off -- COMMAND`. That form comes from the help of `claude mcp add`.

The runner option `--selection off` sets the same setting for a benchmark run. The main
README holds the rules in the section The relevance gate. It also shows the LoCoMo gate grid.

The next table pairs the diagnostic run `raw` of the same store with the product run that has the
gate on. The two runs share the store and the gate. They differ in the render, which includes the
reader prompt. The difference is the product run minus the diagnostic run.

<!-- results:begin history benchmark=longmemeval table=pa-render -->
| Question type (questions) | Diagnostic render % | Product render % | Difference, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|
| All questions (500) | 71.40 | 73.80 | +2.40 [-0.20, +5.00] | 27 / 15 | 0.088 |
| single-session-user (64) | 87.50 | 85.94 | -1.56 [-6.25, +3.12] | 1 / 2 | 1 |
| single-session-assistant (56) | 98.21 | 100.00 | +1.79 [+0.00, +5.36] | 1 / 0 | 1 |
| single-session-preference (30) | 50.00 | 53.33 | +3.33 [-13.33, +20.00] | 4 / 3 | 1 |
| multi-session (121) | 54.55 | 52.89 | -1.65 [-6.61, +2.48] | 3 / 5 | 0.73 |
| knowledge-update (72) | 70.83 | 93.06 | +22.22 [+11.11, +31.94] | 17 / 1 | 0.00014 |
| temporal-reasoning (127) | 68.50 | 66.14 | -2.36 [-5.51, +0.00] | 0 / 3 | 0.25 |
| abstention (30) | 90.00 | 90.00 | +0.00 [-10.00, +10.00] | 1 / 1 | 1 |
<!-- results:end -->

The product runs ran on the tree `49e7431`. The diagnostic `raw` run ran on the tree `8b11a44`. The
diagnostic run was not on a quiet host: `quietHost` is false and 2 other runners were active. Both
product runs were on a quiet host.

The next table shows the cost and the context of the three runs. The cost is tokens times the price
per million tokens of the config. The completion tokens include thinking tokens. All three runs made
0 LLM calls in the write path. None had a truncated, a refused or an unparsed answer (`summary.json`).

<!-- results:begin history benchmark=longmemeval table=pa-cost -->
| Run | Reader prompt tokens | Reader output tokens | Judge prompt tokens | Judge output tokens | Rows recalled, mean | Reader prompt tokens per question, mean | Reader cost USD | Judge cost USD | Total cost USD | Write-path LLM calls |
|---|---|---|---|---|---|---|---|---|---|---|
| Shipped default, gate on (`raw-product-gate-on`) | 2,346,252 | 219,851 | 134,480 | 33,607 | 10.6 | 4,692.5 | 0.34 | 0.03 | 0.37 | 0 |
| Shipped default, gate off (`raw-product-gate-off`) | 4,498,322 | 235,199 | 133,926 | 39,732 | 151.3 | 8,996.6 | 0.57 | 0.03 | 0.60 | 0 |
| Diagnostic render, gate on (`raw`, newer store) | 2,282,742 | 181,161 | 164,802 | 51,783 | 10.7 | 4,565.5 | 0.32 | 0.04 | 0.36 | 0 |
<!-- results:end -->

The column Rows recalled is the mean of the rows that the recall returned. The reader of a product
run gets only the rows that fit the block of 24,000 characters. The committed rows do not hold that
count.

Measured outside the committed files, the block of the gate-on run holds 10.6 rows on average and 35
at most. The block of the gate-off run holds 21.4 rows on average and 49 at most. The measurement
counts the lines with a time stamp in each block of the run directories. No file of this folder holds
it, so you cannot recompute it here.

The next table shows the latency from `metrics.json`. The field `quietHost` is true for both product
runs and false for the diagnostic run. So the latency of the diagnostic run is indicative only.

<!-- results:begin history benchmark=longmemeval table=pa-latency -->
| Run | Recall p50 ms | Recall p95 ms | Recall p99 ms | Chain p50 ms | Chain p95 ms | Chain p99 ms |
|---|---|---|---|---|---|---|
| Shipped default, gate on (`raw-product-gate-on`) | 426.9 | 1,382.2 | 1,970.5 | 4,354.5 | 7,842.0 | 9,644.7 |
| Shipped default, gate off (`raw-product-gate-off`) | 398.0 | 1,384.4 | 1,992.6 | 4,626.3 | 7,642.5 | 9,811.4 |
| Diagnostic render, gate on (`raw`, newer store) | 378.0 | 1,232.7 | 1,769.4 | 3,846.1 | 6,908.4 | 8,742.5 |
<!-- results:end -->

All three runs used a recall deadline of 60 seconds. The manifests record it in `recall_deadline`.
The runner refused no recall in these runs. The logs hold no line `falling back to control`. The next
table shows the host and the deadline.

<!-- results:begin history benchmark=longmemeval table=pa-host -->
| Run | Quiet host | Other runners | CPU count | Load 1 min at ingest start | Load 1 min at recall start | Load 1 min at recall end | Recall deadline ms | Source run |
|---|---|---|---|---|---|---|---|---|
| Shipped default, gate on (`raw-product-gate-on`) | True | 0 | 11 | 3.82 | 3.84 | 2.98 | 60,000 | 20261125-8b11a44-raw |
| Shipped default, gate off (`raw-product-gate-off`) | True | 0 | 11 | 3.78 | 3.64 | 3.96 | 60,000 | 20261125-8b11a44-raw |
| Diagnostic render, gate on (`raw`, newer store) | False | 2 | 11 | 5.00 | 5.01 | 2.88 | 60,000 | n/a |
<!-- results:end -->


#### One repeat of the product gate-on run

This section holds a run with the default settings. A second run of the preset
`raw-product-gate-on` ran on the same store. It scores 73.00 percent
(365 of 500). The first run scored 73.80 percent (369 of 500). The two runs differ on 20 of the 500
questions. The repeat gained 8 questions and lost 12.

The paired difference, repeat minus first run, is -0.80 points with a 95 percent interval of -2.40
to +1.00. The exact sign test gives p = 0.50. A p value of 0.50 does not show that the two runs are equal. The first table shows the scores. The second table
shows the paired counts for each question type.

<!-- results:begin history benchmark=longmemeval table=pa-repeat-metrics -->
| Run | All 500 questions | Answerable, 470 questions | Abstention, 30 questions, % | Task-averaged accuracy % | Reader prompt tokens per question, mean | Total cost USD | Recall p50 ms | Recall p95 ms | Quiet host |
|---|---|---|---|---|---|---|---|---|---|
| First run (`20261125-49e7431-raw-product-gate-on`) | 73.80% (369 of 500) [69.8, 77.5] | 72.77% (342 of 470) [68.6, 76.6] | 90.00 | 76.02 | 4,692.5 | 0.37 | 426.9 | 1,382.2 | True |
| Repeat run (`20261125-4c2758d-raw-product-gate-on`) | 73.00% (365 of 500) [68.9, 76.7] | 72.13% (339 of 470) [67.9, 76.0] | 86.67 | 74.91 | 4,650.2 | 0.37 | 3,078.0 | 17,941.7 | False |
<!-- results:end -->

<!-- results:begin history benchmark=longmemeval table=pa-repeat -->
| Question type (questions) | First run % | Repeat run % | Difference, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|
| All questions (500) | 73.80 | 73.00 | -0.80 [-2.40, +1.00] | 8 / 12 | 0.5 |
| single-session-user (64) | 85.94 | 85.94 | +0.00 [+0.00, +0.00] | 0 / 0 | 1 |
| single-session-assistant (56) | 100.00 | 98.21 | -1.79 [-5.36, +0.00] | 0 / 1 | 1 |
| single-session-preference (30) | 53.33 | 50.00 | -3.33 [-16.67, +10.00] | 2 / 3 | 1 |
| multi-session (121) | 52.89 | 52.89 | +0.00 [-4.96, +4.13] | 4 / 4 | 1 |
| knowledge-update (72) | 93.06 | 93.06 | +0.00 [-4.17, +4.17] | 1 / 1 | 1 |
| temporal-reasoning (127) | 66.14 | 65.35 | -0.79 [-3.94, +1.57] | 1 / 2 | 1 |
| abstention (30) | 90.00 | 86.67 | -3.33 [-10.00, +0.00] | 0 / 1 | 1 |
<!-- results:end -->

The repeat ran on a host that was not quiet: `quietHost` is false. So its recall latency is indicative only.

The repeat ran on the tree `4c2758d`. The first run ran on the tree `49e7431`. The repeat copied the same store, set the gate on explicitly and used the recall deadline of 60 seconds. This
is one repeat only. It gives one estimate of the difference between two runs of the same arm. The
modes table shows the first run, which the README quotes. The section Repeat runs lists a third run of
the gate on.

#### The chat-history profile (opt-in)

The chat-history profile is not the product default. It is opt-in and off unless you set it. It is
not tuned for coding sessions. The presets `raw-product-gate-on-chat` and
`raw-product-gate-off-chat` state its settings.

The committed runs of the profile ran before these presets existed. Their manifests record the
settings `selectionKeepFloor`, `injectionMaxRowChars`, `injectionRowExcerpt` and
`injectionRowCapExemptRows`. They record the preset names `raw-product-gate-on` and
`raw-product-gate-off`. So the tables label these runs "Chat-history profile (opt-in)".

The local gate keeps the rows that look useful for the prompt. On a chat-history benchmark it keeps
few rows, about 11 for each question. A block with few rows can miss the row that holds the answer.
The four settings change three things.

1. **A floor of 30 rows** (`MEMORY_SELECTION_KEEP_FLOOR=30`). A gate may keep 1 to 29 rows. Then the
   next rows of the recall fill the block up to 30. A gate that keeps no row stays empty. The floor
   does not act with the gate off.

2. **A row limit of 500 characters** (`MEMORY_INJECTION_MAX_ROW_CHARS=500`). The limit applies to
   each captured turn. A digest, a fact and a document row keep the old limit. The first 3 turns of
   the block keep the old limit too (`MEMORY_INJECTION_ROW_CAP_EXEMPT_ROWS=3`).

3. **An excerpt** (`MEMORY_INJECTION_ROW_EXCERPT=true`). A turn that the limit cuts shows the part
   around the words of the question, not its first characters.

The settings are opt-in and off by default, also in the local engine. At the default, the gate alone
decides how many rows reach the block. The gate gets this size from its own layer, not from these
settings.

The settings are one bundle for chat-history memories. They are not tuned for coding
sessions. To turn them on, set the four variables in the environment of the run. You can also pass
`--keep-floor 30 --max-row-chars 500 --row-excerpt --row-exempt-rows 3` to `qa_bench`, or use the
presets. The HTTP memory service and the proxy keep the off values.

With the gate on, the profile scores 82.27 percent (the mean of 415, 411 and 408 of 500). The
default settings with the score packer score 73.27 percent. With the gate off, the profile scores 85.80 percent (426, 428
and 433). The default settings with the score packer score 80.53 percent with the gate off.

The profile costs reader
tokens. With the gate on, the reader prompt of the product render holds 5,529.6 tokens for each
question in the first run. The first run of the shipped default held 4,692.5. That is 1.18 times as
many, about 18 percent more. A run of 500 questions costs 0.42 USD for the reader and the judge.
The first run of the shipped default cost 0.37 USD. Your cost depends on your memories and on the
size of your prompts.

The first run of the profile with the gate on scores 83.00 percent. The first run with the gate off
scores 85.20 percent. Both ran on the same 500 questions. The difference, gate off minus gate on, is
+2.20 points with a 95 percent interval of -0.40 to +5.00. The gate-off run is right alone on 30
questions. The gate-on run is right alone on 19. The exact sign test gives p = 0.15.

Each arm has
two more runs. The two ranges do not overlap, and the means differ by 3.53 points.

By question type, the difference in points is: knowledge-update -4.17, multi-session +4.13,
single-session-assistant -3.57, single-session-preference -3.33, single-session-user +6.25 and
temporal-reasoning +7.09. The 30 abstention questions are a separate bucket: -3.33. The last table of
this section shows the intervals.

The gate-on run of the profile recalls 28.9 rows for each question. The gate-off run recalls 151.3
rows.

The block of the recall tool has 15,213 characters on average over all 500 questions with the
gate on. The 22 empty blocks count as 0. The mean over the 478 blocks that are not empty is 15,913.1
characters. With the gate off, every block has 25,367 to 25,440 characters. The reader prompt has
5,529.6 tokens with the gate on and 9,399.1 with the gate off. So the profile with the gate on sends
about 59 percent of the context.

The next table shows the six runs of the profile. The column Answerable counts the 470 questions that
are not in the abstention bucket.

<!-- results:begin history benchmark=longmemeval table=chat-metrics -->
| Run | All 500 questions | Answerable, 470 questions | Abstention, 30 questions, % | Task-averaged accuracy % | Reader prompt tokens per question, mean | Total cost USD | Write-path LLM calls | Quiet host | Recall deadline ms |
|---|---|---|---|---|---|---|---|---|---|
| Chat-history profile (opt-in), gate on, run 1 (`20261129-8f66d68-raw-product-gate-on`) | 83.00% (415 of 500) [79.5, 86.0] | 82.34% (387 of 470) [78.6, 85.5] | 93.33 | 82.16 | 5,529.6 | 0.42 | 0 | False | 60,000 |
| Chat-history profile (opt-in), gate on, run 2 (`20261129-8f66d68-raw-product-gate-on-2`) | 82.20% (411 of 500) [78.6, 85.3] | 81.49% (383 of 470) [77.7, 84.7] | 93.33 | 80.25 | 5,529.1 | 0.42 | 0 | False | 60,000 |
| Chat-history profile (opt-in), gate on, run 3 (`20261129-8f66d68-raw-product-gate-on-3`) | 81.60% (408 of 500) [78.0, 84.8] | 80.85% (380 of 470) [77.0, 84.2] | 93.33 | 80.94 | 5,528.4 | 0.43 | 0 | False | 60,000 |
| Chat-history profile (opt-in), gate off, run 1 (`20261129-8f66d68-raw-product-gate-off`) | 85.20% (426 of 500) [81.8, 88.0] | 84.89% (399 of 470) [81.4, 87.8] | 90.00 | 83.04 | 9,399.1 | 0.62 | 0 | False | 60,000 |
| Chat-history profile (opt-in), gate off, run 2 (`20261129-8f66d68-raw-product-gate-off-2`) | 85.60% (428 of 500) [82.3, 88.4] | 85.32% (401 of 470) [81.8, 88.2] | 90.00 | 83.58 | 9,399.1 | 0.62 | 0 | False | 60,000 |
| Chat-history profile (opt-in), gate off, run 3 (`20261129-8f66d68-raw-product-gate-off-3`) | 86.60% (433 of 500) [83.3, 89.3] | 85.96% (404 of 470) [82.5, 88.8] | 96.67 | 84.37 | 9,399.1 | 0.62 | 0 | False | 60,000 |
<!-- results:end -->

The next two tables pair the first run of the shipped default and the first run of the profile on the
same 500 questions. The difference is the profile run minus the default run. The first table has the
gate on. The second table has the gate off.

<!-- results:begin history benchmark=longmemeval table=chat-vs-default-on -->
| Question type (questions) | Shipped default, gate on % | Chat-history profile (opt-in), gate on % | Difference, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|
| All questions (500) | 73.80 | 83.00 | +9.20 [+6.40, +12.40] | 54 / 8 | < 0.0001 |
| single-session-user (64) | 85.94 | 87.50 | +1.56 [-3.12, +6.25] | 2 / 1 | 1 |
| single-session-assistant (56) | 100.00 | 100.00 | +0.00 [+0.00, +0.00] | 0 / 0 | 1 |
| single-session-preference (30) | 53.33 | 53.33 | +0.00 [-20.00, +20.00] | 5 / 5 | 1 |
| multi-session (121) | 52.89 | 71.07 | +18.18 [+10.74, +25.62] | 23 / 1 | < 0.0001 |
| knowledge-update (72) | 93.06 | 97.22 | +4.17 [+0.00, +9.72] | 3 / 0 | 0.25 |
| temporal-reasoning (127) | 66.14 | 81.10 | +14.96 [+8.66, +22.05] | 20 / 1 | < 0.0001 |
| abstention (30) | 90.00 | 93.33 | +3.33 [+0.00, +10.00] | 1 / 0 | 1 |
<!-- results:end -->

<!-- results:begin history benchmark=longmemeval table=chat-vs-default-off -->
| Question type (questions) | Shipped default, gate off % | Chat-history profile (opt-in), gate off % | Difference, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|
| All questions (500) | 80.80 | 85.20 | +4.40 [+1.40, +7.40] | 42 / 20 | 0.0071 |
| single-session-user (64) | 93.75 | 93.75 | +0.00 [-4.69, +4.69] | 1 / 1 | 1 |
| single-session-assistant (56) | 100.00 | 96.43 | -3.57 [-8.93, +0.00] | 0 / 2 | 0.5 |
| single-session-preference (30) | 56.67 | 50.00 | -6.67 [-26.67, +10.00] | 3 / 5 | 0.73 |
| multi-session (121) | 59.50 | 75.21 | +15.70 [+7.44, +23.97] | 24 / 5 | 0.00055 |
| knowledge-update (72) | 95.83 | 93.06 | -2.78 [-8.33, +2.78] | 1 / 3 | 0.62 |
| temporal-reasoning (127) | 79.53 | 88.19 | +8.66 [+3.15, +14.96] | 13 / 2 | 0.0074 |
| abstention (30) | 96.67 | 90.00 | -6.67 [-16.67, +0.00] | 0 / 2 | 0.5 |
<!-- results:end -->

The next table pairs the first run of the gate on with the first run of the gate off, both with the
profile. The difference is the gate-off run minus the gate-on run.

<!-- results:begin history benchmark=longmemeval table=chat-paired -->
| Question type (questions) | Chat-history profile (opt-in), gate on % | Chat-history profile (opt-in), gate off % | Difference, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|
| All questions (500) | 83.00 | 85.20 | +2.20 [-0.40, +5.00] | 30 / 19 | 0.15 |
| single-session-user (64) | 87.50 | 93.75 | +6.25 [-1.56, +15.62] | 6 / 2 | 0.29 |
| single-session-assistant (56) | 100.00 | 96.43 | -3.57 [-8.93, +0.00] | 0 / 2 | 0.5 |
| single-session-preference (30) | 53.33 | 50.00 | -3.33 [-20.00, +13.33] | 3 / 4 | 1 |
| multi-session (121) | 71.07 | 75.21 | +4.13 [-1.65, +9.92] | 9 / 4 | 0.27 |
| knowledge-update (72) | 97.22 | 93.06 | -4.17 [-9.72, +0.00] | 0 / 3 | 0.25 |
| temporal-reasoning (127) | 81.10 | 88.19 | +7.09 [+2.36, +12.60] | 11 / 2 | 0.022 |
| abstention (30) | 93.33 | 90.00 | -3.33 [-16.67, +6.67] | 1 / 2 | 1 |
<!-- results:end -->

### Retrieval results

Two runs of the retrieval arm are committed. They ran the presets `retrieval-gate-on` and
`retrieval-gate-off` on the tree `a986e17`, with the shipped local defaults. Pull requests 75 and 76
came after the runs. They changed the results, the documents and the guards of the scripts. They
changed no recall, write or scoring code.

Each run ingested the raw turns of 500 questions and recalled 10 memories for each question. A hit
means that a gold session is among the first 5 recalled sessions. The scored set is the 470
questions that name gold evidence. The 30 abstention questions have the support proxy only.

Each run ran once. The gate-off run is a diagnostic. It makes no claim about the default of the gate.

The gate-on run is not a pure gate run. Its log `logs/run_qa.log.gz` holds 6 lines
`[memory] mcp selection failed; falling back to control: deadline`. In `questions.jsonl`, 5 scored
questions show `kept` 0 and `delivered` above 0. The control ranking served these 5 questions, not
the gate. All 5 are hits. Without them the gate-on score is 437 of 465 (93.98 percent), against 442
of 470 (94.04 percent) with them.

The files do not say which question the sixth log line belongs to. The file `metrics.json` does not record the number of fallbacks. The gate-off run has the gate off,
so the fallback does not apply to it.

The tables below are generated from the two runs. `verify_results.py` recomputes the scores from
the committed rows. It regenerates the other cells from `metrics.json`. It cannot recompute those
cells, because the files `ingest.jsonl` and `recall.jsonl` are not committed. The first table shows
the retrieval measures.

<!-- results:begin history benchmark=longmemeval table=retrieval-metrics -->
| Run | Recall_any@5, hits, 95% interval | Recall_all@5, hits, 95% interval | nDCG@10 % | MRR % | Abstention proxy, 30 questions |
|---|---|---|---|---|---|
| Gate on (`retrieval-gate-on`) | 94.04% (442 of 470) [91.5, 95.8] | 82.13% (386 of 470) [78.4, 85.3] | 88.32 | 91.60 | 73.33% (22 of 30) [55.6, 85.8] |
| Gate off (`retrieval-gate-off`, diagnostic) | 98.09% (461 of 470) [96.4, 99.0] | 86.81% (408 of 470) [83.4, 89.6] | 91.67 | 93.61 | 70.00% (21 of 30) [52.1, 83.3] |
<!-- results:end -->

The next table shows Recall_any@5 for each question type. The column Questions counts the scored
questions of the type.

<!-- results:begin history benchmark=longmemeval table=retrieval-types -->
| Question type | Questions | Gate on: Recall_any@5, hits, 95% interval | Gate off: Recall_any@5, hits, 95% interval |
|---|---|---|---|
| All questions | 470 | 94.04% (442) [91.5, 95.8] | 98.09% (461) [96.4, 99.0] |
| single-session-user | 64 | 92.19% (59) [83.0, 96.6] | 100.00% (64) [94.3, 100.0] |
| single-session-assistant | 56 | 100.00% (56) [93.6, 100.0] | 100.00% (56) [93.6, 100.0] |
| single-session-preference | 30 | 93.33% (28) [78.7, 98.2] | 93.33% (28) [78.7, 98.2] |
| multi-session | 121 | 95.04% (115) [89.6, 97.7] | 99.17% (120) [95.5, 99.9] |
| knowledge-update | 72 | 100.00% (72) [94.9, 100.0] | 100.00% (72) [94.9, 100.0] |
| temporal-reasoning | 127 | 88.19% (112) [81.4, 92.7] | 95.28% (121) [90.1, 97.8] |
<!-- results:end -->

The next table pairs the two runs on the same 470 questions. The difference is the gate-off run
minus the gate-on run. A question is gained when only the gate-off run hits. It is lost when only
the gate-on run hits.

The column p is the exact sign test on the gained and lost questions. The
interval comes from 2,000 bootstrap resamples with seed 7. Types with few questions have wide
intervals. The tables show what the runs measured. They do not show why the runs differ.

<!-- results:begin history benchmark=longmemeval table=retrieval-paired -->
| Question type (questions) | Gate on % | Gate off % | Difference, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|
| All questions (470) | 94.04 | 98.09 | +4.04 [+2.34, +5.96] | 20 / 1 | < 0.0001 |
| single-session-user (64) | 92.19 | 100.00 | +7.81 [+1.56, +14.06] | 5 / 0 | 0.062 |
| single-session-assistant (56) | 100.00 | 100.00 | +0.00 [+0.00, +0.00] | 0 / 0 | 1 |
| single-session-preference (30) | 93.33 | 93.33 | +0.00 [-10.00, +10.00] | 1 / 1 | 1 |
| multi-session (121) | 95.04 | 99.17 | +4.13 [+0.83, +8.26] | 5 / 0 | 0.062 |
| knowledge-update (72) | 100.00 | 100.00 | +0.00 [+0.00, +0.00] | 0 / 0 | 1 |
| temporal-reasoning (127) | 88.19 | 95.28 | +7.09 [+3.15, +11.81] | 9 / 0 | 0.0039 |
<!-- results:end -->

Neither run had a quiet host. The field `quietHost` is false in both `metrics.json` files. Other
runners were active on the machine, and the gate-off run began with a high load. The latency
numbers are indicative only. Read a difference between the two runs with care. One recall step of
the first run took 88 seconds.

The ingest percentiles come from a log-bucket histogram. Their resolution is 5 percent. The stat
has `approximate: true`. This flag is not tamper-evident: the committed files do not let a reader
recompute the ingest percentiles.

<!-- results:begin history benchmark=longmemeval table=retrieval-latency -->
| Run | Recall p50 ms | Recall p95 ms | Recall p99 ms | Ingest, remember p50 ms | Ingest, remember p95 ms | Ingest, remember p99 ms |
|---|---|---|---|---|---|---|
| Gate on (`retrieval-gate-on`) | 1,053.8 | 3,386.3 | 6,097.4 | 29.1 | 73.6 | 109.0 |
| Gate off (`retrieval-gate-off`, diagnostic) | 1,111.3 | 2,672.8 | 3,437.1 | 35.4 | 114.0 | 237.0 |
<!-- results:end -->

<!-- results:begin history benchmark=longmemeval table=retrieval-store -->
| Run | Turns offered | Store file bytes | Ingest wall time, s | Embedding rows per second | Recalls timed |
|---|---|---|---|---|---|
| Gate on (`retrieval-gate-on`) | 246,738 | 2,024,463,368 | 9,151.0 | 27.9 | 500 |
| Gate off (`retrieval-gate-off`, diagnostic) | 246,738 | 2,024,216,120 | 11,311.7 | 26.7 | 500 |
<!-- results:end -->

The column Turns offered counts the turns that the run sent to `memory_remember`. The store holds
one row less, 246,737 rows. The memory package refused one turn of 76,719 bytes, which is above the
limit of 65,536 bytes. The turn belongs to question 852ce960 and session sharegpt_FYhsZ0Q_0. The
runner of those two runs skipped the refusal and did not count it. A new retrieval run cuts the turn
and stores it. Every stored row has the role user, because
`memory_remember` stores that role and the text of the row carries the speaker name.

The last table shows the load of the host. The columns hold the 1 minute load average and the
count of other runners from `metrics.json`.

<!-- results:begin history benchmark=longmemeval table=retrieval-host -->
| Run | Quiet host | Other runners | CPU count | Load 1 min at ingest start | Load 1 min at recall start | Load 1 min at recall end | Recall deadline ms | Deadline source |
|---|---|---|---|---|---|---|---|---|
| Gate on (`retrieval-gate-on`) | False | 1 | 11 | 2.65 | 3.91 | 5.33 | not recorded | not recorded |
| Gate off (`retrieval-gate-off`, diagnostic) | False | 2 | 11 | 6.23 | 7.06 | 4.58 | not recorded | not recorded |
<!-- results:end -->

### QA results of the `llm` mode on a 70-question subset

The folder holds one run of the mode `llm`: `20261125-4c2758d-llm`. It covers a 70-question subset, 10
per type, with seed 0. It is not comparable with the 500-question rows.

The run used consolidation,
the gate on, the reader prompt version 3 and the default render. In this render the reader reads
every delivered row. The reader and the judge are `claude-haiku-5-5`. The tree is `4c2758d`.

<!-- results:begin history benchmark=longmemeval table=llm-metrics -->
| Run | Questions | All 70 questions | Answerable, 60 questions | Abstention, 10 questions, % | Task-averaged accuracy % | Reader prompt tokens per question, mean | Rows delivered, mean | Write-path LLM calls | Total cost USD | Quiet host | Recall deadline ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm`, 70-question subset (10 per type), tree `4c2758d` | 70 | 80.00% (56 of 70) [69.2, 87.7] | 76.67% (46 of 60) [64.6, 85.6] | 100.00 | 80.48 | 6,334.3 | 21.6 | n/a | n/a | False | 60,000 |
<!-- results:end -->

The next table shows the score for each question type. Each type has 10 questions, so each interval
is wide.

<!-- results:begin history benchmark=longmemeval table=llm-types -->
| Question type | Questions | `llm`: accuracy, correct, 95% interval |
|---|---|---|
| All questions | 70 | 80.00% (56) [69.2, 87.7] |
| single-session-user | 10 | 80.00% (8) [49.0, 94.3] |
| single-session-assistant | 10 | 100.00% (10) [72.2, 100.0] |
| single-session-preference | 10 | 70.00% (7) [39.7, 89.2] |
| multi-session | 10 | 60.00% (6) [31.3, 83.2] |
| knowledge-update | 10 | 70.00% (7) [39.7, 89.2] |
| temporal-reasoning | 10 | 80.00% (8) [49.0, 94.3] |
| abstention | 10 | 100.00% (10) [72.2, 100.0] |
<!-- results:end -->

The ingest ran on a shared host. It took 50,103 seconds, about 13.9 hours (`metrics.json`).

The log `run_qa.log` shows 3 ingest stops. The runner resumed the ingest after each stop, and each resumed run used the same store. Two stops followed a failed digest. One stop followed a failed write to the store (`memory_capture_turn failed`).

The operator saw a full disk when the write failed. No committed file records that cause. `metrics.json` records only a flag: an ingest run of this result did not complete.

Because of that flag, `metrics.json` holds no write-path call count and no cost for this run. The
manifest counts 3,600 summarizer calls. Two sessions have no digest, because they have no turn of 20 characters or more.

The recall deadline was 60 seconds, as the manifest records. The shipped deadline is 6 seconds. The runner refused no recall. The field `quietHost` is false, so the latency is indicative only.

The log `run_qa.log` holds 3 tracebacks. Each traceback has one marker line in place of its stack
lines. The marker is `[stack lines removed: they matched generic text in the dataset]`. The stack
text matched generic text inside the dataset, and the leak check refused the export. The original
log stays local. This folder makes no comparison of the 70-question score with the 500-question
rows.

### Diagnostic arms: the reader reads every delivered row

This section has the diagnostic arms of the QA runs. In these arms the reader gets the memory lines
of every delivered row, with the benchmark reader prompt of version 3. They are not the product
render. Gate off, the reader gets about 50,000 prompt tokens for each question. That is 11 times the
context of the gate-on run.

The folder holds three runs. The runs `raw` and `raw-gate-off` ran on the tree `a986e17` and share one
older store. A newer run `raw` ran on the tree `8b11a44` with its own ingest and its own store. Where
this section says the `raw` run with no more words, it means the run of the older store.

All runs cover all 500 questions: 470 answerable questions and 30 abstention questions. The reader
and the judge are the same model, `claude-haiku-5-5`. Each preset has one committed run for each
store, at one seed.

The field `treeSha` of `metrics.json` and the Tree column of `results/INDEX.md` show the tree
`a269a898523e15fc`. That is the tree of the export, not the tree of the run. The two runs of the older store ran on `a986e17`.

The twin `raw-gate-off` reads the corpus of the `raw` run of the older store. It does not ingest again. So its store
and ingest numbers are copies of the numbers of the `raw` run. The two runs differ in the gate only.
The twin is a diagnostic of the gate on this benchmark. The next table shows the scores.

<!-- results:begin history benchmark=longmemeval table=qa-metrics -->
| Run | All 500 questions | Answerable, 470 questions | Task-averaged accuracy % | Reader prompt tokens per question, mean |
|---|---|---|---|---|
| Gate on (`raw`, older store) | 72.00% (360 of 500) [67.9, 75.8] | 71.06% (334 of 470) [66.8, 75.0] | 73.33 | 4,548.4 |
| Gate off (`raw-gate-off`, older store) | 86.60% (433 of 500) [83.3, 89.3] | 86.60% (407 of 470) [83.2, 89.4] | 84.16 | 50,091.1 |
| Gate on (`raw`, newer store) | 71.40% (357 of 500) [67.3, 75.2] | 70.21% (330 of 470) [65.9, 74.2] | 72.61 | 4,565.5 |
<!-- results:end -->

The column Answerable counts the 470 questions that are not in the abstention bucket. The column
Task-averaged accuracy is the mean of the accuracy of each question type. Every abstention question
counts inside its original type. It has no interval. The next table shows the scores for each
question type and the abstention row of 30 questions.

<!-- results:begin history benchmark=longmemeval table=qa-types -->
| Question type | Questions | Gate on: accuracy, correct, 95% interval | Gate off: accuracy, correct, 95% interval | Gate on, newer store: accuracy, correct, 95% interval |
|---|---|---|---|---|
| All questions | 500 | 72.00% (360) [67.9, 75.8] | 86.60% (433) [83.3, 89.3] | 71.40% (357) [67.3, 75.2] |
| single-session-user | 64 | 87.50% (56) [77.2, 93.5] | 95.31% (61) [87.1, 98.4] | 87.50% (56) [77.2, 93.5] |
| single-session-assistant | 56 | 98.21% (55) [90.6, 99.7] | 100.00% (56) [93.6, 100.0] | 98.21% (55) [90.6, 99.7] |
| single-session-preference | 30 | 53.33% (16) [36.1, 69.8] | 60.00% (18) [42.3, 75.4] | 50.00% (15) [33.2, 66.8] |
| multi-session | 121 | 58.68% (71) [49.8, 67.1] | 83.47% (101) [75.8, 89.0] | 54.55% (66) [45.7, 63.1] |
| knowledge-update | 72 | 69.44% (50) [58.0, 78.9] | 70.83% (51) [59.5, 80.1] | 70.83% (51) [59.5, 80.1] |
| temporal-reasoning | 127 | 67.72% (86) [59.2, 75.2] | 94.49% (120) [89.1, 97.3] | 68.50% (87) [60.0, 75.9] |
| abstention | 30 | 86.67% (26) [70.3, 94.7] | 86.67% (26) [70.3, 94.7] | 90.00% (27) [74.4, 96.5] |
<!-- results:end -->

The twin has this pre-registered reading. It is a diagnostic of the gate on this benchmark. The next
table pairs the two runs on the same 500 questions. The difference is the gate-off run minus the
gate-on run. A question counts as gained when only the gate-off run is correct. It counts as lost when only the
gate-on run is correct.

The column p is the exact sign test on the gained and lost questions. The
interval comes from 2,000 bootstrap resamples with seed 7. The table makes no claim about why the
runs differ. It makes no claim to adopt a gate setting, and it changes no default.

<!-- results:begin history benchmark=longmemeval table=qa-paired -->
| Question type (questions) | Gate on % | Gate off % | Difference, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|
| All questions (500) | 72.00 | 86.60 | +14.60 [+10.80, +18.40] | 87 / 14 | < 0.0001 |
| single-session-user (64) | 87.50 | 95.31 | +7.81 [+0.00, +15.62] | 6 / 1 | 0.12 |
| single-session-assistant (56) | 98.21 | 100.00 | +1.79 [+0.00, +5.36] | 1 / 0 | 1 |
| single-session-preference (30) | 53.33 | 60.00 | +6.67 [-13.33, +26.67] | 6 / 4 | 0.75 |
| multi-session (121) | 58.68 | 83.47 | +24.79 [+15.70, +33.06] | 33 / 3 | < 0.0001 |
| knowledge-update (72) | 69.44 | 70.83 | +1.39 [-6.94, +9.72] | 5 / 4 | 1 |
| temporal-reasoning (127) | 67.72 | 94.49 | +26.77 [+18.90, +34.65] | 35 / 1 | < 0.0001 |
| abstention (30) | 86.67 | 86.67 | +0.00 [-10.00, +10.00] | 1 / 1 | 1 |
<!-- results:end -->

The newer `raw` run is the same arm as the `raw` run of the older store, with an independent ingest.
The next table pairs them. It is a reference for noise: two ingests of the same arm differ by a few
questions. The difference is the newer run minus the older run.

<!-- results:begin history benchmark=longmemeval table=diag-noise -->
| Question type (questions) | First ingest % | Second ingest % | Difference, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|
| All questions (500) | 72.00 | 71.40 | -0.60 [-2.60, +1.40] | 13 / 16 | 0.71 |
| single-session-user (64) | 87.50 | 87.50 | +0.00 [-4.69, +4.69] | 1 / 1 | 1 |
| single-session-assistant (56) | 98.21 | 98.21 | +0.00 [-5.36, +5.36] | 1 / 1 | 1 |
| single-session-preference (30) | 53.33 | 50.00 | -3.33 [-20.00, +13.33] | 3 / 4 | 1 |
| multi-session (121) | 58.68 | 54.55 | -4.13 [-9.09, +0.00] | 2 / 7 | 0.18 |
| knowledge-update (72) | 69.44 | 70.83 | +1.39 [-4.17, +8.33] | 3 / 2 | 1 |
| temporal-reasoning (127) | 67.72 | 68.50 | +0.79 [+0.00, +2.36] | 1 / 0 | 1 |
| abstention (30) | 86.67 | 90.00 | +3.33 [-6.67, +13.33] | 2 / 1 | 1 |
<!-- results:end -->

The next table shows the cost of each run and the write-path calls. The cost is tokens times the
price per million tokens of the config. The completion tokens include thinking tokens. All three runs
made 0 LLM calls in the write path. No run had a truncated, a refused or an unparsed answer
(`summary.json`). The gate-off reader of the older store read many more recalled memories, so its
reader prompt is about 11 times longer.

<!-- results:begin history benchmark=longmemeval table=qa-cost -->
| Run | Reader prompt tokens | Reader output tokens | Judge prompt tokens | Judge output tokens | Delivered memories, mean | Reader cost USD | Judge cost USD | Total cost USD | Write-path LLM calls |
|---|---|---|---|---|---|---|---|---|---|
| Gate on (`raw`, older store) | 2,274,204 | 177,861 | 164,889 | 52,493 | 10.6 | 0.32 | 0.04 | 0.36 | 0 |
| Gate off (`raw-gate-off`, older store) | 25,045,539 | 225,371 | 167,690 | 59,528 | 151.3 | 2.62 | 0.05 | 2.66 | 0 |
| Gate on (`raw`, newer store) | 2,282,742 | 181,161 | 164,802 | 51,783 | 10.7 | 0.32 | 0.04 | 0.36 | 0 |
<!-- results:end -->

The reader and the judge output limits are in the section The protocol. A first attempt of the
`raw` run used a reader output limit of 1,024 tokens and could not finish.

The question `gpt4_7abb270c` returned no answer text in 6 attempts, probably because the reader
used its limit on thinking. 9 answers were cut at 1,024 tokens. The partial score was 348 of 499
(69.74 percent).

This attempt is not part of the results and is in no table. The reader limit rose to 4,096 tokens,
as for LoCoMo, after the runner asked. The `raw` run ingested the corpus again. These figures come
from run directories that are not in this repository. They cannot be recomputed from the committed
files.

The latency numbers come from `metrics.json`. The chain is the time of one question from recall to
the judge verdict. The field `quietHost` is false in all three files. The host had other runners or a
high load (see the host table below). So the latency numbers are
indicative only. Read a difference between the runs with care.

<!-- results:begin history benchmark=longmemeval table=qa-latency -->
| Run | Recall p50 ms | Recall p95 ms | Recall p99 ms | Chain p50 ms | Chain p95 ms | Chain p99 ms |
|---|---|---|---|---|---|---|
| Gate on (`raw`, older store) | 1,561.4 | 8,754.3 | 18,520.4 | 7,807.3 | 16,826.3 | 25,310.7 |
| Gate off (`raw-gate-off`, older store) | 1,106.3 | 4,535.2 | 10,911.3 | 5,429.0 | 10,413.3 | 15,836.4 |
| Gate on (`raw`, newer store) | 378.0 | 1,232.7 | 1,769.4 | 3,846.1 | 6,908.4 | 8,742.5 |
<!-- results:end -->

Each store holds 246,737 of the 246,738 turns that the run offered. The memory package refuses one
turn in all three runs. The text of the turn has 76,719 bytes. The rendered content that `memory_remember`
checks has 76,750 bytes. Both are above the limit of 65,536 bytes.

The runner skipped the refusal and did not count it. The twin copies the store of the `raw` run of the
older store, so the store numbers are the same. The newer `raw` run has its own ingest, and the two
product runs copy its store.

<!-- results:begin history benchmark=longmemeval table=qa-store -->
| Run | Turns offered | Rows stored | Store file bytes |
|---|---|---|---|
| Gate on (`raw`, older store) | 246,738 | 246,737 | 2,023,555,656 |
| Gate off (`raw-gate-off`, older store) | 246,738 | 246,737 | 2,023,555,656 |
| Gate on (`raw`, newer store) | 246,738 | 246,737 | 2,023,555,656 |
<!-- results:end -->

#### Recall deadline of the QA runs

The `raw` run used two recall deadlines. Its first invocation ran the first 343 recalls with the
shipped deadline of 6 seconds and no deadline variable. On the loaded host the gate then missed the
deadline, and the runner refused a question and stopped. Every later invocation ran the last 157
recalls with a deadline of 60 seconds.

The value 60,000 in `addendum.json` names the longer deadline of the later recalls. An addendum holds
one value only. No committed file records the deadline of each invocation. The reason in
`addendum.json` is "A longer deadline for a loaded host."

The twin ran its whole run with a deadline of 60 seconds. The deadline has no effect on the twin,
because its gate is off. The source run of the twin started before the deadline was recorded, so
neither manifest holds the block `recall_deadline`. A twin of a source with no recorded deadline is
accepted by the runner.

The runner refused 18 recalls of the `raw` run because the gate missed its deadline. Each refused
question was asked again. The committed rows hold no fallback row. A loaded host can change what the
gate delivers with no deadline miss.

The next table shows the deadline and the load of the host from `metrics.json`. For the `raw` run,
the column Recall deadline ms shows the deadline of the last 157 recalls only.

<!-- results:begin history benchmark=longmemeval table=qa-host -->
| Run | Quiet host | Other runners | CPU count | Load 1 min at ingest start | Load 1 min at recall start | Load 1 min at recall end | Recall deadline ms | Deadline source |
|---|---|---|---|---|---|---|---|---|
| Gate on (`raw`, older store) | False | 2 | 11 | 4.00 | 38.67 | 10.02 | 60,000 | addendum |
| Gate off (`raw-gate-off`, older store) | False | 0 | 11 | 24.23 | 23.33 | 30.34 | 60,000 | addendum |
| Gate on (`raw`, newer store) | False | 2 | 11 | 5.00 | 5.01 | 2.88 | 60,000 | manifest |
<!-- results:end -->

The deadline changes how long the gate may score. It is a measured fact that a loaded host can
change what the gate delivers.

Two independent ingests of the same corpus delivered the same memory set in 485 of 500 questions.
One ingest ran under low load with the shipped deadline. The other ran under heavy load. It used the
shipped deadline for the first 343 recalls and 60 seconds for the last 157 recalls.

In 15 questions the set differed. This happened in 4 of the first 343 questions under the shipped
deadline. It happened in 11 of the last 157 questions under the longer deadline. In most of the late
cases the loaded run kept one row fewer.

The source was a set comparison of `recall.jsonl` of the two run directories. The first attempt used
the same corpus and is not part of the results. Results under load can differ by a few rows for each
question. These figures come from run directories that are not in this repository. They cannot be
recomputed from the committed files.

The newer `raw` run and the two product runs have the block `recall_deadline` in their manifests,
with 60,000 ms. They have no `addendum.json`.

### The earlier closed-harness record, which cannot be reproduced here

An earlier evaluation that is not part of this repository reported these figures. This folder cannot
reproduce them. Do not read them as the same measurement as a new run.

- Question answering: 79.8 percent (375 of 470 answerable questions).
- Retrieval, on the 470 non-abstention questions: Recall_any@5 97.87, NDCG@10 93.08, MRR 95.02 and
  Recall_all@5 89.36.

The granularity and the `k` of the retrieval figures are not stated.

The two QA runs above cover 500 questions: 470 answerable questions and 30 abstention questions.
Their 470-question view scores 71.06 percent for `raw` and 86.60 percent for `raw-gate-off`. The
closed-harness record is another measurement. The harness, the settings and the tree differ. This
folder does not compare the figures.

The run `20261128-e165596-raw-product-gate-off` scores 79.80 percent on 500 questions. The figure of
the closed harness has 470 answerable questions as its denominator. The two figures are not the same
measurement.

The two retrieval runs above cover the same 470 answerable questions, at session level, with the
settings and the tree of this repository. The closed-harness figures come from another harness,
other settings and another tree. The two sets are different measurements.

### An earlier run of the raw arm, as a labelled historical run

An older run of the raw arm scored 375 of 500 questions (75.00 percent). It used tree `983d7cc`,
reader prompt version 2, recall depth 10 and no gate. The tree is not the release tree, so the run is
history and not evidence for the current code. Its export comes in a later change.

### What the gate does on this benchmark

This section describes the diagnostic arms of the QA runs. In these arms the reader reads every
delivered row. The gate-off arm gives the reader about 50,000 prompt tokens for each question. The
gate-on arm gives about 4,500. The scores in the section Diagnostic arms belong to these arms. The
product-render arms are in the section QA results with the product render.

The gate is for the memories of coding sessions. LoCoMo and LongMemEval measure something
else: questions about long chat histories. So the tables show what the gate does on this benchmark.
They do not show what it does in an install.

The gate reads the age of each memory from the clock. `memory_remember` has no argument for a
timestamp, so each row gets the time of its write. The benchmark writes all rows of one case in one
ingest. The last table of this section shows the mean ingest time of one case. The longest case is
not recorded.

The gate here sees almost no differences in age between the rows of a case. An install
can have rows that differ in age by hours and days. So the gate here does not see what the gate of an
install sees.

The tables use the committed rows of the QA runs `raw` and `raw-gate-off`. The last table also uses
the two retrieval runs. The files do not hold some data. They hold no pool row ids, no kept row ids,
no selection reason of each row and no gold session ids. So no table can recompute those.

The gold counts come from the fields `gold_total` and `gold_kept` of the rows. The 30
abstention questions have no gold session.

The first table shows the checks on the rows. The gate-off arm delivered as many rows as the gate-on
pool holds, in every question. Every row that the gate-on arm delivered is among the rows that the
gate-off arm delivered. The pool ids are not committed, so the table cannot show that the two sets
are the same set. The gold table uses the gate-off delivered rows as the pool.

<!-- results:begin history benchmark=longmemeval table=gate-checks -->
| Check on the committed rows | Questions where it holds | Questions |
|---|---|---|
| The gate-off delivered count equals the gate-on pool | 500 | 500 |
| Every gate-on delivered row id is among the gate-off delivered row ids | 500 | 500 |
| The gate-off row records no pool and no kept count | 500 | 500 |
| The gate-on delivered count is at most the kept count | 500 | 500 |
| Both runs hold the same gold session count | 500 | 500 |
<!-- results:end -->

The next table shows how many rows the gate-on arm had at each step. The pool is the set of rows
that the gate scored. The kept rows are the rows that the gate kept. The delivered rows are the
rows that the reader received. Each cell shows the mean, the median and the 95th percentile. The
percentile is the nearest rank.

<!-- results:begin history benchmark=longmemeval table=gate-size -->
| Category | Questions | Pool rows | Kept rows | Delivered rows |
|---|---|---|---|---|
| All questions | 500 | 151.3 / 150 / 155 | 11.8 / 9 / 30 | 10.6 / 9 / 23 |
| single-session-user | 64 | 151.3 / 150 / 155 | 6.7 / 5 / 23 | 6.0 / 5 / 17 |
| single-session-assistant | 56 | 150.5 / 150 / 153 | 11.9 / 10 / 29 | 11.5 / 10 / 27 |
| single-session-preference | 30 | 151.4 / 150 / 155 | 16.6 / 14 / 37 | 14.1 / 14 / 25 |
| multi-session | 121 | 151.5 / 150 / 157 | 14.1 / 13 / 32 | 12.2 / 12 / 23 |
| knowledge-update | 72 | 151.3 / 150 / 155 | 14.0 / 12 / 32 | 12.8 / 12 / 25 |
| temporal-reasoning | 127 | 151.3 / 150 / 156 | 10.6 / 9 / 29 | 9.7 / 9 / 21 |
| abstention | 30 | 151.4 / 151 / 155 | 7.8 / 6 / 23 | 7.6 / 6 / 22 |
<!-- results:end -->

The next table shows the reader prompt of both arms. The reader characters are the characters of
the memory lines in the reader prompt. The reader prompt tokens are the prompt tokens that the reader
endpoint counted.

<!-- results:begin history benchmark=longmemeval table=gate-reader -->
| Category | Questions | Gate on: reader characters, mean | Gate on: reader prompt tokens, mean | Gate off: reader characters, mean | Gate off: reader prompt tokens, mean | Prompt tokens, gate off / gate on |
|---|---|---|---|---|---|---|
| All questions | 500 | 11,604.7 | 4,548.4 | 142,961.3 | 50,091.1 | 11.0 |
| single-session-user | 64 | 6,999.2 | 2,932.9 | 145,123.2 | 51,019.6 | 17.4 |
| single-session-assistant | 56 | 9,359.8 | 3,833.4 | 120,766.0 | 42,564.2 | 11.1 |
| single-session-preference | 30 | 15,302.6 | 6,104.0 | 150,212.5 | 53,254.7 | 8.7 |
| multi-session | 121 | 13,627.7 | 5,232.2 | 151,562.7 | 52,792.4 | 10.1 |
| knowledge-update | 72 | 13,897.5 | 5,342.7 | 148,156.0 | 51,946.4 | 9.7 |
| temporal-reasoning | 127 | 11,652.3 | 4,508.7 | 137,815.2 | 48,178.2 | 10.7 |
| abstention | 30 | 8,058.5 | 3,277.7 | 147,154.3 | 51,746.2 | 15.8 |
<!-- results:end -->

The next table shows how often the gate kept no row and how often it kept fewer than 5 rows. The
last column counts the questions where the gate kept more rows than the reader received.

<!-- results:begin history benchmark=longmemeval table=gate-small -->
| Category | Questions | Kept 0 rows | Kept fewer than 5 rows | Kept above delivered |
|---|---|---|---|---|
| All questions | 500 | 21 (4.2%) | 113 (22.6%) | 68 |
| single-session-user | 64 | 5 (7.8%) | 30 (46.9%) | 5 |
| single-session-assistant | 56 | 0 (0.0%) | 10 (17.9%) | 3 |
| single-session-preference | 30 | 1 (3.3%) | 6 (20.0%) | 8 |
| multi-session | 121 | 3 (2.5%) | 22 (18.2%) | 26 |
| knowledge-update | 72 | 0 (0.0%) | 4 (5.6%) | 7 |
| temporal-reasoning | 127 | 9 (7.1%) | 29 (22.8%) | 18 |
| abstention | 30 | 3 (10.0%) | 12 (40.0%) | 1 |
<!-- results:end -->

In these questions the block of the recall tool reached its budget of 24,000 characters. The block
has 25,421 to 25,440 characters (`formatted_chars`) in all 68 questions. The gate-off arm is not cut
by it. The gold table below counts 72 questions that lost a gold session. 4 of them are in this
group, so their loss may come from the cut after the gate.

The next table counts the gold sessions of the 470 answerable questions. A gold session is lost
when the gate-off arm delivered it and the gate-on arm did not.

<!-- results:begin history benchmark=longmemeval table=gate-gold -->
| Category | Questions | Gold sessions | Gold sessions in the pool (gate-off delivered rows) | Gold sessions in the gate-on delivered rows | Questions that lost a gold session | Gold sessions lost | Questions with more gold under the gate |
|---|---|---|---|---|---|---|---|
| All questions | 470 | 890 | 888 | 786 | 72 | 102 | 0 |
| single-session-user | 64 | 64 | 64 | 59 | 5 | 5 | 0 |
| single-session-assistant | 56 | 56 | 56 | 56 | 0 | 0 | 0 |
| single-session-preference | 30 | 30 | 30 | 28 | 2 | 2 | 0 |
| multi-session | 121 | 316 | 315 | 277 | 24 | 38 | 0 |
| knowledge-update | 72 | 144 | 144 | 139 | 5 | 5 | 0 |
| temporal-reasoning | 127 | 280 | 279 | 227 | 36 | 52 | 0 |
<!-- results:end -->

The next table splits the 500 questions by the result of both arms. A question counts as gained when
only the gate-off arm is correct. It counts as lost when only the gate-on arm is correct. The paired test of
these counts is in the section Diagnostic arms.

<!-- results:begin history benchmark=longmemeval table=gate-paired -->
| Category | Questions | Gained (gate off right, gate on wrong) | Lost (gate on right, gate off wrong) | Both right | Both wrong | Gained minus lost |
|---|---|---|---|---|---|---|
| All questions | 500 | 87 | 14 | 346 | 53 | +73 |
| single-session-user | 64 | 6 | 1 | 55 | 2 | +5 |
| single-session-assistant | 56 | 1 | 0 | 55 | 0 | +1 |
| single-session-preference | 30 | 6 | 4 | 12 | 8 | +2 |
| multi-session | 121 | 33 | 3 | 68 | 17 | +30 |
| knowledge-update | 72 | 5 | 4 | 46 | 17 | +1 |
| temporal-reasoning | 127 | 35 | 1 | 85 | 6 | +34 |
| abstention | 30 | 1 | 1 | 25 | 3 | +0 |
<!-- results:end -->

The next two tables show the gate-on rows of the gained questions and of the lost questions. A
question can be in more than one column. The column None of the four counts the questions that are
in no other column.

<!-- results:begin history benchmark=longmemeval table=gate-gained -->
| Category | Questions (gained) | Kept 0 rows | Kept fewer than 5 rows | A gold session absent from the delivered rows | A gold session lost between the arms | None of the four |
|---|---|---|---|---|---|---|
| All questions | 87 | 15 | 47 | 53 | 53 | 26 |
| single-session-user | 6 | 5 | 6 | 5 | 5 | 0 |
| single-session-assistant | 1 | 0 | 0 | 0 | 0 | 1 |
| single-session-preference | 6 | 0 | 3 | 1 | 1 | 3 |
| multi-session | 33 | 2 | 16 | 17 | 17 | 13 |
| knowledge-update | 5 | 0 | 2 | 2 | 2 | 3 |
| temporal-reasoning | 35 | 8 | 20 | 28 | 28 | 5 |
| abstention | 1 | 0 | 0 | 0 | 0 | 1 |
<!-- results:end -->

<!-- results:begin history benchmark=longmemeval table=gate-lost -->
| Category | Questions (lost) | Kept 0 rows | Kept fewer than 5 rows | A gold session absent from the delivered rows | A gold session lost between the arms | None of the four |
|---|---|---|---|---|---|---|
| All questions | 14 | 0 | 1 | 0 | 0 | 13 |
| single-session-user | 1 | 0 | 0 | 0 | 0 | 1 |
| single-session-preference | 4 | 0 | 0 | 0 | 0 | 4 |
| multi-session | 3 | 0 | 0 | 0 | 0 | 3 |
| knowledge-update | 4 | 0 | 0 | 0 | 0 | 4 |
| temporal-reasoning | 1 | 0 | 0 | 0 | 0 | 1 |
| abstention | 1 | 0 | 1 | 0 | 0 | 0 |
<!-- results:end -->

The next table groups the questions by the kept rows of the gate-on arm. It shows the accuracy of
both arms on the same questions.

<!-- results:begin history benchmark=longmemeval table=gate-bucket -->
| Kept rows of the gate-on run | Questions | Gate on correct | Gate off correct, same questions | Gained | Lost |
|---|---|---|---|---|---|
| 0 | 21 | 14.29% (3) | 85.71% (18) | 15 | 0 |
| 1 to 4 | 92 | 59.78% (55) | 93.48% (86) | 32 | 1 |
| 5 to 9 | 138 | 76.81% (106) | 86.23% (119) | 17 | 4 |
| 10 or more | 249 | 78.71% (196) | 84.34% (210) | 23 | 9 |
<!-- results:end -->

The tables show what the rows hold. They do not show why the arms differ. They make no claim about
the gate in an install, and they change no default.

The retrieval arm gives hit flags only. The table of Recall_any@5 in the section Retrieval results
shows them. The gold session ids of the dataset are not committed. So no table here counts the gold
sessions of the retrieval arm.

The last table shows the ingest time. It counts the cases that the run ingested: the scored rows and
the abstention rows. The time is the wall time of the ingest stage.

<!-- results:begin history benchmark=longmemeval table=gate-ingest -->
| Run | Cases | Ingest wall time, s | Ingest wall time for one case, mean, s |
|---|---|---|---|
| Gate on (`retrieval-gate-on`) | 500 | 9,151.0 | 18.3 |
| Gate off (`retrieval-gate-off`) | 500 | 11,311.7 | 22.6 |
| Gate on (`raw`) | 500 | 12,258.5 | 24.5 |
<!-- results:end -->


## Recall deadline

The shipped recall deadline is 6 seconds. The setting is `MEMORY_RECALL_DEADLINE_MS`. The deadline
sets how long the gate may score. The gate also stops after 0.75 seconds at any deadline. A longer
deadline cannot remove a fallback that comes from this fixed cap.

When the gate does not finish in time, the recall falls back to the control ranking. The question answering arms refuse such a question. The retrieval arm keeps the fallback result.

The gate reads the age of each memory from the clock. A loaded host can change that age. So two
runs can differ with no deadline miss. On a loaded machine the gate can also miss the deadline. A
run can then use a longer deadline, for example 60 seconds. This changes no product default.

Each new result states its deadline in two places. The manifest holds `recall_deadline` with the
effective and the shipped deadline in milliseconds. `metrics.json` holds
`reproducibility.recallDeadlineMs`, `reproducibility.recallDeadlineIsDefault` and
`reproducibility.recallDeadlineSource`. A gate-off run records a deadline too. The deadline has
no effect on it.

A result from before this field has `null` with the reason "not recorded: the run predates this
field". The addendum states a fact that the runner did not record. Run this command for the run
directory before the export:

```bash
python benchmarks/_shared/add_run_addendum.py --run-dir RUN_DIR \
  --recallDeadlineMs 60000 --recallDeadlineDefaultMs 6000 --reason "A longer deadline for a loaded host."
```

The reason is one of these sentences. The script and the check refuse any other text.

- A longer deadline for a loaded host.
- The deadline is the shipped default.
- The run started before the deadline was recorded.
- The operator set the deadline.

The export copies `addendum.json` into the result. `recallDeadlineSource` is then `addendum`. The
addendum states the deadline of the run. It never edits a recorded setting. The check refuses an
addendum that contradicts the manifest.

## Cost and time

The retrieval presets cost nothing. The other costs are estimates. They assume a reader and a judge at 0.10 USD for a million input
tokens and 0.50 USD for a million output tokens. The `--estimate`
output of the runner gives a wider range. The run prints its own estimate before it asks.

| Preset | Questions | Sessions | Estimate (USD) | Time |
|---|---|---|---|---|
| `retrieval-gate-on`, `retrieval-gate-off` | 500 | 23,867 | 0 | about 2.5 hours each |
| `raw` | 500 | 23,867 | 0.5 to 0.9 | 2.5 to 4.5 hours |
| `raw-gate-off` | 500 | the corpus of `raw` | 0.5 to 0.9 | 0.5 to 1 hour |
| `llm` (10 a bucket) | 70 | 3,329 | 6.5 to 16.5, not measured | 18 to 33 hours |
| `llm-large` (up to 70 a bucket) | 390 | not measured | about 31, from the planning figure of 0.08 USD for each question, plus about 0.001 USD for the reader and the judge | about 78 hours of ingest in one process, divided by the number of shards |

The committed `llm` run has no recorded write-path cost, because its ingest did not complete in one run. Its ingest stage took 50,103 seconds, about 13.9 hours. A session has about twice the text of
a LoCoMo session, so the estimate is wide. Use `--max-total-tokens` to bound the reader and the judge
tokens of a run. The `raw-gate-off` run needs about 5 GB of free disk space for the copy of the store. The QA results
tables hold the measured cost of each committed run.

## Shards: a large `llm` run in about a day

The `llm` preset is the 70-question subset, 10 questions for each type. Use the `llm-large` preset for a
larger run. It is a stratified sample of 390 of the 500 questions. The planning figure for the summarizer calls
is 0.08 USD for each question, as in the section "Spend limits". The reader and the judge add about 0.001 USD for
each question, from the committed `llm` run. So the run costs about 31 USD. That figure is a plan and not a
measurement. The estimate of the run is the one that counts.

The `llm` preset ingests one question at a time. The committed 70-question run took 50,103 seconds
to ingest, about 12 minutes for each question. So 500 questions take about 100 hours in one process.
A shard run splits the questions over N worker processes that run at the same time. Each worker has
its own store. The benchmark settings do not change. The joined run has the summary of one process.

- **When.** Shard the `llm-large` preset when one process would take days. A `raw` run needs no shard.
- **Memory.** A worker holds about 3 GB of resident memory. `peakRssBytes` in `stages.json` shows
  the number of your run. A machine with 36 GB takes 6 to 8 workers. Do not start more workers than
  the machine has memory and cores for. A swapping worker is slower than no worker.
- **Cost.** The total number of tokens and the total cost equal those of one process, plus the
  repeated work that a restart causes (see "Spend limits").
- **Time.** The elapsed time is about the time of the longest shard. That is about 100 hours divided
  by N, plus the read and judge stages. `ingestWallSeconds` in `metrics.json` stays the sum of the
  shards. The elapsed time of each stage is `elapsedWallSeconds` in `stages.json`.
- **Where sharding shows.** The `shards` key in `manifest.json` is the one place in the exported
  result that names the shards. `metrics.json` has no key for it, except `reproducibility.missingShards` of
  a partial run (see "A partial run").
- **The host.** While the shards overlap, `metrics.json` reports `quietHost: false`, because more
  than one runner is on the host. Treat such a run as a quality run. Do not use it for latency.

### Spend limits

A shard run spends real money, and three facts make the spend harder to bound than for one process.

- `--max-total-tokens` counts the reader tokens, the judge tokens and the tokens of empty replies.
  It does **not** count the summarizer calls of the ingest. In `llm` mode those calls can cost more
  than the reader and the judge together.
- `--max-total-tokens`, `--rpm` and `--concurrency` apply to each shard. N shards allow N times the
  tokens and N times the request rate. Check the rate limit of your endpoint against N workers.
- A restart repeats the case that was in flight when the shard stopped. It pays for that case again.
  Each start of a shard can repeat one case, so the worst case is `--tries` times N repeated cases.
  With 6 shards and 6 tries that is 36 cases. That is at most about 9 percent of the 390 questions of `llm-large`.

The launcher states these facts at the start. It also refuses to start a paid run without
`--cost-ceiling-usd X`. A watcher process reads the rows of every shard directory each
`--watch-interval` seconds (default 60). It prices the reader rows, the judge rows, the summarizer
calls and the empty replies with the prices of the config. The config must hold `price_in` and
`price_out` for the reader and the judge. The summarizer uses the reader price. The watcher prices
the empty replies (`errors.jsonl`) and `metrics.json` does not. So the total of the watcher can be
higher than the cost in `metrics.json`.

The watcher writes `shard-logs/watch.heartbeat` each time it looks. Before each start of a shard,
the supervisor reads the age of that file. When the watcher is gone, or the file is older than
three looks and 30 s, the supervisor writes `shard-logs/STOP` and does not start the shard. A paid
run never starts or restarts a shard without a live watcher. The guard does not stop a shard that
already runs. After a long sleep of the computer the heartbeat is stale: remove `shard-logs/STOP`
and run the start command again. A smoke run needs no watcher.

When the sum passes X, the watcher writes `shard-logs/STOP` first. No supervisor restarts a shard
after that. Then the watcher stops every shard chain and writes a line to `shard-logs/watch.log`.
Calls in flight still finish and cost their tokens. So the real total can pass X by a few calls
for each shard.

The watcher is a safety net, not a hard limit. It sees a reader or judge call when its row is on
disk. It sees the summarizer calls of a case only after the whole case is ingested, because the
runner writes those rows at the end of the case. So the watcher reads the summarizer spend in
steps of one case. At the moment the sum passes X, up to one whole case for each shard is unseen.
A case that a restart repeats is never counted, because its first attempt wrote no rows.

The bounds below use a mean cost of about 0.08 USD for the summarizer calls of one case. That is a
planning figure. It is not a measured number, so replace it with the figure of your own run.

- For 6 shards, up to 6 cases are unseen: about 0.5 USD at the mean, and about 1.5 USD if a case
  costs three times the mean.
- The restarts add to that. In the worst case every start of every shard is killed in the middle
  of a case. With `--tries 6` and 6 shards that is 36 repeated cases, about 2.9 USD unseen at the
  mean. Calls in flight also finish after the watcher stops the shards.

**Set a spend limit on the key at your provider too.** That is the only hard limit.

### A partial run

Sometimes one shard cannot finish. A session of its questions may fail every start, for example.
The other shards are finished and paid for. Do not throw them away. Join them as a partial run:

```sh
python -m memtrunk_benchmarks.merge_shards --out RUN --dataset FILE \
    --without-shards 4 --shards DIR1 DIR2 DIR3 DIR5 DIR6
```

`run.sh --merge-shards 6 --without-shards 4` does the same for the shards of one commit.
`run_sharded.sh --merge --shards 6 --without-shards 4` does not wait for the named shard, and it
exports the run.

The merge never goes silent about a missing shard. It refuses in these cases:

- A missing shard is not named.
- A named shard is finished.
- A named shard is not a shard of the run.

The merge looks for a finished named shard in two places. It checks a directory that you give. It
also checks the directory that has the launch name of the named shard and lies next to the given
directories. `run.sh` passes the directory of a named shard when it exists. A named shard with
no directory at all cannot be checked, and the merge accepts it as missing. A given directory of
an unfinished named shard is left out. The shards that are present must share one tree and one
environment, as for a whole merge. The tree that runs the merge does not matter.

- **What the run holds.** Shard I of N owns the plan positions with `position % N == I - 1`. The
  partial run holds the questions of the present shards, in plan order. The questions of a
  missing shard are the plan positions that its index owns. The run is a sample that the shard
  rule makes. It is not the whole preset, and the missing questions do not follow the buckets.
  So its score does not compare with a whole run.
- **The record.** `manifest.json` holds `shards` (the count of the run), `shard_run_ids` (the
  present shards), `missing_shards`, `planned_questions` and `missing_questions`. `metrics.json`
  holds `reproducibility.missingShards`. The subset has the label `partial: 5 of 6 shards, 325 of
  390 questions`. The label shows in four places. These are the Subset column of the index, the
  Questions cell of the modes table, the header of `RESULTS.md` and the summary that `run.sh` prints.
- **The checks.** `verify_results.py` refuses a partial run without the label. It refuses a label
  without missing shards in the manifest. It refuses a key in `metrics.json` that the manifest
  does not give. It also checks the notice in `RESULTS.md`.
- **The headline.** A partial run never takes the place of the newest run in the modes table.
  Only a pin in `history.toml` shows it, and then the row carries the label.
- **A second merge.** `run.sh --merge-shards N` names a finished partial run. It refuses a request
  for other missing shards, or for a whole join, and it tells you to pass `--new`.

#### Export a partial run from a newer tree

`run.sh` exports a join with the environment of the tree that runs it. When a newer tree joins
shards of an older commit, the record must name the older tree. Use `export_merged.py`:

```sh
# 1. The record of the tree that ran the shards (a checkout of its commit).
git worktree add ../shard-tree COMMIT
python ../shard-tree/benchmarks/longmemeval/scripts/collect_env.py \
    --repo ../shard-tree --out env-COMMIT.json

# 2. The join, into a directory in the runs directory.
python -m memtrunk_benchmarks.merge_shards --dataset FILE --without-shards 4 \
    --out RUNS/DATE-COMMIT-llm-large-partial --shards DIR1 DIR2 DIR3 DIR5 DIR6

# 3. The export, the check, the row of the index and the refresh of the tables.
python benchmarks/longmemeval/scripts/export_merged.py RUNS/DATE-COMMIT-llm-large-partial \
    --results-dir benchmarks/longmemeval/results --env env-COMMIT.json \
    --preset llm-large --config llms.toml --dataset FILE
```

The script copies `run_env.json` of the first present shard into the merged run. It looks for that
shard next to the merged run. Pass `--shard-dir DIR` when the shards lie elsewhere. The config
gives the prices and the hosts. The script stops when `verify_results.py` finds a problem in the
result.

### Commands

Start six shards with the options of a normal run. The run is paid, so read the estimate first.
`run.sh --config ... --preset llm-large` prints it and asks, and you answer `n`. The estimate of one
process is the estimate of the total. The launcher needs `--yes` and `--cost-ceiling-usd` to start:

```sh
bash benchmarks/longmemeval/run_sharded.sh --config benchmarks/longmemeval/config/llms.toml \
    --preset llm-large --runs-dir benchmarks/longmemeval/runs --shards 6 --yes \
    --cost-ceiling-usd 150 --max-total-tokens 20000000 --auto-merge
```

The two ceilings in the example are examples. Work out your own from the estimate and from the
price of your reader, judge and summarizer.

The script fetches the dataset once. Then it starts six detached supervisors and the watcher.
Each supervisor runs `run.sh --shard I/6 --yes` until the shard is finished. It starts the shard at
most `--tries` times (default 6) and waits `--pause` seconds between starts (default 60). A restart
resumes the shard, so no finished question is repeated. The logs are in `runs/shard-logs/`
(`shard-I.log`, `watch.log`, `merge.log`).

`--auto-merge` also starts the join and the export when the last shard ends. Without it, run
`run_sharded.sh --merge` with the same options. It waits for every shard. Then it runs
`run.sh --merge-shards 6`, which joins the shards, exports the run and verifies it. `--dry-run`
prints the commands and the spend limits and starts nothing.

- To stop the run, use `run_sharded.sh --stop --runs-dir runs`. It writes `shard-logs/STOP` first.
  Then it stops every shard chain. Do not stop a chain with `run.sh --stop RUN_ID` alone: the
  supervisor restarts the shard when no `STOP` file exists.
- To resume after a stop or a reboot, remove `shard-logs/STOP` and run the same start command
  again. A shard that is finished ends at once.
- A shard directory is named `<date>-<commit>-<preset>-shardIofN`. The joined run has the normal
  name. Its manifest holds `shards` and `shard_run_ids`. The `store/` folders stay in the shard
  directories. The shard directories are not exported, and `verify_results.py` refuses them.
- `--new` is not supported by the launcher. `run.sh --merge-shards N` refuses to join into a run
  that no merge made. Pass `--new` to `run.sh` to join into a new run.
- The tool that joins the shards is documented in
  [`memtrunk_benchmarks/README.md`](../../memtrunk_benchmarks/README.md#shards).

## Repeat runs

One run is one estimate. This section lists every committed run of eight presets. The preset
`raw-product-gate-on` has three runs. The preset `raw-product-gate-off` has three runs. The preset
`raw` has three runs. The preset `llm` has two runs.

The four packer presets have three runs each. The subsection Packer comparison shows them.

The last two rows of each table give the mean
and the range of the runs. The range runs from the lowest to the highest count of correct answers.
A run after the first run has its paired counts against the first run. The p value is the exact sign
test.

The spread of the runs shows the noise of one run. A difference inside that spread is not the
effect of a change. The mode table keeps the pinned run of each preset. The mean does not replace
that run.

The column Corpus names the store that a run read. The text `own ingest` means that the run made its
own store. The text `source shards` means that the run copied the stores of the shards of another
run. The field `from_run_shards` in its manifest lists them.

The product runs on the tree `e165596` read the store of the run
`20261128-e165596-raw`. The other product runs read the store of `20261125-8b11a44-raw`. So a run
on the tree `e165596` is a repeat with a new ingest. The run on the tree `4c2758d` is a repeat on
the old store.

The runs with an id that starts with `20261128` or `20261129` used a recall deadline of 60 seconds.
The manifest of each run records it. The shipped deadline is 6 seconds. This changes no product
default.

The six runs with an id that starts with `20261129` use the opt-in chat-history profile. They ran on the tree
`8f66d68` and read the store of the run `20261128-e165596-raw`. The host was not quiet in any of them.
One other runner was on the host. The six other runs use the default settings and the score packer, the shipped default before memtrunk-memory 0.28.0.

The
column Quiet host comes from `metrics.json`. Other jobs ran on the host during some runs. The column
Other runners counts them. A loaded host can change what the gate delivers.

### Product render, gate on, shipped default

<!-- results:begin history benchmark=longmemeval table=repeats-gate-on -->
| Run | Tree | Corpus | Quiet host | Other runners | Correct | Accuracy % | Gained / lost against the first run | p |
|---|---|---|---|---|---|---|---|---|
| `20261125-49e7431-raw-product-gate-on` | `49e7431` | `20261125-8b11a44-raw` | True | 0 | 369 of 500 | 73.80 |  |  |
| `20261125-4c2758d-raw-product-gate-on` | `4c2758d` | `20261125-8b11a44-raw` | False | 1 | 365 of 500 | 73.00 | 8 / 12 | 0.5 |
| `20261128-e165596-raw-product-gate-on` | `e165596` | `20261128-e165596-raw` | True | 0 | 365 of 500 | 73.00 | 8 / 12 | 0.5 |
| Mean of 3 runs |  |  |  |  | 366.3 | 73.27 |  |  |
| Range, minimum to maximum |  |  |  |  | 365 to 369 | 73.00 to 73.80 |  |  |
<!-- results:end -->

The three runs score 369, 365 and 365 of 500. The mean is 366.3 and the range is 365 to 369.
Neither later run differs from the first run at the 0.05 level.

### Product render, gate on, chat-history profile (opt-in)

<!-- results:begin history benchmark=longmemeval table=repeats-gate-on-chat -->
| Run | Tree | Corpus | Quiet host | Other runners | Correct | Accuracy % | Gained / lost against the first run | p |
|---|---|---|---|---|---|---|---|---|
| `20261129-8f66d68-raw-product-gate-on` | `8f66d68` | `20261128-e165596-raw` | False | 1 | 415 of 500 | 83.00 |  |  |
| `20261129-8f66d68-raw-product-gate-on-2` | `8f66d68` | `20261128-e165596-raw` | False | 1 | 411 of 500 | 82.20 | 10 / 14 | 0.54 |
| `20261129-8f66d68-raw-product-gate-on-3` | `8f66d68` | `20261128-e165596-raw` | False | 1 | 408 of 500 | 81.60 | 8 / 15 | 0.21 |
| Mean of 3 runs |  |  |  |  | 411.3 | 82.27 |  |  |
| Range, minimum to maximum |  |  |  |  | 408 to 415 | 81.60 to 83.00 |  |  |
<!-- results:end -->

The three runs score 415, 411 and 408 of 500. The mean is 411.3 and the range is 408 to 415.
Neither later run differs from the first run at the 0.05 level.

In run 3 of the gate on, one reader call returned no answer text once. The resume of the run did
the call again for that row.

### Product render, gate off, shipped default

<!-- results:begin history benchmark=longmemeval table=repeats-gate-off -->
| Run | Tree | Corpus | Quiet host | Other runners | Correct | Accuracy % | Gained / lost against the first run | p |
|---|---|---|---|---|---|---|---|---|
| `20261125-49e7431-raw-product-gate-off` | `49e7431` | `20261125-8b11a44-raw` | True | 0 | 404 of 500 | 80.80 |  |  |
| `20261128-e165596-raw-product-gate-off` | `e165596` | `20261128-e165596-raw` | True | 0 | 399 of 500 | 79.80 | 10 / 15 | 0.42 |
| `20261128-e165596-raw-product-gate-off-2` | `e165596` | `20261128-e165596-raw` | False | 6 | 405 of 500 | 81.00 | 15 / 14 | 1 |
| Mean of 3 runs |  |  |  |  | 402.7 | 80.53 |  |  |
| Range, minimum to maximum |  |  |  |  | 399 to 405 | 79.80 to 81.00 |  |  |
<!-- results:end -->

The three runs score 404, 399 and 405 of 500. The mean is 402.7 and the range is 399 to 405. Neither
later run differs from the first run at the 0.05 level. The two later runs read one new store. The
first two runs had a quiet host. The third run had 6 other runners on the host.

### Product render, gate off, chat-history profile (opt-in)

<!-- results:begin history benchmark=longmemeval table=repeats-gate-off-chat -->
| Run | Tree | Corpus | Quiet host | Other runners | Correct | Accuracy % | Gained / lost against the first run | p |
|---|---|---|---|---|---|---|---|---|
| `20261129-8f66d68-raw-product-gate-off` | `8f66d68` | `20261128-e165596-raw` | False | 1 | 426 of 500 | 85.20 |  |  |
| `20261129-8f66d68-raw-product-gate-off-2` | `8f66d68` | `20261128-e165596-raw` | False | 1 | 428 of 500 | 85.60 | 14 / 12 | 0.85 |
| `20261129-8f66d68-raw-product-gate-off-3` | `8f66d68` | `20261128-e165596-raw` | False | 1 | 433 of 500 | 86.60 | 20 / 13 | 0.3 |
| Mean of 3 runs |  |  |  |  | 429.0 | 85.80 |  |  |
| Range, minimum to maximum |  |  |  |  | 426 to 433 | 85.20 to 86.60 |  |  |
<!-- results:end -->

The three runs score 426, 428 and 433 of 500. The mean is 429.0 and the range is 426 to 433.
Neither later run differs from the first run at the 0.05 level.

### Diagnostic render, `raw`

<!-- results:begin history benchmark=longmemeval table=repeats-raw -->
| Run | Tree | Corpus | Quiet host | Other runners | Correct | Accuracy % | Gained / lost against the first run | p |
|---|---|---|---|---|---|---|---|---|
| `20261124-a986e17-raw` | `a269a89` | own ingest | False | 2 | 360 of 500 | 72.00 |  |  |
| `20261125-8b11a44-raw` | `8b11a44` | own ingest | False | 2 | 357 of 500 | 71.40 | 13 / 16 | 0.71 |
| `20261128-e165596-raw` | `e165596` | own ingest | False | 7 | 346 of 500 | 69.20 | 6 / 20 | 0.0094 |
| Mean of 3 runs |  |  |  |  | 354.3 | 70.87 |  |  |
| Range, minimum to maximum |  |  |  |  | 346 to 360 | 69.20 to 72.00 |  |  |
<!-- results:end -->

The three runs score 360, 357 and 346 of 500. The mean is 354.3 and the range is 346 to 360. The
three runs ran on three trees.

The newest run is on the tree `e165596`. It differs from the first
run at the 0.05 level, with 6 questions gained and 20 lost. The host was not quiet in any of the
three runs. The committed files do not show the cause of the lower score. This README names no
cause.

### The `llm` subset

<!-- results:begin history benchmark=longmemeval table=repeats-llm -->
| Run | Tree | Corpus | Quiet host | Other runners | Correct | Accuracy % | Gained / lost against the first run | p |
|---|---|---|---|---|---|---|---|---|
| `20261125-4c2758d-llm` | `4c2758d` | own ingest | False | 1 | 56 of 70 | 80.00 |  |  |
| `20261128-5ef45f9-llm` | `5ef45f9` | own ingest | False | 7 | 59 of 70 | 84.29 | 5 / 2 | 0.45 |
| Mean of 2 runs |  |  |  |  | 57.5 | 82.14 |  |  |
| Range, minimum to maximum |  |  |  |  | 56 to 59 | 80.00 to 84.29 |  |  |
<!-- results:end -->

The two runs score 56 and 59 of 70. The mean is 57.5 and the range is 56 to 59. Both runs answer
the same 70 question ids. The second run has 5 questions gained and 2 lost against the first run.
A subset of 70 questions cannot show a small difference.

The first run was serial. The second run, `20261128-5ef45f9-llm`, used 6 worker processes on one
host and merged 6 shards. The two manifests differ in the shards, the endpoint fingerprint, the
token ceiling, the times and the tool versions.

The serial run took 14 hours 50 minutes from start
to finish. The sharded run took 2 hours 8 minutes. The shard ingests took 43,259 seconds of work in
sum. The serial ingest took 50,103 seconds.

The sharded run records its write-path cost. It made 3,415 write-path calls. They cost 5.50 USD.
The run cost 5.57 USD in total, at 0.10 and 0.50 USD per million tokens. The serial run records no
write-path cost, because its ingest did not complete in one run.

### Packer comparison: score order and density order

The memory package 0.28.0 has two packers for the block that the reader gets. The score packer takes the rows in gate order, best probability first, and the block lists them by time. The density packer takes the rows with the most probability for each character first, and the block lists them in that density order. Both fill the same character budget.

This section compares them on all 500 questions in two corpora. Each packer has three runs on each corpus. The two packers of one corpus read the same store and answer the same questions. The settings in the two manifests differ in the packer mode only.

The raw runs use the chat-history settings. The consolidated runs use the default settings, which have none of the four chat-history settings.

We added three analyses after we saw the counts. The first is the sign test on the number of correct runs of each question. The second is the split by row set of the consolidated corpus. The third counts questions that are correct in all three runs of one packer and wrong in all three runs of the other. They are not planned tests.

#### Raw corpus

The raw runs use the mode `raw` with the gate on, the product render and the opt-in chat-history settings. They ran on the tree `50f156b` with memtrunk-memory 0.28.0. The reader and the judge are `claude-haiku-5-5`.

The manifests record a keep floor of 30 rows, a row limit of 500 characters, an excerpt and 3 exempt rows. The presets `raw-product-gate-on-score` and `raw-product-gate-on-density` do not set these four options. The runs passed them as options of `qa_bench`. To repeat a raw run, start the preset with `--keep-floor 30 --max-row-chars 500 --row-excerpt --row-exempt-rows 3`.

The density runs match the preset `raw-product-gate-on-chat`. No preset has the chat-history settings with the score packer. The manifests name the store as the run `master`, and this folder does not hold that run. The host was not quiet in 11 of the 12 runs of this section. Only the first density run of the raw corpus ran on a quiet host.

<!-- results:begin history benchmark=longmemeval table=packer-raw-repeats-score -->
| Run | Tree | Corpus | Quiet host | Other runners | Correct | Accuracy % | Gained / lost against the first run | p |
|---|---|---|---|---|---|---|---|---|
| `20261208-50f156b-raw-product-gate-on-score` | `50f156b` | `master` | False | 0 | 406 of 500 | 81.20 |  |  |
| `20261208-50f156b-raw-product-gate-on-score-2` | `50f156b` | `master` | False | 2 | 413 of 500 | 82.60 | 16 / 9 | 0.23 |
| `20261208-50f156b-raw-product-gate-on-score-3` | `50f156b` | `master` | False | 0 | 406 of 500 | 81.20 | 16 / 16 | 1 |
| Mean of 3 runs |  |  |  |  | 408.3 | 81.67 |  |  |
| Range, minimum to maximum |  |  |  |  | 406 to 413 | 81.20 to 82.60 |  |  |
<!-- results:end -->

<!-- results:begin history benchmark=longmemeval table=packer-raw-repeats-density -->
| Run | Tree | Corpus | Quiet host | Other runners | Correct | Accuracy % | Gained / lost against the first run | p |
|---|---|---|---|---|---|---|---|---|
| `20261208-50f156b-raw-product-gate-on-density` | `50f156b` | `master` | True | 0 | 406 of 500 | 81.20 |  |  |
| `20261208-50f156b-raw-product-gate-on-density-2` | `50f156b` | `master` | False | 2 | 407 of 500 | 81.40 | 13 / 12 | 1 |
| `20261208-50f156b-raw-product-gate-on-density-3` | `50f156b` | `master` | False | 0 | 406 of 500 | 81.20 | 13 / 13 | 1 |
| Mean of 3 runs |  |  |  |  | 406.3 | 81.27 |  |  |
| Range, minimum to maximum |  |  |  |  | 406 to 407 | 81.20 to 81.40 |  |  |
<!-- results:end -->

The score packer has 406, 413 and 406 of 500 correct. The mean is 408.3. The density packer has 406, 407 and 406 of 500 correct. The mean is 406.3.

The paired tables below put the score packer first. A question that only the density packer answers is a gain. In run 1 the counts are 17 gained and 17 lost. They are 17 and 23 in run 2, and 20 and 20 in run 3. The p values are 1, 0.43 and 1.

<!-- results:begin history benchmark=longmemeval table=packer-raw-paired-1 -->
| Question type (questions) | Score packer, run 1 % | Density packer, run 1 % | Difference, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|
| All questions (500) | 81.20 | 81.20 | +0.00 [-2.40, +2.40] | 17 / 17 | 1 |
| single-session-user (64) | 84.38 | 85.94 | +1.56 [-3.12, +7.81] | 2 / 1 | 1 |
| single-session-assistant (56) | 96.43 | 92.86 | -3.57 [-12.50, +3.57] | 2 / 4 | 0.69 |
| single-session-preference (30) | 36.67 | 56.67 | +20.00 [+3.33, +36.67] | 7 / 1 | 0.07 |
| multi-session (121) | 71.90 | 67.77 | -4.13 [-9.09, +0.83] | 2 / 7 | 0.18 |
| knowledge-update (72) | 94.44 | 95.83 | +1.39 [+0.00, +4.17] | 1 / 0 | 1 |
| temporal-reasoning (127) | 81.10 | 82.68 | +1.57 [-1.57, +4.72] | 3 / 1 | 0.62 |
| abstention (30) | 96.67 | 86.67 | -10.00 [-23.33, +0.00] | 0 / 3 | 0.25 |
<!-- results:end -->

<!-- results:begin history benchmark=longmemeval table=packer-raw-paired-2 -->
| Question type (questions) | Score packer, run 2 % | Density packer, run 2 % | Difference, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|
| All questions (500) | 82.60 | 81.40 | -1.20 [-3.80, +1.40] | 17 / 23 | 0.43 |
| single-session-user (64) | 85.94 | 89.06 | +3.12 [+0.00, +7.81] | 2 / 0 | 0.5 |
| single-session-assistant (56) | 96.43 | 89.29 | -7.14 [-14.29, -1.79] | 0 / 4 | 0.12 |
| single-session-preference (30) | 50.00 | 60.00 | +10.00 [-10.00, +30.00] | 6 / 3 | 0.51 |
| multi-session (121) | 70.25 | 69.42 | -0.83 [-7.44, +5.79] | 7 / 8 | 1 |
| knowledge-update (72) | 94.44 | 95.83 | +1.39 [-2.78, +6.94] | 2 / 1 | 1 |
| temporal-reasoning (127) | 84.25 | 80.31 | -3.94 [-7.87, -0.79] | 0 / 5 | 0.062 |
| abstention (30) | 96.67 | 90.00 | -6.67 [-16.67, +0.00] | 0 / 2 | 0.5 |
<!-- results:end -->

<!-- results:begin history benchmark=longmemeval table=packer-raw-paired-3 -->
| Question type (questions) | Score packer, run 3 % | Density packer, run 3 % | Difference, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|
| All questions (500) | 81.20 | 81.20 | +0.00 [-2.40, +2.40] | 20 / 20 | 1 |
| single-session-user (64) | 85.94 | 89.06 | +3.12 [+0.00, +7.81] | 2 / 0 | 0.5 |
| single-session-assistant (56) | 96.43 | 92.86 | -3.57 [-10.71, +3.57] | 1 / 3 | 0.62 |
| single-session-preference (30) | 50.00 | 56.67 | +6.67 [-13.33, +26.67] | 6 / 4 | 0.75 |
| multi-session (121) | 70.25 | 66.94 | -3.31 [-9.09, +1.65] | 4 / 8 | 0.39 |
| knowledge-update (72) | 94.44 | 95.83 | +1.39 [-2.78, +5.56] | 2 / 1 | 1 |
| temporal-reasoning (127) | 78.74 | 80.31 | +1.57 [-2.36, +6.30] | 5 / 3 | 0.73 |
| abstention (30) | 96.67 | 93.33 | -3.33 [-10.00, +0.00] | 0 / 1 | 1 |
<!-- results:end -->

A question counts as correct in the majority when at least two of its three runs are correct. The majority has 407 correct for the score packer and 411 for the density packer. The density packer alone answers 18 questions and the score packer alone answers 14. The exact sign test gives p 0.60. The sign test on the number of correct runs of each question gives p 0.90. The data show no difference at the 0.05 level on this corpus. The test cannot show that the two packers are equal.

No question is correct in all three density runs and wrong in all three score runs. Six questions are correct in all three score runs and wrong in all three density runs. No question goes the other way. An exact sign test on these two counts gives p 0.031. We chose these counts after we saw the data, so we do not read p 0.031 as proof.

The packers deliver the same rows in 494, 486 and 493 of 500 questions. In 404 of the 473 questions of run 1 with the same non-empty rows, the two packers take the rows in a different order. In 301 of them the block also differs in length. The row cap exempts the first 3 turns (the manifests call them exempt rows) that the packer takes. The two packers take the rows in a different order, so the exempt rows can differ, and the block length with them.

The mean is 29.05 rows for the score packer and 29.04 rows for the density packer. The mean block is 15,272 characters for the score packer and 14,079 for the density packer. In 21 questions neither packer delivers a row.

The density packer has fewer correct answers in four categories. With the chat-history profile, the largest loss of the density packer is multi-session (82.3 of 121 correct against 85.7, mean of three runs). The other three are abstention (27.0 of 30 against 29.0), single-session-assistant (51.3 of 56 against 54.0) and temporal-reasoning (103.0 of 127 against 103.3). It has more in single-session-preference (17.3 of 30 against 13.7), single-session-user (56.3 of 64 against 54.7) and knowledge-update (69.0 of 72 against 68.0). Each number is the mean of three runs.

The tables give an uncorrected p for each of the eight scopes of each run. We did not correct for that. A direction in one category is not evidence.

#### Consolidated corpus

The consolidated runs use the mode `llm` on all 500 questions with the five write-path switches on, the gate on and the product render. They ran on the tree `f27d66f` with memtrunk 0.8.0 and memtrunk-memory 0.28.0. The first score run made the store. The other five runs read that store through the sharded runner with 10 shards. The row of the first score run has no write-path cost. The runs differ in the packer mode and in the calls of the reader and the judge.

<!-- results:begin history benchmark=longmemeval table=packer-llm-repeats-score -->
| Run | Tree | Corpus | Quiet host | Other runners | Correct | Accuracy % | Gained / lost against the first run | p |
|---|---|---|---|---|---|---|---|---|
| `20261209-f27d66f-llm-all-score` | `f27d66f` | own ingest | False | 9 | 401 of 500 | 80.20 |  |  |
| `20261210-f27d66f-llm-all-score-2` | `f27d66f` | source shards | False | 9 | 389 of 500 | 77.80 | 13 / 25 | 0.073 |
| `20261210-f27d66f-llm-all-score-3` | `f27d66f` | source shards | False | 9 | 388 of 500 | 77.60 | 10 / 23 | 0.035 |
| Mean of 3 runs |  |  |  |  | 392.7 | 78.53 |  |  |
| Range, minimum to maximum |  |  |  |  | 388 to 401 | 77.60 to 80.20 |  |  |
<!-- results:end -->

<!-- results:begin history benchmark=longmemeval table=packer-llm-repeats-density -->
| Run | Tree | Corpus | Quiet host | Other runners | Correct | Accuracy % | Gained / lost against the first run | p |
|---|---|---|---|---|---|---|---|---|
| `20261210-f27d66f-llm-all-density` | `f27d66f` | source shards | False | 9 | 402 of 500 | 80.40 |  |  |
| `20261210-f27d66f-llm-all-density-2` | `f27d66f` | source shards | False | 9 | 402 of 500 | 80.40 | 10 / 10 | 1 |
| `20261210-f27d66f-llm-all-density-3` | `f27d66f` | source shards | False | 9 | 402 of 500 | 80.40 | 14 / 14 | 1 |
| Mean of 3 runs |  |  |  |  | 402.0 | 80.40 |  |  |
| Range, minimum to maximum |  |  |  |  | 402 to 402 | 80.40 to 80.40 |  |  |
<!-- results:end -->

The score packer has 401, 389 and 388 of 500 correct. The mean is 392.7. The density packer has 402 of 500 correct in all three runs. The mean is 402.0. The difference of the means is 9.3 questions, or 1.9 points.

In run 1 the paired counts are 23 gained and 22 lost, with p 1. They are 26 and 13 in run 2, with p 0.053. They are 26 and 12 in run 3, with p 0.034.

<!-- results:begin history benchmark=longmemeval table=packer-llm-paired-1 -->
| Question type (questions) | Score packer, run 1 % | Density packer, run 1 % | Difference, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|
| All questions (500) | 80.20 | 80.40 | +0.20 [-2.40, +2.80] | 23 / 22 | 1 |
| single-session-user (64) | 92.19 | 92.19 | +0.00 [-6.25, +6.25] | 2 / 2 | 1 |
| single-session-assistant (56) | 96.43 | 94.64 | -1.79 [-5.36, +0.00] | 0 / 1 | 1 |
| single-session-preference (30) | 56.67 | 56.67 | +0.00 [-20.00, +20.00] | 5 / 5 | 1 |
| multi-session (121) | 62.81 | 65.29 | +2.48 [-4.13, +9.09] | 9 / 6 | 0.61 |
| knowledge-update (72) | 94.44 | 91.67 | -2.78 [-9.72, +4.17] | 2 / 4 | 0.69 |
| temporal-reasoning (127) | 77.95 | 78.74 | +0.79 [-3.15, +4.72] | 4 / 3 | 1 |
| abstention (30) | 93.33 | 93.33 | +0.00 [-10.00, +10.00] | 1 / 1 | 1 |
<!-- results:end -->

<!-- results:begin history benchmark=longmemeval table=packer-llm-paired-2 -->
| Question type (questions) | Score packer, run 2 % | Density packer, run 2 % | Difference, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|
| All questions (500) | 77.80 | 80.40 | +2.60 [+0.20, +5.00] | 26 / 13 | 0.053 |
| single-session-user (64) | 90.62 | 92.19 | +1.56 [-3.12, +7.81] | 2 / 1 | 1 |
| single-session-assistant (56) | 96.43 | 96.43 | +0.00 [-5.36, +5.36] | 1 / 1 | 1 |
| single-session-preference (30) | 46.67 | 53.33 | +6.67 [-13.33, +26.67] | 6 / 4 | 0.75 |
| multi-session (121) | 61.16 | 65.29 | +4.13 [-0.83, +9.09] | 7 / 2 | 0.18 |
| knowledge-update (72) | 90.28 | 93.06 | +2.78 [-1.39, +8.33] | 3 / 1 | 0.62 |
| temporal-reasoning (127) | 75.59 | 77.95 | +2.36 [-2.36, +7.87] | 7 / 4 | 0.55 |
| abstention (30) | 93.33 | 93.33 | +0.00 [+0.00, +0.00] | 0 / 0 | 1 |
<!-- results:end -->

<!-- results:begin history benchmark=longmemeval table=packer-llm-paired-3 -->
| Question type (questions) | Score packer, run 3 % | Density packer, run 3 % | Difference, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|
| All questions (500) | 77.60 | 80.40 | +2.80 [+0.40, +5.20] | 26 / 12 | 0.034 |
| single-session-user (64) | 90.62 | 92.19 | +1.56 [-3.12, +7.81] | 2 / 1 | 1 |
| single-session-assistant (56) | 96.43 | 96.43 | +0.00 [-5.36, +5.36] | 1 / 1 | 1 |
| single-session-preference (30) | 46.67 | 56.67 | +10.00 [-6.67, +26.67] | 5 / 2 | 0.45 |
| multi-session (121) | 59.50 | 66.12 | +6.61 [+0.83, +13.22] | 11 / 3 | 0.057 |
| knowledge-update (72) | 93.06 | 91.67 | -1.39 [-5.56, +2.78] | 1 / 2 | 1 |
| temporal-reasoning (127) | 74.80 | 77.95 | +3.15 [-0.79, +7.87] | 6 / 2 | 0.29 |
| abstention (30) | 93.33 | 90.00 | -3.33 [-10.00, +0.00] | 0 / 1 | 1 |
<!-- results:end -->

Only run 3 has p below 0.05. Run 2 is just above it. The three tests use the same questions, so one low p value is weak evidence.

The majority has 395 correct for the score packer and 406 for the density packer. The density packer alone answers 21 questions and the score packer alone answers 10. The exact sign test gives p 0.071. The sign test on the number of correct runs of each question gives p 0.096.

The density is higher on 43 questions, the score is higher on 28, and 429 are equal. Neither test is below 0.05. The data show a direction. They do not show at the 0.05 level that the density packer is more accurate.

Seven questions are correct in all three density runs and wrong in all three score runs. One goes the other way. An exact sign test on these two counts gives p 0.070. We chose these counts after we saw the data.

The score runs spread by 13 questions. Run 1 of the score packer is the high run. It delivers the same set of rows as run 2 in 499 of 500 questions and as run 3 in 495. Yet it has 401 correct against 389 and 388. So the calls of the reader and the judge alone move the count by about a dozen questions.

The table of the score runs shows it. Run 2 against run 1 has p 0.073. Run 3 against run 1 has p 0.035. Two runs of the same packer differ about as much as the two packers do.

That noise weakens every per-run test. The three density runs all have 402 correct. Yet 20 questions differ between runs 1 and 2, and 28 differ between runs 1 and 3.

The split below is the second of the three analyses that we added after we saw the counts. The packers deliver the same rows in 287, 287 and 288 questions of runs 1 to 3. The block then differs in the order of the rows. In one question it also differs by 1 character in length. The score block lists the rows by time. The density block lists them in density order. A flip there can come from the order or from noise.

In the same-rows questions the density packer gains 7, 11 and 13 and loses 15, 3 and 7. In the different-rows questions it gains 16, 15 and 13 and loses 7, 10 and 5. The smallest of the six p values is 0.057. No subset is below 0.05.

The density packer delivers 25.0 rows for each question on average, and the score packer delivers 20.8. The medians are 24 and 21. The mean block has 18,723 and 18,725 characters. The character cap is 24,000. In 237 questions of every run the block is over 24,000 characters. The longest block has 25,440 characters. In 4 questions neither packer delivers a row.

The density packer has more correct answers in four categories. They are multi-session (79.3 of 121 against 74.0) and temporal-reasoning (99.3 of 127 against 96.7). They are also single-session-preference (16.7 of 30 against 15.0) and single-session-user (59.0 of 64 against 58.3). It has 0.3 fewer in abstention, knowledge-update and single-session-assistant. Each number is the mean of three runs.

The tables give an uncorrected p for each of the eight scopes of each run. We did not correct for that. A direction in one category is not evidence.

#### What this comparison does not show

The LoCoMo corpus gives a different result. There the density packer is significantly lower in the raw mode, and the difference is not significant in the consolidated mode. The [LoCoMo README](../locomo/README.md#packer-comparison-score-order-and-density-order) has the numbers. A result on one corpus does not carry over to the other.

The stores differ from the stores of the last published runs. The runs here use a new store and memtrunk-memory 0.28.0. The last published runs are `20261129-8f66d68-raw-product-gate-on` with its two repeats (415, 411 and 408 of 500) and `20261128-5ef45f9-llm` (59 of 70). The run `20261128-3b282b4-llm-large-partial` (258 of 325) is the third. All of them use older stores and older code. The older runs packed in score order. So the old and the new numbers are a rough guide.

The fair comparison is the density packer against the score packer inside one corpus.

An earlier run of the consolidated arm on 428 questions is not committed as a result directory. It used a selection of 428 questions and no preset. Its numbers are a rough guide too.

## Large llm run (partial)

The run `20261128-3b282b4-llm-large-partial` is a partial run of the preset `llm-large`. The mode is
`llm`. The reader and the judge are `claude-haiku-5-5`. The run has 5 of the 6 shards. It has 325
of the 390 planned questions.

It scores 258 of 325, which is 79.38 percent. The 95 percent interval is 74.7 to 83.4 percent. The
manifest records none of the four opt-in chat-history settings, so the run uses the default settings.

Shard 4 did not finish. So the run has no row for the 65 questions of that shard. The manifest records the missing shard, the planned questions and the missing questions.

The score does not compare with a whole run. The row `llm-large` in the table of the section
Results shows this run through its pin in `history.toml`. The section A partial run explains how
to merge the shards that finished.

The cost column of the row shows n/a. A merged `llm` run carries no write-path cost when an ingest
did not complete.

## Stronger models

The score depends on the reader and the judge model. The headline rows use `claude-haiku-5-5` for
both. A stronger-model row is never the headline. The mode table shows it only through its pin in
`history.toml`, with the label "other models than its source".

A stronger-model run is a corpus copy. It copies the store of an earlier run. So it has the same
recall and the same question ids. Only the reader and the judge model change. The manifest records
`modelDifference`. The reader prompt and the judge template are the same as in the Haiku runs.

The stronger-model run reads and judges with `claude-sonnet-5-5`, at 2.00 and 10.00 USD per million
tokens. The Haiku runs cost 0.10 and 0.50 USD per million tokens. The table pairs the Sonnet run
with the two Haiku runs of the same arm. All three runs read the store of `20261125-8b11a44-raw`.
All three runs use the default settings. The runs with the opt-in chat-history profile have no stronger-model
pair.

<!-- results:begin history benchmark=longmemeval table=stronger -->
| Run | Reader and judge | All 500 questions | Reader prompt tokens per question, mean | Total cost USD | Compared with | Paired difference, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|---|---|---|
| `20261125-49e7431-raw-product-gate-on` | `claude-haiku-5-5` | 73.80% (369 of 500) [69.8, 77.5] | 4,692.5 | 0.37 |  |  |  |  |
| `20261125-4c2758d-raw-product-gate-on` | `claude-haiku-5-5` | 73.00% (365 of 500) [68.9, 76.7] | 4,650.2 | 0.37 |  |  |  |  |
| `20261128-4d6e0bc-raw-product-gate-on-stronger` | `claude-sonnet-5-5` | 75.40% (377 of 500) [71.4, 79.0] | 4,349.1 | 6.47 | `20261125-49e7431-raw-product-gate-on` | +1.60 [-0.80, +4.40] | 25 / 17 | 0.28 |
| `20261128-4d6e0bc-raw-product-gate-on-stronger` | `claude-sonnet-5-5` | 75.40% (377 of 500) [71.4, 79.0] | 4,349.1 | 6.47 | `20261125-4c2758d-raw-product-gate-on` | +2.40 [-0.20, +5.00] | 27 / 15 | 0.088 |
<!-- results:end -->

In this table, Paired difference is the row minus the Compared with run, in points, and a positive value means the row scores higher.

The Sonnet run scores 377 of 500. The paired differences against the Haiku runs are +1.60 and +2.40
points. Both 95 percent intervals include 0.

The gate-on row gains little. The same pairing on
LoCoMo gains more. The [LoCoMo README](../locomo/README.md#stronger-models) has that table. The
committed files do not show why the gains differ. At these prices the Sonnet run cost 6.47 USD and a
Haiku run cost 0.37 USD. The cost is the tokens times the price of the config.

The manifests of both stronger-model runs record `preflight.passed` as false. The file
`preflight.json` of each run directory holds `passed: true`. That file is not committed. The cause is
not decided yet.

The run `20261128-4d6e0bc-raw-product-gate-on-stronger` ran from a scratch tree. The tree `4d6e0bc`
is not in this repository. It is the public commit `4c2758d` with the change `50365e2` on top. Its rendering and doc files
differ from `50365e2`. The run files are the same.

The
files `memtrunk_benchmarks/_qa_arms.py` and `memtrunk_benchmarks/qa_bench.py` of that tree equal
those of `50365e2`. The public commit `e165596` changes both files. The change concerns the key
`modelDifference` on a twin and on a copy of a stronger-model run. This run is neither of them.

## Statistics and noise

- Every share has a Wilson interval of 95 percent.
- A paired comparison uses the exact sign test on the questions where the runs differ. The interval
  of the difference comes from 2,000 bootstrap resamples with seed 7.
- With 500 questions, the 95 percent half-width at 75 percent accuracy is about 3.8 points. With 70
  questions it is about 10 points, and about 25 points for one bucket. Do not rank presets on the
  `llm` subset alone. Use the paired comparison with `raw` on the same ids.
- A model call at temperature above zero adds noise. The presets `raw`, `raw-product-gate-on`, `raw-product-gate-off` and `llm` have more than one run. The four packer presets have three runs each. The section Diagnostic arms pairs two `raw` runs as a reference for noise. The section One repeat of the product gate-on run pairs the first repeat with the first run. The section Repeat runs lists the mean and the range of every preset with more than one run.

## One turn above the memory cap

LongMemEval_S holds one turn that is above the cap of the memory package. It is a user turn of
76,719 bytes, in question 852ce960 and session `sharegpt_FYhsZ0Q_0`. The package refuses a turn of
more than 65,536 bytes. Runs made before this change dropped that turn without a message, and the
capture call refused the whole batch of turns that held it. Runs made after this change cut the
turn to 60,000 bytes, the bound of the capture hook, and label the cut as `truncated_turns`. The
`qa_bench` presets write the label to `ingest.jsonl` and `manifest.json`. The retrieval presets
write it only to `ingest.jsonl`, which the results folder does not keep. The capture hook never
sends a turn above the cap.

The 13 committed runs with the product render, gate on and gate off, answer question 852ce960
correctly with the turn dropped. This folder holds no run with the turn kept, so it does not show
what the full turn would change. The four committed runs with the diagnostic `raw` render score the
question wrong, and this folder does not show whether the drop caused that. The drop can have
changed other numbers of an earlier run, and this folder does not measure that. The committed runs
stay as they are.

## Limitations

- Eight presets have more than one run. The other presets have one run for each store. One seed, one reader and judge model for the headline rows.
- The runner writes all rows of a case in one ingest, so the gate sees almost no age difference between
  rows. The gate is for the memories of coding sessions, and this benchmark measures something else.
- The stored rows carry the dataset prefix `[date] speaker:`. A row in an install has no such prefix.
- The reader and the judge are the same model.
- The results do not compare with the official leaderboard.
- The retrieval arm scores sessions, not turns.
- The abstention proxy measures support, not refusal.
- The dataset comes from outside. Its filler sessions have terms that this folder does not check.

## Troubleshooting

- **The fetch script reports a size or a hash mismatch.** The file at the source changed or the
  download failed. The script wrote nothing. Run it again.
- **The result looks very low or very high.** Check the ingest first: embedding rows without vectors,
  `rows_of_other_users` and `embedding_valid` in the summary. Then check the judge: `judge_unparsed`
  and the truncated and refused counts. Look at the reader last.
- **The runner reports a gate refusal.** The gate needs the local model and the gate weights file.
  Run `memtrunk model fetch`.
- **`raw-gate-off` reports that no finished `raw` run exists.** Run the `raw` preset first, with the
  same `--runs-dir`.
- **`raw-gate-off` reports that it differs from the source run.** The newest finished `raw` run used
  other settings than the preset. Run the `raw` preset again with its own options. The newest run
  is the one with the latest `FINALIZED` file.
- **The run stopped.** Run the same command again. It resumes.

## Submit a run

1. Run a preset from a clean tree with the one command.
2. Run `python benchmarks/longmemeval/scripts/verify_results.py`.
3. Run `python benchmarks/longmemeval/scripts/render_results.py` and commit the generated tables.
4. Check the result directory for a path or a host name. The export scrubs the paths that it knows.
5. Open a pull request with the result directory, `results/INDEX.md` and `results/RESULTS.md`.

## Files in this folder

| Path | Content |
|---|---|
| `run.sh` | The one command. It calls `../_shared/run_benchmark.sh`. |
| `run_sharded.sh` | Runs one preset as N shards at the same time, then joins them. |
| `config/presets/*.toml` | The seven presets. |
| `scripts/fetch_dataset.sh`, `scripts/longmemeval_s.sha256` | The download with the pinned size and hash. |
| `scripts/*.py` | The entries of the shared scripts in `../_shared/`. |
| `results/` | The committed evidence. See `results/README.md`. |
| `runs/`, `data/` | Local. Git ignores them. |
