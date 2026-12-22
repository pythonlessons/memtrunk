# Benchmarks

This folder holds the evidence for the benchmark numbers of MemTrunk. It also holds the commands
that repeat them. The code of the runners is in [`memtrunk_benchmarks/`](../memtrunk_benchmarks/README.md).
This folder holds the scripts around the runners, the settings, and the committed results. It is for readers who want to check a number or add a benchmark.

| Benchmark | What it measures | State |
|-----------|------------------|-------|
| [LoCoMo](locomo/README.md) | Question answering over ten long conversations. A reader model answers from the memories that MemTrunk recalls. A judge model grades each answer. | Twenty runs of the presets and 43 historical runs are committed. Two of the twenty are canonical. Twelve of the twenty compare the score packer with the density packer. One command repeats a run. |
| [LongMemEval_S](longmemeval/README.md) | Retrieval and question answering over long chat histories. The retrieval arm needs no LLM. | Thirty-four runs are committed: two of the retrieval arm and thirty-two of the question answering arm. Twenty-three of the question answering runs are in the mode `raw`. Nine runs are in the mode `llm`. Two of them use a subset of 70 questions. One is a partial run of 325 questions. Six use all 500 questions. One command repeats a run. |

## Contents

- [What the evidence is](#what-the-evidence-is)
- [What the repository keeps and what stays local](#what-the-repository-keeps-and-what-stays-local)
- [Two modes and one metrics bundle](#two-modes-and-one-metrics-bundle)
- [How to read a result](#how-to-read-a-result)
- [Packer comparison across the corpora](#packer-comparison-across-the-corpora)
- [How to add a benchmark](#how-to-add-a-benchmark)

## What the evidence is

A benchmark run in this folder is one command. It uses the public tools of MemTrunk. It runs the
reader and the judge that you name in a config file. At the end it writes a result directory that
anyone can check without a model and without a network.

The evidence for a claim is the result directory of a run. It holds one row for each question. A
script recomputes every number of the marked README tables from those rows. If a number in a table does not
match the rows, the check fails.

## What the repository keeps and what stays local

| Kind | Committed | Why |
|------|-----------|-----|
| Per-question outcome (id, category, split, correct, ids of the delivered rows, counts, tokens, scorer time) | Yes | It is the evidence. It holds no text of the dataset. |
| Manifest, summary, environment, compressed logs, hashes | Yes | They name the settings, the versions and the prompts of the run. |
| Question text, gold answers, reader answers, judge verdicts | No | They are dataset text or they quote it. |
| The dataset files | No | LoCoMo is under CC BY-NC 4.0. This repository does not ship it. The fetch script downloads it and checks its hash. |
| The store and the embeddings | No | They hold the text of the dataset in another form. Each is also large. |
| Keys and the host of your endpoint | No | The key stays in a file that you own. The export replaces the host with `llm.example.com`. |

Each result directory stays under 2 MB. The export refuses a larger output. The export also refuses
any output that holds a piece of 40 characters from a dataset string.

## Two modes and one metrics bundle

Each benchmark has two modes. In `raw` mode no LLM call happens in the write path. In `llm` mode
every LLM feature of the write path is on. The reader and the judge call a model in both modes.
Every run writes `metrics.json` in a fixed, versioned form. The code that builds, validates and
renders it is in [`_shared/`](_shared). Each benchmark folder reuses it. The schema is
`_shared/metrics.schema.json`.

A run that copies a corpus can read it with a stronger reader and judge model. A preset sets
`allow_model_difference = true`. The models come from the `--config` file that you pass. Copy
`config/llms.example.toml` to `config/llms-stronger.toml` and edit the model names and the prices.
Git ignores every `config/llms*.toml` file except the example, so a config file cannot reach a
commit. The manifest and `metrics.json` record `modelDifference`. A generated table never shows
such a run as the newest run of a preset. The mode table of a README and `results/RESULTS.md` label
a pinned run. `results/INDEX.md` lists every run with its reader and judge model. See the README of
each benchmark.

A slow `llm` run can run as N shards in N processes, and `memtrunk_benchmarks.merge_shards` joins
them into one run that `verify_results.py` accepts. See the section "Shards" of the LongMemEval
README. The preset `llm-large` is the stratified sample of 390 questions for such a run.

## How to read a result

1. Open `RESULTS.md` in the result directory. It names the preset, the models, the tree and the score.
2. Run `python benchmarks/<name>/scripts/verify_results.py` to check every committed result and
   every marked table. The script prints `ok` and exits with status 0 when all numbers match.
3. Compare two results with `python benchmarks/<name>/scripts/compare_runs.py RESULT_A RESULT_B`.

Read a single score with care. Two runs with the same settings differ by a few questions. The LoCoMo
README gives the size of that noise.

Compare two runs only when their manifests match on the embedding cache and on reuse. With the cache
on, the runner embeds each missing text alone. A build without the cache embeds in batches of 8.
Tests with 16 and 32 short texts compared the two vectors of one text. The cosine between the text
alone and the text in a batch of 8 was 0.980 to 0.997. So the vectors differ slightly, and the
recall can differ. A reused case keeps the vectors of its source
build. Check `embedding_cache.enabled` and `reuse` in the `manifest.json` of both runs. A paired
measurement of the effect on recall is not decided yet. The section
[The embedding cache](../memtrunk_benchmarks/README.md#the-embedding-cache) has the details.

## Packer comparison across the corpora

The memory package 0.28.0 has two packers for the block that the reader gets. The score packer keeps the gate order. The density packer puts the rows with the most probability for each character first. Both fill the same character budget. Each corpus and mode below has three runs of each packer. The two packers of one set read the same store. Each reader and judge is `claude-haiku-5-5`.

| Corpus and mode | Questions | Score packer, correct in runs 1 to 3 | Density packer, correct in runs 1 to 3 | Majority of three runs, exact paired test | Reading |
|-----------------|-----------|---------------------------------------|-----------------------------------------|-------------------------------------------|---------|
| LongMemEval_S, mode `raw` | 500 | 406, 413, 406 | 406, 407, 406 | p 0.60 | No difference at the 0.05 level. |
| LongMemEval_S, mode `llm` | 500 | 401, 389, 388 | 402, 402, 402 | p 0.071 | The direction is higher for the density packer. It is not significant at the 0.05 level in the majority test. One per-run test has p 0.034. |
| LoCoMo, mode `raw` | 1,540 | 1,237, 1,252, 1,240 | 1,190, 1,201, 1,197 | p below 0.0001 | The density packer is significantly lower. |
| LoCoMo, mode `llm` | 1,540 | 1,311, 1,303, 1,312 | 1,301, 1,301, 1,307 | p 0.59 | No difference at the 0.05 level. The direction is slightly lower for the density packer. |

No majority-of-three test shows that the density packer improves accuracy. One of the six LongMemEval per-run tests has p 0.034 in favor of the density packer (500 questions). We read it as a direction, because six tests were run and the three runs of one mode share the questions. One result shows that the density packer lowers accuracy. It is LoCoMo in raw mode. A test that finds no difference cannot show that two packers are equal. The density packer delivers more rows in the same budget in three of the four sets. In the LongMemEval raw mode both packers deliver the same number of rows. Each result comes from one dataset, one reader, one judge and three runs of each packer. The README of each benchmark has the tables, the post hoc analyses and the limits.

The density packer became the default in 0.28.0. This comparison found no proven gain for it. The LongMemEval raw set uses the chat-history profile (keep floor 30, row limit 500, excerpt, 3 exempt rows), so its runs do not use the default settings. No committed run measures the density packer on LongMemEval_S in raw mode with the default settings. Runs from before 0.28.0, including the figure 73.27 percent on LongMemEval_S, packed in score order.

## How to add a benchmark

1. Add a folder `benchmarks/<name>/` with a `README.md`. The README names the dataset, its license
   and the protocol. It states what the benchmark does not measure.
2. Keep the dataset out of the repository. Add a fetch script that pins the SHA-256 of the file.
3. Add a one-command runner that writes the result directory form that `locomo/results/README.md`
   describes. Reuse `memtrunk_benchmarks/run_qa.sh` for the stages. Reuse `_shared/` for
   `metrics.json`, its schema and its tables.
4. Add a profile in `_shared/bench_profile.py` and extend `verify_results.py`, so that a script can recompute each number of the README. Each folder has thin entry scripts that call the scripts of `_shared/`.
5. Add tests under `memory/tests/` and a job in `.github/workflows/ci.yml`. The job must need no key
   and no network.
