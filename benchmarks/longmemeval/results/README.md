# Committed LongMemEval results

Each directory here is the evidence of one run. The name of the directory is the run id:
`<UTC date>-<short commit>-<preset>`. A run on a tree with changes ends with `-dirty`.
[`INDEX.md`](INDEX.md) lists the runs and [`RESULTS.md`](RESULTS.md) shows the presets side by side.

The directory holds seven committed runs: two of the retrieval arm and five of the question answering
arm. Two question answering runs use the product render: `raw-product-gate-on` and
`raw-product-gate-off`. Three use the diagnostic render, in which the reader reads every delivered
row: `raw` (two runs, on two stores) and its twin `raw-gate-off`. The runs of the older store have an
`addendum.json` that records the longer recall deadline of 60 seconds. The runs of the newer store
record the deadline in the block `recall_deadline` of their manifests. The file `history.toml` lists
the generated tables that `README.md` shows. No run of the mode `llm` is committed yet.

The result directories of this benchmark have the same structure as the LoCoMo results in
`benchmarks/locomo/results/README.md`. That file explains the marked table blocks, the budget and the
check. This file lists the differences.

## What a result directory holds

| File | Content |
|------|---------|
| `RESULTS.md` | A short report that the export generates. It holds a marked accuracy table. |
| `questions.jsonl` | One JSON object for each scored question. See below. |
| `abstention.jsonl` | Only in a retrieval run. One object for each abstention question. |
| `summary.json` | The summary that the runner wrote. |
| `manifest.json` | The settings of the run, the versions and the hashes of the dataset, the embedding model file and the gate weights file. |
| `metrics.json` | The metrics bundle. Its schema is `benchmarks/_shared/metrics.schema.json`. A twin run names its source run in `reproducibility.sourceRunId` and the first 16 characters of the hash of the source manifest in `reproducibility.sourceManifestSha256`. The full hash is in `manifest.json` under `from_run`, and `verify_results.py` ties the three together. The key `reproducibility.weightsHashSource` says where the weights hash came from. The keys `reproducibility.recallDeadlineMs`, `recallDeadlineIsDefault` and `recallDeadlineSource` state the recall deadline. A result from before them has none of these keys. |
| `addendum.json` | Optional. Facts that the runner did not record: the recall deadline and a reason from a closed list. `add_run_addendum.py` writes it. See `Recall deadline` in `README.md`. |
| `run.json` | The run id, the kind (`qa` or `retrieval`), the preset, the mode, the date and the tree. |
| `environment.json` | Versions, operating system, git commit and hashes of the prompts and model files. |
| `logs/*.gz` | The logs of the run, compressed and scrubbed of hosts and paths. |
| `SHA256SUMS` | The SHA-256 of every other file, in the format of `sha256sum`. |

A row of `questions.jsonl` has the fields `id`, `category` (the bucket), `split` (always `all`),
`correct` and the delivery counts of the recall. A question answering row adds `question_type`, the
original question type, and the token counts. A retrieval row adds `all5`, `rr`, `ndcg10`, `ranked`
(the ids of the recalled sessions), `recalled_tokens` and `haystack_tokens`. In a retrieval run
`correct` means a hit at 5.

A row of `abstention.jsonl` has `id`, `question_type` and `unsupported`. The flag `unsupported` is the
abstention proxy: no recalled passage covers enough of the question words.

The files hold no question text, no session text, no recalled memory text, no gold answer, no reader
answer and no verdict.

## Scopes of the tables

A question answering table has the scopes `overall` (500 questions), `answerable` (470), each of
the six question types, `abstention` and `task-averaged`. A retrieval table has the scopes `overall`
(Recall_any@5), the six question types, `recall_all@5`, `ndcg@10`, `mrr` and `abstention proxy`.
The check recomputes the score cells from `questions.jsonl` and `abstention.jsonl`. It regenerates the
latency, ingest, store and host cells from `metrics.json`. It cannot recompute those cells from the
committed files.

## How a directory is verified

Run `python benchmarks/longmemeval/scripts/verify_results.py`. The script uses no model and no
network. It checks the rows, the summary, the hashes, the size and the schema of `metrics.json`. It
recomputes the scores of `metrics.json` from the rows. Then it checks each marked table block in the
Markdown files of `benchmarks/longmemeval/`.

## Compare two runs

```bash
python benchmarks/longmemeval/scripts/compare_runs.py RESULT_A RESULT_B
```

The script prints a paired table for all questions, the answerable questions and each bucket.
