# Committed LoCoMo results

This page explains the committed LoCoMo result directories. It is for contributors who add, verify or compare
benchmark runs.

Each directory here is the evidence of one run. The name of the directory is the run id:
`<UTC date>-<short commit>-<preset>`. A run on a tree with changes ends with `-dirty`.
[`INDEX.md`](INDEX.md) lists the runs.

The directories `historical-<name>` are historical runs. They came from older trees, so nobody can
repeat them exactly. Their `run.json` says `historical: true`. [`HISTORY.md`](HISTORY.md) lists them
with their cell names and scores. A field that a historical run did not record is `null` with the
reason `not recorded`, or absent from its rows. The rows of a historical run hold no token pairs
and, except for four runs, no delivered ids. This keeps each directory small. The canonical runs
have an id of the form `<UTC date>-<short commit>-<preset>`.

The file [`locomo_label_notes.csv`](locomo_label_notes.csv) lists the ids whose gold answer is wrong
or unknowable, by kind. It holds ids, conversations, categories and kinds only.
[`history.toml`](history.toml) defines the tables of the READMEs that quote a historical run.

## Contents

- [What a result directory holds](#what-a-result-directory-holds)
- [The budget](#the-budget)
- [What is never committed](#what-is-never-committed)
- [How a directory is verified](#how-a-directory-is-verified)
- [Marked table blocks](#marked-table-blocks)
- [Compare two runs](#compare-two-runs)

## What a result directory holds

| File | Content |
|------|---------|
| `RESULTS.md` | A short report that the export generates. It holds a marked accuracy table. |
| `questions.jsonl` | One JSON object for each judged question. See below. |
| `summary.json` | The summary that the runner wrote: totals, categories, token sums. |
| `manifest.json` | The settings of the run: models, prompt hashes, recall settings, versions. |
| `addendum.json` | Optional. Facts that the runner did not record: the recall deadline and a reason from a closed list. `add_run_addendum.py` writes it. |
| `metrics.json` | The metrics bundle: scores, latency, size, cost, calls, store, resources and reproducibility. Its schema is `benchmarks/_shared/metrics.schema.json`. |
| `run.json` | The run id, the preset, the mode, the date, the tree and the variables of the runner (`runner_environment`). |
| `environment.json` | Versions, operating system, git commit, hashes of the prompts, the gate weights and the model files. |
| `logs/*.gz` | The logs of the run, compressed. The export replaced the host, the run directory and every home path (`/Users/...`, `/home/...`, `C:\Users\...`). |
| `SHA256SUMS` | The SHA-256 of every other file, in the format of `sha256sum`. |

A row of `questions.jsonl` has these fields: `id`, `category`, `split` (`dev` or `held-out`),
`correct`, `delivered_ids` (the ids of the memories that recall gave to the reader), `delivered`,
`pool`, `kept`, `formatted_chars`, `reader_chars`, `scorer_ms`, `gold_total`, `gold_kept`,
`reader_tokens` and `judge_tokens` (each as `[prompt, completion]`). A field is `null` when the run
did not record it. The file holds no question text, no gold answer, no reader answer and no verdict.

The split follows the frozen conversations. Dev holds `conv-26`, `conv-41`, `conv-43`, `conv-47` and
`conv-49`. Held-out holds `conv-30`, `conv-42`, `conv-44`, `conv-48` and `conv-50`.

## The budget

A result directory stays under 2 MB. The export refuses a larger output.

## What is never committed

- The dataset, or any text from it. The export refuses an output that holds a piece of 40
  characters from a dataset string. It also refuses an output with a whole line that equals a dataset
  string of 12 to 39 characters.
- The store, the embeddings, the stage files with answers, and the verdicts.
- A key, a key file, or the host of your endpoint.
- A local path. The export scrubs the paths that it knows. It cannot find every path form, so
  check a result before you submit it.

## How a directory is verified

Run `python benchmarks/locomo/scripts/verify_results.py`. The script uses no model and no network.
It checks each result directory:

1. `questions.jsonl` parses and holds each question id once.
2. `summary.json` agrees with the rows, overall and for each category.
3. `SHA256SUMS` lists every file and each hash matches.
4. The directory stays under 2 MB.
5. `metrics.json` validates against the schema. A key is missing, a type is wrong or a score does not recompute from `questions.jsonl`: the check fails.
6. Each row of `questions.jsonl` holds known keys with the right types: ids, flags and numbers. A string field holds a short name, never free text. `run.json` and `metrics.json` agree on the run id, the preset, the mode, the smoke flag and the historical flag.

Then it checks each marked table block in the Markdown files of `benchmarks/locomo/`.

## Marked table blocks

A Markdown table is a claim when it sits between two marker lines. The script recomputes its cells
from `questions.jsonl`. A cell must equal the recomputed value rounded to the number of decimals that
the cell shows. A cell of the form `< 0.0001` states that the value is below that bound.

An accuracy block:

```text
<!-- results:begin accuracy run=RUN_ID -->
| Scope | Questions | Correct | Accuracy % | Wilson low % | Wilson high % |
|---|---|---|---|---|---|
| overall | 8 | 5 | 62.50 | 30.6 | 86.3 |
<!-- results:end -->
```

The scope is `overall` or a category: `multi-hop`, `temporal`, `open-domain` or `single-hop`.

A paired block compares two runs on the questions that both hold. The difference is B minus A, in
points. The interval comes from 2,000 bootstrap resamples with seed 7. `p` is the exact two-sided
sign test on the questions where the runs differ. The scope is `all`, `dev`, `held-out` or a category.

```text
<!-- results:begin paired a=RUN_ID_A b=RUN_ID_B -->
| Scope | Questions | A % | B % | Difference | Interval low | Interval high | Gained | Lost | p |
|---|---|---|---|---|---|---|---|---|---|
<!-- results:end -->
```

An index block is the table of `INDEX.md`. Its first column holds the run id, as a link or as plain
text. The script checks the columns for the questions, the correct answers, the accuracy and the
Wilson interval against `questions.jsonl`. It checks the columns for the mode, the write-path LLM
calls, the costs, the recall latency and the subset against `metrics.json`.

```text
<!-- results:begin index -->
| Run id | Date (UTC) | Preset | Mode | Questions | Correct | Accuracy % | Wilson low % | Wilson high % | Reader | Judge | Write-path LLM calls | Write-path cost USD | Total cost USD | Recall p50 ms | Recall p95 ms | Subset | Tree |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
<!-- results:end -->
```

A metrics block shows one section of `metrics.json` of one run. The scripts write it. The check
renders the table again from `metrics.json` and compares the text. The section is `latency`, `size`,
`cost`, `calls`, `store`, `resources` or `reproducibility`.

```text
<!-- results:begin metrics run=RUN_ID section=latency -->
| Metric | Value |
|---|---|
<!-- results:end -->
```

A history block is a table of the READMEs that quotes historical runs. `history.toml` defines it
and `render_results.py` writes it. The check renders it again from the committed rows and compares the
text. The attributes are the benchmark and the id of the table.

```text
<!-- results:begin history benchmark=locomo table=grid -->
| Corpus | `k` | `off` | `on` | `on` minus `off`, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|---|
<!-- results:end -->
```

A gold-notes block counts the ids of `locomo_label_notes.csv` by kind and by category. The check
renders it again from the file.

```text
<!-- results:begin gold-notes benchmark=locomo -->
| Kind | Ids | multi-hop | temporal | open-domain | single-hop |
|---|---|---|---|---|---|
<!-- results:end -->
```

A modes block shows the newest committed run of each preset side by side. A preset with no committed
run shows `no run yet`. `scripts/render_results.py` writes the block in `RESULTS.md` and in the README.
The check renders it again from the committed runs. A run with a subset shows the subset in its row.

```text
<!-- results:begin modes benchmark=locomo presets=d2v3-raw,d2v3-llm -->
| Mode | Preset | Questions | Accuracy % | 95 percent interval | Write-path LLM calls | Write-path cost USD | Reader and judge cost USD | Total cost USD | Recall p50 / p95 ms | Run |
|---|---|---|---|---|---|---|---|---|---|---|
<!-- results:end -->
```

The column names must match these examples. An unknown block kind, a block with no end marker, a
block with other column names or a table that differs from its data fails the check.

## Compare two runs

```bash
python benchmarks/locomo/scripts/compare_runs.py RESULT_A RESULT_B
python benchmarks/locomo/scripts/compare_runs.py RESULT_A RESULT_B --ids-file ids.txt --json
```

The script prints a paired table for all questions, dev, held-out and each category. With
`--ids-file` it adds the same scopes without the listed question ids, and for the listed ids alone.
