# LoCoMo question answering benchmark

This folder lets you run the LoCoMo benchmark of MemTrunk with one command. The run writes
evidence that anyone can check without a model and without a network. The aim is evidence. A reader
should be able to see that the MemTrunk package reached its LoCoMo results, and to repeat the run.
The folder holds twenty runs of the presets and 43 historical runs. Two of the twenty are canonical.
The other eighteen are four repeat runs, one run with a stronger reader and judge, one run with the
opt-in chat-history profile and twelve runs of the packer comparison. The sections [Canonical results](#canonical-results),
[Results](#results), [Repeat runs](#repeat-runs), [Stronger models](#stronger-models) and
[The chat-history profile (opt-in)](#the-chat-history-profile-opt-in) explain the kinds. The subsection
[Packer comparison](#packer-comparison-score-order-and-density-order) explains the twelve packer runs.

**The result in short.** The score packer was the shipped default before memtrunk-memory 0.28.0.
It scores 81.1 percent in raw mode (1,244, 1,248 and 1,255 of 1,540 correct in the older runs).
These runs have the gate on and no keep floor. The opt-in chat-history profile adds a keep floor of 30
rows. One run with the profile scores 81.95 percent (1,262 of 1,540). The profile is not the product default,
and it is not tuned for coding sessions. The gate alone decides the default size of the context.

The runs above packed the rows in score order. Memtrunk-memory 0.28.0 packs in density order by default.
In raw mode on the same questions the density packer scores 77.66 percent (mean of three runs). The
difference to the score packer is significant. The paired p values of the three runs are 0.0002,
below 0.0001 and 0.0009, and the majority of three runs has p below 0.0001.

On the same store the score packer scores 80.71 percent (mean of three runs). In consolidated mode the
difference is not significant (p 0.59). The
subsection [Packer comparison](#packer-comparison-score-order-and-density-order) gives the counts and the tests.

## Contents

- [Quick start](#quick-start)
  - [The options of `run.sh`](#the-options-of-runsh)
  - [What `run.sh` does](#what-runsh-does)
- [What LoCoMo is](#what-locomo-is)
- [The protocol](#the-protocol)
- [Presets and the command lines](#presets-and-the-command-lines)
  - [A stronger reader and judge](#a-stronger-reader-and-judge)
- [Two modes: raw and llm](#two-modes-raw-and-llm)
- [Raw and llm side by side](#raw-and-llm-side-by-side)
- [The metrics bundle](#the-metrics-bundle)
- [How the score is computed](#how-the-score-is-computed)
- [The chat-history profile (opt-in)](#the-chat-history-profile-opt-in)
- [Canonical results](#canonical-results)
- [Results](#results)
- [Recall deadline](#recall-deadline)
- [Cost and time](#cost-and-time)
- [Repeat runs](#repeat-runs)
  - [D2v3 raw, shipped default](#d2v3-raw-shipped-default)
  - [D2v3 llm](#d2v3-llm)
  - [Packer comparison: score order and density order](#packer-comparison-score-order-and-density-order)
    - [Raw mode](#raw-mode)
    - [Consolidated mode](#consolidated-mode)
    - [What this comparison does not show](#what-this-comparison-does-not-show)
- [Stronger models](#stronger-models)
- [Statistics and noise](#statistics-and-noise)
- [Known gold answer errors](#known-gold-answer-errors)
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

   The last command downloads the embedding model once (about 158 MB). The `local` extra brings
   `numpy` and the in-process embedder. The benchmark needs Python 3.12 or newer.

2. Check the whole flow offline. This needs no key and no network. It takes a few seconds.

   ```bash
   benchmarks/locomo/run.sh --smoke --yes
   ```

   The smoke run uses a stub reader and a stub judge on a tiny built-in dataset. Its numbers say
   nothing about accuracy. It proves that the stages, the export and the check work. It writes into a
   temporary directory and removes it after a successful run. Pass `--runs-dir` and `--results-dir`
   to keep the result.

3. Write a config. Copy `config/llms.example.toml` to `config/llms.toml`. Name the reader and the
   judge. Put your key in a file that only you can read. Create the file with your editor, then run
   `chmod 600` on it. The config names the file. It never holds the key.

4. Run the benchmark.

   ```bash
   benchmarks/locomo/run.sh --config benchmarks/locomo/config/llms.toml
   ```

   The default preset is `d2v3-llm`, the headline row in `llm` mode. The script prints an estimate, asks you to
   continue and then runs. The run is paid. See [Cost and time](#cost-and-time).

Run the same command again to resume. Press Ctrl-C to stop watching: the run goes on in its own
session. Use `run.sh --status` to see the progress and `run.sh --stop` to stop the run. The stop
command checks that the process in the lock file is the chain of that run before it sends a signal.

### The options of `run.sh`

| Option | Meaning |
|--------|---------|
| `--config FILE` | The LLM config. Required unless you pass `--smoke`. |
| `--preset NAME` | A file name in `config/presets` (default `d2v3-llm`). |
| `--smoke` | The offline stub path. No key, no network. |
| `--yes` | Start without asking. A paid run needs it when the input is not a terminal. |
| `--max-total-tokens N` | Stop cleanly when the reader and judge replies report more than N tokens. |
| `--runs-dir DIR` | Where the local run directories go (default `benchmarks/locomo/runs`). |
| `--results-dir DIR` | Where the exported results go (default `benchmarks/locomo/results`). |
| `--data-dir DIR` | Where the dataset goes (default `benchmarks/locomo/data`). |
| `--allow-dirty` | Run on a tree with changes. The run id gets `-dirty`. |
| `--allow-loose-key` | Warn, and do not refuse, when a key file is readable by other users. The runner refuses such a file too. |
| `--new` | Measure again when this commit and preset already have a finished run. |
| `--status [RUN_ID]` | Show the progress of a run. |
| `--stop [RUN_ID]` | Stop the running chain. Run the same command again to resume. |

### What `run.sh` does

1. It finds Python 3.12 or newer with the install. If the install is missing, it prints the fix.
2. It downloads `locomo10.json` and checks its SHA-256 (see [What LoCoMo is](#what-locomo-is)).
   `--smoke` skips this step.
3. It checks the config: every required field, the key file, the model names and the preset.
4. It prints the estimate and asks to continue. The estimate needs no network and no model call.
5. It runs the preflight of the runner. The preflight makes a few fixed model calls. It checks that
   the endpoint answers and that the served model equals the model in your config. A model that
   differs stops the run.
6. It starts the stages in a new session through `memtrunk_benchmarks/run_qa.sh`. The stages are
   `ingest`, `recall`, `read`, `judge` and `report`. Each stage keeps its rows on disk.
7. It waits for the end, collects the environment and the logs, and exports the evidence.
8. It runs `verify_results.py` on the exported result, adds a row to `results/INDEX.md` and prints a
   summary.

The run id is `<UTC date>-<short commit>-<preset>`. The short commit is the commit that you have
checked out. The script refuses a tree with changes unless you pass `--allow-dirty`. The id then ends
with `-dirty`. A committed result in `results/` and the local `runs/` and `data/` do not make the
tree dirty. A smoke run adds `-smoke`. The local files of a run stay in
`benchmarks/locomo/runs/<run-id>/`, which git ignores.

The run drops every inherited variable that starts with `MEMORY_` or `MEMTRUNK_QA_` and that the
preset or the config does not set. Such a variable would change what the preset measures. The
exceptions are `MEMORY_LOCAL_EMBEDDER_CACHE_DIR` and `MEMORY_EMBEDDING_CACHE_PATH`. The script prints the dropped names. The file
`run.json` of the result lists the final variables (paths and hosts show as `<set>`) and the
dropped names.

The runner also keeps an embedding cache file for the local embedder by default. Pass
`--embedding-cache off` to `run.sh` to turn it off (see `memtrunk_benchmarks/README.md`).
Compare two runs only when `embedding_cache.enabled` and `reuse` in their manifests match. See
[How to read a result](../README.md#how-to-read-a-result).

The QA presets also load a case from a finished store when one holds the same corpus. Pass `--reuse never` to `run.sh` to build every case again, or `--stores-dir DIR` to name the stores directory. When a finished store of the same dataset holds a case that it cannot supply, the default `--reuse auto` refuses and `run.sh` exits with code 20. The ways out are `--reuse never`, `--reuse partial` (load the cases that match and build the rest) and a request that matches a store. See "Reusing finished cases" in `memtrunk_benchmarks/README.md`.

## What LoCoMo is

LoCoMo is a dataset of ten very long conversations between two speakers. Each conversation spans
many sessions. The dataset has 1,986 questions in five categories.

| Category | Name | Questions |
|----------|------|-----------|
| 1 | multi-hop | 282 |
| 2 | temporal | 321 |
| 3 | open-domain | 96 |
| 4 | single-hop | 841 |
| 5 | adversarial | 446 |

A question of category 5 has no answer in the conversation. The right reply is a refusal. Public
LoCoMo numbers leave out category 5. The benchmark here does the same. Its 1,540 questions are the
categories 1 to 4. The runner reads category 5 only with `--include-adversarial`.

**License and data policy.** LoCoMo has the license CC BY-NC 4.0, for non-commercial use only. See
<https://creativecommons.org/licenses/by-nc/4.0/>. The source is
<https://github.com/snap-research/locomo>, file `data/locomo10.json`. This repository does not ship
the dataset, and no result directory holds text of it. `scripts/fetch_dataset.sh` downloads the file
into `benchmarks/locomo/data/`, which git ignores. It compares the SHA-256 with the pin in
`scripts/locomo10.sha256` (the hash starts with `79fa87e90f040813`). It refuses a file that differs
and writes nothing. It refuses a target directory that git does not ignore. Check the license terms
before you run the benchmark.

## The protocol

The runner is `python -m memtrunk_benchmarks.qa_bench`. It uses only the public tools of MemTrunk.
The [benchmark document](../../memtrunk_benchmarks/README.md) describes every option.

**Ingest.** The runner feeds each conversation, session by session, through `memory_capture_turn`
and `memory_remember`. Four choices shape the corpus.

- *Named speakers* (`--speakers name`). LoCoMo has two human speakers. With the default mode `role`,
  the second speaker gets the role `assistant`, and the digest writer reads that speaker as an AI
  persona. With `name`, the runner captures both speakers as user turns that start with the speaker name.
  In an earlier corpus, 58 of 272 digests held "the assistant" or "an assistant replied" in the role
  mode. With named speakers, 1 of 272 did.
- *Image captions.* The runner appends the caption of an image to the text of the turn, as
  `[image: caption]`. This is on by default.
- *Consolidation* (`--consolidate`). After each session the runner calls `memory_consolidate`. A
  summarizer model writes digests, facts and procedures from the turns. The summarizer is the reader
  endpoint and the reader model. This step costs money. See [Cost and time](#cost-and-time).
- *Ingest mode* (`--ingest bench`, the default). The runner captures and remembers every turn.

**Recall.** For each question the runner calls `memory_recall`. The presets `d2v3-llm` and `d2v3-raw` use the
shipped local defaults:

| Setting | Value | Meaning |
|---------|-------|---------|
| `--k` | 150 | The most memories that recall returns. With the gate on, it is a hard ceiling. |
| Character budget (`MEMORY_INJECTION_MAX_CHARS`) | 24,000 | The most characters of the recalled block. |
| Session cap (`MEMORY_MAX_PER_SESSION`) | 0 | No limit on the rows of one session. |
| Fusion constant (`MEMORY_FUSION_RRF_K`) | 10 | How much the rank fusion of lexical and dense search favors the top ranks. A lower value favors them more. |

The HTTP memory service keeps other defaults: a budget of 8,000, a session cap of 3 and a fusion
constant of 60. Only the local engine changed. The older rows A10 and the grid set those old values
on purpose.

**The gate** (`--selection on`). The gate is a small scorer in the package. It looks at the pool
of up to 150 candidates and keeps the memories that it scores high. It calls no model. The weights
file ships in the package, and its SHA-256 starts with `490ea04ba831`. The committed run
`historical-d2` shows what the gate did with the settings of the headline row. The size table of its
`metrics.json` gives the pool, the kept and the delivered rows:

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


**Reader.** A reader model answers each question from the recalled block. The benchmark uses its own
reader prompt. Version v3 is the prompt of the headline row. Its SHA-256 starts with
`045beace194f2c26`. Version v2 is the older prompt (`bfa67e118369a505`). Every preset names its
prompt, so a later change of the default does not move a row. The prompt is a benchmark method. It
is not a product setting.

*Caveat for category 5.* Prompt v3 answers more questions that the conversation cannot answer. The
table gives the correct refusals of the 446 questions of category 5. The table after it joins the
categories 1 to 4 and the category 5 of the same prompt, and the two prompts score the same. The
headline row leaves category 5 out.

<!-- results:begin history benchmark=locomo table=refusals-v3 -->
| Prompt | Correct refusals of 446 | 95% interval |
|---|---|---|
| v2 | 82.29% (367) | [78.5, 85.6] |
| v3 | 72.65% (324) | [68.3, 76.6] |
<!-- results:end -->

<!-- results:begin history benchmark=locomo table=union5 -->
| Prompt and recall | Categories 1 to 5 together |
|---|---|
| v2 on the recall of A9 | 80.41% (1,597) |
| v3 on the recall of A9 (R3) | 80.51% (1,599) |
| D2v3 with the first v3 category 5 result | 81.37% (1,616) |
| V2 on the recall of D2, with category 5 on the recall of A9 | 81.97% (1,628) |
<!-- results:end -->


**Judge.** A judge model grades each answer against the gold answer and replies CORRECT or WRONG. The
judge prompt is the public LoCoMo judge prompt of a public evaluation suite. The file
`memtrunk_benchmarks/_qa_judge.py` names the source commit and the license. The SHA-256 of the
prompt starts with `62395dd312a631df`. The judge prompt does not change between presets.

**Models.** The headline rows use `claude-haiku-5-5` as the reader, the judge and the summarizer.
You choose the models in `config/llms.toml`. A result is true for the models that its manifest names.
The runner sends no sampling setting to a messages endpoint, so two runs of one setup can differ.

## Presets and the command lines

A preset is a file in `config/presets/`. It holds the flags and the environment of a runner command.
It holds no key, no host and no model name. `run.sh` adds `--dataset`, `--out`, the effort options
and `--max-total-tokens`. The block under each preset is the command line that the preset stands for.
A test compares each block with the line that the script builds, so the text cannot drift.

| Preset | Row | What it does |
|--------|-----|--------------|
| `d2v3-llm` | D2v3, the headline, `llm` mode | A consolidated ingest with named speakers and captions. The gate is on at the shipped local defaults. Reader prompt v3. |
| `d2v3-raw` | The headline, `raw` mode | The same recall, gate and reader prompt over a corpus with no LLM call in the write path. It runs the shipped default and sets no keep floor. See [Two modes](#two-modes-raw-and-llm). |
| `d2v3-llm-score` | The packer twin of `d2v3-llm` | The preset `d2v3-llm` with the score packer (`--packer-mode score`). The two presets differ in the packer mode only. |
| `d2v3-raw-score` | The packer twin of `d2v3-raw` | The preset `d2v3-raw` with the score packer (`--packer-mode score`). The two presets differ in the packer mode only. |
| `d2v3-raw-chat` | The chat-history profile of `d2v3-raw` | The preset `d2v3-raw` with the keep floor of 30 rows. It is opt-in and not the product default. See [The chat-history profile (opt-in)](#the-chat-history-profile-opt-in). |
| `raw-stronger` | A stronger-model arm of `d2v3-raw` | It copies the corpus of the newest finished `d2v3-raw` run and reads it with the reader and the judge of your config. See [A stronger reader and judge](#a-stronger-reader-and-judge). |
| `d2` | D2 | The `d2v3-llm` settings with reader prompt v2. The historical D2 run packed in score order. The preset now uses the density packer. |
| `a10` | A10 | The gate off, `k` 50, no character budget, session cap 0, fusion constant 60. Reader prompt v2. |
| `grid` | The gate grid | The cells off and on, `k` 10, 25, 50 and none, a budget of 8,000, session cap 3, fusion constant 60. Reader prompt v2. The historical grid runs packed in score order. The preset now uses the density packer. |

The rows D2 and D2v3 in [docs/benchmarks.md](../../docs/benchmarks.md) read a corpus that an earlier run built. The preset
runs a fresh ingest, so the corpus has new digests, and the score can differ from those rows. The
grid preset makes its own run directories, so `run.sh --preset grid` prints the estimate and does not
start the grid yet. Run the grid command by hand.

Preset `d2v3-llm`:

<!-- preset:d2v3-llm -->
```bash
MEMORY_EMBEDDING_PROVIDER=local MEMORY_RERANKER_PROVIDER=none \
  python -m memtrunk_benchmarks.qa_bench --benchmark locomo --dataset locomo10.json \
  --consolidate --speakers name --selection on --packer-mode density --reader-prompt v3
```

Preset `d2v3-raw`:

<!-- preset:d2v3-raw -->
```bash
MEMORY_EMBEDDING_PROVIDER=local MEMORY_RERANKER_PROVIDER=none \
  python -m memtrunk_benchmarks.qa_bench --benchmark locomo --dataset locomo10.json \
  --speakers name --selection on --packer-mode density --reader-prompt v3
```

Preset `d2v3-llm-score`:

<!-- preset:d2v3-llm-score -->
```bash
MEMORY_EMBEDDING_PROVIDER=local MEMORY_RERANKER_PROVIDER=none \
  python -m memtrunk_benchmarks.qa_bench --benchmark locomo --dataset locomo10.json \
  --consolidate --speakers name --selection on --packer-mode score --reader-prompt v3
```

Preset `d2v3-raw-score`:

<!-- preset:d2v3-raw-score -->
```bash
MEMORY_EMBEDDING_PROVIDER=local MEMORY_RERANKER_PROVIDER=none \
  python -m memtrunk_benchmarks.qa_bench --benchmark locomo --dataset locomo10.json \
  --speakers name --selection on --packer-mode score --reader-prompt v3
```

Preset `d2v3-raw-chat`:

<!-- preset:d2v3-raw-chat -->
```bash
MEMORY_EMBEDDING_PROVIDER=local MEMORY_RERANKER_PROVIDER=none \
  python -m memtrunk_benchmarks.qa_bench --benchmark locomo --dataset locomo10.json \
  --speakers name --selection on --packer-mode density --reader-prompt v3 --keep-floor 30
```

Preset `raw-stronger`:

<!-- preset:raw-stronger -->
```bash
MEMORY_EMBEDDING_PROVIDER=local MEMORY_RERANKER_PROVIDER=none \
  python -m memtrunk_benchmarks.qa_bench --benchmark locomo --dataset locomo10.json \
  --speakers name --selection on --packer-mode density --reader-prompt v3
```

Preset `d2`:

<!-- preset:d2 -->
```bash
MEMORY_EMBEDDING_PROVIDER=local MEMORY_RERANKER_PROVIDER=none \
  python -m memtrunk_benchmarks.qa_bench --benchmark locomo --dataset locomo10.json \
  --consolidate --speakers name --selection on --packer-mode density --reader-prompt v2
```

Preset `a10`:

<!-- preset:a10 -->
```bash
MEMORY_EMBEDDING_PROVIDER=local MEMORY_FUSION_RRF_K=60 MEMORY_MAX_PER_SESSION=0 MEMORY_RERANKER_PROVIDER=none \
  python -m memtrunk_benchmarks.qa_bench --benchmark locomo --dataset locomo10.json \
  --consolidate --speakers name --k 50 --reader-prompt v2
```

Preset `grid`:

<!-- preset:grid -->
```bash
MEMORY_EMBEDDING_PROVIDER=local MEMORY_FUSION_RRF_K=60 MEMORY_MAX_PER_SESSION=3 MEMORY_RERANKER_PROVIDER=none \
  python -m memtrunk_benchmarks.qa_bench --benchmark locomo --dataset locomo10.json \
  --grid --grid-selector off,on --grid-k 10,25,50,none --max-chars 8000 --consolidate --reader-prompt v2 --packer-mode density
```

The environment of each preset also sets `MEMORY_EMBEDDING_PROVIDER=local` and
`MEMORY_RERANKER_PROVIDER=none`: the embeddings come from the in-process model and the reranker is off.
The smoke path ignores the environment of the preset and drops `--selection on` and
`--packer-mode`, because the gate needs the local model.

Every preset with the gate on names the density packer with `--packer-mode density`, so a run does
not depend on the shipped default. The committed runs before memtrunk-memory 0.28.0 packed in score
order. Their manifests have no `packerMode`. To read a corpus with the other order, copy it with
`--from-run` and pass `--packer-mode score`.

### A stronger reader and judge

The preset `raw-stronger` copies the corpus of the newest finished `d2v3-raw` run, so the store, the
recall settings and reader prompt v3 stay the same. The reader and the judge are the models of the
`--config` file that you pass. Copy `config/llms.example.toml` to `config/llms-stronger.toml`. Edit
the model names, for example `claude-sonnet-5-5`, and the prices from the vendor pricing page. Git
ignores every `config/llms*.toml` file except the example, so the file cannot reach a commit. The
preset names no model and no price. The
copy refuses to start when both models equal those of the source run. The preset key
`allow_model_difference = true` makes the runner pass `--allow-model-difference`. The runner then
accepts a difference in the reader and judge model names and their output limits, and in no other
setting. The manifest records `modelDifference`, and `metrics.json` holds
`reproducibility.modelDifference`. A generated table never shows such a run as the newest run of a
preset. A table shows it only when `history.toml` pins it. The mode table of this README and
`results/RESULTS.md` then label the row with the difference from the source. `results/INDEX.md`
lists every run with its reader and judge model. The score is a paired comparison with `d2v3-raw` and not a new headline.

Use the same `--runs-dir` as for `d2v3-raw` and a config file with the stronger models:

```bash
benchmarks/locomo/run.sh --config benchmarks/locomo/config/llms-stronger.toml --runs-dir RUNS --preset raw-stronger
```

## Two modes: raw and llm

Each benchmark has two modes. They differ in the write path only.

- **`raw`** captures and stores each turn. No LLM call happens anywhere in the write path. The corpus
  holds one row per turn, with both speakers named and the image captions. The preset is `d2v3-raw`.
- **`llm`** switches on every LLM feature of the write path. The preset consolidates, with synthesis,
  the digest pitfall, the dedup adjudicator, known facts and the fact quality gate. The preset is
  `d2v3-llm`.

The recall settings, the gate, the reader prompt and the judge are the same in both modes. The reader
and the judge still call a model in both modes.

The runner proves the mode. When you call `qa_bench` yourself, a `raw` run stops at the start if a
`MEMORY_SUMMARIZER_*` variable is set. A run through `run.sh` does not stop on such a variable.
`run.sh` drops every inherited `MEMORY_*` variable that the preset does not set, prints the names and
records them in `run.json`. A run is `raw` only when `summarizerCalls` in `manifest.json` is 0. An
`llm` run stops at the start when one of the five write-path switches is off. `run.sh` also
refuses a preset whose name ends in `-raw` and that passes `--consolidate`, or whose name ends in
`-llm` and does not. The option `--consolidate` is not an option of `run.sh`: choose the preset.

**The corpora differ.** The raw corpus holds one row per turn. The consolidated corpus holds about
two raw rows per turn plus the digests, the facts and the procedures. The `store` section of
`metrics.json` shows the rows by tier and role.

## Raw and llm side by side

The script `scripts/render_results.py` writes the table from the committed runs. It shows the run that
`history.toml` pins for each preset. The row `d2v3-raw` shows the first run with the default settings. The preset `d2v3-raw-chat` has no run under its own name, so its row says `no run yet`. The run of the profile is in the section [The chat-history profile (opt-in)](#the-chat-history-profile-opt-in). A row that says `no run yet` has no committed run. The table holds no
number that a committed run does not hold. Run the script again after you commit a run. The same
table is in [`results/RESULTS.md`](results/RESULTS.md).

<!-- results:begin modes benchmark=locomo presets=d2v3-raw,d2v3-raw-score,d2v3-raw-chat,d2v3-llm,d2v3-llm-score,raw-stronger -->
| Mode | Preset | Questions | Accuracy % | 95 percent interval | Write-path LLM calls | Write-path cost USD | Reader and judge cost USD | Total cost USD | Recall p50 / p95 ms | Run |
|---|---|---|---|---|---|---|---|---|---|---|
| raw | `d2v3-raw` | 1540 | 80.78 | 78.7 to 82.7 | 0 | 0.00 | 1.82 | 1.82 | 26.9 / 36.6 | `20261124-a986e17-d2v3-raw` |
| raw | `d2v3-raw-score` | 1540 | 80.32 | 78.3 to 82.2 | 0 | 0.00 | 1.82 | 1.82 | 57.9 / 92.2 (host not quiet) | `20261210-f27d66f-d2v3-raw-score` |
| raw | `d2v3-raw-chat` | no run yet | - | - | - | - | - | - | - | - |
| llm | `d2v3-llm` | 1540 | 84.48 | 82.6 to 86.2 | 411 | 0.45 | 1.64 | 2.09 | 42.8 / 64.0 (host not quiet) | `20261124-78be133-d2v3-llm` |
| llm | `d2v3-llm-score` | 1540 | 85.13 | 83.3 to 86.8 | 427 | 0.45 | 1.64 | 2.09 | 96.6 / 190.0 (host not quiet) | `20261210-f27d66f-d2v3-llm-score` |
| raw | `raw-stronger` (other models than its source) | 1540 | 88.44 | 86.7 to 89.9 | 0 | 0.00 | 29.94 | 29.94 | 25.8 / 33.5 (host not quiet) | `20261128-e165596-raw-stronger` |
<!-- results:end -->

The rows `d2v3-raw` and `d2v3-llm` show runs from before memtrunk-memory 0.28.0. Those runs packed in score order. The presets of these names now use the density packer. The section Packer comparison has their density runs: 77.66 percent in raw mode and 84.61 percent in consolidated mode. We kept the old pins, because a pin names the first run of a preset and a re-pin would change the canonical runs.

A `raw` run makes no write-path LLM call, and its reader and judge still call a model. The `llm`
store also holds about a second copy of each raw turn. Read the two scores with the note above.

## The metrics bundle

Every run writes `metrics.json` in a fixed, versioned form. The schema is
`benchmarks/_shared/metrics.schema.json`. `verify_results.py` checks the file of each committed run
against the schema. It fails on a missing key, a wrong type or a score that does not recompute from
`questions.jsonl`. A value that a run could not measure is `null` with a `nullReason` next to it. A
run that predates a measurement shows `not recorded`. No script fills in a number.

| Section | Content |
|---------|---------|
| `scores` | Accuracy with the Wilson interval, overall, by category and by split. Error counts. |
| `latencyMs` | Count, mean, p50, p90, p95, p99 and max for: the whole recall and each recall stage, the ingest steps, the consolidation and dedup calls, the reader, the judge and the whole chain of a question. A stage that did not run, or that ran and rounds to 0.000 ms, is left out of its own block. The ingest percentiles of a run with several cases come from a log-bucket histogram. The stat then has `approximate: true` and three significant figures. The resolution is 5 percent for times from 0.01 ms to 100,000 ms. A time outside that range counts in the first or last bucket, and a percentile never reads above the exact max. The mean and max are exact. The `approximate` flag is not tamper-evident: the exported files do not let a reader recompute the ingest percentiles. |
| `size` | Pool, kept and delivered rows, characters, and prompt, completion and thinking tokens. |
| `cost` | Tokens and USD for the summarizer, the reader and the judge, from the prices of your config. The meter figure is always `null`: the bundle does not read the loopback meter. |
| `calls` | Calls for each role, the write-path LLM calls, retries and failures. The write-path counts and costs are `null` with a reason when `summarizer_calls.jsonl` does not match the call count of the manifest, or when an ingest run did not complete. A run that you stopped and resumed has an ingest run that did not complete, so its write-path numbers stay `null` with that reason. This holds for `llm` runs. A `raw` run makes no call, so an open stage entry does not change its 0. |
| `store` | Rows by tier and role, digests, facts, procedures, database bytes, the embedding model, the ingest wall time. |
| `resources` | Peak memory of each stage, the CPU, the load average, the concurrent runners and `quietHost`. |
| `reproducibility` | The tree, the dataset hash, the preset, a hash of the settings, the prompt hashes, the seeds and the recall deadline (`recallDeadlineMs`, `recallDeadlineIsDefault` and `recallDeadlineSource`). A result from before the deadline fields has none of these keys. |

The latency numbers come from in-process timers. The latency of an LLM host is network-bound. A
latency run needs a quiet host.

The field `quietHost` is `true` when two things hold. The load average over 1 minute at the start of
the ingest and of the recall is below half of the CPU count. No other runner was running. The field
is `null` with a reason when a value is missing. A table then shows `(host load unknown)`.

`RESULTS.md` of each run shows every section as a marked table that `verify_results.py` renders again
from `metrics.json`.

## How the score is computed

The score is the accuracy of the judge: the number of CORRECT verdicts divided by the number of
questions that the run asked. `summary.json` holds the overall accuracy and the accuracy of each
category. The result directory holds the verdict of each question as a flag in `questions.jsonl`.

The interval of an accuracy is the Wilson 95 percent interval. The test of a paired difference is
the exact sign test (the exact McNemar test) on the questions where two runs differ. The interval of
a paired difference comes from 2,000 bootstrap resamples of the questions, with seed 7. All three
are in `../_shared/bench_stats.py`, and `verify_results.py` uses the same code.

## The chat-history profile (opt-in)

The chat-history profile is not the product default. It is opt-in and off unless you set it. It is
not tuned for coding sessions. For LoCoMo it is one setting: the keep floor of 30 rows with the gate
on. The preset `d2v3-raw-chat` states it. The gate alone decides the default size of the context.

The runs of the profile packed in score order. The preset now uses the density packer.

The run `20261128-b772bf6-d2v3-raw` ran before this preset existed. Its manifest records the keep
floor of 30 only, and it records the preset name `d2v3-raw`. The run of the profile scores 81.95 percent (1,262 of
1,540). The three runs with the default settings scored 1,244, 1,248 and 1,255 of 1,540. Their mean
is 1,249.0 (81.10 percent). The run of the profile is 0.8 points above that mean.

A pin of
`history.toml` must name a run that recorded the same preset as the pin key. So the pin of
`d2v3-raw` is the first run with the default settings, and the tables label the run of the profile.

The preset `d2v3-raw` has no product render. The row limit, the excerpt and the exempt turns do not
act on the reader input of LoCoMo. To turn the floor on, set `MEMORY_SELECTION_KEEP_FLOOR=30`, pass
`--keep-floor 30` to `qa_bench`, or use the preset `d2v3-raw-chat`.

The next table shows the run of the profile and the three runs with the default settings. The second
table pairs the run of the profile with the first run with the default settings on the same 1,540
questions. The difference is the run of the profile minus the default run.

<!-- results:begin history benchmark=locomo table=chat-locomo -->
| Run | All 1,540 questions | Reader prompt tokens per question, mean | Total cost USD | Write-path LLM calls |
|---|---|---|---|---|
| Chat-history profile (opt-in, not the product default), keep floor 30 (`20261128-b772bf6-d2v3-raw`) | 81.95% (1,262 of 1,540) [79.9, 83.8] | 8,091.7 | 1.83 | 0 |
| Shipped default, run 1 (`20261124-a986e17-d2v3-raw`) | 80.78% (1,244 of 1,540) [78.7, 82.7] | 8,085.8 | 1.82 | 0 |
| Shipped default, run 2 (`20261128-50365e2-d2v3-raw`) | 81.04% (1,248 of 1,540) [79.0, 82.9] | 8,085.8 | 1.83 | 0 |
| Shipped default, run 3 (`20261128-e165596-d2v3-raw`) | 81.49% (1,255 of 1,540) [79.5, 83.4] | 8,085.8 | 1.83 | 0 |
<!-- results:end -->

<!-- results:begin history benchmark=locomo table=chat-vs-default -->
| Scope (questions) | Shipped default, run 1 % | Chat-history profile (opt-in) % | Difference, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|
| All (1,540) | 80.78 | 81.95 | +1.17 [+0.06, +2.27] | 44 / 26 | 0.041 |
| Dev (788) | 81.35 | 81.98 | +0.63 [-0.89, +2.16] | 21 / 16 | 0.51 |
| Held-out (752) | 80.19 | 81.91 | +1.73 [+0.27, +3.32] | 23 / 10 | 0.035 |
| Multi-hop (282) | 66.31 | 69.50 | +3.19 [+0.00, +6.38] | 15 / 6 | 0.078 |
| Temporal (321) | 82.55 | 82.55 | +0.00 [-2.18, +2.18] | 7 / 7 | 1 |
| Open-domain (96) | 52.08 | 48.96 | -3.13 [-8.33, +2.08] | 2 / 5 | 0.45 |
| Single-hop (841) | 88.23 | 89.66 | +1.43 [+0.24, +2.73] | 20 / 8 | 0.036 |
<!-- results:end -->

The consolidated arm `d2v3-llm` was not run again. The committed run `20261128-e165596-d2v3-llm` has
168 of 1,540 blocks that keep 1 to 29 rows. The floor can add rows to at most those blocks. The row
limit, the excerpt and the exempt turns apply to captured turns only. So they change no digest row
and no fact row. The digest rows of the committed `llm` runs stay valid.

## Canonical results

These are the first runs that the one command made, with the default settings. Each run used the model `claude-haiku-5-5` for
the reader and the judge. The `llm` run used it for the summarizer too. Each run read all 1,540 questions of the categories 1 to 4
with reader prompt v3. The two runs differ in the write path only.

These runs ran before memtrunk-memory 0.28.0 and packed the rows in score order. The command below now uses the density packer. The subsection [Packer comparison](#packer-comparison-score-order-and-density-order) gives the runs of both packers.

```bash
benchmarks/locomo/run.sh --config benchmarks/locomo/config/llms.toml --preset d2v3-llm
benchmarks/locomo/run.sh --config benchmarks/locomo/config/llms.toml --preset d2v3-raw
```

| Run | Preset | Tree | Questions answered correctly |
|-----|--------|------|------------------------------|
| `20261124-78be133-d2v3-llm` | `d2v3-llm` | `78be133` | 1,301 of 1,540 (84.48 percent) |
| `20261124-a986e17-d2v3-raw` | `d2v3-raw` | `a986e17` | 1,244 of 1,540 (80.78 percent) |

The two runs came from two trees. The tree of the `raw` run holds the fix of an empty store in a raw
run. That fix changes the store location of a raw run with the selection on. The path of the `llm`
run already dropped the cached settings, so the fix leaves it unchanged. Each number is one run, so
read it with the noise note below. The section Repeat runs lists two more runs of each preset.

The side-by-side table in the next section gives the score with its 95 percent interval, the
write-path calls and the cost of each run. This table gives the score by scope.

<!-- results:begin history benchmark=locomo table=canon-scopes -->
| Scope (questions) | `d2v3-raw` % | `d2v3-llm` % |
|---|---|---|
| All (1,540) | 80.78 | 84.48 |
| Dev (788) | 81.35 | 83.76 |
| Held-out (752) | 80.19 | 85.24 |
| Multi-hop (282) | 66.31 | 76.60 |
| Temporal (321) | 82.55 | 83.18 |
| Open-domain (96) | 52.08 | 54.17 |
| Single-hop (841) | 88.23 | 91.08 |
<!-- results:end -->

The cost is the token cost. The script multiplies the prompt and the completion tokens of the
summarizer, the reader and the judge by the prices of the config: 0.10 USD for each million prompt
tokens and 0.50 USD for each million completion tokens. It does not cover the machine, the energy or
the download of the embedding model. The summarizer calls use the price of the reader.

<!-- results:begin history benchmark=locomo table=canon-cost -->
| Run | Write-path LLM calls | Summarizer USD | Reader USD | Judge USD | Total USD | Ingest wall time, s |
|---|---|---|---|---|---|---|
| `d2v3-raw` | 0 | 0.00 | 1.53 | 0.29 | 1.82 | 72.18 |
| `d2v3-llm` | 411 | 0.45 | 1.35 | 0.29 | 2.09 | 4460.86 |
<!-- results:end -->

The paired difference of `d2v3-llm` minus `d2v3-raw` on the same questions. "Gained" counts the
questions that only `d2v3-llm` answered correctly. "Lost" counts the questions that only `d2v3-raw`
answered correctly. The p value is the exact sign test.

<!-- results:begin history benchmark=locomo table=canon-pairs -->
| Scope (questions) | `d2v3-raw` % | `d2v3-llm` % | Difference, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|
| All (1,540) | 80.78 | 84.48 | +3.70 [+2.08, +5.32] | 112 / 55 | < 0.0001 |
| Dev (788) | 81.35 | 83.76 | +2.41 [+0.13, +4.57] | 50 / 31 | 0.045 |
| Held-out (752) | 80.19 | 85.24 | +5.05 [+2.79, +7.58] | 62 / 24 | < 0.0001 |
| Multi-hop (282) | 66.31 | 76.60 | +10.28 [+6.03, +14.54] | 36 / 7 | < 0.0001 |
| Temporal (321) | 82.55 | 83.18 | +0.62 [-2.80, +4.36] | 19 / 17 | 0.87 |
| Open-domain (96) | 52.08 | 54.17 | +2.08 [-7.29, +11.46] | 11 / 9 | 0.82 |
| Single-hop (841) | 88.23 | 91.08 | +2.85 [+0.95, +4.76] | 46 / 22 | 0.0049 |
<!-- results:end -->

Two runs with the same settings flip about 5 percent of the questions between them. See
[Statistics and noise](#statistics-and-noise).

The two corpora differ. The `raw` corpus holds one
row per turn. The `llm` corpus holds about two raw rows per turn plus the digests, the facts and the
procedures. These tables state what the numbers show. They make no claim about the reason.

The `d2v3-llm` run has the settings of the historical runs D2v3 (the headline run) and NZ (its
repeat), with one difference. The judge limit `max_tokens` is 1024 here and 4096 in those runs. No
judge reply was unparsed in either run. The pairs show where the new run sits:

<!-- results:begin history benchmark=locomo table=canon-history -->
| Pair | Accuracy of the first run | Accuracy of the second run | Difference, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|
| `d2v3-llm` (canonical) against D2v3 (historical, the headline run) | 83.90 | 84.48 | +0.58 [-0.58, +1.75] | 49 / 40 | 0.4 |
| `d2v3-llm` (canonical) against NZ (historical, the repeat of D2v3) | 84.48 | 84.48 | +0.00 [-1.17, +1.17] | 44 / 44 | 1 |
<!-- results:end -->

In this table, Difference is the second-run column minus the first-run column, in points. The Pair column names the second run first. A positive value means the second run scores higher.

**Latency and the host.** The latency numbers come from in-process timers. The latency of the reader
and the judge is network-bound, so the chain of a question depends on the endpoint. The field
`quietHost` says if the host was quiet. The `d2v3-raw` run had a quiet host. The `d2v3-llm` run did
not, because another runner was active on the machine. Read its latency numbers as indicative.

<!-- results:begin history benchmark=locomo table=canon-latency -->
| Run | Recall p50 ms | Recall p95 ms | Recall p99 ms | Question chain p50 ms | Question chain p95 ms | Question chain p99 ms |
|---|---|---|---|---|---|---|
| `d2v3-raw` | 26.93 | 36.57 | 52.97 | 3822.96 | 6833.60 | 8496.01 |
| `d2v3-llm` | 42.82 | 64.02 | 83.52 | 3564.81 | 6136.95 | 7476.63 |
<!-- results:end -->

<!-- results:begin history benchmark=locomo table=canon-host -->
| Run | quietHost | Other runners | Load 1 min at ingest start | Load 1 min at recall start | CPU cores | CPU |
|---|---|---|---|---|---|---|
| `d2v3-raw` | True | 0 | 2.93 | 4.29 | 11 | Apple M3 Pro |
| `d2v3-llm` | False | 1 | 5.21 | 3.02 | 11 | Apple M3 Pro |
<!-- results:end -->

The log of the `llm` run holds one line at the start of the recall stage. It says that no
summarizer endpoint is configured. The recall stage makes no write-path call, so the line does not
describe the ingest. The ingest made 411 write-path calls, and the `store` section of
`metrics.json` shows the digests, facts and procedures that they wrote.

A first raw run on tree `78be133` was invalid, because its store was empty. The runner now catches
an empty store before any paid call. That run is not part of these results.

## Results

This folder holds the historical runs that the READMEs quote. Each one is a result directory
`results/historical-<name>/`. A historical run came from an older tree, so nobody can repeat it
exactly. Its `run.json` says `historical: true`, and its `RESULTS.md` says so. A field that the run did
not record is `null` with the reason `not recorded`, or absent from the rows of `questions.jsonl`.
The rows of a historical run hold no delivered ids and no token pairs, to keep the directory small.
The runs `historical-d2v3`, `historical-nz`, `historical-v1` and `historical-v2` keep the delivered
ids, because the README counts the questions whose recalled rows match.

[`results/INDEX.md`](results/INDEX.md) lists every committed run. The side-by-side table of `raw` and
`llm` shows the two canonical runs. A historical run never fills it. The tables of [docs/benchmarks.md](../../docs/benchmarks.md) that quote a historical run are generated blocks.
`scripts/render_results.py` writes them from the committed rows, and `verify_results.py` renders them
again and compares. [`results/README.md`](results/README.md) explains the files of a result directory
and the marked tables. The cell name and the directory of each run are in
[`results/HISTORY.md`](results/HISTORY.md).

The text says so when this folder cannot reproduce a number. These are the costs from the meter
ledgers and the replay figures of the failure study. They also include the counts of replies that
refuse or answer, and figures that need the memory text of a store.

Compare two committed results with `compare_runs.py`:

```bash
python benchmarks/locomo/scripts/compare_runs.py RESULT_A RESULT_B
```

The table has one row for all questions, dev, held-out and each category. Each row shows the
accuracy of both runs and the difference with its interval. It shows the questions that only B got
right (gained) and that only A got right (lost). It also shows the sign test. Dev is the five conversations `conv-26`, `conv-41`, `conv-43`, `conv-47`
and `conv-49` (788 questions). Held-out is the other five (752 questions). The split does not change. Read
a difference as real only when its interval excludes 0 on all questions and the sign is the same on
dev and held-out.

## Recall deadline

The shipped recall deadline is 6 seconds. The setting is `MEMORY_RECALL_DEADLINE_MS`. The deadline
sets how long the gate may score. The gate also stops after 0.75 seconds at any deadline. A longer
deadline cannot remove a fallback that comes from this fixed cap.

When the gate does not finish in time, the recall falls back to the control ranking. The question answering arms refuse such a question.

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

A real run is paid. Run the estimate first. `run.sh` prints it before it asks. The estimate is a
range, and its upper bound is wide. The table shows what earlier runs cost. The numbers come from the
meters of those runs, which counted the tokens of each call. They are for `claude-haiku-5-5`. Another
model has another price.

| Step | Calls | Cost (USD) | Wall time |
|------|-------|-----------|-----------|
| Consolidated ingest (summarizer) of the A10 corpus | 415 | 0.46 | not timed apart |
| One cell: recall, read and judge of 1,540 questions (the repeat of D2v3) | 3,081 | 1.65 | 52 min |
| One whole run, ingest and cell, the A10 run | 3,496 | 1.72 | 2 h 08 min |

The meter ledgers of these runs are not committed, so the costs and the wall times are not
reproducible from this folder. The wall times depend on your endpoint and its rate limits. The runner
sends at most 60 requests a minute by default, and 3,080 calls at that pace need 51 minutes. The
preflight makes a few fixed calls. We did not measure its cost. The canonical runs above give
measured costs and wall times of one run for each mode.

Disk and hardware. Recall runs on the CPU. The embedding model is an ONNX model of about 158 MB.
Each consolidated store took 54 to 58 MB on disk. We did not measure memory use or the CPU time
of the ingest. The cost of the reader and the judge rests on your endpoint, not on your machine.

## Repeat runs

One run is one estimate. This section lists every committed run of the two presets `d2v3-raw` and
`d2v3-llm`. Each preset has three runs. Each run made its own store.

The last two rows of each table
give the mean and the range of the runs. The range runs from the lowest to the highest count of
correct answers. A run after the first run has its paired counts against the first run. The p value
is the exact sign test.

The spread of the runs shows the noise of one run. A difference inside that spread is not the
effect of a change. The section Canonical results keeps the first run of each preset with the default settings. The mean does
not replace that run.

The two first runs predate the recall deadline field. Their manifests record no deadline. The five
runs with an id that starts with `20261128` used a recall deadline of 60 seconds. Their manifests
record it. The shipped deadline is 6 seconds. This changes no product default.

The column Quiet host
comes from `metrics.json`. Other jobs ran on the host during some runs. The column Other runners
counts them.

The run `20261128-50365e2-d2v3-raw` carries the id of the commit `50365e2`. Its manifest records
the tree `e165596`, which is the next commit. That commit changes the handling of copies and twins
of stronger-model runs, the verifier, the ignore rules and the README texts. This run is a fresh
run. It is neither a copy nor a twin.

### D2v3 raw, shipped default

The section [The chat-history profile (opt-in)](#the-chat-history-profile-opt-in) has the run with the opt-in chat-history profile.

<!-- results:begin history benchmark=locomo table=repeats-d2v3-raw -->
| Run | Tree | Corpus | Quiet host | Other runners | Correct | Accuracy % | Gained / lost against the first run | p |
|---|---|---|---|---|---|---|---|---|
| `20261124-a986e17-d2v3-raw` | `a986e17` | own ingest | True | 0 | 1,244 of 1,540 | 80.78 |  |  |
| `20261128-50365e2-d2v3-raw` | `e165596` | own ingest | False | 2 | 1,248 of 1,540 | 81.04 | 38 / 34 | 0.72 |
| `20261128-e165596-d2v3-raw` | `e165596` | own ingest | False | 7 | 1,255 of 1,540 | 81.49 | 42 / 31 | 0.24 |
| Mean of 3 runs |  |  |  |  | 1,249.0 | 81.10 |  |  |
| Range, minimum to maximum |  |  |  |  | 1,244 to 1,255 | 80.78 to 81.49 |  |  |
<!-- results:end -->

The three runs score 1,244, 1,248 and 1,255 of 1,540. The mean is 1,249.0 and the range is 1,244 to
1,255. Neither later run differs from the first run at the 0.05 level.

### D2v3 llm

<!-- results:begin history benchmark=locomo table=repeats-d2v3-llm -->
| Run | Tree | Corpus | Quiet host | Other runners | Correct | Accuracy % | Gained / lost against the first run | p |
|---|---|---|---|---|---|---|---|---|
| `20261124-78be133-d2v3-llm` | `78be133` | own ingest | False | 1 | 1,301 of 1,540 | 84.48 |  |  |
| `20261128-e165596-d2v3-llm` | `e165596` | own ingest | False | 1 | 1,305 of 1,540 | 84.74 | 51 / 47 | 0.76 |
| `20261128-e165596-d2v3-llm-2` | `e165596` | own ingest | False | 6 | 1,295 of 1,540 | 84.09 | 52 / 58 | 0.63 |
| Mean of 3 runs |  |  |  |  | 1,300.3 | 84.44 |  |  |
| Range, minimum to maximum |  |  |  |  | 1,295 to 1,305 | 84.09 to 84.74 |  |  |
<!-- results:end -->

The three runs score 1,301, 1,305 and 1,295 of 1,540. The mean is 1,300.3 and the range is 1,295 to
1,305. Neither later run differs from the first run at the 0.05 level. The run
`20261128-e165596-d2v3-llm-2` is the second run on the tree `e165596`.

### Packer comparison: score order and density order

This section compares the score packer with the density packer on all 1,540 questions of the categories 1 to 4. The score packer takes the rows in gate order, best probability first, and the block lists them by time. The density packer takes the rows with the most probability for each character first, and the block lists them in that density order. Both fill the same character budget. Each mode has three runs of each packer. The two packers of one mode read the same store. The settings in the two manifests differ in the packer mode only.

The runs use reader prompt v3, the speaker names, the gate on and the default settings. They ran on the tree `f27d66f` with memtrunk-memory 0.28.0. The reader and the judge are `claude-haiku-5-5`. The presets are `d2v3-raw-score`, `d2v3-raw`, `d2v3-llm-score` and `d2v3-llm`. The density presets are also the presets of the older runs above. The older runs did not record a packer mode, and memtrunk-memory before 0.28.0 packed in score order. The host was not quiet in any of the 12 runs.

The first score run of each mode made the store. The run of the raw mode is `20261210-f27d66f-d2v3-raw-score`. The run of the llm mode made 427 summarizer calls.

The other five runs of the mode read that store with `qa_bench --from-run`. Their manifests name the source as `raw-s1` or `cons-s1`. This is the id that the run had on the host. `raw-s1` is `20261210-f27d66f-d2v3-raw-score`, and `cons-s1` is `20261210-f27d66f-d2v3-llm-score`.

The manifest records the hash of the source manifest before the export redacted the header names. So the recorded hash (`27d23d9` and `7fac0c1`) does not match the committed manifest (`ae7dca3` and `08f2440`). The verifier checks a hash only when the source directory has the name in `from_run`, and here it has not.

The manifests record a recall deadline of 60 seconds and a reader limit of 4,096 tokens, as the runs of `20261128` do. The presets set neither value. To repeat a run, set `MEMTRUNK_QA_READER_MAX_TOKENS=4096`, which the example config sets as `max_tokens`. Set the 60-second recall deadline as the section [Recall deadline](#recall-deadline) says. The manifests record a judge limit of 1,024 tokens. Keep that value.

The two build runs started at 14:55 UTC. The other ten runs started in two batches of five, at about 17:51 and 18:50 UTC, on the same host. In the raw mode, the two runs with number 2 ran in the first batch. The two runs with number 3 ran in the second batch. In the llm mode, the two runs with number 2 ran in different batches.

We added two analyses after we saw the counts. The first is the sign test on the number of correct runs of each question. The second counts the questions that are correct in all three runs of one packer and wrong in all three runs of the other. They are not planned tests.

#### Raw mode

<!-- results:begin history benchmark=locomo table=packer-raw-repeats-score -->
| Run | Tree | Corpus | Quiet host | Other runners | Correct | Accuracy % | Gained / lost against the first run | p |
|---|---|---|---|---|---|---|---|---|
| `20261210-f27d66f-d2v3-raw-score` | `f27d66f` | own ingest | False | 1 | 1,237 of 1,540 | 80.32 |  |  |
| `20261210-f27d66f-d2v3-raw-score-2` | `f27d66f` | `raw-s1` | False | 4 | 1,252 of 1,540 | 81.30 | 47 / 32 | 0.11 |
| `20261210-f27d66f-d2v3-raw-score-3` | `f27d66f` | `raw-s1` | False | 4 | 1,240 of 1,540 | 80.52 | 45 / 42 | 0.83 |
| Mean of 3 runs |  |  |  |  | 1,243.0 | 80.71 |  |  |
| Range, minimum to maximum |  |  |  |  | 1,237 to 1,252 | 80.32 to 81.30 |  |  |
<!-- results:end -->

<!-- results:begin history benchmark=locomo table=packer-raw-repeats-density -->
| Run | Tree | Corpus | Quiet host | Other runners | Correct | Accuracy % | Gained / lost against the first run | p |
|---|---|---|---|---|---|---|---|---|
| `20261210-f27d66f-d2v3-raw` | `f27d66f` | `raw-s1` | False | 4 | 1,190 of 1,540 | 77.27 |  |  |
| `20261210-f27d66f-d2v3-raw-2` | `f27d66f` | `raw-s1` | False | 4 | 1,201 of 1,540 | 77.99 | 45 / 34 | 0.26 |
| `20261210-f27d66f-d2v3-raw-3` | `f27d66f` | `raw-s1` | False | 4 | 1,197 of 1,540 | 77.73 | 51 / 44 | 0.54 |
| Mean of 3 runs |  |  |  |  | 1,196.0 | 77.66 |  |  |
| Range, minimum to maximum |  |  |  |  | 1,190 to 1,201 | 77.27 to 77.99 |  |  |
<!-- results:end -->

The score packer has 1,237, 1,252 and 1,240 of 1,540 correct. The mean is 1,243.0, or 80.71 percent. The Wilson 95 percent interval of the mean at 1,540 questions is 78.7 to 82.6 percent. The density packer has 1,190, 1,201 and 1,197 correct. The mean is 1,196.0, or 77.66 percent, with the interval 75.5 to 79.7 percent. The paired tables below put the score packer first. A question that only the density packer answers is a gain.

<!-- results:begin history benchmark=locomo table=packer-raw-paired-1 -->
| Scope (questions) | Score packer, run 1 % | Density packer, run 1 % | Difference, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|
| All (1,540) | 80.32 | 77.27 | -3.05 [-4.55, -1.56] | 54 / 101 | 0.0002 |
| Dev (788) | 79.95 | 77.41 | -2.54 [-4.70, -0.25] | 30 / 50 | 0.033 |
| Held-out (752) | 80.72 | 77.13 | -3.59 [-5.72, -1.33] | 24 / 51 | 0.0024 |
| Multi-hop (282) | 67.73 | 64.18 | -3.55 [-7.45, +0.35] | 11 / 21 | 0.11 |
| Temporal (321) | 80.06 | 76.64 | -3.43 [-6.54, -0.31] | 9 / 20 | 0.061 |
| Open-domain (96) | 48.96 | 44.79 | -4.17 [-11.46, +3.12] | 5 / 9 | 0.42 |
| Single-hop (841) | 88.23 | 85.61 | -2.62 [-4.76, -0.59] | 29 / 51 | 0.018 |
<!-- results:end -->

<!-- results:begin history benchmark=locomo table=packer-raw-paired-2 -->
| Scope (questions) | Score packer, run 2 % | Density packer, run 2 % | Difference, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|
| All (1,540) | 81.30 | 77.99 | -3.31 [-4.81, -1.75] | 51 / 102 | < 0.0001 |
| Dev (788) | 81.73 | 78.30 | -3.43 [-5.58, -1.40] | 23 / 50 | 0.0021 |
| Held-out (752) | 80.85 | 77.66 | -3.19 [-5.72, -0.93] | 28 / 52 | 0.0097 |
| Multi-hop (282) | 67.02 | 63.83 | -3.19 [-6.74, +0.35] | 9 / 18 | 0.12 |
| Temporal (321) | 82.55 | 78.50 | -4.05 [-7.48, -0.62] | 10 / 23 | 0.035 |
| Open-domain (96) | 51.04 | 48.96 | -2.08 [-8.33, +4.17] | 4 / 6 | 0.75 |
| Single-hop (841) | 89.06 | 85.85 | -3.21 [-5.23, -1.19] | 28 / 55 | 0.004 |
<!-- results:end -->

<!-- results:begin history benchmark=locomo table=packer-raw-paired-3 -->
| Scope (questions) | Score packer, run 3 % | Density packer, run 3 % | Difference, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|
| All (1,540) | 80.52 | 77.73 | -2.79 [-4.48, -1.23] | 60 / 103 | 0.00094 |
| Dev (788) | 80.96 | 77.66 | -3.30 [-5.46, -1.02] | 31 / 57 | 0.0073 |
| Held-out (752) | 80.05 | 77.79 | -2.26 [-4.52, +0.00] | 29 / 46 | 0.064 |
| Multi-hop (282) | 66.31 | 65.25 | -1.06 [-5.32, +2.84] | 16 / 19 | 0.74 |
| Temporal (321) | 81.31 | 77.57 | -3.74 [-7.48, -0.31] | 10 / 22 | 0.05 |
| Open-domain (96) | 53.12 | 44.79 | -8.33 [-15.62, -1.04] | 3 / 11 | 0.057 |
| Single-hop (841) | 88.11 | 85.73 | -2.38 [-4.40, -0.36] | 31 / 51 | 0.035 |
<!-- results:end -->

On the raw mode the density packer scores significantly lower than the score packer. In run 1 the counts are 54 gained and 101 lost, with p 0.0002. They are 51 and 102 in run 2, with p below 0.0001. They are 60 and 103 in run 3, with p 0.0009. Each test has 1,540 questions.

A question counts as correct in the majority when at least two of its three runs are correct. The majority has 1,243 correct for the score packer and 1,188 for the density packer. The density packer alone answers 46 questions and the score packer alone answers 101. The exact sign test gives p below 0.0001. The sign test on the number of correct runs of each question gives p below 0.0001. The score packer is higher on 155 questions, the density packer on 89, and 1,296 are equal.

Forty-six questions are correct in all three score runs and wrong in all three density runs. Eighteen questions go the other way. An exact sign test on these two counts gives p 0.0006. We chose these counts after we saw the data, so we do not read p 0.0006 as proof. This is a post hoc analysis.

The density packer delivers more rows. The mean over the three runs is 122.4 rows for each question, against 109.2 for the score packer. The medians are 126 and 111. The mean block has 24,668 characters for the density packer and 24,675 for the score packer.

Run 1 alone has 122.43 and 109.27 rows, and 24,670 and 24,691 characters. The longest block has 25,440 characters for both. The packers deliver the same rows in 51, 127 and 132 of 1,540 questions in runs 1 to 3. We did not test why more rows go with a lower score.

The density packer is lower in all four categories. The means of three runs are 181.7 against 189.0 in multi-hop (282 questions) and 249.0 against 261.0 in temporal (321). They are 44.3 against 49.0 in open-domain (96) and 721.0 against 744.0 in single-hop (841). The tables give an uncorrected p for each of the seven scopes of each run. We did not correct for that. A direction in one category is not evidence.

#### Consolidated mode

<!-- results:begin history benchmark=locomo table=packer-llm-repeats-score -->
| Run | Tree | Corpus | Quiet host | Other runners | Correct | Accuracy % | Gained / lost against the first run | p |
|---|---|---|---|---|---|---|---|---|
| `20261210-f27d66f-d2v3-llm-score` | `f27d66f` | own ingest | False | 1 | 1,311 of 1,540 | 85.13 |  |  |
| `20261210-f27d66f-d2v3-llm-score-2` | `f27d66f` | `cons-s1` | False | 4 | 1,303 of 1,540 | 84.61 | 26 / 34 | 0.37 |
| `20261210-f27d66f-d2v3-llm-score-3` | `f27d66f` | `cons-s1` | False | 4 | 1,312 of 1,540 | 85.19 | 26 / 25 | 1 |
| Mean of 3 runs |  |  |  |  | 1,308.7 | 84.98 |  |  |
| Range, minimum to maximum |  |  |  |  | 1,303 to 1,312 | 84.61 to 85.19 |  |  |
<!-- results:end -->

<!-- results:begin history benchmark=locomo table=packer-llm-repeats-density -->
| Run | Tree | Corpus | Quiet host | Other runners | Correct | Accuracy % | Gained / lost against the first run | p |
|---|---|---|---|---|---|---|---|---|
| `20261210-f27d66f-d2v3-llm` | `f27d66f` | `cons-s1` | False | 4 | 1,301 of 1,540 | 84.48 |  |  |
| `20261210-f27d66f-d2v3-llm-2` | `f27d66f` | `cons-s1` | False | 4 | 1,301 of 1,540 | 84.48 | 37 / 37 | 1 |
| `20261210-f27d66f-d2v3-llm-3` | `f27d66f` | `cons-s1` | False | 4 | 1,307 of 1,540 | 84.87 | 39 / 33 | 0.56 |
| Mean of 3 runs |  |  |  |  | 1,303.0 | 84.61 |  |  |
| Range, minimum to maximum |  |  |  |  | 1,301 to 1,307 | 84.48 to 84.87 |  |  |
<!-- results:end -->

The score packer has 1,311, 1,303 and 1,312 of 1,540 correct. The mean is 1,308.7, or 84.98 percent, with the Wilson 95 percent interval 83.1 to 86.7 percent. The density packer has 1,301, 1,301 and 1,307 correct. The mean is 1,303.0, or 84.61 percent, with the interval 82.7 to 86.3 percent.

<!-- results:begin history benchmark=locomo table=packer-llm-paired-1 -->
| Scope (questions) | Score packer, run 1 % | Density packer, run 1 % | Difference, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|
| All (1,540) | 85.13 | 84.48 | -0.65 [-1.95, +0.58] | 47 / 57 | 0.38 |
| Dev (788) | 84.90 | 84.26 | -0.63 [-2.54, +1.27] | 27 / 32 | 0.6 |
| Held-out (752) | 85.37 | 84.71 | -0.66 [-2.39, +1.06] | 20 / 25 | 0.55 |
| Multi-hop (282) | 81.56 | 78.01 | -3.55 [-7.80, +0.71] | 13 / 23 | 0.13 |
| Temporal (321) | 82.87 | 82.87 | +0.00 [-2.18, +2.49] | 7 / 7 | 1 |
| Open-domain (96) | 50.00 | 47.92 | -2.08 [-9.38, +5.21] | 6 / 8 | 0.79 |
| Single-hop (841) | 91.20 | 91.44 | +0.24 [-1.19, +1.78] | 21 / 19 | 0.87 |
<!-- results:end -->

<!-- results:begin history benchmark=locomo table=packer-llm-paired-2 -->
| Scope (questions) | Score packer, run 2 % | Density packer, run 2 % | Difference, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|
| All (1,540) | 84.61 | 84.48 | -0.13 [-1.36, +1.10] | 46 / 48 | 0.92 |
| Dev (788) | 84.77 | 83.76 | -1.02 [-2.66, +0.63] | 21 / 29 | 0.32 |
| Held-out (752) | 84.44 | 85.24 | +0.80 [-0.93, +2.53] | 25 / 19 | 0.45 |
| Multi-hop (282) | 78.01 | 77.30 | -0.71 [-4.96, +3.55] | 16 / 18 | 0.86 |
| Temporal (321) | 83.80 | 83.80 | +0.00 [-2.18, +2.18] | 6 / 6 | 1 |
| Open-domain (96) | 52.08 | 51.04 | -1.04 [-7.29, +5.21] | 4 / 5 | 1 |
| Single-hop (841) | 90.84 | 90.96 | +0.12 [-1.31, +1.55] | 20 / 19 | 1 |
<!-- results:end -->

<!-- results:begin history benchmark=locomo table=packer-llm-paired-3 -->
| Scope (questions) | Score packer, run 3 % | Density packer, run 3 % | Difference, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|
| All (1,540) | 85.19 | 84.87 | -0.32 [-1.56, +0.91] | 45 / 50 | 0.68 |
| Dev (788) | 85.03 | 84.39 | -0.63 [-2.28, +1.02] | 21 / 26 | 0.56 |
| Held-out (752) | 85.37 | 85.37 | +0.00 [-1.86, +1.73] | 24 / 24 | 1 |
| Multi-hop (282) | 79.79 | 78.37 | -1.42 [-5.67, +2.48] | 15 / 19 | 0.61 |
| Temporal (321) | 84.11 | 83.18 | -0.93 [-3.12, +0.93] | 4 / 7 | 0.55 |
| Open-domain (96) | 50.00 | 50.00 | +0.00 [-7.29, +6.25] | 6 / 6 | 1 |
| Single-hop (841) | 91.44 | 91.68 | +0.24 [-1.31, +1.55] | 20 / 18 | 0.87 |
<!-- results:end -->

On the consolidated mode the data show no difference at the 0.05 level. In run 1 the counts are 47 gained and 57 lost, with p 0.38. They are 46 and 48 in run 2, with p 0.92. They are 45 and 50 in run 3, with p 0.68. The direction is slightly lower for the density packer in each run. The tests cannot show that the two packers are equal.

The majority has 1,311 correct for the score packer and 1,305 for the density packer. The density packer alone answers 40 questions and the score packer alone answers 46. The exact sign test gives p 0.59. The sign test on the number of correct runs of each question gives p 0.87. The score packer is higher on 82 questions, the density packer on 79, and 1,379 are equal.

Eighteen questions are correct in all three score runs and wrong in all three density runs. Nine questions go the other way. An exact sign test on these two counts gives p 0.12. We chose these counts after we saw the data. This is a post hoc analysis.

The density packer delivers 94.8 rows for each question on average, and the score packer delivers 78.0. The medians are 104 and 85. The mean block has 22,257 characters for the density packer and 22,256 for the score packer. The longest block has 25,440 characters for both. The packers deliver the same rows in 463, 466 and 472 of 1,540 questions in runs 1 to 3.

The means of three runs for the density packer and the score packer are 219.7 and 225.0 in multi-hop. They are 47.7 and 48.7 in open-domain, and 267.3 and 268.3 in temporal. In single-hop they are 768.3 and 766.7, so the density packer is higher by 1.7 questions there. The tables give an uncorrected p for each of the seven scopes of each run. We did not correct for that. A direction in one category is not evidence.

#### What this comparison does not show

The last published runs of the raw mode are `20261124-a986e17-d2v3-raw`, `20261128-50365e2-d2v3-raw` and `20261128-e165596-d2v3-raw`. They have 1,244, 1,248 and 1,255 correct. The last published runs of the llm mode are `20261124-78be133-d2v3-llm`, `20261128-e165596-d2v3-llm` and `20261128-e165596-d2v3-llm-2`. They have 1,301, 1,305 and 1,295 correct. These runs used memtrunk-memory 0.16.1 and 0.18.1, older stores and the score order. So the old and the new numbers are a rough guide. The fair comparison is the density packer against the score packer inside one mode.

The comparison covers one dataset, one reader and one judge. A result on LongMemEval does not carry over to LoCoMo, and the reverse is also true. The [LongMemEval README](../longmemeval/README.md#packer-comparison-score-order-and-density-order) has the other corpus.

## Stronger models

The score depends on the reader and the judge model. The headline rows use `claude-haiku-5-5` for
both. The run `raw-stronger` and its source packed in score order. The preset now uses the density packer. A stronger-model row is never the headline. The mode table shows it only through its pin in
`history.toml`, with the label "other models than its source".

A stronger-model run is a corpus copy. It copies the store of an earlier run. So it has the same
recall and the same question ids. Only the reader and the judge model change. The manifest records
`modelDifference`. The reader prompt and the judge template are the same as in the Haiku run.

The stronger-model run reads and judges with `claude-sonnet-5-5`, at 2.00 and 10.00 USD per million
tokens. The Haiku runs cost 0.10 and 0.50 USD per million tokens. The run
`20261128-e165596-raw-stronger` copies the store of `20261128-50365e2-d2v3-raw`. The table pairs the
two runs.

<!-- results:begin history benchmark=locomo table=stronger -->
| Run | Reader and judge | All 1,540 questions | Reader prompt tokens per question, mean | Total cost USD | Compared with | Paired difference, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|---|---|---|
| `20261128-50365e2-d2v3-raw` | `claude-haiku-5-5` | 81.04% (1,248 of 1,540) [79.0, 82.9] | 8,085.8 | 1.83 |  |  |  |  |
| `20261128-e165596-raw-stronger` | `claude-sonnet-5-5` | 88.44% (1,362 of 1,540) [86.7, 89.9] | 8,082.8 | 29.94 | `20261128-50365e2-d2v3-raw` | +7.40 [+5.78, +8.90] | 134 / 20 | < 0.0001 |
<!-- results:end -->

In this table, Paired difference is the row minus the Compared with run, in points, and a positive value means the row scores higher.

The Sonnet run scores 1,362 of 1,540 and the Haiku run scores 1,248. The Sonnet run gains 134
questions and loses 20. The paired difference is +7.40 points.

At these prices the Sonnet run costs 29.94 USD and the Haiku run costs 1.83 USD. The cost is the
tokens times the price of the config. The LongMemEval gate-on row gains little in the same pairing. The
[LongMemEval README](../longmemeval/README.md#stronger-models) has that table. The committed files
do not show why the gains differ.

The manifests of both stronger-model runs record `preflight.passed` as false. The file
`preflight.json` of each run directory holds `passed: true`. That file is not committed. The cause is
not decided yet.

## Statistics and noise

One run is one draw. The repeat of the headline run recalls, reads and judges again with the same
settings. The tables give the two runs, the pair by split, and the recalled rows of the two runs.

<!-- results:begin history benchmark=locomo table=noise -->
| Cell | Settings | Accuracy and 95% interval | Compared with | Paired difference | Gained / lost | p |
|---|---|---|---|---|---|---|
| D2v3 | gate on, `k` 150, cap 0, constant 10, `--speakers name`, captions, v3 | 83.90% (1,292) [82.0, 85.6] |  |  |  |  |
| NZ (repeat of D2v3) | as D2v3 | 84.48% (1,301) [82.6, 86.2] | D2v3 | +0.58 [-0.52, +1.69] | 44 / 35 | 0.37 |
<!-- results:end -->

In this table, Paired difference is NZ minus D2v3, in points, and a positive value means NZ scores higher.

<!-- results:begin history benchmark=locomo table=noise-scopes -->
| Scope (questions) | D2v3 % | NZ % | Difference, 95% interval | Gained / lost | p |
|---|---|---|---|---|---|
| All (1,540) | 83.90 | 84.48 | +0.58 [-0.52, +1.69] | 44 / 35 | 0.37 |
| Dev (788) | 82.99 | 83.76 | +0.76 [-0.89, +2.41] | 25 / 19 | 0.45 |
| Held-out (752) | 84.84 | 85.24 | +0.40 [-1.06, +1.99] | 19 / 16 | 0.74 |
| All, without the 79 ids of the gold notes (1,461) | 88.43 | 88.43 | +0.00 [-1.03, +1.10] | 35 / 35 | 1 |
<!-- results:end -->

In this table, Difference is the NZ column minus the D2v3 column, in points, and a positive value means NZ scores higher.

<!-- results:begin history benchmark=locomo table=noise-recall -->
| Pair | Questions | Same recalled rows | Different recalled rows | Flips among the different |
|---|---|---|---|---|
| D2v3 and NZ | 1540 | 1,405 | 135 | 3 |
<!-- results:end -->

The questions that flip between the two runs are the gained and the lost questions together. The
recalled rows are the same for most questions. A few questions with other recalled rows flip. So
almost all flips come from the reader and the judge.

So a difference of less than about 1 point on all questions cannot be told from run-to-run noise.
The paired interval is about 1.1 points wide on each side over all questions, and about 1.6 on the
dev split alone. This is one pair of runs of one cell. It does not give the noise of another cell. A
new ingest adds more variation, because the digests change. [docs/benchmarks.md](../../docs/benchmarks.md) describes this
study in the section "How much one run varies".

## Known gold answer errors

A failure study read the 248 questions that the headline run answered wrongly. It found ids whose
gold answer is wrong. It also found ids whose gold answer is an inference that no system could
know. The study is not part of this repository, and its replay figures are not reproducible from this
folder.

The file [`results/locomo_label_notes.csv`](results/locomo_label_notes.csv) lists these ids. A row
has four columns: `id`, `conversation`, `category` and `kind`. The kind is `wrong_gold` or
`unknowable_gold`. The file holds no question text and no gold text. The table counts the ids by kind
and by category. `verify_results.py` renders it again from the file, and it checks that every id is
a question of the historical runs:

<!-- results:begin gold-notes benchmark=locomo -->
| Kind | Ids | multi-hop | temporal | open-domain | single-hop |
|---|---|---|---|---|---|
| `wrong_gold` | 52 | 15 | 13 | 10 | 14 |
| `unknowable_gold` | 27 | 11 | 4 | 11 | 1 |
| total | 79 | 26 | 17 | 21 | 15 |
<!-- results:end -->

```bash
python benchmarks/locomo/scripts/verify_results.py
```

The command also recomputes the scores of the runs without these ids. The last row of the pair table
in the section on noise is that computation: `All, without the 79 ids of the gold notes`.

These limits apply to the study:

- It read one run, the first run of the headline row.
- It read 40 of the 83 single-hop failures. It did not read the other 43. The counts for single-hop
  are an estimate from that sample.
- A doubtful gold answer is a judgment of the reader of the study. Others may judge it differently.

The ids of the file and the questions that flip between the two runs are different sets.

## Limitations

- The runner calls the public tools in process. It does not run through the proxy or through the
  `/mcp` server of a client. A real coding agent uses other paths.
- The run measures the open package. It does not measure any add-on that this repository does not
  ship.
- The benchmark measures question answering with a reader and a judge. It does not measure latency,
  cost per task or memory growth.
- LongMemEval_S is not measured here. See [`../longmemeval/README.md`](../longmemeval/README.md).
- Each cell is one run. A single run has the noise that the section above describes.
- The reader and the judge are the same model in the headline rows. We did not measure if this
  changes the score.
- Prompt v3 raises the score on the categories 1 to 4 and lowers the correct refusals of category 5.

## Troubleshooting

| Message or symptom | What to do |
|--------------------|------------|
| `cannot import: memtrunk_benchmarks, ...` | Install the package as the quick start shows. Run the script from the environment. |
| `key_file ... does not exist` | Check the path in `config/llms.toml`. A leading `~` is expanded. |
| `key_file ... is readable by other users` | Run `chmod 600` on the key file. The script refuses a wider mode, and so does the runner. |
| `[reader] protocol must be anthropic` | The consolidated presets need the anthropic protocol for the summarizer. |
| The preflight stops with a model name problem | The served model must equal the name in the config. A name such as `claude-haiku-5-50` for the request `claude-haiku-5-5` stops the run. Use the exact name, a snapshot name or the name plus `-latest`. |
| The preflight stops because a reply holds only thinking | Raise `max_tokens` in the config. The headline run used 4096. |
| HTTP 429 or 529 | The runner repeats a failing call up to 5 times with a growing wait. If the stage still fails, run the same command again. It resumes and skips every complete row. |
| `another chain ... holds this run directory` | A chain of this run is running. Use `run.sh --status`. If no such process exists, remove the lock file that the message names. |
| `the chain stopped before it finished` | Read the last log lines that the message prints. Fix the cause. Run the same command again to resume. |
| `run.sh refused to start` or a refused option | A preset cannot set `--out`, `--dataset`, `--yes`, `--resume`, `--stages`, `--from-run` or `--grid`. The runner script refuses `--from-run` and `--grid`. |
| `--resume: the setting ... differs from the stored run` | You changed a setting between two starts of one run. Start a new run, or restore the setting. |
| `the work tree has changes` | Commit your changes, or pass `--allow-dirty`. |
| `the exported result fails its own check` | Do not commit that result. Open an issue with the output. |
| `SHA-256 mismatch` from the fetch script | The file at the source changed, or the download broke. The script wrote nothing. Try again. If it repeats, open an issue. |

## Submit a run

Open an issue or a pull request with the result directory
`benchmarks/locomo/results/<run-id>/` and its row in `results/INDEX.md`. Say which models and
which endpoint family you used. Do not name your host. These checks apply:

- `python benchmarks/locomo/scripts/verify_results.py` passes.
- The directory holds no dataset text, no key and no local path.
- The run id names a commit that exists in this repository, and the preset is one of the presets
  here. A run id that ends with `-dirty` names a tree that nobody can recreate, so maintainers will
  ask for a clean run.
- The manifest names the models, the prompt hashes and the recall settings of the run.

## Files in this folder

| Path | Purpose |
|------|---------|
| `run.sh` | The one command. |
| `config/llms.example.toml` | The model config. Each field has a comment. |
| `config/presets/*.toml` | The flags and the environment of each preset. |
| `scripts/fetch_dataset.sh`, `scripts/locomo10.sha256` | The dataset download and its pinned hash. |
| `scripts/*.py` | The entries of the shared scripts in `../_shared/`: `collect_env.py`, `export_run.py`, `verify_results.py`, `compare_runs.py` and `render_results.py`. |
| `../_shared/bench_run.py` | The steps behind `run.sh`. |
| `../_shared/bench_stats.py` | The statistics of the tables and of the paired comparison. |
| `results/` | The committed evidence, `results/README.md` and `results/INDEX.md`. |
| `runs/`, `data/` | Local only. Git ignores both. |
