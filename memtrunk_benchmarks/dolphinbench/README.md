# DolphinBench runner

This package runs MemTrunk memory on [DolphinBench](https://dolphinbench.ai/), an agent-memory
benchmark by mem0. An agent must keep a rule from a long dated history and apply it later without a
reminder. The runner plugs into the official DolphinBench flow as an adapter and adds a spend ceiling,
a resumable chain and a results folder.

Status: not run yet. No result exists.

## What this result is and is not

> **WARNING. Read this before you compare any number.**
>
> - This runner is not like-for-like with any leaderboard row.
> - It has its own agent loop and system prompt.
> - It uses `claude-haiku-5-5` with thinking disabled and its own hook-style memory.
> - It has no control arm without memory, so it cannot show what memory adds in this harness.
> - A partial result is never comparable with the leaderboard.
> - You decide about any upload. Upload is a manual step on the DolphinBench website. This tool
>   never uploads.

## The benchmark

The facts below come from the DolphinBench repository and its dataset card. The paper is
[arXiv 2609.24971](https://arxiv.org/abs/2609.24971). This package cites it and did not check it.

- Three personas hold 13,539 dated history messages: `morgan` 3,400, `alex` 5,011 and `riley` 5,128.
- Each persona has 200 tests. The release has 600 tests and 1,920 checks. 610 checks are model-judged.
- Simulated Slack, email and calendar tools run as local MCP servers.
- Grading checks the tool, the target and the content of each call. A test passes only when all of
  its checks pass.
- The judge is Azure `gpt-5.6-sol` at medium reasoning. The official runner refuses another judge.
  585 of the 600 tests have a model-judged check. 15 do not.

### Leaderboard rows as reported by the project

These rows are as reported by the DolphinBench project at commit `81cb6f8`. They were not re-run
here. Each row names the harness and the model of that row. This runner uses neither.

| Harness | Model | Memory | Passed of 600 |
|---|---|---|---|
| Hermes | gpt-5.6-luna | Mem0 | 424 (70.7%) |
| Hermes | gpt-5.6-luna | Hindsight | 417 (69.5%) |
| Hermes | gpt-5.6-luna | Honcho | 411 (68.5%) |
| Hermes | gpt-5.6-luna | built-in | 394 (65.7%) |
| Hermes | gpt-5.6-luna | Supermemory | 355 (59.2%) |
| Hermes | minimax-m3 | several systems | from 120 to 287 |
| Claude Code | claude-sonnet-5 | built-in | 158 (26.3%) |
| Claude Code | claude-sonnet-5 | Honcho | 215 (35.8%) |
| Claude Code | claude-sonnet-5 | Mem0 | 194 (32.3%) |

The project reports costs from about $61 (Hermes with gpt-5.6-luna, built-in memory) to about $1,830
(Claude Code with claude-sonnet-5, Mem0). The ingestion share is not a project figure. We derived it
from the project's per-persona cost files: ingestion is 92% to 94% of the cost of the three Claude
Code rows. Two of these rows include memory cost.

## Requirements and install

- Python 3.12 or newer.
- A clone of [`mem0ai/dolphinbench`](https://github.com/mem0ai/dolphinbench) and its dataset
  ([`mem0ai/dolphinbench`](https://huggingface.co/datasets/mem0ai/dolphinbench) on Hugging Face).
  Follow the DolphinBench README to put the dataset in the clone. This README does not repeat those
  steps and does not check where the files must go.
- `bash`, because the chain script is a bash script.
- A Messages API endpoint and a key for `claude-haiku-5-5`.
- For real vector recall, the embedder service of this repository. Set `MEMORY_EMBEDDER_URL`.

Install this package and the DolphinBench requirements in the same virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .                                   # from the root of this repository
pip install -r /path/to/dolphinbench/requirements.txt
git -C /path/to/dolphinbench checkout 81cb6f8405b40a9e76089cef650806a80af06ea2
```

The checkout line is optional. It selects the commit that the authors tested this runner against.

## Quick start

Replace the paths and the numbers. Run every command with the interpreter of this virtual
environment, because `run` gives that interpreter to the stage processes.

```bash
DB=/path/to/dolphinbench
RUN=memtrunk_benchmarks/dolphinbench/runs/first
CMD="python -m memtrunk_benchmarks.dolphinbench"

$CMD smoke                                              # offline, no clone, no key
$CMD init --dolphinbench "$DB" --run-dir "$RUN"         # writes $RUN/run.yaml, no network
$CMD check --config "$RUN/run.yaml"                     # offline preflight, no model call
$CMD estimate --dolphinbench "$DB"                      # ESTIMATE of the cost, no network

export MEMTRUNK_DOLPHINBENCH_BASE_URL=...               # names only here: set your own values
export MEMTRUNK_DOLPHINBENCH_API_KEY_FILE=...           # a file with mode 0600
export MEMORY_EMBEDDER_URL=...                          # optional, for real vector recall
$CMD run --config "$RUN/run.yaml" --budget-usd 80 --yes # spends money, detaches

$CMD status --config "$RUN/run.yaml"                    # state from disk, spend, ETA estimate
$CMD stop --config "$RUN/run.yaml"                      # SIGTERM, never SIGKILL
$CMD reconcile --config "$RUN/run.yaml"                 # list markers of uncertain calls
$CMD collect --config "$RUN/run.yaml"                   # after the run finishes
```

In a check of this README, `smoke` made 7 scripted model calls and ended with `smoke OK`. It proves
that the adapter works. It says nothing about accuracy.

`run` detaches into a new session and returns at once. Run the same `run` command again to resume
after a stop, a failure or a closed terminal. The chain skips each finished stage.

Each flag in this README appears in the output of `<sub> --help`.

## Environment variables

Set names only in commands and files that you share. Never print a value.

| Name | Meaning | Required |
|---|---|---|
| `MEMTRUNK_DOLPHINBENCH_BASE_URL` | Base URL of the Messages API endpoint. It must be `https://`, or `http://` to a loopback host. | Yes, for `run` |
| `MEMTRUNK_DOLPHINBENCH_API_KEY` | The key. Set this or the file variable, not both. | One of the two |
| `MEMTRUNK_DOLPHINBENCH_API_KEY_FILE` | Path of a file that holds the key. The mode must be 0600 or tighter. | One of the two |
| `MEMTRUNK_DOLPHINBENCH_MODEL` | The loop reads it, but the `model` option of `run.yaml` replaces it. Set the model with `init --model`. | No |
| `MEMTRUNK_DOLPHINBENCH_BUDGET_USD` | The spend ceiling in USD. `run` sets it from `--budget-usd`. | Set by `run` |
| `MEMTRUNK_DOLPHINBENCH_PYTHON` | The interpreter for the stage processes. `run` sets it to its own interpreter. | Set by `run` |
| `MEMTRUNK_DOLPHINBENCH_FOREGROUND` | `run --foreground` sets it to `1`. The chain then runs in the calling process. | Set by `run` |
| `MEMORY_EMBEDDER_URL` | URL of the embedder service for real vector recall. | No |
| `MEMORY_EMBEDDING_PROVIDER` | Embedding provider of the memory engine. The run records it. | No |
| `AZURE_OPENAI_ENDPOINT` | Endpoint of the Azure judge. | Judged mode only |
| `AZURE_OPENAI_API_KEY` | Key of the Azure judge. | Judged mode only |

The memory engine also reads `MEMORY_EMBEDDING_MODEL` and `MEMORY_RERANKER_PROVIDER`. The run
identity records both when they are set. An unset embedding provider follows the rule of the
memory engine, and each persona checkpoint records the provider that the engine used.

The code refuses a base URL with `http://` to a host that is not loopback, unless
`MEMTRUNK_QA_ALLOW_HTTP=1` is set. That variable belongs to the other benchmark runners of this
package.

The `--env-file` option of `run` names a shell file with mode 0600. Each stage process sources it,
and `run` never reads it. The file must hold shell assignments. With `--env-file` you must also give
`--grading partial` or `--grading judged`, because `run` cannot see the Azure names in the file.

## Money and safety

### Estimates

These figures are an ESTIMATE from the `estimate` command of this release. No real run has
happened. The assumptions behind them print with the command.

| Part | ESTIMATE |
|---|---|
| Ingestion | about $9 to $63 |
| Tests | about $1 to $7 |
| Memory processing | $0, because consolidation is not run |
| Total without the judge | about $10 to $70 |
| Judge | price not known, at most 610 calls |
| Time | ingestion 6 to 10 hours, tests 1 to 2 hours (not measured) |

Ingestion is sequential in the official runner. The time figures are a rough ESTIMATE from that fact.

### The gate

- `run` refuses without `--budget-usd` and without `--yes`.
- A ceiling above 500 USD also needs `--allow-large-budget`.
- `run` checks the environment before it starts paid work. The first stage checks it again.

### Two ceilings

1. **The in-process ledger.** The ledger reserves the worst-case cost of a request before it sends
   the request. It refuses the request when the spent total, the reservations in flight and the new
   reservation pass the ceiling.
2. **An independent forwarder, optional.** Run a forwarder that counts usage and that you trust in
   front of the key. Point `MEMTRUNK_DOLPHINBENCH_BASE_URL` at it. This package ships no forwarder.

To compare the forwarder ledger with the ledger of this package, run
`reconcile --config "$RUN/run.yaml" --forwarder-ledger FILE`. The file is a JSONL ledger with
`cost_nano` or `cost_usd` in each row. Change the tolerance with `--tolerance-usd`.

The ledger prices a try at the worst case when the provider can bill it. That covers three cases:

- A timeout after the request left.
- A reply that the code cannot decode.
- A 5xx status.

A definite refusal costs nothing. Examples are a 4xx status and a connection that never opened.

The price table has one row, for `claude-haiku-5-5`. The code refuses another model name.

- Up to 100,000 prompt tokens, input costs $0.10 and output costs $0.50 for each million tokens.
- Above 100,000 prompt tokens, input costs $0.50 and output costs $2.50.
- The price table comes from the Anthropic API model table cached on 2026-11-03.
- The ledger prices a cache read at the full input price and a cache write at 1.25 times it.
- This tool did not check any price against the provider page.

### The key

The key comes from an environment variable or from a file with mode 0600. It never goes into an
argument vector. The code sends it in one request header. The ledger, the logs, the error messages
and the recorded messages do not hold it.

The stage processes run code from the DolphinBench clone, and the key is in their environment.
Read the clone before you run it. The commands `check` and `estimate` run clone code with a scrubbed
environment that holds no variable that looks like a key, a token or an endpoint.

### What the ledger records

`ledger.jsonl` in the output directory has one durable row for each HTTP try. A row holds:

- The time, the phase, the persona, the interaction, the try number, the model and the role.
- The HTTP status and the token counts.
- The cost and its basis: `usage`, `worst_case` or `error`.
- The duration and an error text.

A row holds no prompt and no reply. The ledger flushes each row to disk before the call returns. A
damaged row or a cut last line stops the open with an error. The ledger never repairs a row.

### Known limits

- A kill between a model response and its ledger row can lose that one call.
- `reconcile --clear-interrupted` adds one worst-case row for each cleared marker. It overcounts.
- After `kill -9` of the chain, a stage process can keep running and hold the ledger. `status` then
  shows a WARNING and `run` refuses to start.

## Grading modes

`run --grading auto` is the default. It picks judged when both Azure names are set and partial when
they are not. `--grading judged` fails when a name is missing.

| Mode | Chain | Result |
|---|---|---|
| judged | ingest, official `evaluate` with the judge, official `package` | `submission.zip` and a score |
| partial | ingest, own grading of the saved traces | a score range, no `submission.zip` |

In partial mode every test runs. The grader runs twice on the saved trace. It fails every judge
check in the first run and passes every judge check in the second run. These two runs give a lower
and an upper bound for each test.

- Passed: the test passes even when every judge check fails.
- Failed: the test fails even when every judge check passes.
- Undecided: the judge decides the test.

Only 15 tests have no model-judged check, so the range is wide. A partial result has
`leaderboard_valid: false` and the banner `PARTIAL RESULT. NOT COMPARABLE WITH THE LEADERBOARD.` The
`package` stage does not run in partial mode.

### Judge a partial run later

The saved test evidence stays valid. To get the judged result, set both Azure names and run the
same `run` command with `--grading judged` on the same run directory. The chain skips ingestion,
runs the official `evaluate` and then `package`. The official commands are
`python -m harness.runner evaluate --config RUN/run.yaml --confirm-paid-calls` and
`python -m harness.runner package --config RUN/run.yaml`. They run in `RUN/output`, so give the
absolute path of `run.yaml` to `--config`. A relative path does not work.

- The release, the configuration and the `MEMORY_*` variables must not change between the two runs.
- The official runner should reuse the saved evidence and make no new agent call. It should ask the
  judge only for tests without a grade file. Code reading and a test with a fake runner support
  this.
- This path is not verified end to end with a real judge. The judge price is not known.

`status` and `check` print a regrade check that lists what would stop a later judged `evaluate`.

## What a run does

1. **Ingestion.** For each persona the runner replays the dated history as interactions. Each
   interaction recalls from the memory of that persona and adds the recall block to the system
   prompt. It then runs one model conversation with the app tools.
2. **Writing the turn.** In `hooks` mode, the default, the runner calls `memory_capture_turn` and
   queues `memory_consolidate`. The queue call only queues the session. No summarizer runs, so the
   runner makes no digest. In `raw` mode the runner stores each turn verbatim with `memory_remember`.
   Choose the mode with `init --memory-mode`.
3. **Freeze.** After ingestion the memory of each persona becomes one read-only file, and the
   official runner checks it against a checkpoint.
4. **Tests.** Each test runs on a private copy of the frozen file. The runner recalls before the
   message, like ingestion.

### Memory isolation in tests

- The copy is private to one test, so no test sees a write of another test.
- The transport blocks every write. A blocked call returns a tool error that the model can read.
- The model may call only `memory_recall`, `memory_entities` and `memory_graph`, besides the app
  tools. `tools/list` shows only those three.
- On exit the runner proves that the frozen file has the same hash as before.

The agent loop sends one `thinking: disabled` request for each model call. It marks the first system
block for the prompt cache. It sends no sampling field. The recorded settings hold the tool
definitions. The system prompt is in `prompts.py`.

## The run directory

`init --run-dir RUN` writes `RUN/run.yaml`. All run files go to `RUN/output`.

| File in `RUN/output` | Purpose |
|---|---|
| `ledger.jsonl` | The cost ledger. One row for each attempt. |
| `run.log` | The output of the stages. |
| `state.json` | The stage, its status, the grading mode and the ceiling. |
| `env.json` | Which environment names were set. Never a value. |
| `.run.lock` | A link to the process id of the live chain. |
| `.stage-*.done` | One marker for each finished stage. |
| `DONE` | Written after the last stage. |
| `ingestion/`, `tests/` | Saved evidence of each interaction, one JSON file each. |
| `<phase>/<persona>/<id>.inflight` | A marker of an interaction that started and has no saved evidence. |
| `memtrunk/stores/`, `memtrunk/frozen/` | The live stores and the frozen files of the personas. |
| `partial/` | Partial grading rows and `summary.json`. Partial mode only. |
| `grades/`, `submission.zip` | Judged mode only. Written by the official runner. |

The official runner owns the evidence files, `checkpoints/`, `grades/`, `costs/` and `run.json`.
The names above are the ones that this package reads. They are not a full list.

### Resume, stop and repair

- **Resume.** Run the same `run` command again. You must give `--budget-usd` and `--yes` again.
- **Stop.** `stop` sends SIGTERM to the chain and waits. The default wait is 120 seconds. It never
  sends SIGKILL. A stop in the middle of an interaction leaves a marker. Run
  `reconcile --clear-interrupted` first, then resume with `run`. Without that step, `run` stops with
  the message `Uncertain interaction ... reconcile before resuming`.
- **`reconcile`.** A marker means that the runner started an interaction and saved no evidence. A
  request can exist and can cost money. `reconcile` lists the markers.
- **`reconcile --clear-interrupted`.** No chain may run. The command adds one worst-case row for
  each marker, then removes the marker. A row covers a prompt of 100,001 tokens and a full reply,
  about 0.07 USD. The next `run` replays the interaction and pays again.
- **Orphan stage.** After `kill -9` of the chain, `status` shows a WARNING. List the stage process
  with `pgrep -f harness.runner`, or with `pgrep -f dolphinbench.partial_run` for the partial
  evaluate stage. Stop it by hand, then start `run` again.

## Results folder and `collect`

`collect` writes one versioned folder for a finished run. It needs the `DONE` file. With
`--allow-incomplete` it also collects an unfinished run and marks the folder `-incomplete`.

The default location is `memtrunk_benchmarks/dolphinbench/results` for an editable checkout, and
`./results` otherwise. Choose another one with `--results-dir`. The folder never holds persona text,
history messages, evidence files or `submission.zip`. It holds counts, costs, tool names, logs and
checksums. See [results/README.md](results/README.md) for the naming rule and the files.

`leaderboard_valid` in the files is `true` only for a finished judged run with a fresh, valid
`submission.zip` from the official `package` stage. It says that the package is valid. It does not
say that a score is comparable with any row.

## Package size

The `package` stage writes `ingestion.json` and `tests.json` into `submission.zip`. The official
packager has a limit of 512 MiB for each file.

- ESTIMATE for `ingestion.json`: 226 to 656 MiB. The high figure passes the limit.
- The real size is not known until a run.
- `check` prints the figures for both files and a WARNING when the high figure passes 400 MiB.
- What to do when `package` refuses a file is not decided yet.

## License and data

- The DolphinBench repository is under Apache-2.0. The Hugging Face dataset card says `apache-2.0`.
  Both were read on 2026-11-23. The copyright line of the repository license is a template
  placeholder, and the repository has no `NOTICE` file.
- This package vendors nothing from DolphinBench. You fetch the repository and the dataset yourself.
- The results folder holds no dataset text.

## Known gaps and not decided yet

- The control arm without memory is not implemented. `--arm` accepts only `memtrunk`.
- The cache prices are not checked against the provider page. The minimum cacheable prefix of
  `claude-haiku-5-5` is not checked. Cache reads in replies are not measured yet.
- The real cost is not measured yet.
- The real score is not measured yet.
- The real size of `ingestion.json` is not measured yet.
- The real run time is not measured yet.
- The effect of disabled thinking on the score is not measured yet.
- The judge price is not known.
- The judged path after a partial run is not verified end to end.
- Consolidation is not run, because no summarizer is set. Memory processing cost is zero by design.

## Tested against

DolphinBench commit `81cb6f8405b40a9e76089cef650806a80af06ea2`.
