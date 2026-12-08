# DolphinBench results

No run exists yet. This folder holds only this file and `INDEX.md`.

The command `python -m memtrunk_benchmarks.dolphinbench collect --config RUN/run.yaml` writes one
folder here for each finished run. See the [runner README](../README.md) for the full flow.

## Folder name

`<UTC date>-<tree short sha>-<model>-<arm>`, then these flags in this order when they apply:

| Flag | Meaning |
|---|---|
| `-partial` | The run used partial grading. The model judge did not run. |
| `-incomplete` | The run had no `DONE` file. You gave `--allow-incomplete`. |
| `-dirty` | The source tree of this package had changes outside `results/`, or it is not a git tree. |

The tree short sha is `nogit` when the package is not in a git work tree. Example:
`2026-12-01-1a2b3c4-claude-haiku-5-5-memtrunk-partial`. This example is not a real run.

`collect` refuses to write into a folder that exists. Remove the old folder or choose another
`--results-dir`.

## Files in a run folder

| File | Content |
|---|---|
| `RESULTS.md` | The readable result. A partial run starts with the partial banner. An unfinished run starts with `INCOMPLETE RESULT. THE RUN DID NOT FINISH.` |
| `summary.json` | The counts and the score. A partial run has a score range. |
| `manifest.json` | Versions, the source tree, the DolphinBench commit, the options, the grading mode, `leaderboard_valid` and its reason, the cost, and the evidence counts. |
| `cost.json` | The cost by phase and in total, and the number of ledger rows. |
| `tests.jsonl` | One row for each test: persona, test id, outcome, cost, latency, assistant turns and tool names. |
| `logs/run.log.gz` | The stage output of the run. Read it before you publish it. |
| `logs/ledger.jsonl.gz` | The cost ledger. |
| `SHA256SUMS` | The checksum of every other file in the folder. |

`manifest.json` records which environment names were set, as true or false. It never holds a value.

`leaderboard_valid` is `true` only for a finished judged run that has a fresh, valid
`submission.zip`. It says that the package is valid. It does not say that a score is comparable
with any other result.

## What is never stored

- Persona text and history messages.
- The prompts and the replies of the model.
- The evidence files of the official runner.
- `submission.zip`.
- Any key or endpoint value.

## Verify the checksums

Run this command inside a run folder. Every line must say `OK`.

```bash
cd results/<run folder>
sha256sum -c SHA256SUMS        # Linux
shasum -a 256 -c SHA256SUMS    # macOS
```

## The index

`INDEX.md` has one row for each collected run. `collect` appends the row. It removes the line
`No run yet.` when it appends the first row.
