# The relevance gate

This page explains the relevance gate, how to turn it on or off, and what it costs.

The gate is an optional step of recall. For each row of the pool, it makes one decision: keep the
row or drop it. It scores the row against the prompt and keeps the row when the score reaches a
threshold. The kept rows continue in the order of their scores. The count of kept rows changes from
prompt to prompt, and it can be zero. When it is zero, the recall hook adds nothing to the prompt.

- **What it needs.** The gate needs the local embedding model, NumPy and one weights file. The model
  is `hotchpotch/bekko-embedding-v1-a25m-quint8`. When another model is in use, the gate stays off.
  The gate also needs a character budget of 8000 or more. Both default budgets meet that need.
- **The weights.** The package ships one weights file in `memtrunk_memory/selection_data/`. The file
  holds numbers only. The code uses a file only when its SHA-256 is on a list inside the package.
- **The license.** The weights file is under the Apache License 2.0. [NOTICE](../NOTICE) names the file.
- **The pool.** With the gate on, recall takes a pool of 150 rows and runs no reranker.

## Turn the gate on or off

The hooks and the MCP server choose the default when they start.

| Situation | Gate |
|-----------|------|
| The local embedder is in use, the model is in the cache, NumPy imports and the weights file verifies | on |
| Lexical-only recall, or the model is not installed | off |
| The HTTP memory service | off, until you set `MEMORY_LOCAL_SELECTION=on` |
| `MEMORY_LOCAL_SELECTION=on` or `=off` is set | your value wins |

- With `MEMORY_LOCAL_SELECTION=on` and a missing requirement, recall runs without the gate. The recall
  hook prints one line on stderr that names the requirement.
- `memtrunk status` prints one line about the gate. It reads `selection: on, artifact source:
  bundled` when the gate is on. Otherwise it reads `selection: off,` and the reason. When you set
  `MEMORY_LOCAL_SELECTION=off`, the line does not appear.
- A call of `memory_recall` with `tiers` skips the gate.

## What the gate costs and what we measured

- **Time.** The gate stops after 0.75 seconds at the most. When the recall deadline is shorter, the
  gate stops sooner. When the gate misses the deadline, recall returns the rows that it returns with
  the gate off.
- **Load time of the weights and NumPy import time.** Not measured.
- **Effect on answer accuracy.** This repository holds two measurements. The QA grid measured the
  gate at an 8,000-character budget on LoCoMo. See
  [What the gate grid measured](benchmarks.md#what-the-gate-grid-measured). Twelve product-render runs on
  LongMemEval_S compare the gate on and off. With the default settings and the score packer, the shipped default before memtrunk-memory 0.28.0, the gate on scored 73.80, 73.00 and 73.00 percent. The gate off scored 80.80, 79.80 and 81.00 percent. The default packer is now the density packer, and the paired comparison of the two packers found no proven gain for it. With the opt-in chat-history profile, which is not the product default, the gate on scored 83.00, 82.20 and 81.60 percent. The gate off scored 85.20, 85.60 and 86.60 percent. See
  [End-to-end QA with `qa_bench`](benchmarks.md#end-to-end-qa-with-qa_bench). The gate stays on by default for
  the local engine.
- **Effect on the share of relevant rows that the gate keeps.** This repository holds one
  measurement, on LongMemEval_S. In the diagnostic runs, 72 of the 470 answerable questions lost a
  gold session between the gate-off arm and the gate-on arm. That is 102 of 890 gold sessions. See
  [What the gate does on this benchmark](../benchmarks/longmemeval/README.md#what-the-gate-does-on-this-benchmark).

Details of the gate, its result field `selection` and its reasons are in
[memory/README.md](../memory/README.md#local-selection).
