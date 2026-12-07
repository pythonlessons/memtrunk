# Result index

One row for each committed run. `run.sh` adds a row at the end of a run. The script
`scripts/verify_results.py` recomputes the numbers of each row from the rows of the result
directory.

The file [`RESULTS.md`](RESULTS.md) shows the five presets side by side.

<!-- results:begin index -->
| Run id | Date (UTC) | Preset | Mode | Questions | Correct | Accuracy % | Wilson low % | Wilson high % | Reader | Judge | Write-path LLM calls | Write-path cost USD | Total cost USD | Recall p50 ms | Recall p95 ms | Subset | Tree |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [20261124-a986e17-retrieval-gate-on](20261124-a986e17-retrieval-gate-on/RESULTS.md) | 2026-11-24 | retrieval-gate-on | raw | 470 | 442 | 94.04 | 91.5 | 95.8 | none | none | 0 | 0.00 | n/a | 1053.8 | 3386.3 | none | a986e17d1c2a8b68 |
| [20261124-a986e17-retrieval-gate-off](20261124-a986e17-retrieval-gate-off/RESULTS.md) | 2026-11-24 | retrieval-gate-off | raw | 470 | 461 | 98.09 | 96.4 | 99.0 | none | none | 0 | 0.00 | n/a | 1111.3 | 2672.8 | none | a986e17d1c2a8b68 |
| [20261124-a986e17-raw](20261124-a986e17-raw/RESULTS.md) | 2026-11-24 | raw | raw | 500 | 360 | 72.00 | 67.9 | 75.8 | claude-haiku-5-5 | claude-haiku-5-5 | 0 | 0.00 | 0.36 | 1561.4 | 8754.3 | none | a269a898523e15fc |
| [20261125-a986e17-raw-gate-off](20261125-a986e17-raw-gate-off/RESULTS.md) | 2026-11-25 | raw-gate-off | raw | 500 | 433 | 86.60 | 83.3 | 89.3 | claude-haiku-5-5 | claude-haiku-5-5 | 0 | 0.00 | 2.66 | 1106.3 | 4535.2 | none | a269a898523e15fc |
| [20261125-49e7431-raw-product-gate-on](20261125-49e7431-raw-product-gate-on/RESULTS.md) | 2026-11-25 | raw-product-gate-on | raw | 500 | 369 | 73.80 | 69.8 | 77.5 | claude-haiku-5-5 | claude-haiku-5-5 | 0 | 0.00 | 0.37 | 426.9 | 1382.2 | none | 49e7431172c5bd20 |
| [20261125-49e7431-raw-product-gate-off](20261125-49e7431-raw-product-gate-off/RESULTS.md) | 2026-11-25 | raw-product-gate-off | raw | 500 | 404 | 80.80 | 77.1 | 84.0 | claude-haiku-5-5 | claude-haiku-5-5 | 0 | 0.00 | 0.60 | 398.0 | 1384.4 | none | 49e7431172c5bd20 |
| [20261125-8b11a44-raw](20261125-8b11a44-raw/RESULTS.md) | 2026-11-25 | raw | raw | 500 | 357 | 71.40 | 67.3 | 75.2 | claude-haiku-5-5 | claude-haiku-5-5 | 0 | 0.00 | 0.36 | 378.0 | 1232.7 | none | 8b11a44b7f8d859b |
| [20261125-4c2758d-raw-product-gate-on](20261125-4c2758d-raw-product-gate-on/RESULTS.md) | 2026-11-25 | raw-product-gate-on | raw | 500 | 365 | 73.00 | 68.9 | 76.7 | claude-haiku-5-5 | claude-haiku-5-5 | 0 | 0.00 | 0.37 | 3078.0 | 17941.7 | none | 4c2758dcd11b5218 |
| [20261125-4c2758d-llm](20261125-4c2758d-llm/RESULTS.md) | 2026-11-25 | llm | llm | 70 | 56 | 80.00 | 69.2 | 87.7 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | 87.2 | 204.0 | per_type 10, seed 0 | 4c2758dcd11b5218 |
| [20261128-e165596-raw](20261128-e165596-raw/RESULTS.md) | 2026-11-28 | raw | raw | 500 | 346 | 69.20 | 65.0 | 73.1 | claude-haiku-5-5 | claude-haiku-5-5 | 0 | 0.00 | 0.37 | 179.3 | 598.9 | none | e1655962e0643456 |
| [20261128-e165596-raw-product-gate-on](20261128-e165596-raw-product-gate-on/RESULTS.md) | 2026-11-28 | raw-product-gate-on | raw | 500 | 365 | 73.00 | 68.9 | 76.7 | claude-haiku-5-5 | claude-haiku-5-5 | 0 | 0.00 | 0.38 | 175.7 | 776.2 | none | e1655962e0643456 |
| [20261128-5ef45f9-llm](20261128-5ef45f9-llm/RESULTS.md) | 2026-11-28 | llm | llm | 70 | 59 | 84.29 | 74.0 | 91.0 | claude-haiku-5-5 | claude-haiku-5-5 | 3415 | 5.50 | 5.57 | 69.0 | 113.0 | per_type 10, seed 0 | 5ef45f93348519ef |
| [20261128-4d6e0bc-raw-product-gate-on-stronger](20261128-4d6e0bc-raw-product-gate-on-stronger/RESULTS.md) | 2026-11-28 | raw-product-gate-on-stronger | raw | 500 | 377 | 75.40 | 71.4 | 79.0 | claude-sonnet-5-5 | claude-sonnet-5-5 | 0 | 0.00 | 6.47 | 381.4 | 1754.8 | none | 4d6e0bc2ef1a3235 |
| [20261128-e165596-raw-product-gate-off](20261128-e165596-raw-product-gate-off/RESULTS.md) | 2026-11-28 | raw-product-gate-off | raw | 500 | 399 | 79.80 | 76.1 | 83.1 | claude-haiku-5-5 | claude-haiku-5-5 | 0 | 0.00 | 0.60 | 173.2 | 754.1 | none | e1655962e0643456 |
| [20261128-e165596-raw-product-gate-off-2](20261128-e165596-raw-product-gate-off-2/RESULTS.md) | 2026-11-28 | raw-product-gate-off | raw | 500 | 405 | 81.00 | 77.3 | 84.2 | claude-haiku-5-5 | claude-haiku-5-5 | 0 | 0.00 | 0.60 | 221.9 | 1400.1 | none | e1655962e0643456 |
| [20261129-8f66d68-raw-product-gate-on](20261129-8f66d68-raw-product-gate-on/RESULTS.md) | 2026-11-29 | raw-product-gate-on | raw | 500 | 415 | 83.00 | 79.5 | 86.0 | claude-haiku-5-5 | claude-haiku-5-5 | 0 | 0.00 | 0.42 | 146.6 | 720.0 | none | 8f66d68ae4075d2c |
| [20261129-8f66d68-raw-product-gate-on-2](20261129-8f66d68-raw-product-gate-on-2/RESULTS.md) | 2026-11-29 | raw-product-gate-on | raw | 500 | 411 | 82.20 | 78.6 | 85.3 | claude-haiku-5-5 | claude-haiku-5-5 | 0 | 0.00 | 0.42 | 155.4 | 774.0 | none | 8f66d68ae4075d2c |
| [20261129-8f66d68-raw-product-gate-on-3](20261129-8f66d68-raw-product-gate-on-3/RESULTS.md) | 2026-11-29 | raw-product-gate-on | raw | 500 | 408 | 81.60 | 78.0 | 84.8 | claude-haiku-5-5 | claude-haiku-5-5 | 0 | 0.00 | 0.43 | 172.6 | 623.4 | none | 8f66d68ae4075d2c |
| [20261129-8f66d68-raw-product-gate-off](20261129-8f66d68-raw-product-gate-off/RESULTS.md) | 2026-11-29 | raw-product-gate-off | raw | 500 | 426 | 85.20 | 81.8 | 88.0 | claude-haiku-5-5 | claude-haiku-5-5 | 0 | 0.00 | 0.62 | 140.6 | 761.4 | none | 8f66d68ae4075d2c |
| [20261129-8f66d68-raw-product-gate-off-2](20261129-8f66d68-raw-product-gate-off-2/RESULTS.md) | 2026-11-29 | raw-product-gate-off | raw | 500 | 428 | 85.60 | 82.3 | 88.4 | claude-haiku-5-5 | claude-haiku-5-5 | 0 | 0.00 | 0.62 | 150.2 | 597.3 | none | 8f66d68ae4075d2c |
| [20261129-8f66d68-raw-product-gate-off-3](20261129-8f66d68-raw-product-gate-off-3/RESULTS.md) | 2026-11-29 | raw-product-gate-off | raw | 500 | 433 | 86.60 | 83.3 | 89.3 | claude-haiku-5-5 | claude-haiku-5-5 | 0 | 0.00 | 0.62 | 134.8 | 595.3 | none | 8f66d68ae4075d2c |
| [20261128-3b282b4-llm-large-partial](20261128-3b282b4-llm-large-partial/RESULTS.md) | 2026-11-28 | llm-large | llm | 325 | 258 | 79.38 | 74.7 | 83.4 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | 90.6 | 154.5 | per_type 70, seed 0, partial: 5 of 6 shards, 325 of 390 questions | 3b282b4b175b9f0c |
<!-- results:end -->
