# Result index

One row for each committed run. `run.sh` adds a row at the end of a run. The script
`scripts/verify_results.py` recomputes the numbers of each row from the rows of the result
directory.

The file [`RESULTS.md`](RESULTS.md) shows `d2v3-raw` and `d2v3-llm` side by side.

The index lists the canonical runs and the historical runs. A historical run has an id that starts with
`historical-`.

<!-- results:begin index -->
| Run id | Date (UTC) | Preset | Mode | Questions | Correct | Accuracy % | Wilson low % | Wilson high % | Reader | Judge | Write-path LLM calls | Write-path cost USD | Total cost USD | Recall p50 ms | Recall p95 ms | Subset | Tree |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [historical-grid-cons-off-k10](historical-grid-cons-off-k10/RESULTS.md) | 2026-11-21 | historical-grid-cons-off-k10 | llm | 1540 | 1049 | 68.12 | 65.7 | 70.4 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-grid-cons-off-k25](historical-grid-cons-off-k25/RESULTS.md) | 2026-11-21 | historical-grid-cons-off-k25 | llm | 1540 | 1123 | 72.92 | 70.6 | 75.1 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-grid-cons-off-k50](historical-grid-cons-off-k50/RESULTS.md) | 2026-11-21 | historical-grid-cons-off-k50 | llm | 1540 | 1132 | 73.51 | 71.2 | 75.7 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-grid-cons-on-k10](historical-grid-cons-on-k10/RESULTS.md) | 2026-11-21 | historical-grid-cons-on-k10 | llm | 1540 | 1064 | 69.09 | 66.7 | 71.3 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-grid-cons-on-k25](historical-grid-cons-on-k25/RESULTS.md) | 2026-11-21 | historical-grid-cons-on-k25 | llm | 1540 | 1130 | 73.38 | 71.1 | 75.5 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-grid-cons-on-k50](historical-grid-cons-on-k50/RESULTS.md) | 2026-11-21 | historical-grid-cons-on-k50 | llm | 1540 | 1139 | 73.96 | 71.7 | 76.1 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-grid-cons-on-knone](historical-grid-cons-on-knone/RESULTS.md) | 2026-11-21 | historical-grid-cons-on-knone | llm | 1540 | 1136 | 73.77 | 71.5 | 75.9 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-grid-raw-off-k10](historical-grid-raw-off-k10/RESULTS.md) | 2026-11-20 | historical-grid-raw-off-k10 | llm | 1540 | 974 | 63.25 | 60.8 | 65.6 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-grid-raw-off-k25](historical-grid-raw-off-k25/RESULTS.md) | 2026-11-20 | historical-grid-raw-off-k25 | llm | 1540 | 1039 | 67.47 | 65.1 | 69.8 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-grid-raw-off-k50](historical-grid-raw-off-k50/RESULTS.md) | 2026-11-20 | historical-grid-raw-off-k50 | llm | 1540 | 1026 | 66.62 | 64.2 | 68.9 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-grid-raw-on-k10](historical-grid-raw-on-k10/RESULTS.md) | 2026-11-20 | historical-grid-raw-on-k10 | llm | 1540 | 926 | 60.13 | 57.7 | 62.5 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-grid-raw-on-k25](historical-grid-raw-on-k25/RESULTS.md) | 2026-11-20 | historical-grid-raw-on-k25 | llm | 1540 | 1002 | 65.06 | 62.6 | 67.4 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-grid-raw-on-k50](historical-grid-raw-on-k50/RESULTS.md) | 2026-11-20 | historical-grid-raw-on-k50 | llm | 1540 | 1038 | 67.40 | 65.0 | 69.7 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-grid-raw-on-knone](historical-grid-raw-on-knone/RESULTS.md) | 2026-11-20 | historical-grid-raw-on-knone | llm | 1540 | 1050 | 68.18 | 65.8 | 70.5 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-a1](historical-a1/RESULTS.md) | 2026-11-21 | historical-a1 | llm | 1540 | 1173 | 76.17 | 74.0 | 78.2 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-a2](historical-a2/RESULTS.md) | 2026-11-21 | historical-a2 | llm | 1540 | 1150 | 74.68 | 72.4 | 76.8 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-a3](historical-a3/RESULTS.md) | 2026-11-21 | historical-a3 | llm | 1540 | 1201 | 77.99 | 75.8 | 80.0 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-a4](historical-a4/RESULTS.md) | 2026-11-21 | historical-a4 | llm | 1540 | 1055 | 68.51 | 66.1 | 70.8 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-a5](historical-a5/RESULTS.md) | 2026-11-21 | historical-a5 | llm | 1540 | 1170 | 75.97 | 73.8 | 78.0 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-a7](historical-a7/RESULTS.md) | 2026-11-21 | historical-a7 | llm | 1540 | 925 | 60.06 | 57.6 | 62.5 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-a8](historical-a8/RESULTS.md) | 2026-11-21 | historical-a8 | llm | 1540 | 1145 | 74.35 | 72.1 | 76.5 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-a9](historical-a9/RESULTS.md) | 2026-11-22 | historical-a9 | llm | 1540 | 1230 | 79.87 | 77.8 | 81.8 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-a10](historical-a10/RESULTS.md) | 2026-11-22 | historical-a10 | llm | 1540 | 1239 | 80.45 | 78.4 | 82.4 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-h10-off](historical-h10-off/RESULTS.md) | 2026-11-22 | historical-h10-off | llm | 1540 | 1222 | 79.35 | 77.3 | 81.3 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-d1](historical-d1/RESULTS.md) | 2026-11-22 | historical-d1 | llm | 1540 | 1219 | 79.16 | 77.1 | 81.1 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-d2](historical-d2/RESULTS.md) | 2026-11-22 | historical-d2 | llm | 1540 | 1245 | 80.84 | 78.8 | 82.7 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-d2v3](historical-d2v3/RESULTS.md) | 2026-11-22 | historical-d2v3 | llm | 1540 | 1292 | 83.90 | 82.0 | 85.6 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-c1](historical-c1/RESULTS.md) | 2026-11-22 | historical-c1 | llm | 1540 | 1229 | 79.81 | 77.7 | 81.7 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-c2](historical-c2/RESULTS.md) | 2026-11-22 | historical-c2 | llm | 1540 | 1276 | 82.86 | 80.9 | 84.7 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-r3](historical-r3/RESULTS.md) | 2026-11-22 | historical-r3 | llm | 1540 | 1275 | 82.79 | 80.8 | 84.6 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-nz](historical-nz/RESULTS.md) | 2026-11-22 | historical-nz | llm | 1540 | 1301 | 84.48 | 82.6 | 86.2 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-o1](historical-o1/RESULTS.md) | 2026-11-22 | historical-o1 | llm | 1540 | 1278 | 82.99 | 81.0 | 84.8 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-o2](historical-o2/RESULTS.md) | 2026-11-22 | historical-o2 | llm | 1540 | 1348 | 87.53 | 85.8 | 89.1 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-o3](historical-o3/RESULTS.md) | 2026-11-22 | historical-o3 | llm | 1540 | 1355 | 87.99 | 86.3 | 89.5 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-v1](historical-v1/RESULTS.md) | 2026-11-22 | historical-v1 | llm | 1540 | 1312 | 85.19 | 83.3 | 86.9 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-v2](historical-v2/RESULTS.md) | 2026-11-22 | historical-v2 | llm | 1540 | 1326 | 86.10 | 84.3 | 87.7 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-hdr-h0](historical-hdr-h0/RESULTS.md) | 2026-11-23 | historical-hdr-h0 | llm | 1540 | 1282 | 83.25 | 81.3 | 85.0 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-hdr-h0-repeat](historical-hdr-h0-repeat/RESULTS.md) | 2026-11-23 | historical-hdr-h0-repeat | llm | 1540 | 1277 | 82.92 | 81.0 | 84.7 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-adv-v2](historical-adv-v2/RESULTS.md) | 2026-11-22 | historical-adv-v2 | llm | 446 | 367 | 82.29 | 78.5 | 85.6 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-adv-v3](historical-adv-v3/RESULTS.md) | 2026-11-22 | historical-adv-v3 | llm | 446 | 324 | 72.65 | 68.3 | 76.6 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-adv-v3-rerun](historical-adv-v3-rerun/RESULTS.md) | 2026-11-22 | historical-adv-v3-rerun | llm | 446 | 329 | 73.77 | 69.5 | 77.6 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-adv-v1](historical-adv-v1/RESULTS.md) | 2026-11-22 | historical-adv-v1 | llm | 446 | 312 | 69.96 | 65.5 | 74.0 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [historical-adv-v2rules](historical-adv-v2rules/RESULTS.md) | 2026-11-22 | historical-adv-v2rules | llm | 446 | 302 | 67.71 | 63.2 | 71.9 | claude-haiku-5-5 | claude-haiku-5-5 | n/a | n/a | n/a | n/a | n/a | none | unknown |
| [20261124-78be133-d2v3-llm](20261124-78be133-d2v3-llm/RESULTS.md) | 2026-11-24 | d2v3-llm | llm | 1540 | 1301 | 84.48 | 82.6 | 86.2 | claude-haiku-5-5 | claude-haiku-5-5 | 411 | 0.45 | 2.09 | 42.8 | 64.0 | none | 78be133cc0a0fd84 |
| [20261124-a986e17-d2v3-raw](20261124-a986e17-d2v3-raw/RESULTS.md) | 2026-11-24 | d2v3-raw | raw | 1540 | 1244 | 80.78 | 78.7 | 82.7 | claude-haiku-5-5 | claude-haiku-5-5 | 0 | 0.00 | 1.82 | 26.9 | 36.6 | none | a986e17d1c2a8b68 |
| [20261128-50365e2-d2v3-raw](20261128-50365e2-d2v3-raw/RESULTS.md) | 2026-11-28 | d2v3-raw | raw | 1540 | 1248 | 81.04 | 79.0 | 82.9 | claude-haiku-5-5 | claude-haiku-5-5 | 0 | 0.00 | 1.83 | 34.3 | 47.9 | none | e1655962e0643456 |
| [20261128-e165596-d2v3-raw](20261128-e165596-d2v3-raw/RESULTS.md) | 2026-11-28 | d2v3-raw | raw | 1540 | 1255 | 81.49 | 79.5 | 83.4 | claude-haiku-5-5 | claude-haiku-5-5 | 0 | 0.00 | 1.83 | 38.8 | 67.3 | none | e1655962e0643456 |
| [20261128-e165596-d2v3-llm](20261128-e165596-d2v3-llm/RESULTS.md) | 2026-11-28 | d2v3-llm | llm | 1540 | 1305 | 84.74 | 82.9 | 86.4 | claude-haiku-5-5 | claude-haiku-5-5 | 419 | 0.46 | 2.10 | 46.6 | 63.4 | none | e1655962e0643456 |
| [20261128-e165596-d2v3-llm-2](20261128-e165596-d2v3-llm-2/RESULTS.md) | 2026-11-28 | d2v3-llm | llm | 1540 | 1295 | 84.09 | 82.2 | 85.8 | claude-haiku-5-5 | claude-haiku-5-5 | 420 | 0.47 | 2.11 | 45.9 | 63.6 | none | e1655962e0643456 |
| [20261128-e165596-raw-stronger](20261128-e165596-raw-stronger/RESULTS.md) | 2026-11-28 | raw-stronger | raw | 1540 | 1362 | 88.44 | 86.7 | 89.9 | claude-sonnet-5-5 | claude-sonnet-5-5 | 0 | 0.00 | 29.94 | 25.8 | 33.5 | none | e1655962e0643456 |
| [20261128-b772bf6-d2v3-raw](20261128-b772bf6-d2v3-raw/RESULTS.md) | 2026-11-28 | d2v3-raw | raw | 1540 | 1262 | 81.95 | 79.9 | 83.8 | claude-haiku-5-5 | claude-haiku-5-5 | 0 | 0.00 | 1.83 | 27.7 | 42.9 | none | b772bf606a2b09f2 |
| [20261210-f27d66f-d2v3-raw-score](20261210-f27d66f-d2v3-raw-score/RESULTS.md) | 2026-12-10 | d2v3-raw-score | raw | 1540 | 1237 | 80.32 | 78.3 | 82.2 | claude-haiku-5-5 | claude-haiku-5-5 | 0 | 0.00 | 1.82 | 57.9 | 92.2 | none | f27d66f6e7f74343 |
| [20261210-f27d66f-d2v3-raw-score-2](20261210-f27d66f-d2v3-raw-score-2/RESULTS.md) | 2026-12-10 | d2v3-raw-score | raw | 1540 | 1252 | 81.30 | 79.3 | 83.2 | claude-haiku-5-5 | claude-haiku-5-5 | 0 | 0.00 | 1.82 | 91.3 | 163.6 | none | f27d66f6e7f74343 |
| [20261210-f27d66f-d2v3-raw-score-3](20261210-f27d66f-d2v3-raw-score-3/RESULTS.md) | 2026-12-10 | d2v3-raw-score | raw | 1540 | 1240 | 80.52 | 78.5 | 82.4 | claude-haiku-5-5 | claude-haiku-5-5 | 0 | 0.00 | 1.82 | 71.2 | 102.0 | none | f27d66f6e7f74343 |
| [20261210-f27d66f-d2v3-raw](20261210-f27d66f-d2v3-raw/RESULTS.md) | 2026-12-10 | d2v3-raw | raw | 1540 | 1190 | 77.27 | 75.1 | 79.3 | claude-haiku-5-5 | claude-haiku-5-5 | 0 | 0.00 | 1.85 | 90.2 | 161.5 | none | f27d66f6e7f74343 |
| [20261210-f27d66f-d2v3-raw-2](20261210-f27d66f-d2v3-raw-2/RESULTS.md) | 2026-12-10 | d2v3-raw | raw | 1540 | 1201 | 77.99 | 75.8 | 80.0 | claude-haiku-5-5 | claude-haiku-5-5 | 0 | 0.00 | 1.85 | 93.6 | 172.2 | none | f27d66f6e7f74343 |
| [20261210-f27d66f-d2v3-raw-3](20261210-f27d66f-d2v3-raw-3/RESULTS.md) | 2026-12-10 | d2v3-raw | raw | 1540 | 1197 | 77.73 | 75.6 | 79.7 | claude-haiku-5-5 | claude-haiku-5-5 | 0 | 0.00 | 1.85 | 74.7 | 114.3 | none | f27d66f6e7f74343 |
| [20261210-f27d66f-d2v3-llm-score](20261210-f27d66f-d2v3-llm-score/RESULTS.md) | 2026-12-10 | d2v3-llm-score | llm | 1540 | 1311 | 85.13 | 83.3 | 86.8 | claude-haiku-5-5 | claude-haiku-5-5 | 427 | 0.45 | 2.09 | 96.6 | 190.0 | none | f27d66f6e7f74343 |
| [20261210-f27d66f-d2v3-llm-score-2](20261210-f27d66f-d2v3-llm-score-2/RESULTS.md) | 2026-12-10 | d2v3-llm-score | llm | 1540 | 1303 | 84.61 | 82.7 | 86.3 | claude-haiku-5-5 | claude-haiku-5-5 | 0 | 0.00 | 1.64 | 118.1 | 210.5 | none | f27d66f6e7f74343 |
| [20261210-f27d66f-d2v3-llm-score-3](20261210-f27d66f-d2v3-llm-score-3/RESULTS.md) | 2026-12-10 | d2v3-llm-score | llm | 1540 | 1312 | 85.19 | 83.3 | 86.9 | claude-haiku-5-5 | claude-haiku-5-5 | 0 | 0.00 | 1.64 | 100.3 | 148.4 | none | f27d66f6e7f74343 |
| [20261210-f27d66f-d2v3-llm](20261210-f27d66f-d2v3-llm/RESULTS.md) | 2026-12-10 | d2v3-llm | llm | 1540 | 1301 | 84.48 | 82.6 | 86.2 | claude-haiku-5-5 | claude-haiku-5-5 | 0 | 0.00 | 1.67 | 120.4 | 215.5 | none | f27d66f6e7f74343 |
| [20261210-f27d66f-d2v3-llm-2](20261210-f27d66f-d2v3-llm-2/RESULTS.md) | 2026-12-10 | d2v3-llm | llm | 1540 | 1301 | 84.48 | 82.6 | 86.2 | claude-haiku-5-5 | claude-haiku-5-5 | 0 | 0.00 | 1.67 | 98.0 | 147.0 | none | f27d66f6e7f74343 |
| [20261210-f27d66f-d2v3-llm-3](20261210-f27d66f-d2v3-llm-3/RESULTS.md) | 2026-12-10 | d2v3-llm | llm | 1540 | 1307 | 84.87 | 83.0 | 86.6 | claude-haiku-5-5 | claude-haiku-5-5 | 0 | 0.00 | 1.67 | 100.1 | 151.9 | none | f27d66f6e7f74343 |
<!-- results:end -->
