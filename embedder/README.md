# MemTrunk embedder

Standalone on-device embedding and reranking service. It is the embedder half of MemTrunk,
beside `memory/`. It has no imports to or from the memory service. The only coupling is the
stable HTTP contract that the memory service's remote embedder and reranker clients call. This file is for operators who run the embedder and for developers who call its HTTP contract.

## Contents

- [Endpoints](#endpoints)
- [Run & test](#run--test)
- [Workers](#workers)
- [Key env vars](#key-env-vars)
- [Allowed models](#allowed-models)
- [Reranker](#reranker)
- [Calibration on public MTEB / BEIR retrieval sets](#calibration-on-public-mteb--beir-retrieval-sets)

## Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/embed` | `{texts}` → `{embeddings, model, dim}` |
| POST | `/rerank` | `{query, documents}` → `{scores}` |
| GET | `/healthz` | `{status, embedder, embedderState, reranker, rerankerEnabled, model, dim, rerankerModel, version}` (open, for container probes, never waits for a model load) |
| GET | `/logs` | `{logs: [...]}` — ring-buffer history (bearer-gated) |
| GET | `/logs/stream` | SSE of live log entries (bearer-gated) |
| GET | `/stats` | Process, cgroup, worker and inference self-report (bearer-gated) |
| GET | `/metrics` | Prometheus text metrics (bearer-gated) |
| GET, POST, DELETE | `/config` | Read the effective settings, set a live override of the ONNX sub-batch size or of the reranker switch, or clear every override (bearer-gated) |

`/embed`, `/rerank`, `/logs*`, `/stats`, `/metrics` and `/config` require `Authorization: Bearer <MEMORY_EMBEDDER_AUTH_TOKEN>`
when that env var is set (constant-time compare); unset means an open
compose-internal service. `/healthz` is always open. Use only ASCII characters in the token.
With any other character, every guarded route refuses every request, and startup logs a warning.

The embedder model never loads on the event loop. Startup loads it before the service accepts
requests. A failed load can be tried again after a cooldown of 5 seconds. The next request to
`/healthz`, `/metrics` or `/embed` then starts one shared load in the background.

`/healthz` reports the load in `embedderState`:

| `embedderState` | `embedder` | `status` | Meaning |
|-----|-----|-----|-----|
| `loaded` | `true` | `ok` | The model is in memory. |
| `loading` | `false` | `degraded` | A load runs, or no load has ended yet. |
| `failed` | `false` | `degraded` | The last load failed. A probe after the cooldown starts the next try and still answers `failed`. |
| `disabled` | `false` | `degraded` | `MEMORY_EMBEDDING_PROVIDER` is `none`. No load starts. |

- The memory service records no outage alert for a `disabled` embedder, because this setup is
  deliberate. It counts no failed sample for it, but still stores the sample as `unhealthy`.
- `/healthz` and `/metrics` do not wait. While the model is not loaded, `/healthz` answers `200`
  and `/metrics` reports the embedder as not ready. A later probe reports the loaded model.
- `/embed` waits for the shared load. It answers `503` if the model is still unavailable. A client
  that disconnects does not stop the load.
- While the reranker is on, `/rerank` requests that find no loaded reranker share one load in the
  same way.
- Each shared load runs on a thread of its own, so a full thread pool cannot delay it.

### A long first load

The service accepts no request until the load at startup ends. A probe gets no answer in that time,
so it gets no `embedderState`. A start with an empty model cache downloads the model, so this load
can take long.

The memory service treats a long first load as an outage:

- It samples `/healthz` every 60 seconds by default. The memory service setting
  `EMBEDDER_HEALTH_SAMPLE_INTERVAL_SEC` changes the interval.
- It records an outage alert after `embedderHealthMinConsecutiveFailures` failed samples in a row.
  The default is 2. The setting `embedderHealthAlertsEnabled` must be on, and it is on by default.
- It records at most one outage alert for each throttle window
  (`embedderHealthThrottleHours`, default 12).
- After such an alert, the first healthy sample records a recovery event.

The alert needs a running memory service. The shipped `docker-compose.yml` starts
`memtrunk-memory` only after the embedder is healthy. Thus the load of a first `docker compose up`
raises no outage alert.

To allow a longer first load, a master admin can raise the count. Send
`PUT /v1/admin/settings` to the memory service with the body
`{"updates": {"embedderHealthMinConsecutiveFailures": 10}}`. Send the service token and an
`X-Memory-Actor` header of a `master_admin`, as in the [upgrade notes](../docs/upgrading.md). A
higher count also delays the alert for every other outage.

## Run & test

```bash
cd embedder
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
python -m pytest -q          # provider=fake — no model download
python -m embedder_service   # serve (EMBEDDER_SERVICE_PORT, default 8082)
```

## Workers

`/embed` and `/rerank` run on a bounded pool: `EMBEDDER_WORKERS` (default 2)
dedicated threads share ONE in-process ONNX model (ONNX releases the GIL). A
request that would push in-flight past `EMBEDDER_WORKERS + EMBEDDER_MAX_QUEUE`
(default 32) is rejected with **503** (backpressure), never queued unboundedly.

## Key env vars

| Var | Purpose | Default |
|-----|---------|---------|
| `EMBEDDER_SERVICE_PORT` | Bind port | `8082` |
| `HOST` | Bind host. The Docker image sets `0.0.0.0` | `127.0.0.1` |
| `MEMORY_EMBEDDING_PROVIDER` | `onnx` \| `fake` \| `none` | `onnx` |
| `MEMORY_RERANKER_PROVIDER` | `onnx` \| `fake` \| `none` | `none` |
| `MEMORY_EMBEDDING_MODEL` / `MEMORY_EMBEDDING_DIM` | Dense model + width | `hotchpotch/bekko-embedding-v1-a25m-quint8` / `384` |
| `MEMORY_RERANKER_MODEL` | Cross-encoder reranker model, used when the reranker provider is `onnx` (see below) | `cross-encoder/ms-marco-TinyBERT-L2-v2` |
| `MEMORY_ALLOW_UNLISTED_MODELS` | Load a fastembed model that is not in the allowed list (see below) | `false` |
| `FASTEMBED_CACHE_PATH` | Model cache dir | `embedder/.cache/fastembed` |
| `MEMORY_ONNX_THREADS` / `MEMORY_ONNX_CUDA` | onnxruntime pool cap / GPU | `0` / `false` |
| `MEMORY_EMBEDDER_AUTH_TOKEN` | Shared bearer token | (unset = open) |
| `EMBEDDER_WORKERS` / `EMBEDDER_MAX_QUEUE` | Worker pool sizing | `2` / `32` |

## Allowed models

The service downloads model files from Hugging Face at run time. This repository ships no
embedding model weights. It ships one file of numbers for the in-process relevance gate of
`memory/`, and the embedder does not read it. The service loads only the models in this table.
Each repository declares its license in its model card.

| Model name | Role | Default or optional | License | Source |
|-----|-----|-----|-----|-----|
| `hotchpotch/bekko-embedding-v1-a25m-quint8` | embedding | default | `mit` | [hotchpotch/bekko-embedding-v1-a25m](https://huggingface.co/hotchpotch/bekko-embedding-v1-a25m) |
| `Xenova/all-MiniLM-L6-v2-int8` | embedding | optional | `apache-2.0` | [Xenova/all-MiniLM-L6-v2](https://huggingface.co/Xenova/all-MiniLM-L6-v2) |
| `jinaai/jina-reranker-v1-tiny-en` | reranker | optional | `apache-2.0` | [jinaai/jina-reranker-v1-tiny-en](https://huggingface.co/jinaai/jina-reranker-v1-tiny-en) |
| `cross-encoder/ms-marco-TinyBERT-L2-v2` | reranker | default | `apache-2.0` | [cross-encoder/ms-marco-TinyBERT-L2-v2](https://huggingface.co/cross-encoder/ms-marco-TinyBERT-L2-v2) |

The table `ALLOWED_MODELS` in `embedder_service/models.py` holds the same list. A test
checks that every custom model entry has a row in this table.

A model name outside the list stops the service at startup. The error names the setting
and lists the allowed names for that role. This refusal never turns into a silent
"reranker off".

To load another model, set `MEMORY_ALLOW_UNLISTED_MODELS=true`. The service then accepts any
fastembed native model name for `MEMORY_EMBEDDING_MODEL` or `MEMORY_RERANKER_MODEL`. It logs
one warning line that names the model. The license of that model is your responsibility.
Check the license before you use the model. A later `fastembed` version can add native
names, and the opt-in loads each of them. You must check the license of each model that you
name. A native embedding model also needs a matching `MEMORY_EMBEDDING_DIM`.

The names `BAAI/bge-reranker-v2-m3` and `BAAI/bge-reranker-v2-m3-int8` stay refused, also with
the opt-in. Their ONNX repository declares no license.

The service compares a model name after it removes outer spaces and ignores case, as
`fastembed` does. A refused name stays refused in any spelling. A listed name in another
spelling, for example in lowercase, is refused with or without the opt-in. The error shows the
exact name to write.

## Reranker

The reranker is off by default. With `MEMORY_RERANKER_PROVIDER=none` the service loads no
reranker model and `/rerank` answers `503` with `{"detail": "reranker unavailable"}`. `/healthz`
then reports `reranker: false` and `rerankerModel: null`. `/embed` works as usual. To turn the
reranker on, set `MEMORY_RERANKER_PROVIDER=onnx` on the embedder, or switch it on at runtime
(see "Runtime switch"). A deployment that calls `/rerank` must do one of the two.

### Runtime switch

`POST /config` accepts `rerankerEnabled` (a strict boolean or `null`) and `embedderOnnxBatchSize`.
A body needs at least one of the two fields. An empty body or a field of the wrong type is a
`422`. `{"embedderOnnxBatchSize": null}` alone is also a `422`, because only `rerankerEnabled`
has a clear.

- `{"rerankerEnabled": true}` loads the reranker model. The load runs off the event loop. A
  failed load is fail-open: the response is a `200` with `rerankerLoaded: false`, and the usual
  retry cooldown applies. If the env provider is `none`, the service uses `onnx`. If the env
  provider is another real provider, the service keeps it. A model name that the license gate
  refuses is a `422`, and the switch stays unchanged.
- `{"rerankerEnabled": false}` releases the model and runs `gc.collect()`. `/rerank` then answers
  `503`, as with `MEMORY_RERANKER_PROVIDER=none`. A later enable loads the model again.
- `{"rerankerEnabled": null}` clears only the reranker override. The batch size override stays.
  The model then follows `MEMORY_RERANKER_PROVIDER`: it loads or it is released to match. With
  no override set, the request keeps the current switch state and answers `200`. A model name that the license
  gate refuses is a `422`, and the override stays unchanged. A body can combine `null` with
  `embedderOnnxBatchSize`, and the service applies both.
- `DELETE /config` clears the reranker override and the batch size override. The reranker then
  follows `MEMORY_RERANKER_PROVIDER` again.

The override lives in process memory. A restart drops it and the env provider applies again.

A disable releases the model object. The allocator can keep the freed memory, so RSS can stay
high. The numbers below are observations from two runs. They are not guarantees. A live test on a
production host on 2026-11-24 showed RSS at 597 MB after a disable and a rise of 36 MB after the
enable. A container test on aarch64 Linux used a fake embedding model and the real reranker. The
release alone returned 15 to 30 MB, and `malloc_trim(0)` returned about 10 MB more. The service
does not call `malloc_trim`.

`GET /config`, `POST /config` and `DELETE /config` return the same payload. These keys describe
the reranker:

| Key | Meaning |
|-----|---------|
| `rerankerEnabled` | The effective provider is not `none`. |
| `rerankerOverride` | `true`, `false`, or `null` when no override is set. |
| `rerankerLoaded` | The model is in memory now. |

`/healthz` never loads the reranker. `reranker` is true while the model is loaded.
`rerankerEnabled` is true while the effective provider is not `none`.

`MEMORY_RERANKER_MODEL` is the **only** reranker model knob. Its default is
`cross-encoder/ms-marco-TinyBERT-L2-v2`, loaded from a pinned revision of its upstream
repository. There is no primary/fallback cascade and no force-fallback flag.

A different model is selected **by value**. An allowed model that fails to build degrades
fail-open to *no rerank stage* rather than silently substituting another one:

```bash
MEMORY_RERANKER_MODEL=jinaai/jina-reranker-v1-tiny-en    # allowed, fastembed-native
MEMORY_ALLOW_UNLISTED_MODELS=true MEMORY_RERANKER_MODEL=BAAI/bge-reranker-base   # unlisted, you check the license
```

`/healthz`'s `rerankerModel` always reports the model that actually loaded
(`null` when none did), so check it before trusting any measurement.

`EMBEDDER_SERVICE_VERSION` (in `embedder_service/__init__.py`) is the slow-moving
"same embedder instance?" signal on `/healthz`. Change it when the model, the `/embed`,
`/rerank` or `/healthz` contract, or the int8 registration changes. Do not change it for a
release of an application that calls the embedder.

## Calibration on public MTEB / BEIR retrieval sets

Use `scripts/mteb_retrieval_eval.py` to benchmark dense retrieval + cross-encoder
reranking (`nDCG@10`, `MRR@10`, `Recall@10`, mean rerank latency) against public
BEIR-format datasets (`corpus.jsonl`, `queries.jsonl`, `qrels/<split>.tsv`, for example
SciFact, NFCorpus, ArguAna and FiQA). Without `--beir-dir` it runs a built-in synthetic smoke set:

```bash
cd embedder
python scripts/mteb_retrieval_eval.py --provider fake
python scripts/mteb_retrieval_eval.py --beir-dir /path/to/scifact --split test
python scripts/mteb_retrieval_eval.py --beir-dir /path/to/scifact \
    --reranker-model cross-encoder/ms-marco-TinyBERT-L2-v2
```
