"""Offline MTEB / BEIR retrieval + reranking evaluation harness for the embedder.

Not part of the pytest suite (outside `tests/`, filename does not match `test_*`).
Evaluates dense top-k retrieval (`get_embedder()`) followed by cross-encoder
reranking (`get_reranker()`) on public BEIR-format datasets (`corpus.jsonl`,
`queries.jsonl`, `qrels/*.tsv`) or the built-in public synthetic smoke split,
reporting `nDCG@k`, `MRR@k`, `Recall@k`, and per-query latency without touching
any private data.

Usage::

    cd embedder
    python scripts/mteb_retrieval_eval.py --provider fake
    python scripts/mteb_retrieval_eval.py --beir-dir /path/to/scifact --split test
    python scripts/mteb_retrieval_eval.py --beir-dir /path/to/scifact \\
        --reranker-model cross-encoder/ms-marco-TinyBERT-L2-v2
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

_EMBEDDER_ROOT = Path(__file__).resolve().parent.parent
if str(_EMBEDDER_ROOT) not in sys.path:
    sys.path.insert(0, str(_EMBEDDER_ROOT))

from embedder_service import models  # noqa: E402
from embedder_service.config import get_settings  # noqa: E402

_SMOKE_CORPUS: dict[str, str] = {
    "d1": "PostgreSQL advisory locks require a direct session-pinned connection bypassing PgBouncer transaction pooling.",
    "d2": "Cross-encoder reranking with jina-reranker-v1-tiny-en scores query-document pairs in ONNX Runtime.",
    "d3": "OAuth PKCE token rotation uses a single-flight lock and persists updated credentials atomically.",
    "d4": "Next.js App Router rewrites proxy API prefixes to the FastAPI backend over loopback HTTP.",
    "d5": "SQLite WAL mode supports concurrent readers alongside a single writer for local storage.",
}

_SMOKE_QUERIES: dict[str, str] = {
    "q1": "Why do PostgreSQL advisory locks bypass PgBouncer transaction pooling?",
    "q2": "How does the embedder score query document pairs during reranking?",
    "q3": "How is OAuth PKCE token refresh deduplicated across concurrent workers?",
}

_SMOKE_QRELS: dict[str, dict[str, int]] = {
    "q1": {"d1": 2, "d5": 1},
    "q2": {"d2": 2},
    "q3": {"d3": 2},
}


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def ndcg_at_k(ranked_doc_ids: list[str], qrels: dict[str, int], k: int) -> float:
    dcg = 0.0
    for idx, doc_id in enumerate(ranked_doc_ids[:k]):
        rel = qrels.get(doc_id, 0)
        if rel > 0:
            dcg += (2**rel - 1) / math.log2(idx + 2)
    ideal_rels = sorted((r for r in qrels.values() if r > 0), reverse=True)[:k]
    idcg = sum((2**rel - 1) / math.log2(idx + 2) for idx, rel in enumerate(ideal_rels))
    return dcg / idcg if idcg > 0 else 0.0


def mrr_at_k(ranked_doc_ids: list[str], qrels: dict[str, int], k: int) -> float:
    for idx, doc_id in enumerate(ranked_doc_ids[:k]):
        if qrels.get(doc_id, 0) > 0:
            return 1.0 / (idx + 1)
    return 0.0


def recall_at_k(ranked_doc_ids: list[str], qrels: dict[str, int], k: int) -> float:
    relevant = {doc_id for doc_id, rel in qrels.items() if rel > 0}
    if not relevant:
        return 0.0
    hits = sum(1 for doc_id in ranked_doc_ids[:k] if doc_id in relevant)
    return hits / len(relevant)


def load_beir_dataset(
    beir_dir: Path, split: str = "test"
) -> tuple[dict[str, str], dict[str, str], dict[str, dict[str, int]]]:
    corpus: dict[str, str] = {}
    with (beir_dir / "corpus.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            title = (row.get("title") or "").strip()
            text = (row.get("text") or "").strip()
            corpus[str(row["_id"])] = f"{title}\n{text}".strip() if title else text

    queries: dict[str, str] = {}
    with (beir_dir / "queries.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            queries[str(row["_id"])] = str(row["text"])

    qrels: dict[str, dict[str, int]] = {}
    qrels_path = beir_dir / "qrels" / f"{split}.tsv"
    with qrels_path.open(encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        for idx, parts in enumerate(reader):
            if not parts or (idx == 0 and parts[0].lower().startswith("query")):
                continue
            qid, did, score = str(parts[0]), str(parts[1]), int(float(parts[2]))
            if score > 0:
                qrels.setdefault(qid, {})[did] = score

    queries = {qid: text for qid, text in queries.items() if qid in qrels}
    return corpus, queries, qrels


def evaluate_retrieval(
    corpus: dict[str, str],
    queries: dict[str, str],
    qrels: dict[str, dict[str, int]],
    *,
    embedder: models.Embedder,
    reranker: models.Reranker | None,
    top_k: int = 10,
    rerank_depth: int = 25,
) -> dict[str, Any]:
    doc_ids = list(corpus.keys())
    doc_texts = [corpus[did] for did in doc_ids]
    t0 = time.perf_counter()
    doc_vecs = embedder.embed_documents(doc_texts)
    corpus_embed_ms = (time.perf_counter() - t0) * 1000.0

    dense_ndcg, dense_mrr, dense_recall = [], [], []
    rerank_ndcg, rerank_mrr, rerank_recall = [], [], []
    rerank_latencies_ms: list[float] = []

    depth = max(top_k, rerank_depth)
    for qid, qtext in queries.items():
        rel_map = qrels.get(qid, {})
        if not rel_map:
            continue
        qvec = embedder.embed_query(qtext)
        scored = sorted(
            ((cosine_similarity(qvec, dvec), did) for did, dvec in zip(doc_ids, doc_vecs, strict=True)),
            key=lambda item: item[0],
            reverse=True,
        )
        dense_ranked = [did for _, did in scored[:depth]]
        dense_ndcg.append(ndcg_at_k(dense_ranked, rel_map, top_k))
        dense_mrr.append(mrr_at_k(dense_ranked, rel_map, top_k))
        dense_recall.append(recall_at_k(dense_ranked, rel_map, top_k))

        if reranker is not None and dense_ranked:
            candidate_texts = [corpus[did] for did in dense_ranked]
            rt0 = time.perf_counter()
            rscores = reranker.rerank(qtext, candidate_texts)
            rerank_latencies_ms.append((time.perf_counter() - rt0) * 1000.0)
            reranked = [
                did
                for _, did in sorted(
                    zip(rscores, dense_ranked, strict=True),
                    key=lambda item: item[0],
                    reverse=True,
                )
            ]
        else:
            reranked = dense_ranked

        rerank_ndcg.append(ndcg_at_k(reranked, rel_map, top_k))
        rerank_mrr.append(mrr_at_k(reranked, rel_map, top_k))
        rerank_recall.append(recall_at_k(reranked, rel_map, top_k))

    n_queries = len(dense_ndcg) or 1
    return {
        "queries_evaluated": len(dense_ndcg),
        "corpus_size": len(doc_ids),
        "top_k": top_k,
        "rerank_depth": depth,
        "corpus_embed_ms": round(corpus_embed_ms, 2),
        "dense": {
            f"ndcg@{top_k}": round(sum(dense_ndcg) / n_queries, 4),
            f"mrr@{top_k}": round(sum(dense_mrr) / n_queries, 4),
            f"recall@{top_k}": round(sum(dense_recall) / n_queries, 4),
        },
        "reranked": {
            f"ndcg@{top_k}": round(sum(rerank_ndcg) / n_queries, 4),
            f"mrr@{top_k}": round(sum(rerank_mrr) / n_queries, 4),
            f"recall@{top_k}": round(sum(rerank_recall) / n_queries, 4),
            "mean_latency_ms": round(
                sum(rerank_latencies_ms) / len(rerank_latencies_ms), 2
            )
            if rerank_latencies_ms
            else 0.0,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--beir-dir",
        type=Path,
        default=None,
        help="Path to a BEIR dataset directory (corpus.jsonl, queries.jsonl, qrels/<split>.tsv). "
        "Omit to run the built-in public synthetic smoke split.",
    )
    parser.add_argument("--split", default="test", help="BEIR qrels split name (default: test)")
    parser.add_argument(
        "--provider",
        choices=("onnx", "fake"),
        default="onnx",
        help="Model provider: onnx (real fastembed models) or fake (deterministic smoke double)",
    )
    parser.add_argument(
        "--embedding-model",
        default=None,
        help="Override MEMORY_EMBEDDING_MODEL (default: config default)",
    )
    parser.add_argument(
        "--reranker-model",
        default=None,
        help="Override MEMORY_RERANKER_MODEL (default: config default)",
    )
    parser.add_argument("--top-k", type=int, default=10, help="Cutoff k for metrics (default: 10)")
    parser.add_argument(
        "--rerank-depth",
        type=int,
        default=25,
        help="Number of dense candidates passed to the cross-encoder (default: 25)",
    )
    args = parser.parse_args(argv)

    os.environ["MEMORY_EMBEDDING_PROVIDER"] = args.provider
    os.environ["MEMORY_RERANKER_PROVIDER"] = args.provider
    if args.embedding_model:
        os.environ["MEMORY_EMBEDDING_MODEL"] = args.embedding_model
    if args.reranker_model:
        os.environ["MEMORY_RERANKER_MODEL"] = args.reranker_model
    get_settings.cache_clear()
    models.reset_model_singletons()

    embedder = models.get_embedder()
    if embedder is None:
        print("error: embedder failed to initialize", file=sys.stderr)
        return 1
    reranker = models.get_reranker()

    if args.beir_dir is not None:
        corpus, queries, qrels = load_beir_dataset(args.beir_dir, split=args.split)
    else:
        corpus, queries, qrels = _SMOKE_CORPUS, _SMOKE_QUERIES, _SMOKE_QRELS

    summary = evaluate_retrieval(
        corpus,
        queries,
        qrels,
        embedder=embedder,
        reranker=reranker,
        top_k=args.top_k,
        rerank_depth=args.rerank_depth,
    )
    settings = get_settings()
    summary["provider"] = args.provider
    summary["embedding_model"] = settings.memory_embedding_model
    summary["reranker_model"] = models.loaded_reranker_model() or settings.memory_reranker_model
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
