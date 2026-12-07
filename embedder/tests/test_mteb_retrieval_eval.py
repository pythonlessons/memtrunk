"""Offline unit tests for the MTEB / BEIR retrieval evaluation harness."""

from __future__ import annotations

import json
from pathlib import Path

from embedder_service import models
from scripts import mteb_retrieval_eval as eval_mod


def test_ir_metrics_exact_and_partial_ranking() -> None:
    qrels = {"d1": 2, "d2": 1}
    assert eval_mod.ndcg_at_k(["d1", "d2", "d3"], qrels, k=10) == 1.0
    assert eval_mod.mrr_at_k(["d3", "d1", "d2"], qrels, k=10) == 0.5
    assert eval_mod.recall_at_k(["d1", "d3"], qrels, k=2) == 0.5
    assert eval_mod.ndcg_at_k(["d3"], {}, k=10) == 0.0


def test_load_beir_dataset_and_evaluate_with_fake_provider(tmp_path: Path) -> None:
    (tmp_path / "corpus.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"_id": "c1", "title": "Postgres Locks", "text": "Advisory locks use direct session connections."}),
                json.dumps({"_id": "c2", "title": "OAuth PKCE", "text": "Token rotation uses single flight."}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / "queries.jsonl").write_text(
        json.dumps({"_id": "q1", "text": "Postgres advisory locks session connections"}) + "\n",
        encoding="utf-8",
    )
    qrels_dir = tmp_path / "qrels"
    qrels_dir.mkdir()
    (qrels_dir / "test.tsv").write_text("query-id\tcorpus-id\tscore\nq1\tc1\t1\n", encoding="utf-8")

    corpus, queries, qrels = eval_mod.load_beir_dataset(tmp_path, split="test")
    assert set(corpus) == {"c1", "c2"}
    assert queries == {"q1": "Postgres advisory locks session connections"}
    assert qrels == {"q1": {"c1": 1}}

    summary = eval_mod.evaluate_retrieval(
        corpus,
        queries,
        qrels,
        embedder=models.FakeEmbedder(dim=64),
        reranker=models.FakeReranker(),
        top_k=2,
        rerank_depth=2,
    )
    assert summary["queries_evaluated"] == 1
    assert summary["dense"]["ndcg@2"] == 1.0
    assert summary["reranked"]["ndcg@2"] == 1.0


def test_cli_smoke_split_runs_offline(capsys) -> None:
    rc = eval_mod.main(["--provider", "fake", "--top-k", "3"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["provider"] == "fake"
    assert payload["queries_evaluated"] == 3
    assert payload["reranked"]["ndcg@3"] > 0.9
