"""The seam types of the embedder clients: the Embedder/Reranker protocols, the failure kind of an
embed or rerank call, and FakeEmbedder/FakeReranker, the deterministic in-process doubles for the
test suite (provider="fake"; no network, no models)."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Literal, Protocol


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    def rerank(self, query: str, documents: list[str]) -> list[float]: ...


# Why a failed embed failed, for callers that must decide whether the DATA is at
# fault: only "rejected" (the embedder answered and refused) is attributable to a
# row — see embed_documents_classified.
EmbedFailureKind = Literal["none", "rejected", "unavailable"]

# HTTP statuses that mean the request never reached a healthy embedder: the reverse
# proxy in front of it answered instead (rolling restart, model warm-up) or the
# embedder shed load. The payload was never judged, so these are NOT attributable.
_GATEWAY_STATUSES = frozenset({429, 502, 503, 504})


def _classify_embed_exception(exc: BaseException) -> EmbedFailureKind:
    """Attribute an embed/rerank call FAILURE to "rejected" (a non-gateway HTTP
    status — the embedder read the payload and refused it) or "unavailable"
    (everything else: a gateway-class status, a transport failure, or any other
    exception) — see EmbedFailureKind above. The ONE decision point
    shared by embed_documents_classified() (what it returns as `kind`) and the
    weighted-concurrent router below (whether to advance to the next candidate) —
    never duplicate this logic at either call site.
    """
    import httpx  # noqa: PLC0415 — keep module import light

    if isinstance(exc, httpx.HTTPStatusError):
        return "unavailable" if exc.response.status_code in _GATEWAY_STATUSES else "rejected"
    return "unavailable"


_WORD_RE = re.compile(r"\w+")


# --- fake (deterministic, test-only) ------------------------------------------


def _hash_bucket(word: str, dim: int) -> int:
    digest = hashlib.blake2b(word.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % dim


class FakeEmbedder:
    """Deterministic hashing-trick bag-of-words embedder — no download, no ML.

    The same input text always produces the same vector, and texts sharing words
    land closer in cosine space than unrelated texts — all the test suite needs
    from a "sane" embedding double.
    """

    def __init__(self, dim: int) -> None:
        self._dim = dim

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        for word in _WORD_RE.findall(text.lower()):
            vec[_hash_bucket(word, self._dim)] += 1.0
        norm = math.sqrt(sum(x * x for x in vec))
        return [x / norm for x in vec] if norm else vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class FakeReranker:
    """Deterministic lexical-overlap reranker double: score = shared word count."""

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        q_words = set(_WORD_RE.findall(query.lower()))
        return [float(len(q_words & set(_WORD_RE.findall(d.lower())))) for d in documents]
