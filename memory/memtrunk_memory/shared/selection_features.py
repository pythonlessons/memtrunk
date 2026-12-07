"""Per-request inputs of the selection scorer, built from one recall result.

``candidate_meta`` gives the seven metadata values of each row. ``extra_columns`` gives the
``EXTRA_WIDTH`` text-derived numbers of each row: ``STREAM_WIDTH`` numbers about how each retrieval
leg ranked the row, then ``LEXICAL_WIDTH`` numbers about the overlap of the query text and the row
text. The functions use the standard library only and return the same values for the same inputs.
Nothing is cached across requests. Row text is user content, so the only memo is the word scan that
lives for one call. This module imports nothing from another sub-package.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from itertools import chain
from typing import Any, Final

from .selection_scoring import KNOWLEDGE_TYPES, TIERS, MetaRow

_INPUT_ROLES = (
    "user",
    "assistant",
    "summary",
    "fact",
    "procedure",
    "doc",
    "agent_reported",
    "other",
)
_POOL_FIELDS = (
    "lexicalRank",
    "lexicalScore",
    "denseRank",
    "denseScore",
    "conceptRank",
    "fusedScore",
)

EPS: Final = 1e-9
QUERY_MAX_CHARS: Final = 2000
QUERY_TRIGRAM_CHARS: Final = 512
MAX_SPECIAL_WORD_CHARS: Final = 128
ROW_VIEW_HEAD: Final = 1000
ROW_VIEW_TAIL: Final = 500
LONG_TOKEN_LEN: Final = 6
MIN_QUOTED_CHARS: Final = 3

_EXTS: Final = "py|tsx?|jsx?|md|json|sh|sql|ya?ml|toml|csv|txt|html|css"
_TOKEN_RE: Final = re.compile(r"[a-z0-9_]{2,}")
_QUOTED_RE: Final = re.compile(r"`([^`\n]{0,200})`|\"([^\"\n]{0,200})\"")
_SPECIAL_RE: Final = re.compile(
    "|".join(
        (
            r"(?P<flag>(?<![\w-])--[a-z][a-z0-9]*(?:-[a-z0-9]+)*)",
            rf"(?P<path>(?<![\w/.-])\.{{0,2}}/?(?:[\w.-]+/)+[\w.-]+"
            rf"|\b\w+(?:-\w+)*\.(?:{_EXTS})\b|(?<!\w)\.(?:{_EXTS})\b)",
            r"(?P<numver>\b(?i:adr)-\d+\b|\bv\d+(?:\.\d+)+\b|#\d+\b|\b\d+(?:\.\d+)+\b"
            r"|\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,40}\b|\b\d{3,}\b)",
            r"(?P<env>\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b)",
            r"(?P<code>\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b|\b[a-z]+(?:[A-Z][a-z0-9]+)+\b"
            r"|\b(?:[A-Z][a-z0-9]+){2,}\b|\b[A-Za-z_]\w+(?:\.[A-Za-z_]\w+)+\b)",
        )
    )
)
# The row view has at most head + tail + 1 characters and `str.lower()` can turn one character
# into two, so its normalized text stays under 3200. A longer text takes the slow path.
_SLICES: Final = tuple(slice(i, i + 3) for i in range(3200))


def _seconds(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except (ValueError, OverflowError, OSError):
        return None


def _rounded(value: Any) -> int | float | None:
    """The value as the recall record keeps it: six significant digits for a float."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return float(f"{value:.6g}")
    return None


def _choice(value: Any, values: Sequence[str]) -> str:
    return value if isinstance(value, str) and value in values else "other"


def candidate_meta(
    rows: Sequence[Mapping[str, Any]],
    pool_ids: Sequence[Any],
    features_by_id: Mapping[Any, Mapping[str, Any]],
    *,
    now: str,
) -> list[MetaRow]:
    """Content length, age in seconds, 1-based pool rank, dense score, tier, role and knowledge
    type of each row. A value the request did not record is None."""
    pool_at = {item_id: index for index, item_id in enumerate(pool_ids)}
    now_seconds = _seconds(now)
    meta: list[MetaRow] = []
    for row in rows:
        position = pool_at.get(row["id"])
        row_seconds = _seconds(row.get("ts"))
        age = (
            max(0.0, now_seconds - row_seconds)
            if now_seconds is not None and row_seconds is not None
            else None
        )
        role = _choice(row.get("role"), _INPUT_ROLES)
        dense = (
            None
            if position is None
            else _rounded(features_by_id.get(pool_ids[position], {}).get("denseScore"))
        )
        meta.append(
            (
                len(row.get("content") or ""),
                _rounded(age),
                None if position is None else position + 1,
                dense,
                _choice(row.get("tier"), TIERS),
                "agent_report" if role == "agent_reported" else role,
                _choice(row.get("knowledgeType"), KNOWLEDGE_TYPES),
            )
        )
    return meta


def recall_stream_columns(
    rows: Sequence[Mapping[str, Any]],
    *,
    query_chars: int,
    query_multihop: bool,
    query_time_window: bool,
) -> list[list[float]]:
    """``STREAM_WIDTH`` numbers per pool row. A missing or None value means the leg did not hit.

    Row keys: ``lexicalScore``, ``lexicalRank``, ``fusedScore``, ``denseScore``, ``denseRank``,
    ``conceptRank`` and ``chunkHit``. The fused score is also standardized over the request.
    """
    fused = [None if (v := r.get("fusedScore")) is None else float(v) for r in rows]
    present = [v for v in fused if v is not None]
    mean = sum(present) / len(present) if present else 0.0
    std = math.sqrt(sum((v - mean) ** 2 for v in present) / len(present)) if present else 0.0
    q_chars = math.log1p(max(query_chars, 0))
    multihop, time_window = float(query_multihop), float(query_time_window)

    def recip(rank: Any) -> float:
        return 0.0 if rank is None else 1.0 / (1.0 + max(float(rank), 0.0))

    out = []
    for r, f in zip(rows, fused, strict=True):
        lexical = r.get("lexicalScore") is not None
        dense = r.get("denseScore") is not None
        out.append(
            [
                float(r.get("lexicalScore") or 0.0),
                float(lexical),
                recip(r.get("lexicalRank")),
                0.0 if f is None else f,
                0.0 if f is None else (f - mean) / (std + EPS),
                float(dense),
                recip(r.get("denseRank")),
                float(r.get("conceptRank") is not None),
                float(lexical and dense),
                float(bool(r.get("chunkHit"))),
                q_chars,
                multihop,
                time_window,
            ]
        )
    return out


@dataclass(frozen=True, slots=True)
class _QueryProfile:
    n_chars: int
    n_tokens: int
    trigrams: frozenset[str]
    tokens: frozenset[str]
    long_tokens: frozenset[str]
    bigrams: frozenset[tuple[str, str]]
    code_ids: frozenset[str]
    paths: frozenset[str]
    num_vers: frozenset[str]
    flags_env: frozenset[str]
    quoted: frozenset[str]
    n_special: int


@dataclass(frozen=True, slots=True)
class _RowScan:
    norm: str
    tokens: list[str]
    token_set: set[str]
    num_vers: set[str]
    n_special: int


def _special_matches(text: str) -> Iterator[tuple[str, str]]:
    # No alternative spans whitespace, so a word of plain lowercase letters cannot start a special
    # item and is skipped before the regex pass. A word over MAX_SPECIAL_WORD_CHARS is skipped too,
    # which bounds the regex backtracking on pathological input.
    for m in _SPECIAL_RE.finditer(
        " ".join(
            w
            for w in text.split()
            if 1 < len(w) <= MAX_SPECIAL_WORD_CHARS and not (w.isalpha() and w.islower())
        )
    ):
        value = m.group().lower()
        yield m.lastgroup or "", value.rstrip(".-") if m.lastgroup == "path" else value


def _profile_query(query_text: str) -> _QueryProfile:
    query_text = query_text[:QUERY_MAX_CHARS]
    norm = " ".join(query_text.lower().split())
    tokens = _TOKEN_RE.findall(norm)
    groups: defaultdict[str, set[str]] = defaultdict(set)
    n_special = 0
    for group, value in _special_matches(query_text):
        n_special += 1
        if group == "env":
            groups["code"].add(value)
            groups["flag"].add(value)
        else:
            groups[group].add(value)
    head = norm[:QUERY_TRIGRAM_CHARS]
    spans = (
        " ".join((m.group(1) or m.group(2) or "").lower().split())
        for m in _QUOTED_RE.finditer(query_text)
    )
    return _QueryProfile(
        n_chars=len(query_text),
        n_tokens=len(tokens),
        trigrams=frozenset(head[i : i + 3] for i in range(len(head) - 2)),
        tokens=frozenset(tokens),
        long_tokens=frozenset(t for t in tokens if len(t) >= LONG_TOKEN_LEN),
        bigrams=frozenset(zip(tokens, tokens[1:], strict=False)),
        code_ids=frozenset(groups["code"]),
        paths=frozenset(groups["path"]),
        num_vers=frozenset(groups["numver"]),
        flags_env=frozenset(groups["flag"]),
        quoted=frozenset(s for s in spans if len(s) >= MIN_QUOTED_CHARS),
        n_special=n_special,
    )


def _scan_word(word: str) -> tuple[int, tuple[str, ...]]:
    """The special item count and the lowered version-like items of one word."""
    if not (1 < len(word) <= MAX_SPECIAL_WORD_CHARS) or (word.isalpha() and word.islower()):
        return 0, ()
    matches = list(_SPECIAL_RE.finditer(word))
    return len(matches), tuple(m.group().lower() for m in matches if m.lastgroup == "numver")


def _scan_row(text: str, word_memo: dict[str, tuple[int, tuple[str, ...]]]) -> _RowScan:
    view = (
        text
        if len(text) <= ROW_VIEW_HEAD + ROW_VIEW_TAIL
        else f"{text[:ROW_VIEW_HEAD]}\n{text[-ROW_VIEW_TAIL:]}"
    )
    norm = " ".join(view.lower().split())
    tokens = _TOKEN_RE.findall(norm)
    words = view.split()
    unique = set(words)
    for word in unique.difference(word_memo):
        word_memo[word] = _scan_word(word)
    return _RowScan(
        norm,
        tokens,
        set(tokens),
        {v for word in unique for v in word_memo[word][1]},
        sum(word_memo[word][0] for word in words),
    )


def _ratio(num: float, den: float) -> float:
    return num / den if den else 0.0


def lexical_columns(query_text: str, row_texts: Sequence[str]) -> list[list[float]]:
    """``LEXICAL_WIDTH`` numbers per row. The query is tokenized once and the IDF weights come from
    the rows of this request. A number with an empty denominator is 0.0."""
    prof = _profile_query(query_text)
    word_memo: dict[str, tuple[int, tuple[str, ...]]] = {}
    scans = [_scan_row(t, word_memo) for t in row_texts]
    commons = [prof.tokens & s.token_set for s in scans]
    df = Counter(chain.from_iterable(commons))
    n_docs = len(scans)
    weight = {
        t: math.log(1.0 + n_docs / (df[t] or 1)) * math.log(1.0 + len(t)) for t in prof.tokens
    }
    total_weight, q_len, q_special = (
        sum(weight.values()),
        math.log1p(prof.n_chars),
        min(1.0, _ratio(prof.n_special, prof.n_tokens)),
    )
    flags = [float(bool(x)) for x in (prof.code_ids, prof.paths, prof.num_vers)]
    n_trigrams, n_tokens, n_long, n_bigrams = (
        len(prof.trigrams),
        len(prof.tokens),
        len(prof.long_tokens),
        len(prof.bigrams),
    )
    out = []
    for s, common in zip(scans, commons, strict=True):
        n_common = len(common)
        idf_cov = _ratio(sum(map(weight.__getitem__, common)), total_weight)
        if prof.trigrams:
            n_tri_len = max(len(s.norm) - 2, 0)
            tri = (
                set(map(s.norm.__getitem__, _SLICES[:n_tri_len]))
                if n_tri_len <= len(_SLICES)
                else {s.norm[j : j + 3] for j in range(n_tri_len)}
            )
            n_tri = len(prof.trigrams & tri)
            tri_jaccard = _ratio(n_tri, n_trigrams + len(tri) - n_tri)
        else:
            tri_jaccard = 0.0
        code = _ratio(sum(c in s.norm for c in prof.code_ids), len(prof.code_ids))
        path = _ratio(
            sum(p in s.norm or p.rsplit("/", 1)[-1] in s.norm for p in prof.paths), len(prof.paths)
        )
        numver = _ratio(len(prof.num_vers & s.num_vers), len(prof.num_vers))
        quoted = _ratio(sum(q in s.norm for q in prof.quoted), len(prof.quoted))
        bigram = (
            _ratio(len(prof.bigrams & set(zip(s.tokens, s.tokens[1:], strict=False))), n_bigrams)
            if prof.bigrams
            else 0.0
        )
        out.append(
            [
                _ratio(n_common, n_tokens + len(s.token_set) - n_common),
                _ratio(n_common, n_tokens),
                idf_cov,
                _ratio(len(prof.long_tokens & s.token_set), n_long),
                tri_jaccard,
                bigram,
                code,
                flags[0],
                path,
                flags[1],
                numver,
                flags[2],
                _ratio(sum(f in s.norm for f in prof.flags_env), len(prof.flags_env)),
                quoted,
                math.log1p(max(map(len, common), default=0)),
                q_len,
                q_special,
                min(1.0, _ratio(s.n_special, len(s.tokens))),
            ]
        )
    return out


def extra_columns(
    rows: Sequence[Mapping[str, Any]],
    pool_ids: Sequence[Any],
    features_by_id: Mapping[Any, Mapping[str, Any]],
    *,
    query_text: str,
    query_multihop: bool,
    query_time_window: bool,
) -> list[list[float]]:
    """``EXTRA_WIDTH`` numbers per row: the recall-stream block, then the lexical block.

    A row whose id is not in ``pool_ids`` gets the stream block of a row that no leg hit.
    """
    pool_rows = []
    for item_id in pool_ids:
        captured = features_by_id.get(item_id, {})
        row = {name: _rounded(captured.get(name)) for name in _POOL_FIELDS}
        row["chunkHit"] = bool(captured.get("chunkHit", False))
        pool_rows.append(row)
    stream = partial(
        recall_stream_columns,
        query_chars=len(query_text),
        query_multihop=query_multihop,
        query_time_window=query_time_window,
    )
    stream_by_id = dict(zip(pool_ids, stream(pool_rows) if pool_rows else [], strict=True))
    blank = stream([{}])[0]
    lexical = lexical_columns(query_text, [str(row.get("content") or "") for row in rows])
    return [
        stream_by_id.get(row.get("id"), blank) + lex for row, lex in zip(rows, lexical, strict=True)
    ]
