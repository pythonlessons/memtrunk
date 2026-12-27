"""Every function that sends text to a model states how it reads the memory state first.

A person can turn memory off while a job runs. The send gate (``shared/send_gate.py``) reads the
state before a request, but only inside a scope. This test reads the syntax tree of each module and
fails for a new sender or a new HTTP call that no table entry covers.

The transport rule: each HTTP call on a client is in ``TRANSPORTS``. ``LLMClient`` is built only
where ``LLM_CLIENT_USERS`` says. The two model transports read the gate above the request.

The sender rule: ``SENDERS`` names the model client calls. Each function that refers to one, also
with no call, is in ``CLASSIFIED``, and the test checks the claim of its class where a scan can:

- ``scope``: each reference is inside a ``with`` of a scope opener, or is an argument of ``gated``.
- ``caller-scope``: the function relies on the scope of its caller. Its name is a sender name too,
  and the listed callers are exactly the functions that refer to it.
- ``reads``: each reference is in a scope, or the function awaits the listed consent read above it.
- ``live``: a request that the person makes now. The scan cannot prove this.
- ``fixed``: each call sends constants and UPPER_CASE names only, by position and by keyword.
- ``client``: a layer of a model client. Its name is a sender name, or its class is private to a
  sender, so the rule covers its callers.
- ``wiring``: passes a sender on and calls none.
- ``local``: the model runs in this process. The module imports no HTTP library.
- ``gap``: stored text leaves with no read of the memory state. The reason says why.

Shapes that the scan misses: a name in a string (``getattr``, the endpoint pool), a function that
is defined inside a scope and called outside it, a client under a name that is no client name and
has no client annotation, a send through a library that ``FOREIGN_HTTP`` does not list, and a
sender that ``loop.run_in_executor`` runs from inside a scope, because that call drops the context.
The hooks of an extension are outside this repository.
"""

from __future__ import annotations

import ast
import textwrap
from collections.abc import Iterator
from pathlib import Path

import pytest

import memtrunk_memory
from tests.model_send_census_support import (
    SCOPE_OPENERS,
    Key,
    Ref,
    all_references,
    foreign_http_imports,
    gate_is_above,
    http_calls,
    last_name,
    opens,
    parse_trees,
    read_above,
    sends_constants,
    units,
)

REPO = Path(memtrunk_memory.__file__).resolve().parents[2]
ROOTS = ("memory/memtrunk_memory", "memtrunk_launcher")
PKG = "memory/memtrunk_memory/"
INGEST = f"{PKG}ingestion/"
CLIENTS = f"{PKG}clients/"
WORKER = f"{INGEST}consolidation.py"
SUMMARIZER = f"{INGEST}summarizer.py"

SENDERS = frozenset(
    {
        "digest_session",
        "summarize_session",
        "extract_facts",
        "extract_procedures",
        "complete_adjudication",
        "complete_single_attempt",
        "complete_structured",
        "embed",
        "embed_documents",
        "embed_documents_off_loop",
        "embed_documents_classified",
        "embed_query",
        "rerank",
        "rerank_rows",
        "adjudicate",
        "plan_ingest",
        "plan_tiers",
        "digest_chunk",
        "_digest_one",
        "_complete",
        "_post_once",
        "_post",
        "ping",
    }
)
# ``complete`` is not a sender name, because the job queue uses it too. It is a method of
# ``LLMClient``, and the transport rule limits who builds one.
CLIENT_CLASSES = {"LLMClient": None, "_Chunk": "digest_chunk"}  # The sender that builds each.
TRANSPORTS = {
    (f"{CLIENTS}llm_client.py", "LLMClient._post"): "the LLM request; _post_once reads the gate",
    (f"{CLIENTS}embedder_router.py", "_RemoteModelClient._post"): "the embed and rerank request",
    (f"{CLIENTS}embedder_control.py", "probe_embedder_health"): "a health read, no stored text",
    (f"{CLIENTS}embedder_control.py", "_send_config_request"): "the settings push, no stored text",
    (f"{PKG}admin/embedder.py", "logs"): "reads the embedder log, no stored text",
    (f"{PKG}admin/embedder.py", "logs_stream"): "reads the embedder log, no stored text",
    (f"{PKG}hooks_cli.py", "http_transport"): "a hook call to the memory service, not to a model",
}
# (path, function) -> (the gate call, the calls that it must stand above)
GATED_TRANSPORTS = {
    (SUMMARIZER, "ApiSummarizer._post_once"): ("send_gate.check", ("begin_attempt", "complete")),
    (f"{CLIENTS}embedder_router.py", "_RemoteModelClient._post"): (
        "send_gate.check_from_thread",
        ("post",),
    ),
}
LLM_CLIENT_USERS = {(SUMMARIZER, "ApiSummarizer._post_once"), (SUMMARIZER, "probe_api_summarizer")}

_SCOPE = ("scope", "opens the send gate around its model work")
_CLIENT = ("client", "a layer of a model client")
_LIVE = ("live", "recall or remember of the person, now")
_WIRING = ("wiring", "passes the sender to a plan")
_GAP = ("gap", "sends stored turns to a remote embedder with no hard off read; a follow-up")


def _under(*callers: str) -> tuple[str, str, tuple[str, ...]]:
    return ("caller-scope", "runs under the scope of its caller", callers)


def _reads(read: str) -> tuple[str, str, str]:
    return ("reads", "a consent read stands above the send", read)


_PLAN_TIERS = f"{INGEST}ingest_plan.py::plan_tiers"
_PLAN_INGEST = f"{INGEST}ingest_plan.py::plan_ingest"
_STORE = f"{INGEST}agent_report_facts.py::_store"
_WRITE = f"{INGEST}subagent_turn_facts.py::_write"
_DIGEST = f"{WORKER}::_digest_and_store"

# path -> function -> (class, reason) or (class, reason, detail)
CLASSIFIED: dict[str, dict[str, tuple]] = {
    f"{PKG}admin/summarizer.py": {"_test_crosscheck": ("fixed", "a connection test")},
    f"{CLIENTS}embedder_client.py": {
        "embed_documents_off_loop": _CLIENT,
        "embed_documents_classified": _CLIENT,
    },
    f"{CLIENTS}embedder_router.py": {
        "RemoteEmbedder.embed_documents": _CLIENT,
        "RemoteEmbedder.embed_query": _CLIENT,
        "RemoteReranker.rerank": _CLIENT,
    },
    f"{CLIENTS}llm_client.py": {
        "LLMClient.ping": ("fixed", "a readiness probe"),
        "LLMClient.complete": _CLIENT,
    },
    f"{CLIENTS}local_embedder.py": {
        "LocalEmbedder._embed": ("local", "the ONNX model of this process"),
        "LocalEmbedder.embed_query": _CLIENT,
    },
    f"{INGEST}adjudicator.py": {
        "adjudicate": _under(
            f"{INGEST}dedup_sweep.py::run_dedup_sweep",
            f"{INGEST}ingest_plan.py::PlanHooks",
            _PLAN_INGEST,
            f"{WORKER}::_plan_hooks",
        )
    },
    f"{INGEST}agent_report.py": {"_process": _reads("eligible")},
    f"{INGEST}agent_report_facts.py": {
        "extract_report_facts": _reads("eligible"),
        "_store": _SCOPE,
    },
    WORKER: {
        "_known_facts_for_digest": _under(
            f"{WORKER}::_start_digest_prefetch",
            _DIGEST,
            f"{INGEST}agent_report_facts.py::extract_report_facts",
            f"{INGEST}subagent_turn_facts.py::run_subagent_turn_facts",
        ),
        "_start_digest_prefetch": _SCOPE,
        "_synthesize": _under(_DIGEST),
        "_rollup_row": _under(_DIGEST),
        "_digest_and_store": _under(f"{WORKER}::_process_claimed_job"),
        "_process_claimed_job": _SCOPE,
        "_plan_hooks": _WIRING,
        # No function of the package calls it. A new caller must be listed here.
        "ingest_facts": _under(),
        "consolidate_episodic_to_semantic": _SCOPE,
        "consolidate_to_procedural": _SCOPE,
    },
    f"{INGEST}dedup_sweep.py": {"run_dedup_sweep": _SCOPE},
    f"{INGEST}digest_split.py": {"_Chunk.send": _CLIENT},
    f"{INGEST}direct_ingest.py": {"_remember": _LIVE},
    f"{INGEST}enrichment.py": {
        "enrich_batch": _GAP,
        "_reembed_rows_individually": _GAP,
        "_embed_chunk_texts": _GAP,
        "reembed_batch": _GAP,
    },
    f"{INGEST}ingest_plan.py": {
        "PlanHooks": _WIRING,
        "plan_ingest": _under(_PLAN_TIERS, f"{WORKER}::ingest_facts"),
        "plan_tiers": _under(
            _STORE, _WRITE, _DIGEST, f"{WORKER}::consolidate_episodic_to_semantic"
        ),
    },
    f"{INGEST}structured_output.py": {"complete_structured": _CLIENT},
    f"{INGEST}subagent_turn_facts.py": {
        "_run_windows": _reads("eligible"),
        "_write": _SCOPE,
        "run_subagent_turn_facts": _SCOPE,
    },
    SUMMARIZER: {
        **{
            f"ApiSummarizer.{name}": _CLIENT
            for name in (
                "_complete",
                "complete_single_attempt",
                "_digest_one",
                "digest_session",
                "summarize_session",
                "extract_facts",
                "extract_procedures",
                "complete_adjudication",
            )
        },
        "probe_api_summarizer": ("fixed", "a readiness probe"),
    },
    f"{PKG}retrieval/recall.py": {"_recall_candidates": _LIVE, "recall": _LIVE},
    f"{PKG}retrieval/rerank.py": {"rerank_rows": _CLIENT},
}

TREES = parse_trees(REPO, ROOTS)


def _entries() -> Iterator[tuple[Key, tuple]]:
    for path, functions in CLASSIFIED.items():
        for function, entry in functions.items():
            yield (path, function), entry


def sender_names() -> frozenset[str]:
    under = (key[1].rsplit(".", 1)[-1] for key, entry in _entries() if entry[0] == "caller-scope")
    return SENDERS | frozenset(under)


# One walk of the tree serves the senders and the client classes.
_WATCHED = all_references(TREES, sender_names() | frozenset(CLIENT_CLASSES))


def _referring(names: frozenset[str]) -> dict[Key, list[Ref]]:
    return {
        key: kept
        for key, refs in _WATCHED.items()
        if (kept := [ref for ref in refs if ref.name in names])
    }


REFERENCES = _referring(sender_names())


def _unit(key: Key) -> ast.AST:
    return next(node for name, node in units(TREES[key[0]]) if name == key[1])


def _key(caller: str) -> Key:
    path, function = caller.split("::")
    return path, function


def test_every_sender_is_classified():
    assert sorted(set(REFERENCES) - {key for key, _ in _entries()}) == []


def test_no_entry_is_stale():
    assert sorted({key for key, _ in _entries()} - set(REFERENCES)) == []


@pytest.mark.parametrize(
    "key, entry",
    list(_entries()),
    ids=[f"{path.rsplit('/', 1)[-1]}::{function}" for (path, function), _ in _entries()],
)
def test_the_claim_of_each_class_holds(key: Key, entry: tuple):
    refs, kind = REFERENCES[key], entry[0]
    if kind == "scope":
        assert [ref.line for ref in refs if not ref.scoped] == []
    elif kind == "caller-scope":
        name = key[1].rsplit(".", 1)[-1]
        callers = {
            other for other, found in REFERENCES.items() for ref in found if ref.name == name
        }
        assert callers - {key} == {_key(caller) for caller in entry[2]}
        assert {_key(caller) for caller in entry[2]} <= {known for known, _ in _entries()}
    elif kind == "reads":
        assert [ref.line for ref in refs if not (ref.scoped or read_above(ref, entry[2]))] == []
    elif kind == "fixed":
        assert all(ref.call is not None and sends_constants(ref.call) for ref in refs)
    elif kind == "client":
        owner, _, name = key[1].rpartition(".")
        assert name in SENDERS or owner in CLIENT_CLASSES
    elif kind == "wiring":
        assert [ref.line for ref in refs if ref.call is not None] == []
    elif kind == "local":
        nodes = ast.walk(TREES[key[0]])
        imports = {a.name for n in nodes if isinstance(n, ast.Import) for a in n.names}
        assert "httpx" not in imports and not foreign_http_imports(TREES[key[0]])
    else:
        assert kind in {"live", "gap"} and entry[1]


def test_a_private_client_class_is_built_only_by_its_sender():
    for name, sender in CLIENT_CLASSES.items():
        if sender is None:  # LLM_CLIENT_USERS covers it.
            continue
        users = _referring(frozenset({name}))
        calls = {key for key, refs in users.items() if any(ref.call for ref in refs)}
        assert {key[1].rsplit(".", 1)[-1] for key in calls} == {sender}
        assert sender in SENDERS


def test_every_scope_opener_leads_to_the_gate():
    openers = SCOPE_OPENERS | {"gated"}
    defined = {
        function: unit
        for tree in TREES.values()
        for function, unit in units(tree)
        if function in openers
    }
    assert set(defined) == openers
    for name, unit in defined.items():
        calls = [node for node in ast.walk(unit) if isinstance(node, ast.Call)]
        # An opener cannot vouch for itself.
        assert any(opens(call) and last_name(call) != name for call in calls), name


def test_each_http_call_is_in_the_transport_table():
    assert http_calls(TREES) == set(TRANSPORTS)


def test_the_llm_client_is_built_only_where_the_table_says():
    assert set(_referring(frozenset({"LLMClient"}))) == LLM_CLIENT_USERS


def test_no_module_imports_another_http_library():
    assert {
        path: found for path, tree in TREES.items() if (found := foreign_http_imports(tree))
    } == {}


@pytest.mark.parametrize("key", GATED_TRANSPORTS, ids=lambda key: key[1])
def test_each_model_transport_reads_the_gate_above_the_request(key: Key):
    assert gate_is_above(_unit(key), *GATED_TRANSPORTS[key])


def _parse(source: str) -> ast.Module:
    return ast.parse(textwrap.dedent(source))


def _scan(source: str) -> dict[Key, list[Ref]]:
    return all_references({"m.py": _parse(source)}, SENDERS)


def test_the_scanner_finds_references_aliases_and_scopes():
    found = _scan(
        """
        from .plan import plan_tiers as tiers

        async def scoped(sm, job):
            async with job_send_scope(sm, job.user_id, None, meter):
                async def call(s):
                    return await s.digest_session([])
            await gated(job, tiers)(sm)

        async def bare(client):
            run = client.embed_documents
            async with something_else():
                await tiers()

        class Hooks:
            embed = adjudicate
        """
    )

    assert {
        key[1]: [(r.name, r.scoped, bool(r.call)) for r in refs] for key, refs in found.items()
    } == {
        "scoped": [("digest_session", True, True), ("plan_tiers", True, False)],
        "bare": [("embed_documents", False, False), ("plan_tiers", False, True)],
        "Hooks": [("adjudicate", False, False)],
    }


@pytest.mark.parametrize(
    "body, above",
    [
        ("await send_gate.check()\n    meter.begin_attempt()", True),
        ("meter.begin_attempt()\n    await send_gate.check()", False),
        ("if on:\n        await send_gate.check()\n    meter.begin_attempt()", False),
        ("meter.begin_attempt()", False),
    ],
)
def test_the_order_check_reads_the_statements(body: str, above: bool):
    function = ast.parse(f"async def send():\n    {body}\n").body[0]

    assert gate_is_above(function, "send_gate.check", ("begin_attempt",)) is above


def test_the_read_check_wants_the_read_above_the_send():
    above = _scan("async def f(s):\n    await eligible()\n    await s.embed_query('a')\n")
    below = _scan("async def f(s):\n    await s.embed_query('a')\n    await eligible()\n")

    assert read_above(above["m.py", "f"][0], "eligible")
    assert not read_above(below["m.py", "f"][0], "eligible")


@pytest.mark.parametrize(
    "call, fixed",
    [
        ("s.ping('a', PROMPT, max_tokens=_LIMIT, timeout_s=timeout_s)", True),
        ("s.ping(row.content)", False),
        ("s.ping(*rows)", False),
        ("s.ping('a', user=row.content)", False),
        ("s.ping('a', user=text)", False),
        ("s.ping('a', **options)", False),
    ],
)
def test_the_fixed_check_reads_each_argument(call: str, fixed: bool):
    assert sends_constants(ast.parse(call).body[0].value) is fixed  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "source",
    [
        "async def f(url):\n    async with httpx.AsyncClient() as c:\n        await c.post(url)",
        "async def f(c: httpx.AsyncClient, url):\n    await c.get(url)",
        "def f(url):\n    session = httpx.Client()\n    session.stream('GET', url)",
        "def f(self, url):\n    self._client.post(url)",
        "def f(url):\n    httpx.post(url)",
        "async def f(url):\n    await get_http_client().request('GET', url)",
    ],
)
def test_the_scanner_finds_an_http_call(source: str):
    assert http_calls({"m.py": _parse(source)}) == {("m.py", "f")}


def test_the_scanner_ignores_a_mapping_read_and_finds_a_foreign_library():
    assert http_calls({"m.py": _parse("def f(headers):\n    return headers.get('a')")}) == set()
    assert foreign_http_imports(_parse("from urllib import request\nimport requests")) == {
        "urllib.request",
        "requests",
    }
    assert foreign_http_imports(_parse("from urllib.parse import urlsplit")) == set()
    assert foreign_http_imports(_parse("from httpx import post as send\nsend(url)")) == {
        "httpx.post"
    }
    assert foreign_http_imports(_parse("import httpx\nfrom httpx import AsyncClient")) == set()
