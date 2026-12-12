"""Every function that reads ``session_memory`` states how it treats a hidden subagent row.

A shadow or holdout run of the subagent turn-facts stage writes rows with ``isLatest = false``,
``originClass = 'agent'`` and ``sessionKind = 'subagent'``. No reader may show, count or recall such
a row. This test scans the source for each function that selects from ``session_memory`` or
``session_memory_chunk`` (ORM or raw SQL). It fails for a reader that is not in ``CLASSIFIED`` and
for an entry that no longer matches a reader. A new reader must pick a class before it merges.

A class that names a code feature is checked against the source of the function: the entry must
give a token, and the token must appear in the function. The isolation test with data is in
test_subagent_hidden_row_isolation.py.

Classes:
- ``isLatest-gated``: the function filters ``isLatest`` itself, so a retired row never passes.
- ``gated-by-helper``: the function takes its ``isLatest`` filter from a helper that is itself gated.
- ``hidden-excluded``: the function applies ``not_subagent_hidden`` and shows rows that are not latest.
- ``final-gate-protected``: a candidate leg of recall. ``fetch_memories`` drops the row afterwards.
- ``id-list-lookup``: reads explicit ids that a gated read produced, or turns of the working tier.
- ``other-tier-only``: reads rows of another tier or class. A hidden row is never one of those.
- ``counter-or-admin``: a counter, a maintenance read or a worker read that shows no row to a user.
- ``writer-only``: writes counters on rows that the caller holds.
- ``archive-or-purge``: removes, refiles, erases or marks rows by owner and scope.
- ``hidden-marker``: defines the marker itself.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

import memtrunk_memory

REPO = Path(memtrunk_memory.__file__).resolve().parents[2]
ROOTS = ("memory/memtrunk_memory", "memtrunk_benchmarks", "memtrunk_launcher", "scripts")
MODELS = frozenset({"SessionMemory", "SessionMemoryChunk"})
SELECT_CALLS = frozenset({"select", "select_from", "exists"})
RAW_SELECT = re.compile(r"(from|join|into|update)\s+\"?session_memory(_chunk)?\b", re.I)
PREDICATE_NAME = re.compile(r"(clauses|predicate|conditions|filter|clause)$")
CLASSES = frozenset(
    {
        "isLatest-gated",
        "gated-by-helper",
        "hidden-excluded",
        "final-gate-protected",
        "id-list-lookup",
        "other-tier-only",
        "counter-or-admin",
        "writer-only",
        "archive-or-purge",
        "hidden-marker",
    }
)
TOKEN_CLASSES = frozenset({"gated-by-helper", "other-tier-only"})
CANDIDATE_LEGS = ("lexical_search", "dense_search", "dense_search_chunks", "concept_search")

PKG = "memory/memtrunk_memory/"
REPOS = f"{PKG}repositories/"
SM = f"{REPOS}session_memory.py"

_GATED = ("isLatest-gated", "carries the isLatest predicate")
_LEG = ("final-gate-protected", "candidate leg; fetch_memories gates it")
_COUNTER = ("counter-or-admin", "maintenance or counter read, no row shown to a user")
_PURGE = ("archive-or-purge", "removes or refiles rows by owner and scope")
_IDS = ("id-list-lookup", "explicit ids from a gated read")
_HIDDEN = ("hidden-excluded", "applies not_subagent_hidden")
_WORKING = ("other-tier-only", "reads working turns, which a hidden row never is", "working")
_PENDING = (
    "other-tier-only",
    "reads pending subagent working turns, which a hidden row never is",
    "_AGENT_REPORT_PENDING",
)
_HELPER = (
    "gated-by-helper",
    "takes its isLatest filter from _dedup_seed_clauses",
    "_dedup_seed_clauses(",
)

# path -> function -> (class, reason) or (class, reason, token)
CLASSIFIED: dict[str, dict[str, tuple[str, ...]]] = {
    f"{PKG}hooks_cli.py": {
        "_digest_rows": ("other-tier-only", "reads episodic summary rows", "episodic"),
        "store_rows": _HIDDEN,
        "digest_sessions": ("other-tier-only", "reads episodic summary rows", "episodic"),
    },
    f"{PKG}ingestion/agent_report.py": {
        "run_agent_report_tick": _IDS,
    },
    f"{PKG}observability/injection_signal_worker.py": {
        "_score_rendered_rows": ("id-list-lookup", "renderedIds were rendered after the gate"),
        "_score_rendered_rows_v2": ("id-list-lookup", "renderedIds were rendered after the gate"),
    },
    f"{REPOS}agent_report.py": {
        "source_turns": _WORKING,
        "persist": _IDS,
    },
    f"{REPOS}export.py": {
        "owned_extent": _HIDDEN,
        "owned_page": _HIDDEN,
    },
    f"{REPOS}label_stat.py": {
        "delete_memory_labels_for_project": _PURGE,
    },
    f"{REPOS}session_erasure.py": {
        "inventory": (
            "archive-or-purge",
            "erasure counts; hidden rows are erased with their source",
        ),
        "_closure": (
            "archive-or-purge",
            "erasure lineage; hidden rows hold the report id as source",
        ),
        "_other_project_sessions": ("archive-or-purge", "erasure scope check"),
        "remove": ("archive-or-purge", "erasure by lineage closure"),
    },
    SM: {
        "_chunk_project_orm": _LEG,
        "_chunk_project_sql": _LEG,
        "_build_dense_search_sql": _LEG,
        "lexical_search": _LEG,
        "dense_search": _LEG,
        "dense_search_chunks": _LEG,
        "concept_search": _LEG,
        "_term_stats": ("counter-or-admin", "document counts for ranking, no row shown"),
        "get_unenriched_project_pairs": (
            "other-tier-only",
            "capture turns that own no memory row yet",
            "_unenriched_conditions",
        ),
        "_unenriched_conditions": (
            "other-tier-only",
            "capture turns that own no memory row yet",
            "id.is_(None)",
        ),
        "get_unenriched": (
            "other-tier-only",
            "capture turns that own no memory row yet",
            "_unenriched_conditions",
        ),
        "get_unenriched_for_sessions": (
            "other-tier-only",
            "capture turns that own no memory row yet",
            "_unenriched_conditions",
        ),
        "fetch_embedding_stale": _COUNTER,
        "mark_embed_failure": ("writer-only", "writes counters on held rows"),
        "fetch_chunk_stale": _COUNTER,
        "fetch_memories": _GATED,
        "fetch_age_excluded_ids": _IDS,
        "fetch_embeddings_by_ids": _IDS,
        "fetch_session_turns": _GATED,
        "fetch_in_window": _GATED,
        "get_idle_working_sessions": _WORKING,
        "get_material_working_sessions": _WORKING,
        "get_working_turns": _WORKING,
        "get_standing_session_digests": _GATED,
        "get_unconsumed_digests": ("other-tier-only", "reads episodic summary rows", "episodic"),
        "get_semantic_facts": _GATED,
        "nearest_semantic_facts._query": _GATED,
        "_build_top_known_facts_sql": _GATED,
        "top_known_facts": _GATED,
        "_dedup_seed_clauses": _GATED,
        "unswept_derived_rows": _HELPER,
        "count_unswept_derived": _HELPER,
        "latest_derived_text_page": _GATED,
        "get_decayable_derived": (
            "counter-or-admin",
            "decay scan; it writes confidence, shows nothing",
        ),
        "get_knowledge_doc_hashes": ("other-tier-only", "reads knowledge documents", "knowledge"),
        "delete_knowledge_path": _PURGE,
        "_expiry_clause": _PURGE,
        "_delete_doomed_batch": _PURGE,
        "delete_by_project": _PURGE,
        "delete_null_project": _PURGE,
        "activity_cutoffs": _COUNTER,
        "pending_agent_runs": _PENDING,
        "pending_agent_projects": _PENDING,
        "agent_run_pending_ids": _PENDING,
        "agent_run_ready": _WORKING,
        "agent_run_turns": _PENDING,
        "fetch_assistant_turns_by_ids": ("id-list-lookup", "working assistant turns of the owner"),
        "existing_assistant_turn_ids": ("id-list-lookup", "working assistant turns of the owner"),
        "subagent_hidden_clause": ("hidden-marker", "the marker of a hidden row"),
        "max_memory_id": _COUNTER,
        "subagent_hidden_rows": ("archive-or-purge", "pages hidden rows for the purge"),
        "delete_subagent_hidden_rows": ("archive-or-purge", "deletes hidden rows"),
        "unreconstructable_pending_ids": _PENDING,
        "count_pending_agent_turns": _PENDING,
    },
    f"{REPOS}stats.py": {
        "tier_counts": _HIDDEN,
        "embedding_counts": _HIDDEN,
        "knowledge_type_counts": _HIDDEN,
        "project_counts": _HIDDEN,
        "browse_memories": _HIDDEN,
        "count_knowledge_docs": (
            "other-tier-only",
            "counts knowledge documents",
            "_KNOWLEDGE_TIER",
        ),
        "embed_backlog": ("counter-or-admin", "global worker backlog, not user data"),
        "awaiting_consolidation_by_project": _WORKING,
        "_entity_ids_in_project": ("counter-or-admin", "entity ids; a hidden row owns no mention"),
    },
    "memtrunk_benchmarks/_common.py": {
        "file_rows": ("counter-or-admin", "row count of a benchmark store"),
    },
    "memtrunk_benchmarks/_qa_hook.py": {
        "stored_corpus": (
            "other-tier-only",
            "joins stored turns to capture rows",
            "sessionContentId",
        ),
    },
    "memtrunk_benchmarks/scale_bench.py": {
        "refuse_nonempty": ("counter-or-admin", "row count of a benchmark store"),
        "_store.vector_counts": ("counter-or-admin", "vector counts of a benchmark store"),
    },
}


def _own_nodes(function: ast.AST):
    pending = list(ast.iter_child_nodes(function))
    while pending:
        node = pending.pop()
        yield node
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda):
            pending.extend(ast.iter_child_nodes(node))


def _callee(call: ast.Call) -> str | None:
    func = call.func
    return func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)


def _is_model(node: ast.AST) -> bool:
    name = node.id if isinstance(node, ast.Name) else getattr(node, "attr", None)
    return name in MODELS


def _reads_table(function: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    docstring = ast.get_docstring(function, clean=False)
    nodes = list(_own_nodes(function))
    uses_model = any(_is_model(node) for node in nodes)
    orm_select = uses_model and any(
        isinstance(node, ast.Call)
        and (
            _callee(node) in SELECT_CALLS
            or (_callee(node) == "get" and node.args and _is_model(node.args[0]))
        )
        for node in nodes
    )
    raw_select = any(
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value != docstring
        and RAW_SELECT.search(node.value)
        and re.search(r"\bselect\b", node.value, re.I)
        for node in nodes
    )
    return orm_select or raw_select or (uses_model and bool(PREDICATE_NAME.search(function.name)))


def scan() -> dict[str, dict[str, str]]:
    """``path -> function -> source`` of every function that reads the table."""
    found: dict[str, dict[str, str]] = {}

    def visit(parent: ast.AST, prefix: str, source: str, into: dict[str, str]) -> None:
        for child in ast.iter_child_nodes(parent):
            if isinstance(child, ast.ClassDef):
                visit(child, f"{prefix}{child.name}.", source, into)
            elif isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                if _reads_table(child):
                    into[f"{prefix}{child.name}"] = ast.get_source_segment(source, child) or ""
                visit(child, f"{prefix}{child.name}.", source, into)
            else:
                visit(child, prefix, source, into)

    for root in ROOTS:
        for path in sorted((REPO / root).rglob("*.py")) if (REPO / root).is_dir() else []:
            if ".venv" in path.parts or "migrations" in path.parts:
                continue
            source = path.read_text()
            readers: dict[str, str] = {}
            visit(ast.parse(source), "", source, readers)
            if readers:
                found[path.relative_to(REPO).as_posix()] = readers
    return found


SCANNED = scan()


def _entries():
    return [
        (path, name, entry)
        for path, functions in CLASSIFIED.items()
        for name, entry in functions.items()
    ]


def test_every_reader_of_the_table_is_classified() -> None:
    found = {(path, name) for path, functions in SCANNED.items() for name in functions}
    known = {(path, name) for path, name, _entry in _entries()}
    assert found - known == set(), (
        "A function reads session_memory and is not classified. Decide how it treats a hidden "
        "subagent row (isLatest = false), then add it to CLASSIFIED."
    )
    assert known - found == set(), "CLASSIFIED names a function that no longer reads the table."


def test_every_entry_names_a_known_class_and_gives_a_reason() -> None:
    for path, name, entry in _entries():
        assert entry[0] in CLASSES, (path, name)
        assert len(entry) >= 2 and entry[1].strip(), (path, name)
        assert (len(entry) == 3) == (entry[0] in TOKEN_CLASSES), (path, name, "token mismatch")


@pytest.mark.parametrize(("path", "name", "entry"), _entries(), ids=lambda value: str(value)[:60])
def test_the_class_of_a_reader_matches_its_source(
    path: str, name: str, entry: tuple[str, ...]
) -> None:
    source = SCANNED[path][name]
    match entry[0]:
        case "isLatest-gated":
            assert re.search(r"isLatest|is_latest", source), "no isLatest predicate"
        case "hidden-excluded":
            assert "not_subagent_hidden(" in source, "does not apply the hidden-row exclusion"
        case "gated-by-helper" | "other-tier-only":
            assert entry[2] in source, f"token {entry[2]!r} is absent"
        case "hidden-marker":
            assert "isLatest.is_(False)" in source


def test_a_helper_that_a_reader_relies_on_is_gated_itself() -> None:
    gated = {name for _path, name, entry in _entries() if entry[0] == "isLatest-gated"}
    for _path, _name, entry in _entries():
        if entry[0] == "gated-by-helper":
            assert entry[2].removesuffix("(") in gated


def test_a_reader_that_shows_rows_with_no_isLatest_filter_applies_the_hidden_exclusion() -> None:
    applying = {
        (path, name)
        for path, functions in SCANNED.items()
        for name, source in functions.items()
        if "not_subagent_hidden(" in source
    }
    declared = {(path, name) for path, name, entry in _entries() if entry[0] == "hidden-excluded"}
    assert applying == declared


def test_only_recall_calls_the_candidate_legs() -> None:
    callers = {
        (path.relative_to(REPO).as_posix(), leg)
        for path in (REPO / "memory/memtrunk_memory").rglob("*.py")
        if path.relative_to(REPO).as_posix() != SM and "migrations" not in path.parts
        for leg in CANDIDATE_LEGS
        if re.search(rf"\b{leg}\(", path.read_text())
    }
    assert {path for path, _leg in callers} == {f"{PKG}retrieval/recall.py"}
    assert {leg for _path, leg in callers} == set(CANDIDATE_LEGS)


def test_recall_fetches_every_fused_candidate_through_the_gated_read() -> None:
    recall_source = (REPO / f"{PKG}retrieval/recall.py").read_text()
    last_leg = max(recall_source.rfind(f"{leg}(") for leg in CANDIDATE_LEGS)
    assert 0 <= last_leg < recall_source.index("await fetch_memories(")
    assert CLASSIFIED[SM]["fetch_memories"][0] == "isLatest-gated"


def test_the_private_candidate_helpers_have_no_caller_outside_the_repository_module() -> None:
    helpers = ("_chunk_project_orm", "_chunk_project_sql", "_build_dense_search_sql")
    for path in (REPO / "memory/memtrunk_memory").rglob("*.py"):
        if path.relative_to(REPO).as_posix() == SM or "migrations" in path.parts:
            continue
        assert not any(helper in path.read_text() for helper in helpers), path
