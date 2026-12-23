"""Every function that reads ``session_memory`` states how it treats a hidden subagent row.

A shadow or holdout run of the subagent turn-facts stage writes rows with ``isLatest = false``,
``originClass = 'agent'``, ``sessionKind = 'subagent'`` and no ``supersededBy``. No reader may show,
count or recall such a row. This test scans the source for each function that selects from
``session_memory`` or ``session_memory_chunk`` (ORM or raw SQL). It fails for a reader that is not in
``CLASSIFIED`` and for an entry that no longer matches a reader. A new reader must pick a class
before it merges.

A label alone never passes. The test reads the syntax tree of each function and checks the claim of
its class:

- ``isLatest-gated`` needs a comparison of ``isLatest`` with true inside the arguments of a
  ``where`` or ``filter`` call, or inside the list that a predicate helper returns. A mention in a
  select list does not count.
- A class that does not forbid reading text needs one of two things. The function selects no
  ``content`` column, or it applies a hidden-row exclusion (``HIDDEN_EXCLUSIONS``).
- ``ids-or-vectors-only`` forbids selecting ``content``.
- A class with a token needs the token in the code of the function. A docstring does not count.
- ``worker-only`` and ``tier-limited-sweep`` have their own tests below.

A syntactic check cannot prove what a predicate means. A token in a predicate position passes
when the predicate has the wrong meaning, for example ``SessionMemory.sessionId != "working"``. The
check makes a false label costly. It does not make it impossible, so a reviewer still reads each
new entry.

Reader shapes that the scan finds: ``select``, ``exists``, ``query`` and ``session.get`` on a model
or on an ``import ... as`` alias of a model, a Core ``table("session_memory")``, a raw select whose
table name is built from constants, and a predicate helper of a model. Shapes that it misses: a table
name that a variable, a call or a format field builds, a read through a relationship that loads
lazily, and a statement that another module builds and passes in. A reader of that kind needs a
review of its own.

Gap: this test scans only the directories in ``ROOTS``. A reader of ``session_memory`` outside
them is not checked here, and its owner needs a check of their own that uses ``not_subagent_hidden``.
The test with data is in test_subagent_hidden_row_isolation.py.

Classes:
- ``isLatest-gated``: the function filters ``isLatest`` itself, so a retired row never passes.
- ``gated-by-helper``: the function takes its ``isLatest`` filter from a helper that is itself gated.
- ``hidden-excluded``: the function applies a hidden-row exclusion and shows rows that are not latest.
- ``final-gate-protected``: a candidate leg of recall. ``fetch_memories`` drops the row afterwards.
- ``id-list-lookup``: reads explicit ids. When it selects text, it also applies the exclusion.
- ``ids-or-vectors-only``: reads ids, vectors or counts and never text, whatever the ids are.
- ``other-tier-only``: reads rows of another tier or class. A hidden row is never one of those.
- ``counter-or-admin``: a counter or a maintenance read that shows no row to a user.
- ``writer-only``: writes counters on rows that the caller holds.
- ``archive-or-purge``: removes, refiles, erases or marks rows by owner and scope.
- ``worker-only``: a background worker reads text, and only ingestion code calls the function.
- ``tier-limited-sweep``: retention removes or archives only tiers that no hidden row has.
- ``hidden-marker``: defines the marker itself.
"""

from __future__ import annotations

import ast
import re
import textwrap
from pathlib import Path

import pytest

import memtrunk_memory

REPO = Path(memtrunk_memory.__file__).resolve().parents[2]
ROOTS = ("memory/memtrunk_memory", "memtrunk_benchmarks", "memtrunk_launcher", "scripts")
MODELS = frozenset({"SessionMemory", "SessionMemoryChunk"})
SELECT_CALLS = frozenset({"select", "select_from", "exists", "query"})
RAW_TABLE = re.compile(r"session_memory(_chunk)?", re.I)
RAW_SELECT = re.compile(r"(from|join|into|update)\s+\"?session_memory(_chunk)?\b", re.I)
PREDICATE_NAME = re.compile(r"(clauses|predicate|conditions|filter|clause)$")
CLASSES = frozenset(
    {
        "isLatest-gated",
        "gated-by-helper",
        "hidden-excluded",
        "final-gate-protected",
        "id-list-lookup",
        "ids-or-vectors-only",
        "other-tier-only",
        "counter-or-admin",
        "writer-only",
        "archive-or-purge",
        "worker-only",
        "tier-limited-sweep",
        "hidden-marker",
    }
)
TOKEN_CLASSES = frozenset({"gated-by-helper", "other-tier-only"})
TEXT_ALLOWED_WITH_EXCLUSION = frozenset(
    {
        "counter-or-admin",
        "final-gate-protected",
        "id-list-lookup",
        "writer-only",
        "archive-or-purge",
    }
)
HIDDEN_EXCLUSIONS = (
    "not_subagent_hidden(",
    "_not_hidden_marker_orm(",
    "_not_hidden_sql(",
    "grouped_counts_without_hidden(",
    "subagent_hidden_clause(",
)
PREDICATE_VARIABLE = re.compile(r"(clauses|conditions|predicate|filters?|where|scope)$", re.I)
WHERE_CALLS = frozenset({"where", "filter", "filter_by", "and_", "or_", "not_", "having", "join"})
CANDIDATE_LEGS = ("lexical_search", "dense_search", "dense_search_chunks", "concept_search")

PKG = "memory/memtrunk_memory/"
REPOS = f"{PKG}repositories/"
SM = f"{REPOS}session_memory.py"
DENSE = f"{REPOS}dense_query.py"
FILTERS = f"{REPOS}sql_filters.py"
SCOPE = f"{REPOS}dense_scope.py"

_GATED = ("isLatest-gated", "carries the isLatest predicate")
_LEG = ("final-gate-protected", "candidate leg; fetch_memories gates it")
_COUNTER = ("counter-or-admin", "maintenance or counter read, no row shown to a user")
_PURGE = ("archive-or-purge", "removes or refiles rows by owner and scope")
_IDS = ("id-list-lookup", "explicit ids that a gated read produced")
_VECTORS = ("ids-or-vectors-only", "ids, vectors or counts and never text")
_WORKER = ("worker-only", "a background worker reads text; only ingestion code calls it")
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
        "_score_rendered_rows": (
            "id-list-lookup",
            "renderedIds were rendered; text needs the exclusion",
        ),
        "_score_rendered_rows_v2": (
            "id-list-lookup",
            "renderedIds were rendered; text needs the exclusion",
        ),
    },
    f"{REPOS}agent_report.py": {
        "source_turns": _WORKING,
        "persist": _IDS,
        "reported_runs_page": (
            "other-tier-only",
            "reads agent report rows, which a hidden row never is",
            "agent_reported",
        ),
    },
    f"{REPOS}erase_guard.py": {
        "surviving": ("id-list-lookup", "the source ids of a derived write"),
        "shown_fact_rows": _GATED,
    },
    f"{REPOS}export.py": {
        "owned_extent": _HIDDEN,
        "owned_page": _HIDDEN,
    },
    f"{REPOS}lexical_query.py": {
        "lexical_statement": _LEG,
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
    SCOPE: {
        "_capped_count_sql": ("counter-or-admin", "a row count that picks a scan plan"),
    },
    DENSE: {
        "_build_dense_search_sql": _LEG,
        "_build_top_known_facts_sql": _GATED,
    },
    SM: {
        "_chunk_project_orm": _LEG,
        "_chunk_project_sql": _LEG,
        "lexical_search": _LEG,
        "dense_search": _LEG,
        "dense_search_chunks": _LEG,
        "concept_search": _LEG,
        "_term_stats": ("hidden-excluded", "term counts that rank live rows skip hidden rows"),
        "get_unenriched_project_pairs": (
            "other-tier-only",
            "capture turns that own no memory row yet",
            "SessionMemory.id.is_(None)",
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
        "fetch_embedding_stale": _WORKER,
        "mark_embed_failure": ("writer-only", "writes counters on held rows"),
        "fetch_chunk_stale": _WORKER,
        "fetch_memories": _GATED,
        "fetch_age_excluded_ids": _VECTORS,
        "fetch_embeddings_by_ids": _VECTORS,
        "fetch_session_turns": _GATED,
        "fetch_in_window": _GATED,
        "get_working_turns": _WORKING,
        "get_standing_session_digests": _GATED,
        "get_unconsumed_digests": ("other-tier-only", "reads episodic summary rows", "episodic"),
        "_latest_semantic_rows": _GATED,
        "_text_candidate_filter": (
            "ids-or-vectors-only",
            "builds a predicate over content and selects no row",
        ),
        "record_access": ("writer-only", "bumps the access counters of rows that were rendered"),
        "nearest_semantic_facts._query": _GATED,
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
        "_delete_doomed_batch": (
            "tier-limited-sweep",
            "retention removes or archives verbatim tiers only",
        ),
        "delete_by_project": _PURGE,
        "delete_null_project": _PURGE,
        "activity_cutoffs": _COUNTER,
        "pending_agent_runs": _PENDING,
        "pending_agent_projects": _PENDING,
        "agent_run_pending_ids": _PENDING,
        "agent_run_ready": _WORKING,
        "agent_run_turns": _PENDING,
        "fetch_assistant_turns_by_ids": (
            "other-tier-only",
            "working assistant turns of the owner",
            "_assistant_turns_where(",
        ),
        "existing_assistant_turn_ids": (
            "other-tier-only",
            "working assistant turn ids of the owner",
            "_assistant_turns_where(",
        ),
        "turn_origin_classes": _WORKING,
        "subagent_hidden_clause": ("hidden-marker", "the marker of a hidden row"),
        "max_memory_id": _COUNTER,
        "subagent_hidden_rows": ("archive-or-purge", "pages hidden rows for the purge"),
        "delete_subagent_hidden_rows": ("archive-or-purge", "deletes hidden rows"),
        "unreconstructable_pending_ids": _PENDING,
        "count_pending_agent_turns": _PENDING,
    },
    f"{REPOS}session_scan.py": {
        "get_idle_working_sessions": _WORKING,
        "get_material_working_sessions": _WORKING,
    },
    f"{REPOS}stats.py": {
        "embedding_counts.count": ("counter-or-admin", "counts the rows of the conditions it gets"),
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


def _static_string(node: ast.AST) -> str | None:
    """The value of a string that the source builds from constants alone, else None.

    It folds ``"a" + "b"`` and an f-string whose parts are constants. Any other part makes the
    string dynamic, and the census cannot follow it.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _static_string(node.left), _static_string(node.right)
        return left + right if left is not None and right is not None else None
    if isinstance(node, ast.JoinedStr):
        parts = [_static_string(part) for part in node.values]
        return "".join(parts) if None not in parts else None
    return None


def model_names(tree: ast.AST) -> frozenset[str]:
    """The names that a module binds to a session_memory model, with ``import ... as`` aliases."""
    aliases = {
        alias.asname
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if alias.name in MODELS and alias.asname
    }
    return MODELS | frozenset(aliases)


def _reads_table(
    function: ast.FunctionDef | ast.AsyncFunctionDef, models: frozenset[str] = MODELS
) -> bool:
    docstring = ast.get_docstring(function, clean=False)
    nodes = list(_own_nodes(function))

    def is_model(node: ast.AST) -> bool:
        name = node.id if isinstance(node, ast.Name) else getattr(node, "attr", None)
        return name in models

    uses_model = any(is_model(node) for node in nodes)
    core_table = any(
        isinstance(node, ast.Call)
        and _callee(node) in ("table", "Table")
        and node.args
        and RAW_TABLE.fullmatch(_static_string(node.args[0]) or "")
        for node in nodes
    )
    selecting = any(
        isinstance(node, ast.Call)
        and (
            _callee(node) in SELECT_CALLS
            or (_callee(node) == "get" and node.args and is_model(node.args[0]))
        )
        for node in nodes
    )
    raw_select = any(
        isinstance(node, ast.BinOp | ast.JoinedStr | ast.Constant)
        and (text := _static_string(node)) is not None
        and text != docstring
        and RAW_SELECT.search(text)
        and re.search(r"\bselect\b", text, re.I)
        for node in nodes
    )
    return (
        ((uses_model or core_table) and selecting)
        or raw_select
        or (uses_model and bool(PREDICATE_NAME.search(function.name)))
    )


def scan() -> dict[str, dict[str, str]]:
    """``path -> function -> source`` of every function that reads the table."""
    found: dict[str, dict[str, str]] = {}

    def visit(
        parent: ast.AST, prefix: str, source: str, into: dict[str, str], models: frozenset[str]
    ) -> None:
        for child in ast.iter_child_nodes(parent):
            if isinstance(child, ast.ClassDef):
                visit(child, f"{prefix}{child.name}.", source, into, models)
            elif isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                if _reads_table(child, models):
                    into[f"{prefix}{child.name}"] = ast.get_source_segment(source, child) or ""
                visit(child, f"{prefix}{child.name}.", source, into, models)
            else:
                visit(child, prefix, source, into, models)

    for root in ROOTS:
        for path in sorted((REPO / root).rglob("*.py")) if (REPO / root).is_dir() else []:
            if ".venv" in path.parts or "migrations" in path.parts:
                continue
            source = path.read_text()
            readers: dict[str, str] = {}
            tree = ast.parse(source)
            visit(tree, "", source, readers, model_names(tree))
            if readers:
                found[path.relative_to(REPO).as_posix()] = readers
    return found


SCANNED = scan()


def _function_of(source: str) -> ast.FunctionDef | ast.AsyncFunctionDef:
    function = ast.parse(textwrap.dedent(source)).body[0]
    assert isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef)
    return function


def _code_of(source: str) -> str:
    """The function as normalized code, without its docstring. Comments do not survive parsing."""
    function = _function_of(source)
    if ast.get_docstring(function, clean=False) is not None:
        function.body = function.body[1:] or [ast.Pass()]
    return ast.unparse(function)


def _parents(function: ast.AST) -> dict[ast.AST, ast.AST]:
    return {child: node for node in ast.walk(function) for child in ast.iter_child_nodes(node)}


def _is_latest_true(node: ast.AST) -> bool:
    """``X.isLatest.is_(True)``, ``X.isLatest == True`` or ``X.isLatest.is_not(False)``."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        target = node.func.value
        if not (isinstance(target, ast.Attribute) and target.attr == "isLatest"):
            return False
        if len(node.args) != 1 or not isinstance(node.args[0], ast.Constant):
            return False
        value = node.args[0].value
        return (node.func.attr == "is_" and value is True) or (
            node.func.attr in ("is_not", "isnot") and value is False
        )
    if isinstance(node, ast.Compare) and isinstance(node.left, ast.Attribute):
        return (
            node.left.attr == "isLatest"
            and isinstance(node.ops[0], ast.Eq | ast.Is)
            and isinstance(node.comparators[0], ast.Constant)
            and node.comparators[0].value is True
        )
    return False


def gates_is_latest(source: str) -> bool:
    """True when the function compares ``isLatest`` with true in a predicate position.

    A predicate position is an argument of ``where``, ``filter``, ``and_``, ``or_``, ``not_``,
    ``having`` or ``join``. A predicate helper, a function whose name ends in ``clauses``,
    ``conditions``, ``predicate``, ``filter`` or ``clause``, may return the predicate in a list. A
    raw SQL string needs ``isLatest = true`` or ``isLatest IS TRUE`` after a ``WHERE`` or ``AND``.
    """
    function = _function_of(source)
    parents = _parents(function)
    for node in ast.walk(function):
        if _is_latest_true(node):
            child, ancestor = node, parents.get(node)
            while ancestor is not None and ancestor is not function:
                if isinstance(ancestor, ast.Call) and (
                    getattr(ancestor.func, "attr", getattr(ancestor.func, "id", None))
                    in WHERE_CALLS
                ):
                    arguments = [*ancestor.args, *(keyword.value for keyword in ancestor.keywords)]
                    if child in arguments:
                        return True
                if isinstance(ancestor, ast.List | ast.Tuple) and PREDICATE_NAME.search(
                    function.name
                ):
                    return True
                child, ancestor = ancestor, parents.get(ancestor)
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and re.search(r"\b(where|and)\s+\"?isLatest\"?(\s*=\s*(true|1)|\s+is\s+true)\b", node.value, re.I)
        ):
            return True
    return False


def selects_text(source: str) -> bool:
    """True when the function selects or returns the ``content`` column or a whole row.

    ``func.length(SessionMemory.content)`` reads text inside the database and returns a number, so
    it does not count. A direct column of ``select`` or ``returning`` does, and so does a whole
    ``SessionMemory`` entity, ``_ARCHIVE_COLUMNS`` and a raw select that names ``content``.
    """
    function = _function_of(source)
    docstring = ast.get_docstring(function, clean=False)
    for node in ast.walk(function):
        if isinstance(node, ast.Call):
            callee = getattr(node.func, "attr", getattr(node.func, "id", None))
            if callee in ("select", "returning", "load_only", "scalars"):
                for arg in node.args:
                    if isinstance(arg, ast.Name) and arg.id in MODELS | {"_ARCHIVE_COLUMNS"}:
                        return True
                    if (
                        isinstance(arg, ast.Attribute)
                        and arg.attr == "content"
                        and isinstance(arg.value, ast.Name)
                        and arg.value.id in MODELS
                    ):
                        return True
                    if isinstance(arg, ast.Starred) and isinstance(arg.value, ast.Name):
                        if arg.value.id == "returning":
                            return True
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value != docstring
            and re.search(r"\bselect\b", node.value, re.I)
            and re.search(r"\bcontent\b|\bselect\s+\*|\b\w+\.\*", node.value, re.I)
        ):
            return True
    return False


def token_in_predicate(source: str, token: str) -> bool:
    """True when *token* is in a predicate position of the function, not only somewhere in it.

    A predicate position is an argument of ``where``, ``filter``, ``and_``, ``or_``, ``not_``,
    ``having`` or ``join``, a list or tuple that a variable named like a predicate holds, or the
    return value of a predicate helper. A docstring or a string that is only selected does not count.
    """
    function = _function_of(source)
    positions: list[ast.AST] = []
    for node in ast.walk(function):
        if isinstance(node, ast.Call) and (
            getattr(node.func, "attr", getattr(node.func, "id", None)) in WHERE_CALLS
        ):
            positions += [*node.args, *(keyword.value for keyword in node.keywords)]
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and PREDICATE_VARIABLE.search(target.id)
            for target in node.targets
        ):
            positions.append(node.value)
        if (
            isinstance(node, ast.Return)
            and node.value is not None
            and PREDICATE_NAME.search(function.name)
        ):
            positions.append(node.value)
    return any(token in ast.unparse(position) for position in positions)


def applies_exclusion(source: str) -> bool:
    code = _code_of(source)
    return any(marker in code for marker in HIDDEN_EXCLUSIONS)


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
    source, kind = SCANNED[path][name], entry[0]
    if kind == "isLatest-gated":
        assert gates_is_latest(source), "no isLatest comparison in a predicate position"
    elif kind == "hidden-excluded":
        assert applies_exclusion(source), "does not apply a hidden-row exclusion"
    elif kind == "gated-by-helper":
        assert entry[2] in _code_of(source), f"token {entry[2]!r} is absent from the code"
    elif kind == "other-tier-only":
        assert token_in_predicate(source, entry[2]), (
            f"token {entry[2]!r} is in no predicate of the function"
        )
    elif kind == "hidden-marker":
        assert "_hidden_marker_terms(" in _code_of(source)
        terms = ast.unparse(
            next(
                node
                for node in ast.walk(ast.parse((REPO / SM).read_text()))
                if isinstance(node, ast.FunctionDef) and node.name == "_hidden_marker_terms"
            )
        )
        assert "isLatest.is_(False)" in terms and "supersededBy.is_(None)" in terms
    elif kind == "ids-or-vectors-only":
        assert not selects_text(source), "selects text"
    elif kind in TEXT_ALLOWED_WITH_EXCLUSION:
        assert not selects_text(source) or applies_exclusion(source), (
            "selects text and applies no hidden-row exclusion"
        )


def test_a_helper_that_a_reader_relies_on_is_gated_itself() -> None:
    gated = {name for _path, name, entry in _entries() if entry[0] == "isLatest-gated"}
    for _path, _name, entry in _entries():
        if entry[0] == "gated-by-helper":
            assert entry[2].removesuffix("(") in gated


def test_the_counting_helper_subtracts_the_marker() -> None:
    source = (REPO / f"{REPOS}stats.py").read_text()
    helper = source[source.index("async def grouped_counts_without_hidden") :]
    assert "subagent_hidden_clause(" in helper.split("\nasync def ")[0]


def _worker_only_names() -> list[str]:
    return [name for _path, name, entry in _entries() if entry[0] == "worker-only"]


def references_name(source: str, name: str) -> bool:
    """True when the module uses *name*, under its own name or an ``import ... as`` alias.

    A use is a name or an attribute that is not a definition or an import. A call through an
    alias, a call from another function of the same module and a reference that is not a call
    all count.
    """
    tree = ast.parse(source)
    aliases = {name} | {
        alias.asname
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if alias.name == name and alias.asname
    }
    return any(
        (isinstance(node, ast.Name) and node.id in aliases)
        or (isinstance(node, ast.Attribute) and node.attr in aliases)
        for node in ast.walk(tree)
    )


@pytest.mark.parametrize("name", _worker_only_names())
def test_a_worker_only_reader_has_no_caller_outside_ingestion(name: str) -> None:
    callers = {
        path.relative_to(REPO).as_posix()
        for path in (REPO / "memory/memtrunk_memory").rglob("*.py")
        if "migrations" not in path.parts and references_name(path.read_text(), name)
    }
    assert callers, "the reader has no user left; delete it or relabel it"
    assert all(path.startswith(f"{PKG}ingestion/") for path in callers), callers


def test_the_caller_check_sees_an_alias_and_a_call_inside_the_module() -> None:
    aliased = "from x import fetch_chunk_stale as _stale\n\nasync def f(sm):\n    return await _stale(sm)\n"
    in_module = "async def other(sm):\n    return await fetch_chunk_stale(sm)\n"
    attribute = "import x\n\nasync def f(sm):\n    return await x.fetch_chunk_stale(sm)\n"
    unrelated = "async def f(sm):\n    return 1\n"
    assert references_name(aliased, "fetch_chunk_stale")
    assert references_name(in_module, "fetch_chunk_stale")
    assert references_name(attribute, "fetch_chunk_stale")
    assert not references_name(unrelated, "fetch_chunk_stale")


def test_the_scanner_finds_the_reader_shapes_that_a_label_scan_would_miss() -> None:
    def reads(source: str, models: frozenset[str] = MODELS) -> bool:
        return _reads_table(_function_of(source), models)

    assert reads("def f(s):\n    return s.query(SessionMemory).all()\n")
    assert reads(
        "def f(s):\n    return s.execute(select(SM.id))\n",
        model_names(ast.parse("from m import SessionMemory as SM")),
    )
    assert reads("def f(s):\n    t = sa.table('session_memory')\n    return s.execute(select(t))\n")
    assert reads(
        "def f(s):\n    return s.execute(text('SELECT id FROM ' + 'session_' + 'memory'))\n"
    )
    # A table name that a format field builds is dynamic. The docstring lists this gap.
    assert not reads("def f(s):\n    return s.execute(text('SELECT id FROM %s' % TABLE))\n")
    assert not reads("def f(s):\n    return s.execute(select(Other.id))\n")


def test_every_worker_only_reader_is_a_function_of_the_repository_module() -> None:
    assert _worker_only_names()
    assert all(name in SCANNED[SM] for name in _worker_only_names()), (
        "a worker-only reader must live in session_memory.py, where the caller test looks"
    )


def test_the_retention_sweep_touches_no_tier_that_a_hidden_row_has() -> None:
    from sqlalchemy.dialects import postgresql

    from memtrunk_memory.repositories import session_memory

    sql = str(
        session_memory._SWEEPABLE.compile(
            dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}
        )
    )
    assert "semantic" not in sql and "procedural" not in sql
    module = ast.parse((REPO / SM).read_text())
    callers = {
        node.name: ast.unparse(node)
        for node in ast.walk(module)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        and node.name != "_delete_doomed_batch"
        and "_delete_doomed_batch(" in ast.unparse(node)
    }
    assert callers
    assert all("_SWEEPABLE" in code or "_expiry_clause(" in code for code in callers.values())
    assert "_SWEEPABLE" in ast.unparse(
        next(
            node
            for node in ast.walk(module)
            if isinstance(node, ast.FunctionDef) and node.name == "_expiry_clause"
        )
    )


# --- the checker itself: each shape that once slipped through must fail ---------------------------

_UNFILTERED_TEXT = """
async def leak(session):
    return (await session.execute(select(SessionMemory.id, SessionMemory.content))).all()
"""
_LATEST_IN_SELECT_LIST = """
async def leak(session, user_id):
    stmt = select(SessionMemory.id, SessionMemory.isLatest.is_(True)).where(
        SessionMemory.userId == user_id
    )
    return (await session.execute(stmt)).all()
"""
_LATEST_IN_WHERE = """
async def safe(session, user_id):
    stmt = select(SessionMemory.id).where(
        SessionMemory.userId == user_id, SessionMemory.isLatest.is_(True)
    )
    return (await session.execute(stmt)).all()
"""
_LATEST_ONLY_IN_DOCSTRING = (
    "async def leak(session):\n"
    '    """The filter on isLatest = true is described here only."""\n'
    "    return (await session.execute(select(SessionMemory.id))).all()\n"
)


def test_the_checker_refuses_a_reader_that_returns_text_with_no_exclusion() -> None:
    """A label such as counter-or-admin must not excuse a reader that returns text."""
    assert selects_text(_UNFILTERED_TEXT) and not applies_exclusion(_UNFILTERED_TEXT)
    excluded = _UNFILTERED_TEXT.replace(".all()", ".where(not_subagent_hidden(user_id)).all()")
    assert applies_exclusion(excluded)


def test_the_checker_refuses_an_isLatest_mention_outside_a_predicate() -> None:
    assert not gates_is_latest(_LATEST_IN_SELECT_LIST)
    assert not gates_is_latest(_LATEST_ONLY_IN_DOCSTRING)
    assert gates_is_latest(_LATEST_IN_WHERE)
    raw = 'def f():\n    return text(\'SELECT id FROM session_memory WHERE a AND "isLatest" IS {}\')\n'
    assert gates_is_latest(raw.format("TRUE"))
    assert not gates_is_latest(raw.format("FALSE"))


def test_the_checker_counts_a_whole_entity_and_a_raw_select_of_content_as_text() -> None:
    assert selects_text("async def f(s):\n    return await s.scalars(select(SessionMemory))\n")
    assert selects_text("def f():\n    return text('SELECT content FROM session_memory')\n")
    assert not selects_text(
        "async def f(s):\n    return await s.scalar(select(func.length(SessionMemory.content)))\n"
    )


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
        if path.relative_to(REPO).as_posix() in (SM, DENSE, FILTERS) or "migrations" in path.parts:
            continue
        assert not any(helper in path.read_text() for helper in helpers), path


def test_the_fact_read_of_the_dedup_path_goes_through_the_gated_helper() -> None:
    """``get_semantic_facts`` reads nothing itself, so the census cannot class it by its own code."""
    module = ast.parse((REPO / SM).read_text())
    function = next(
        node
        for node in ast.walk(module)
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "get_semantic_facts"
    )
    assert "_latest_semantic_rows(" in ast.unparse(function)
    assert CLASSIFIED[SM]["_latest_semantic_rows"][0] == "isLatest-gated"


def test_the_checker_wants_a_tier_token_in_a_predicate_and_not_only_in_the_function() -> None:
    in_where = "async def f(s):\n    return await s.execute(select(SessionMemory.id).where(SessionMemory.tier == 'working'))\n"
    in_scope = "async def f(s):\n    scope = (SessionMemory.tier == 'working',)\n    return await s.execute(select(SessionMemory.id).where(*scope))\n"
    in_variable = "async def f(s):\n    tier = 'working'\n    return await s.execute(select(SessionMemory.id, SessionMemory.content))\n"
    in_docstring = 'async def f(s):\n    """Reads the working tier."""\n    return await s.execute(select(SessionMemory.id))\n'
    assert token_in_predicate(in_where, "working")
    assert token_in_predicate(in_scope, "working")
    assert not token_in_predicate(in_variable, "working")
    assert not token_in_predicate(in_docstring, "working")
