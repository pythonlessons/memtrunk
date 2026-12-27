"""The scanner of ``test_model_send_census.py``. It reads syntax trees and holds no table."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

CLIENT_NAME = re.compile(r"(client|http|httpx)$", re.I)
CLIENT_FACTORIES = frozenset(
    {"Client", "AsyncClient", "get_http_client", "get_single_attempt_client"}
)
HTTP_CALLS = frozenset(
    {"post", "put", "patch", "request", "stream", "send", "get", "delete", "head", "options"}
)
FOREIGN_HTTP = (
    "requests",
    "aiohttp",
    "urllib.request",
    "urllib3",
    "http.client",
    "openai",
    "anthropic",
)
# A verb that a module imports by name has no receiver, so ``http_calls`` cannot see its call.
BARE_HTTP = tuple(f"httpx.{name}" for name in sorted(HTTP_CALLS))
# The keywords of a ``fixed`` call that limit the wait and hold no text.
WAIT_OPTIONS = frozenset({"timeout_s"})

SCOPE_OPENERS = frozenset(
    {"job_send_scope", "memory_send_scope", "user_send_scope", "owner_send_scope", "charged_group"}
)

Key = tuple[str, str]


@dataclass(frozen=True)
class Ref:
    """One reference to a watched name. *scoped* is True inside a scope. *function* is the
    innermost function that holds it, and *call* is the call of which it is the callee."""

    name: str
    scoped: bool
    function: ast.AST | None
    line: int
    call: ast.Call | None


def last_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Call):
        node = node.func
    return node.id if isinstance(node, ast.Name) else getattr(node, "attr", None)


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    return node.id if isinstance(node, ast.Name) else ""


def units(tree: ast.Module, prefix: str = "") -> Iterator[tuple[str, ast.AST]]:
    """Each top-level function and method of *tree*, and each other statement under the name of
    its class or ``<module>``. A nested function belongs to the function that holds it."""
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            yield prefix + node.name, node
        elif isinstance(node, ast.ClassDef):
            yield from units(node, f"{prefix}{node.name}.")  # type: ignore[arg-type]
        else:
            yield prefix.rstrip(".") or "<module>", node


def opens(expression: ast.AST) -> bool:
    if not isinstance(expression, ast.Call):
        return False
    return last_name(expression) in SCOPE_OPENERS or _dotted(expression.func) == "send_gate.scope"


def references(unit: ast.AST, names: frozenset[str], aliases: dict[str, str]) -> list[Ref]:
    found: list[Ref] = []

    def walk(node: ast.AST, scoped: bool, function: ast.AST | None, call: ast.Call | None) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            function = node
        if isinstance(node, ast.With | ast.AsyncWith):
            inner = scoped or any(opens(item.context_expr) for item in node.items)
            for item in node.items:
                walk(item, scoped, function, None)
            for statement in node.body:
                walk(statement, inner, function, None)
            return
        if isinstance(getattr(node, "ctx", None), ast.Load) and (last := last_name(node)):
            if (name := aliases.get(last, last)) in names:
                found.append(Ref(name, scoped, function, node.lineno, call))
        if isinstance(node, ast.Call):
            walk(node.func, scoped, function, node)
            for argument in (*node.args, *(keyword.value for keyword in node.keywords)):
                walk(argument, scoped or last_name(node.func) == "gated", function, None)
            return
        for child in ast.iter_child_nodes(node):
            walk(child, scoped, function, None)

    walk(unit, False, None, None)
    return found


def import_aliases(tree: ast.AST) -> dict[str, str]:
    return {
        alias.asname: alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if alias.asname
    }


def parse_trees(repo: Path, roots: tuple[str, ...]) -> dict[str, ast.Module]:
    return {
        path.relative_to(repo).as_posix(): ast.parse(path.read_text(encoding="utf-8"))
        for root in roots
        for path in sorted((repo / root).rglob("*.py"))
    }


def all_references(trees: dict[str, ast.Module], names: frozenset[str]) -> dict[Key, list[Ref]]:
    found: dict[Key, list[Ref]] = {}
    for path, tree in trees.items():
        aliases = import_aliases(tree)
        for function, unit in units(tree):
            if refs := references(unit, names, aliases):
                found.setdefault((path, function), []).extend(refs)
    return found


def client_bound_names(tree: ast.AST) -> set[str]:
    """The names that *tree* binds to an HTTP client, or annotates as one."""
    bound: list[ast.AST] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign | ast.AnnAssign) and node.value is not None:
            if last_name(node.value) in CLIENT_FACTORIES and isinstance(node.value, ast.Call):
                bound += node.targets if isinstance(node, ast.Assign) else [node.target]
        elif isinstance(node, ast.withitem) and node.optional_vars is not None:
            if last_name(node.context_expr) in CLIENT_FACTORIES:
                bound.append(node.optional_vars)
    names = {name for target in bound if (name := last_name(target))}
    return names | {
        node.arg
        for node in ast.walk(tree)
        if isinstance(node, ast.arg)
        and node.annotation is not None
        and re.search(r"\b(Async)?Client\b", ast.unparse(node.annotation))
    }


def http_calls(trees: dict[str, ast.Module]) -> set[Key]:
    found: set[Key] = set()
    for path, tree in trees.items():
        bound = client_bound_names(tree)
        for function, unit in units(tree):
            for node in ast.walk(unit):
                if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                    continue
                receiver = last_name(node.func.value) or ""
                client = receiver in bound or CLIENT_NAME.search(receiver)
                if node.func.attr in HTTP_CALLS and client:
                    found.add((path, function))
    return found


def foreign_http_imports(tree: ast.AST) -> set[str]:
    imported = {
        name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import | ast.ImportFrom)
        for alias in node.names
        for name in (
            [alias.name]
            if isinstance(node, ast.Import)
            else [node.module or "", f"{node.module}.{alias.name}"]
        )
    }
    return {
        name
        for name in imported
        if any(name == lib or name.startswith(f"{lib}.") for lib in (*FOREIGN_HTTP, *BARE_HTTP))
    }


def sends_constants(call: ast.Call) -> bool:
    """Whether each argument of *call*, by position or by keyword, is a constant or an UPPER_CASE
    name. A keyword of ``WAIT_OPTIONS`` can hold any value."""
    values = [*call.args, *(k.value for k in call.keywords if k.arg not in WAIT_OPTIONS)]
    return all(
        isinstance(value, ast.Constant) or (isinstance(value, ast.Name) and value.id.isupper())
        for value in values
    )


def read_above(ref: Ref, read: str) -> bool:
    """Whether the function of *ref* awaits *read* on a line above the reference."""
    return ref.function is not None and any(
        isinstance(node, ast.Await)
        and isinstance(node.value, ast.Call)
        and last_name(node.value) == read
        and node.lineno < ref.line
        for node in ast.walk(ref.function)
    )


def gate_is_above(function: ast.AST, gate: str, sends: tuple[str, ...]) -> bool:
    """Whether *gate* is a statement of the body of *function* itself, so no branch skips it, and
    every call of *sends* stands in a later statement."""
    calls_of = [
        {
            _dotted(n.func) if _dotted(n.func) == gate else last_name(n.func)
            for n in ast.walk(s)
            if isinstance(n, ast.Call)
        }
        for s in function.body  # type: ignore[attr-defined]
    ]
    gates = [
        index
        for index, statement in enumerate(function.body)  # type: ignore[attr-defined]
        if isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Await | ast.Call)
        and gate in calls_of[index]
    ]
    sent = [index for index, names in enumerate(calls_of) if names & set(sends)]
    return bool(gates and sent) and gates[0] < min(sent)
