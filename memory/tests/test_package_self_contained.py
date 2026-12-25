"""The liftability gate: everything under ``memory/`` stands on its own.

``memory/`` can be lifted out of this repository (``git subtree split --prefix=memory`` leaves
``embedder/`` and ``memtrunk_benchmarks/`` behind) and still
install, import, migrate and test, because nothing under it reaches the application that hosts it.
This file is the mechanical proof, in four layers:

  IMPORTS — AST-based and closed: no file under ``memtrunk_memory/`` or
  ``tests/`` imports the host (``memtrunk``) by any spelling, absolute or relative (a relative
  import that climbs above its own top-level package is an import of whatever lives above it), at
  module level or function-local, nor names a host module in a string (a patch target, an
  ``import_module`` argument). A RUNTIME closure then imports every module with ``memtrunk``
  blocked at the finder, in a clean interpreter, so a dependency the AST cannot see still fails.

  PATHS — nothing computes a filesystem path that leaves ``memory/``: ``Path(__file__)`` chains are
  evaluated statically and must stay inside it, no ``/ ".."`` operand, no ``../x`` or
  host-repository path literal in shipped code, and no config or documentation file points
  outside it.

  CONTRACT — the package's own layering: the sub-package DAG, the ``api`` facade partition, the
  metrics-shadow ban and the vendored platform layer's closure.

  SELF-DESCRIPTION — ``pyproject.toml``'s version equals ``__version__``, ``.env.example`` lists
  exactly the keys ``MemorySettings`` reads, both lock files are hash-pinned, and Alembic reports a
  single head when run from this directory.

Anti-vacuity meta-tests prove each detector fires on a planted violation: a gate that never goes
red is not a gate. The inbound direction (which host modules may import ``memtrunk_memory``, and
only its ``api``) is the host's own test, not this one.
"""

from __future__ import annotations

import ast
import functools
import importlib
import importlib.util
import os
import re
import subprocess
import sys
import tomllib
import types
from collections.abc import Iterable, Mapping
from pathlib import Path

import pytest

import memtrunk_memory
from memtrunk_memory import api as memory_api
from memtrunk_memory.shared import extensions
from memtrunk_memory.shared.selection import NoSelection
from memtrunk_memory.shared.settings import MemorySettings

_PACKAGE_ROOT = Path(memtrunk_memory.__file__).resolve().parent
_MEMORY_ROOT = _PACKAGE_ROOT.parent
_SELF = Path(__file__).resolve()
_HOST = "memtrunk"
_SKIPPED_DIRS = frozenset({"__pycache__", ".venv", "data", ".cache", ".results", ".git"})


def _holds_source(path: Path) -> bool:
    """False for a directory that holds only bytecode caches. A checkout that removes a package
    leaves such a directory behind, because Git does not track the caches inside it."""
    if not path.is_dir():
        return path.exists()
    files = (p for p in path.rglob("*") if p.is_file())
    return any("__pycache__" not in p.relative_to(path.parent).parts for p in files)


# ─── Import resolution ────────────────────────────────────────────────────────


def _module_and_package_parts(file_path: Path) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Dotted module parts for `file_path`, and the package its relative imports resolve
    against — an __init__.py's own package is itself; any other module's package is its
    parent directory."""
    parts = file_path.resolve().relative_to(_MEMORY_ROOT).with_suffix("").parts
    is_init = file_path.name == "__init__.py"
    module_parts = parts[:-1] if is_init else parts
    package_parts = module_parts if is_init else module_parts[:-1]
    return module_parts, package_parts


def _climbs_out(node: ast.ImportFrom, package_parts: tuple[str, ...]) -> bool:
    """A relative import whose level walks above the top-level package: it names whatever sits
    next to that package, which is never a module this package owns."""
    return node.level > len(package_parts)


def _resolve_from_import_base(node: ast.ImportFrom, package_parts: tuple[str, ...]) -> str:
    """Absolute dotted base module a `from X import Y` statement imports from. node.level == 0 is
    already absolute; level N > 0 walks up (N - 1) packages above the containing package before
    appending node.module (None for `from . import Y`). A level past the top of the package
    resolves to the empty base: only the imported names remain."""
    if node.level == 0:
        return node.module or ""
    keep = max(len(package_parts) - (node.level - 1), 0)
    base_parts = package_parts[:keep]
    return ".".join((*base_parts, node.module)) if node.module else ".".join(base_parts)


def _import_candidates(node: ast.stmt, package_parts: tuple[str, ...]) -> list[tuple[str, int]]:
    """Resolved absolute dotted candidate strings for one import statement, one per imported
    name — `import a.b` and `from a import b` both fold into the same prefix-matchable shape."""
    if isinstance(node, ast.Import):
        return [(alias.name, node.lineno) for alias in node.names]
    if isinstance(node, ast.ImportFrom):
        base = _resolve_from_import_base(node, package_parts)
        return [
            (f"{base}.{alias.name}" if base else alias.name, node.lineno) for alias in node.names
        ]
    return []


def _all_imports(source: str, package_parts: tuple[str, ...]) -> list[tuple[str, int]]:
    """Every import in `source` — module-level and function-local alike (ast.walk, not tree.body,
    is what sees a lazy import nested inside a function)."""
    return [
        candidate
        for node in ast.walk(ast.parse(source))
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for candidate in _import_candidates(node, package_parts)
    ]


def _matches_prefix(candidate: str, prefix: str) -> bool:
    return candidate == prefix or candidate.startswith(f"{prefix}.")


def _label(path: Path) -> str:
    return path.resolve().relative_to(_MEMORY_ROOT).as_posix()


def _walk_files(root: Path, suffixes: tuple[str, ...]) -> list[Path]:
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix in suffixes
        and not _SKIPPED_DIRS.intersection(path.relative_to(root).parts)
    )


@functools.cache
def _package_files() -> list[Path]:
    """Every module of the package, at any nesting depth (rglob, not glob: a subpackage module
    policed by no scan is silent vacuity exactly where the package is growing)."""
    return _walk_files(_PACKAGE_ROOT, (".py",))


@functools.cache
def _scanned_files() -> list[Path]:
    """Every Python file under memory/ except this gate, whose own source spells the forbidden
    names on purpose."""
    return sorted(path for path in _walk_files(_MEMORY_ROOT, (".py",)) if path.resolve() != _SELF)


def _ids(path: Path) -> str:
    return _label(path)


# ─── IMPORTS — nothing under memory/ imports the host ─────────────────────────


def _host_violations(source: str, package_parts: tuple[str, ...], label: str) -> list[str]:
    """Imports of the host (absolute) and relative imports that climb out of their package."""
    lines = source.splitlines()
    violations = [
        f"{label}:{lineno}: imports the host {candidate!r}: {lines[lineno - 1].strip()}"
        for candidate, lineno in _all_imports(source, package_parts)
        if _matches_prefix(candidate, _HOST)
    ]
    violations += [
        f"{label}:{node.lineno}: relative import climbs above its top-level package: "
        f"{lines[node.lineno - 1].strip()}"
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.ImportFrom) and _climbs_out(node, package_parts)
    ]
    return violations


@pytest.mark.parametrize("path", _scanned_files(), ids=_ids)
def test_no_file_imports_the_host(path: Path) -> None:
    _, package_parts = _module_and_package_parts(path)
    violations = _host_violations(path.read_text(encoding="utf-8"), package_parts, _label(path))
    assert not violations, "\n".join(violations)


_HOST_MODULE_STRING = re.compile(rf"^{_HOST}(\.[A-Za-z_][A-Za-z0-9_]*)+$")
# The default SQLite file name, which spells like the host's ``db`` package but is not a module.
_NOT_A_MODULE = frozenset({"memtrunk.db"})


def _host_string_violations(source: str, label: str) -> list[str]:
    """A string that is a dotted host module path: the spelling of a patch target, an
    ``import_module`` argument or a ``sys.modules`` key, none of which the import scan sees."""
    return [
        f"{label}:{node.lineno}: names the host module {node.value!r}"
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value not in _NOT_A_MODULE
        and _HOST_MODULE_STRING.match(node.value.split(":")[0])
    ]


@pytest.mark.parametrize("path", _scanned_files(), ids=_ids)
def test_no_file_names_a_host_module_in_a_string(path: Path) -> None:
    violations = _host_string_violations(path.read_text(encoding="utf-8"), _label(path))
    assert not violations, "\n".join(violations)


_RUNTIME_CLOSURE_PROBE = r"""
import importlib
import importlib.abc
import pkgutil
import sys

root = sys.argv[1]
sys.path.insert(0, root)


class BlockHost(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "memtrunk" or name.startswith("memtrunk."):
            raise ImportError("blocked host module " + name)
        return None


sys.meta_path.insert(0, BlockHost())
failures = []
package = importlib.import_module("memtrunk_memory")
names = ["memtrunk_memory"] + [
    info.name
    for info in pkgutil.walk_packages(package.__path__, "memtrunk_memory.")
    if not info.name.endswith(".__main__")
]
for name in names:
    try:
        importlib.import_module(name)
    except BaseException as exc:
        failures.append(name + ": " + type(exc).__name__ + ": " + str(exc))
leaked = sorted(m for m in sys.modules if m == "memtrunk" or m.startswith("memtrunk."))
print("FAILURES", len(failures))
for line in failures:
    print(line)
print("LEAKED", leaked)
"""


def test_every_module_imports_with_the_host_blocked_at_the_finder() -> None:
    """The runtime half of the gate: a fresh interpreter (-I: no cwd, no PYTHON* env) refuses
    every ``memtrunk`` import, then imports every module of the package.
    A dependency the AST scan cannot see — a dynamic import, a transitive third party that
    imports the host — fails here."""
    result = subprocess.run(
        [sys.executable, "-I", "-c", _RUNTIME_CLOSURE_PROBE, str(_MEMORY_ROOT)],
        capture_output=True,
        text=True,
        cwd="/",
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("FAILURES 0\n"), result.stdout
    assert result.stdout.rstrip().endswith("LEAKED []"), result.stdout


def test_host_import_detector_flags_every_spelling() -> None:
    package_parts = ("memtrunk_memory", "injection")
    label = "memtrunk_memory/injection/x.py"
    for forbidden in (
        "import memtrunk\n",
        "import memtrunk.config\n",
        "from memtrunk import config\n",
        "from memtrunk.config import get_settings\n",
        "from memtrunk.settings.server_settings import get_server_settings\n",
        "from memtrunk.db.models.identity import User\n",
        "from memtrunk.db.engine import get_memory_sessionmaker\n",
        "from memtrunk.db.cache_invalidation import register_handler\n",
        "def f():\n    from memtrunk.routes import messages\n",
        "from ...config import get_settings\n",
        "from ... import config\n",
        "from ...routes import messages\n",
        "from ...db.models.identity import User\n",
    ):
        violations = _host_violations(forbidden, package_parts, label)
        assert violations, forbidden
    for allowed in (
        "from ..shared.runtime_config import get_settings\n",
        "from ..shared.settings import get_memory_settings\n",
        "from ..shared.platform.engine import get_memory_engine\n",
        "from memtrunk_memory.api import recall\n",
        "from . import sibling\n",
        "import memtrunk_memory\n",
    ):
        assert _host_violations(allowed, package_parts, label) == [], allowed


def test_host_string_detector_flags_patch_targets_and_import_module_names() -> None:
    for forbidden in (
        'patch("memtrunk.config.get_settings")\n',
        'importlib.import_module("memtrunk.db.engine")\n',
        'monkeypatch.setattr("memtrunk.main.create_app", None)\n',
        'target = "memtrunk.usage.shared:memory_port"\n',
    ):
        assert _host_string_violations(forbidden, "x.py"), forbidden
    for allowed in (
        'patch("memtrunk_memory.api.recall")\n',
        'header = "x-memtrunk-no-persist"\n',
        'name = "memtrunk"\n',
        'sentence = "memtrunk.db is a gateway package"\n',
    ):
        assert _host_string_violations(allowed, "x.py") == [], allowed


# ─── PATHS — nothing computes a path that leaves memory/ ──────────────────────


def _file_chain(node: ast.expr, file: Path) -> Path | None:
    """Statically evaluate ``Path(__file__)`` with ``.resolve()`` / ``.absolute()`` /
    ``.expanduser()`` / ``.parent`` / ``.parents[k]`` applied, or None for any other expression."""
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Name) and func.id == "Path":
            if len(node.args) == 1 and isinstance(node.args[0], ast.Name):
                return file if node.args[0].id == "__file__" else None
            return None
        if isinstance(func, ast.Attribute) and func.attr in {"resolve", "absolute", "expanduser"}:
            return _file_chain(func.value, file)
        return None
    if isinstance(node, ast.Attribute) and node.attr == "parent":
        base = _file_chain(node.value, file)
        return None if base is None else base.parent
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "parents"
        and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, int)
    ):
        base = _file_chain(node.value.value, file)
        if base is None:
            return None
        parents = base.parents
        return parents[node.slice.value] if node.slice.value < len(parents) else Path("/")
    return None


def _path_escape_violations(source: str, file: Path, root: Path) -> list[str]:
    """`__file__`-anchored paths that leave `root`, and ``/ ".."`` operands."""
    label = file.name
    violations = []
    for node in ast.walk(ast.parse(source)):
        if (resolved := _file_chain(node, file)) is not None and not resolved.is_relative_to(root):
            violations.append(f"{label}:{node.lineno}: path {resolved} leaves {root}")
        if (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Div)
            and isinstance(node.right, ast.Constant)
            and node.right.value == ".."
        ):
            violations.append(f"{label}:{node.lineno}: path operand '..' climbs out of its anchor")
    return violations


@pytest.mark.parametrize("path", _scanned_files(), ids=_ids)
def test_no_file_computes_a_path_outside_memory(path: Path) -> None:
    source = path.read_text(encoding="utf-8")
    violations = _path_escape_violations(source, path.resolve(), _MEMORY_ROOT)
    assert not violations, "\n".join(f"{_label(path)}: {v}" for v in violations)


_OUTSIDE_LITERAL = re.compile(r"(^|/)\.\./|/\.\.$|(?<![\w.\-])backend/")
# Heuristic vocabulary, not a filesystem path: the contamination scorer's regex of path-like
# markers a recalled turn may mention.
_LITERAL_ALLOW = frozenset({"memtrunk_memory/ingestion/contamination.py"})


def _outside_literal_violations(source: str, label: str) -> list[str]:
    return [
        f"{label}:{node.lineno}: literal {node.value[:60]!r} points outside memory/"
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and _OUTSIDE_LITERAL.search(node.value)
    ]


@pytest.mark.parametrize(
    "path",
    [p for p in _scanned_files() if _label(p).split("/")[0] != "tests"],
    ids=_ids,
)
def test_no_shipped_file_names_a_path_outside_memory(path: Path) -> None:
    """Scans the package (tests carry synthetic path data on purpose)."""
    if _label(path) in _LITERAL_ALLOW:
        pytest.skip("a heuristic vocabulary, not a path")
    violations = _outside_literal_violations(path.read_text(encoding="utf-8"), _label(path))
    assert not violations, "\n".join(violations)


def test_literal_allowlist_has_no_stale_entries() -> None:
    stale = [
        entry
        for entry in _LITERAL_ALLOW
        if not _outside_literal_violations(
            (_MEMORY_ROOT / entry).read_text(encoding="utf-8"), entry
        )
    ]
    assert not stale, f"allow-listed files that no longer name an outside path: {stale}"


def test_path_detector_flags_escapes_and_passes_in_tree_anchors(tmp_path: Path) -> None:
    root = tmp_path / "memory"
    file = root / "pkg" / "sub" / "mod.py"
    file.parent.mkdir(parents=True)
    for forbidden in (
        "Path(__file__).resolve().parents[3] / 'data'\n",
        "Path(__file__).resolve().parent.parent.parent.parent\n",
        "Path(__file__).parents[9]\n",
        "Path(__file__).resolve().parent / '..' / 'x'\n",
    ):
        assert _path_escape_violations(forbidden, file, root), forbidden
    for allowed in (
        "Path(__file__).resolve().parents[2] / 'migrations'\n",
        "Path(__file__).resolve().parent / 'data'\n",
        "Path(__file__).resolve().parents[1]\n",
        "Path(other).resolve().parents[9]\n",
    ):
        assert _path_escape_violations(allowed, file, root) == [], allowed


def test_literal_detector_flags_outside_paths_and_passes_prose() -> None:
    for forbidden in (
        "'../embedder/x'\n",
        "'a/b/..'\n",
        "'backend/data/x.db'\n",
        "'cd backend/ && ls'\n",
    ):
        assert _outside_literal_violations(forbidden, "x.py"), forbidden
    for allowed in ("'..'\n", "'a..b'\n", "'subbackend/x'\n", "'x-backend/y'\n", "'plain'\n"):
        assert _outside_literal_violations(allowed, "x.py") == [], allowed


_CONFIG_FILES = (
    "pyproject.toml",
    "alembic.ini",
    ".env.example",
    ".dockerignore",
    "Dockerfile",
    "README.md",
)
_OUTSIDE_TEXT = re.compile(r"(^|[\s\"'=(/])\.\./|(?<![\w.\-])backend/")


def test_config_files_point_nowhere_outside_memory() -> None:
    offenders = [
        f"{name}:{number}: {line.strip()}"
        for name in _CONFIG_FILES
        if (path := _MEMORY_ROOT / name).is_file()
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if _OUTSIDE_TEXT.search(line)
    ]
    assert not offenders, "\n".join(offenders)


_MARKDOWN_LINK = re.compile(r"\]\(([^)#\s]+)")


def test_markdown_links_stay_inside_memory() -> None:
    offenders = []
    for doc in _walk_files(_MEMORY_ROOT, (".md",)):
        for target in _MARKDOWN_LINK.findall(doc.read_text(encoding="utf-8")):
            if "://" in target or target.startswith(("mailto:", "#")):
                continue
            resolved = (doc.parent / target).resolve()
            if not resolved.is_relative_to(_MEMORY_ROOT):
                offenders.append(f"{_label(doc)}: {target}")
    assert not offenders, "\n".join(offenders)


def test_no_symlink_under_memory_leaves_it() -> None:
    offenders = [
        _label(path)
        for path in _MEMORY_ROOT.rglob("*")
        if path.is_symlink()
        and not _SKIPPED_DIRS.intersection(path.relative_to(_MEMORY_ROOT).parts)
        and not path.resolve().is_relative_to(_MEMORY_ROOT)
    ]
    assert not offenders, f"symlinks pointing outside memory/: {offenders}"


# ─── CONTRACT — the package's own layering ────────────────────────────────────

_WEB_FRAMEWORKS = ("fastapi", "starlette")

# The only modules that may import a web framework: the service's HTTP entrypoint and credentials.
_HTTP_ENTRYPOINTS = frozenset(
    {
        _PACKAGE_ROOT / "app.py",
        _PACKAGE_ROOT / "auth.py",
        _PACKAGE_ROOT / "closing_stream.py",
        _PACKAGE_ROOT / "request_body.py",
        _PACKAGE_ROOT / "routes_recall.py",
    }
)


def _web_framework_violations(source: str, package_parts: tuple[str, ...], label: str) -> list[str]:
    """The package is transport-agnostic: HTTP types belong to its host's routes. Third-party
    framework imports need their own gate (the host gate only polices ``memtrunk``)."""
    lines = source.splitlines()
    return [
        f"{label}:{lineno}: imports web framework {candidate!r} — the package stays "
        f"transport-agnostic (take a Protocol, raise a domain error): {lines[lineno - 1].strip()}"
        for candidate, lineno in _all_imports(source, package_parts)
        if any(_matches_prefix(candidate, framework) for framework in _WEB_FRAMEWORKS)
    ]


@pytest.mark.parametrize("path", _package_files(), ids=_ids)
def test_package_never_imports_web_framework(path: Path) -> None:
    if path in _HTTP_ENTRYPOINTS:
        pytest.skip(f"{_label(path)} IS part of a standalone service's HTTP entrypoint")
    _, package_parts = _module_and_package_parts(path)
    violations = _web_framework_violations(
        path.read_text(encoding="utf-8"), package_parts, _label(path)
    )
    assert not violations, "\n".join(violations)


_DELETED_SEAMS = (
    "memtrunk.memory_host",
    "memtrunk_memory.shared.host_ports",
    "memtrunk.db.memory_host",
    "memtrunk_memory.shared.notification_sink",
)


def test_the_host_seam_modules_no_longer_exist() -> None:
    assert not (_PACKAGE_ROOT / "shared" / "host_ports.py").exists()
    assert not (_PACKAGE_ROOT / "shared" / "notification_sink.py").exists()
    for name in ("memtrunk_memory.shared.host_ports", "memtrunk_memory.shared.notification_sink"):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(name)


def test_no_module_names_a_deleted_seam() -> None:
    offenders = sorted(
        f"{_label(path)}:{lineno}: {candidate}"
        for path in _package_files()
        for candidate, lineno in _all_imports(
            path.read_text(encoding="utf-8"), _module_and_package_parts(path)[1]
        )
        if any(_matches_prefix(candidate, seam) for seam in _DELETED_SEAMS)
    )
    assert not offenders, offenders


# ─── CLOSURE — what the package reaches transitively ──────────────────────────
#
# The import gate reads each file's own imports. It cannot see a module that is legal to import but
# drags a forbidden module in behind it: this walks the import graph across the package — following
# every edge that stays inside it, including the package __init__ each import also executes — and
# reports the first host module it reaches.

_PLATFORM_PREFIX = "memtrunk_memory.shared.platform"


@functools.cache
def _module_imports() -> dict[str, tuple[str, ...]]:
    """Dotted module name -> every import candidate it makes, for each module of the package (a
    package's __init__ is keyed by the package name)."""
    return {
        ".".join(module_parts): tuple(
            candidate
            for candidate, _lineno in _all_imports(path.read_text(encoding="utf-8"), package_parts)
        )
        for path in _package_files()
        for module_parts, package_parts in [_module_and_package_parts(path)]
    }


def _closure_escapes(
    roots: Iterable[str], imports: Mapping[str, tuple[str, ...]]
) -> dict[str, tuple[str, ...]]:
    """Every host module reachable from `roots` through the package, mapped to the import chain
    that reaches it."""
    escapes: dict[str, tuple[str, ...]] = {}
    seen: set[str] = set()
    stack = [(root, (root,)) for root in roots]
    while stack:
        name, chain = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        for candidate in imports[name]:
            if _matches_prefix(candidate, "memtrunk_memory"):
                parts = candidate.split(".")
                stack.extend(
                    (module, (*chain, module))
                    for i in range(1, len(parts) + 1)
                    if (module := ".".join(parts[:i])) in imports and module not in seen
                )
            elif _matches_prefix(candidate, _HOST):
                escapes.setdefault(candidate, (*chain, candidate))
    return escapes


def _format_escapes(escapes: Mapping[str, tuple[str, ...]]) -> str:
    return "\n".join(f"{' -> '.join(chain)}" for chain in escapes.values())


def test_import_closure_never_reaches_the_host() -> None:
    imports = _module_imports()
    escapes = _closure_escapes(imports, imports)
    assert not escapes, f"the package transitively reaches the host:\n{_format_escapes(escapes)}"


def test_vendored_platform_closure_never_reaches_the_host() -> None:
    """The vendored platform layer is held to the same closure from its own roots, so a leaf that
    grows a host dependency through a sibling fails by name."""
    imports = _module_imports()
    roots = [m for m in imports if _matches_prefix(m, _PLATFORM_PREFIX)]
    assert roots, "no vendored platform module found"
    escapes = _closure_escapes(roots, imports)
    assert not escapes, f"the platform layer reaches the host:\n{_format_escapes(escapes)}"


def test_closure_detector_follows_a_vendored_hop_to_the_host() -> None:
    """Negative control on a synthetic graph: a vendored module importing a host module is
    reported with the chain that reaches it, and a package __init__ is walked."""
    imports = {
        "memtrunk_memory": ("memtrunk_memory.shared.platform.leaf",),
        "memtrunk_memory.ingestion.worker": ("memtrunk_memory.shared.platform.leaf.record",),
        "memtrunk_memory.shared": (),
        "memtrunk_memory.shared.platform": ("memtrunk.secret_scrub",),
        "memtrunk_memory.shared.platform.leaf": ("memtrunk.config", "sqlalchemy"),
    }
    assert _closure_escapes(["memtrunk_memory.ingestion.worker"], imports) == {
        "memtrunk.secret_scrub": (
            "memtrunk_memory.ingestion.worker",
            "memtrunk_memory.shared.platform",
            "memtrunk.secret_scrub",
        ),
        "memtrunk.config": (
            "memtrunk_memory.ingestion.worker",
            "memtrunk_memory.shared.platform.leaf",
            "memtrunk.config",
        ),
    }


# ─── INTRA-PACKAGE — the sub-package layering DAG ─────────────────────────────
#
# A closed edge set: a sub-package may import only the sub-packages named here (plus itself). An
# unexercised edge is dead policy, and test_subpackage_dag_has_no_stale_edges rejects it.
#
# api.py and __init__.py sit ABOVE the DAG (top of the package, no sub-package) and may reach
# anything. The converse is a cycle and is forbidden outright: nothing inside a sub-package may
# import the facade. _facade is the one sub-package that exists FOR the facade: it holds api.py's
# per-domain re-exports, so it sits above every layer it re-exports from and is itself
# imported only by api.py. Its "owner_export" edge names the one top-level module (not a
# sub-package) it re-exports from.

_SUBPACKAGE_DAG: dict[str, frozenset[str]] = {
    "shared": frozenset(),  # layer 0 — depends on no OTHER sub-package
    "clients": frozenset({"repositories", "shared"}),
    "repositories": frozenset({"shared"}),
    "observability": frozenset({"shared", "repositories"}),
    "ingestion": frozenset({"shared", "clients", "repositories"}),
    "retrieval": frozenset({"shared", "clients", "observability", "repositories"}),
    "injection": frozenset({"shared", "retrieval", "observability", "repositories"}),
    "migrations": frozenset({"shared"}),  # the Alembic history: only memory's own schema
    "admin": frozenset(
        {
            "shared",
            "clients",
            "repositories",
            "observability",
            "ingestion",
            "retrieval",
            "injection",
            "owner_export",
        }
    ),
    "_facade": frozenset(
        {
            "shared",
            "clients",
            "repositories",
            "observability",
            "ingestion",
            "retrieval",
            "injection",
            "owner_export",
            "admin",
        }
    ),
}


def _memory_submodule(candidate: str) -> str | None:
    """Top-level submodule name `candidate` reaches into, or None if it doesn't touch
    memtrunk_memory at all. A bare `memtrunk_memory` yields "" — never a permitted entry."""
    if candidate == "memtrunk_memory":
        return ""
    if not candidate.startswith("memtrunk_memory."):
        return None
    return candidate.removeprefix("memtrunk_memory.").split(".", 1)[0]


def _subpackage_of(path: Path) -> str | None:
    """The sub-package `path` belongs to (including the `_facade` re-export layer behind api.py),
    or None for api.py and __init__.py, which are the package top rather than a layer in it."""
    parts = path.relative_to(_PACKAGE_ROOT).parts
    return parts[0] if len(parts) > 1 else None


def _dag_violations(
    source: str, package_parts: tuple[str, ...], subpackage: str, label: str
) -> list[str]:
    allowed = _SUBPACKAGE_DAG[subpackage] | {subpackage}
    violations = []
    lines = source.splitlines()
    for candidate, lineno in _all_imports(source, package_parts):
        target = _memory_submodule(candidate)
        if target is None or target in allowed:
            continue
        reason = (
            "the api facade is the package's OUTBOUND surface; importing it from inside is a cycle"
            if target == "api"
            else f"{subpackage!r} may import only {sorted(allowed)} — either this inverts the "
            f"layering, or the edge is legal and merely undeclared, in which case add it to "
            f"_SUBPACKAGE_DAG (the closed edge set lists only what the tree exercises)"
        )
        violations.append(
            f"{label}:{lineno}: {subpackage} imports {target or '<package>'} — forbidden by the "
            f"package layering DAG ({reason}): {lines[lineno - 1].strip()}"
        )
    return violations


@pytest.mark.parametrize("path", _package_files(), ids=_ids)
def test_subpackage_edges_follow_the_layering_dag(path: Path) -> None:
    """Covers every sub-package, `_facade` included; only api.py and __init__.py are exempt."""
    if (subpackage := _subpackage_of(path)) is None:
        pytest.skip("api.py and __init__.py sit above the DAG")
    _, package_parts = _module_and_package_parts(path)
    violations = _dag_violations(
        path.read_text(encoding="utf-8"), package_parts, subpackage, _label(path)
    )
    assert not violations, "\n".join(violations)


def test_subpackage_dag_covers_every_subpackage_on_disk() -> None:
    """A sub-package added without a DAG entry would KeyError rather than be silently unpoliced —
    but only once something imports through it, so assert the map is exhaustive up front."""
    on_disk = {p.name for p in _PACKAGE_ROOT.iterdir() if p.is_dir() and any(p.rglob("*.py"))}
    assert on_disk == set(_SUBPACKAGE_DAG), (
        f"sub-packages on disk {sorted(on_disk)} do not match the declared DAG "
        f"{sorted(_SUBPACKAGE_DAG)}"
    )


def test_subpackage_dag_has_no_stale_edges() -> None:
    """An edge no module actually traverses is permission granted for nothing."""
    exercised: set[tuple[str, str]] = set()
    for path in _package_files():
        if (subpackage := _subpackage_of(path)) is None:
            continue
        _, package_parts = _module_and_package_parts(path)
        for candidate, _lineno in _all_imports(path.read_text(encoding="utf-8"), package_parts):
            if (target := _memory_submodule(candidate)) and target != subpackage:
                exercised.add((subpackage, target))
    declared = {(src, dst) for src, dsts in _SUBPACKAGE_DAG.items() for dst in dsts}
    stale = declared - exercised
    assert not stale, f"unexercised sub-package DAG edges (dead policy): {sorted(stale)}"


def _facade_domain_modules() -> dict[str, types.ModuleType]:
    names = sorted(p.stem for p in (_PACKAGE_ROOT / "_facade").glob("*.py") if p.stem != "__init__")
    return {name: importlib.import_module(f"memtrunk_memory._facade.{name}") for name in names}


def test_facade_domain_modules_partition_all_with_no_duplicates() -> None:
    """api.py's __all__ is exactly the disjoint union of the _facade domain modules' own: a name
    exported by two domains, a domain module api.py forgot to re-export, or a name added to api.py
    behind the split's back all fail here rather than going unnoticed."""
    domains = _facade_domain_modules()
    assert domains, "no _facade domain modules found — the split has gone missing"

    api_source = (_PACKAGE_ROOT / "api.py").read_text(encoding="utf-8")
    unimported = sorted(n for n in domains if f"from ._facade.{n} import" not in api_source)
    assert not unimported, f"_facade modules api.py does not re-export: {unimported}"

    owners: dict[str, list[str]] = {}
    for domain, module in domains.items():
        for name in module.__all__:
            owners.setdefault(name, []).append(domain)
    duplicated = {name: sorted(ds) for name, ds in owners.items() if len(ds) > 1}
    assert not duplicated, f"names exported by more than one _facade domain: {duplicated}"

    shipped = set(memory_api.__all__) - extensions.registered_export_names()
    assert set(owners) == shipped, (
        f"_facade union and api.__all__ disagree — only in _facade: "
        f"{sorted(set(owners) - shipped)}, only in api: {sorted(shipped - set(owners))}"
    )
    assert len(memory_api.__all__) == len(set(memory_api.__all__)), "api.__all__ repeats a name"
    unbound = sorted(n for n in memory_api.__all__ if not hasattr(memory_api, n))
    assert not unbound, f"api.__all__ names not bound on memtrunk_memory.api: {unbound}"


def test_extension_registry_defaults_are_noop_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """With ``MEMTRUNK_MEMORY_EXTENSIONS=off`` every getter answers "nothing registered", even if an
    extension was registered earlier in the process, and the overlay finder serves no module."""
    monkeypatch.setenv(extensions.ENV_VAR, "off")
    extension = extensions.MemoryExtension(
        overlay_root=_MEMORY_ROOT,
        after_digest=lambda: None,
        after_digest_timeout_s=lambda: 1.0,
        workers=(("w", lambda: None, lambda: None),),
        selection=NoSelection(),
        erasure=object(),
        capture_excerpts=lambda excerpts: None,
        admit_claim_run=lambda *args, **kwargs: None,
        knobs=extensions.KnobRegistration(
            defaults={"k": 1}, setting_keys=("k",), derived_writes=lambda updates: {"d": 1}
        ),
        config_validators=(lambda: None,),
        admin_operations=lambda op: (op,),
        prepare_candidate=lambda: None,
        api_exports=lambda: {"x": 1},
        service_routes=lambda router: None,
        labels=("a",),
    )
    monkeypatch.setattr(extensions, "_registered", [extension])
    assert extensions.extensions_disabled()
    assert extensions.get_after_digest() is None
    assert extensions.get_after_digest_timeout_s() is None
    assert extensions.get_workers() == ()
    assert extensions.get_selection() is None
    assert extensions.get_erasure() is None
    assert extensions.get_capture_excerpts() is None
    assert extensions.get_admit_claim_run() is None
    assert extensions.get_knob_defaults() == {}
    assert extensions.get_setting_keys() == ()
    assert extensions.derived_knob_writes({"k": 1}) == {}
    assert extensions.get_config_validators() == ()
    extensions.run_config_validators()
    assert extensions.get_admin_operations(object) == ()
    assert extensions.get_prepare_candidate() is None
    assert extensions.get_service_routes() == ()
    assert extensions.get_labels() == extensions.DEFAULT_LABELS
    assert extensions.registered_export_names() == set()
    namespace: dict[str, object] = {}
    exported: list[str] = []
    extensions.apply_api_exports(namespace, exported)
    assert namespace == {} and exported == []
    assert extensions._OverlayFinder().find_spec("memtrunk_memory.ingestion.consolidation") is None


def test_the_overlay_finder_serves_only_modules_the_package_lacks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An overlay module fills a name the package does not have; a name the package ships is never
    shadowed, and a path that is not ``memtrunk_memory.<subpackage>.<module>`` is never claimed."""
    monkeypatch.delenv(extensions.ENV_VAR, raising=False)
    (tmp_path / "ingestion").mkdir()
    (tmp_path / "ingestion" / "overlay_only.py").write_text("VALUE = 7\n")
    monkeypatch.setattr(
        extensions, "_registered", [extensions.MemoryExtension(overlay_root=tmp_path)]
    )
    finder = extensions._OverlayFinder()
    spec = finder.find_spec("memtrunk_memory.ingestion.overlay_only")
    assert spec is not None and spec.origin == str(tmp_path / "ingestion" / "overlay_only.py")
    assert finder.find_spec("memtrunk_memory.ingestion.absent") is None
    assert finder.find_spec("memtrunk_memory.overlay_only") is None
    assert finder.find_spec("other.ingestion.overlay_only") is None
    assert importlib.util.find_spec("memtrunk_memory.ingestion.consolidation").origin.endswith(
        "ingestion/consolidation.py"
    )


@pytest.mark.parametrize("value", ["on", "pkg", ":ATTR", "mod:"])
def test_a_malformed_extension_spec_is_refused_loudly(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setattr(extensions, "_loaded", False)
    monkeypatch.setattr(extensions, "_registered", [])
    monkeypatch.setenv(extensions.ENV_VAR, value)
    with pytest.raises(ValueError, match=extensions.ENV_VAR):
        extensions.ensure_extensions_loaded()


# ─── The metrics shadow ──────────────────────────────────────────────────
#
# A host Prometheus module named `metrics` and a package-local `metrics` module must never be
# confusable: moving a module one package deeper rebinds `..`, so a relative import that resolved
# to one silently resolves to the other — no ImportError, no test failure, just the wrong module.
# The package owns exactly ONE module named `metrics`, the vendored platform layer's, so a
# relative import resolving to that one module is the sole spelling this ban lets through.

_VENDORED_METRICS = "memtrunk_memory.shared.platform.metrics"


def _names_a_metrics_module(candidate: str) -> bool:
    return candidate != _VENDORED_METRICS and (
        candidate == "metrics" or candidate.endswith(".metrics")
    )


def _metrics_shadow_violations(
    source: str, package_parts: tuple[str, ...], label: str
) -> list[str]:
    """Relative imports resolving to a module named `metrics`. Deliberately conservative: it also
    fires on `from ..somewhere import metrics` where metrics is a SYMBOL, not a module — a false
    positive here fails loudly and is trivially rewritten to an absolute import, whereas the miss
    it guards against is silent."""
    violations = []
    lines = source.splitlines()
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.ImportFrom) or node.level == 0:
            continue
        base = _resolve_from_import_base(node, package_parts)
        candidates = [c for c, _lineno in _import_candidates(node, package_parts)]
        if not any(_names_a_metrics_module(t) for t in (base, *candidates)):
            continue
        violations.append(
            f"{label}:{node.lineno}: relative import of a `metrics` module — the package's one "
            f"metrics module is {_VENDORED_METRICS}; any other relative spelling can be rebound "
            f"by package depth (metrics-shadow rule): {lines[node.lineno - 1].strip()}"
        )
    return violations


@pytest.mark.parametrize("path", _package_files(), ids=_ids)
def test_package_never_imports_metrics_relatively(path: Path) -> None:
    _, package_parts = _module_and_package_parts(path)
    violations = _metrics_shadow_violations(
        path.read_text(encoding="utf-8"), package_parts, _label(path)
    )
    assert not violations, "\n".join(violations)


# ─── Resolver unit tests ──────────────────────────────────────────────────────


def test_resolver_handles_level_zero_absolute_import() -> None:
    node = ast.parse("from sqlalchemy.orm import Session\n").body[0]
    assert _resolve_from_import_base(node, ("memtrunk_memory", "ingestion")) == "sqlalchemy.orm"


def test_resolver_handles_level_one_with_module() -> None:
    """A single-dot sibling import inside a sub-package."""
    node = ast.parse("from .temporal import has_relative_offset\n").body[0]
    package_parts = ("memtrunk_memory", "retrieval")
    assert _resolve_from_import_base(node, package_parts) == "memtrunk_memory.retrieval.temporal"


def test_resolver_handles_level_one_without_module() -> None:
    """`from . import X` binds the module object rather than a name inside it: a naive resolver
    returns the package itself and loses X entirely, so the capability is asserted."""
    node = ast.parse("from . import temporal\n").body[0]
    package_parts = ("memtrunk_memory", "retrieval")
    assert _resolve_from_import_base(node, package_parts) == "memtrunk_memory.retrieval"
    [(candidate, _lineno)] = _import_candidates(node, package_parts)
    assert candidate == "memtrunk_memory.retrieval.temporal"


def test_resolver_handles_level_two_with_module() -> None:
    """Up one level out of the sub-package, back down into a sibling sub-package."""
    node = ast.parse("from ..shared.recall_timing import STAGES\n").body[0]
    package_parts = ("memtrunk_memory", "observability")
    assert _resolve_from_import_base(node, package_parts) == "memtrunk_memory.shared.recall_timing"
    [(candidate, _lineno)] = _import_candidates(node, package_parts)
    assert candidate == "memtrunk_memory.shared.recall_timing.STAGES"


def test_resolver_reports_a_climb_above_the_top_level_package() -> None:
    """From memtrunk_memory/<subpkg>/mod.py, three dots reach beyond memtrunk_memory itself: the
    base is empty and the import is flagged as climbing out, never mistaken for an in-package one."""
    node = ast.parse("from ...routes import messages\n").body[0]
    package_parts = ("memtrunk_memory", "retrieval")
    assert _climbs_out(node, package_parts)
    assert _resolve_from_import_base(node, package_parts) == "routes"
    two = ast.parse("from ..shared import x\n").body[0]
    assert not _climbs_out(two, package_parts)


def test_resolver_distinguishes_a_climbing_metrics_from_a_package_local_one() -> None:
    """The metrics-shadow hazard in one assertion: from a sub-package, three dots leave the
    package and two dots name a package-local `metrics` — same spelling, different module,
    no ImportError."""
    package_parts = ("memtrunk_memory", "retrieval")
    outside = _import_candidates(ast.parse("from ... import metrics\n").body[0], package_parts)
    local = _import_candidates(ast.parse("from .. import metrics\n").body[0], package_parts)
    assert [candidate for candidate, _lineno in outside] == ["metrics"]
    assert [candidate for candidate, _lineno in local] == ["memtrunk_memory.metrics"]


def test_module_and_package_parts_for_a_nested_subpackage_module() -> None:
    nested = _PACKAGE_ROOT / "retrieval" / "recall.py"
    module_parts, package_parts = _module_and_package_parts(nested)
    assert module_parts == ("memtrunk_memory", "retrieval", "recall")
    assert package_parts == ("memtrunk_memory", "retrieval")


def test_all_imports_finds_function_local_imports() -> None:
    """A lazy import inside a function is function-local, not module-level, so ast.walk (not
    tree.body) is what makes it visible at all."""
    source = "def _lazy() -> None:\n    from memtrunk_memory.api import warm_models\n"
    assert _all_imports(source, ("memtrunk_memory",)) == [("memtrunk_memory.api.warm_models", 2)]


# ─── Detector-fires meta-tests ────────────────────────────────────────────────


def test_web_framework_detector_flags_fastapi_and_starlette_imports() -> None:
    package_parts = ("memtrunk_memory", "injection")
    for forbidden in (
        "from fastapi import Request\n",
        "from fastapi import HTTPException\n",
        "from starlette.requests import Request\n",
    ):
        violations = _web_framework_violations(forbidden, package_parts, "injection/x.py")
        assert len(violations) == 1, forbidden
        assert "transport-agnostic" in violations[0]
    assert _web_framework_violations("import json\n", package_parts, "x.py") == []


def test_dag_detector_flags_an_upward_subpackage_edge() -> None:
    """shared is layer 0: it may import nothing intra-package. A shared -> retrieval edge is the
    canonical inversion the DAG exists to stop."""
    package_parts = ("memtrunk_memory", "shared")
    violations = _dag_violations(
        "from ..retrieval.recall import recall\n", package_parts, "shared", "shared/x.py"
    )
    assert len(violations) == 1
    assert "shared imports retrieval" in violations[0]
    assert _dag_violations("from .chunking import x\n", package_parts, "shared", "x.py") == []


def test_dag_detector_flags_a_subpackage_importing_the_api_facade() -> None:
    """The facade imports every sub-package; a sub-package importing it back is a cycle, so `api`
    is on no successor set and the message says why."""
    violations = _dag_violations(
        "from ..api import run_hop\n",
        ("memtrunk_memory", "retrieval"),
        "retrieval",
        "retrieval/x.py",
    )
    assert len(violations) == 1
    assert "retrieval imports api" in violations[0]
    assert "is a cycle" in violations[0]


def test_metrics_shadow_detector_flags_relative_metrics_imports() -> None:
    """Both spellings of the metrics-shadow hazard fire; the vendored platform module (the one
    package-local `metrics`) and the renamed recall module do not."""
    package_parts = ("memtrunk_memory", "ingestion")
    label = "ingestion/x.py"
    for forbidden in ("from .. import metrics\n", "from ... import metrics\n"):
        violations = _metrics_shadow_violations(forbidden, package_parts, label)
        assert len(violations) == 1, forbidden
        assert "metrics-shadow rule" in violations[0]
    for allowed in (
        "from ..shared.platform import metrics\n",
        "from ..shared.platform.metrics import record_embed_rows\n",
        "from ..observability.recall_metrics import record_recall\n",
        "from ..observability import recall_metrics\n",
    ):
        assert _metrics_shadow_violations(allowed, package_parts, label) == [], allowed


# ─── SELF-DESCRIPTION — pyproject, env template, locks, Alembic ───────────────


def _pyproject() -> dict:
    return tomllib.loads((_MEMORY_ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_pyproject_version_matches_the_package_version() -> None:
    project = _pyproject()["project"]
    assert project["name"] == "memtrunk-memory"
    assert project["version"] == memtrunk_memory.__version__


def test_pyproject_builds_exactly_the_package() -> None:
    wheel = _pyproject()["tool"]["hatch"]["build"]["targets"]["wheel"]
    assert wheel["packages"] == ["memtrunk_memory"]


_ENV_KEY = re.compile(r"^(#\s*)?([A-Z][A-Z0-9_]*)=")


def _env_example_keys() -> set[str]:
    return {
        match.group(2)
        for line in (_MEMORY_ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
        if (match := _ENV_KEY.match(line))
    }


def test_env_example_lists_every_memory_setting() -> None:
    expected = {name.upper() for name in MemorySettings.model_fields}
    missing = sorted(expected - _env_example_keys())
    assert not missing, f".env.example lacks keys MemorySettings reads: {missing}"
    assert {key for key in expected if key.startswith("MEMORY_")}, "no MEMORY_* settings found"


def test_env_example_lists_no_key_memory_does_not_read() -> None:
    expected = {name.upper() for name in MemorySettings.model_fields}
    stale = sorted(_env_example_keys() - expected)
    assert not stale, f".env.example names keys nothing reads: {stale}"


def test_env_example_carries_no_value_for_a_secret() -> None:
    secret_keys = {
        name.upper()
        for name, field in MemorySettings.model_fields.items()
        if "SecretStr" in str(field.annotation)
    }
    assert secret_keys, "no SecretStr settings found"
    carried = [
        line
        for line in (_MEMORY_ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
        if (match := _ENV_KEY.match(line))
        and match.group(2) in secret_keys
        and line.split("=", 1)[1].strip()
    ]
    assert not carried, f".env.example carries a value for a secret key: {carried}"


_REMOVED_SELECTOR_PATHS = (
    "selector_service",
    "shared/selector_model.py",
    "shared/selector_wire.py",
    "shared/gate_stack_model.py",
    "shared/gate_lexical.py",
    "injection/selector_pilot.py",
    "injection/selector_experiment.py",
    "injection/selector_client.py",
    "injection/_builtin_selection.py",
    "shared/usefulness_features.py",
)


def _dotted_names(tree: ast.AST) -> set[str]:
    """Every name part an import, or a dotted string such as a patch target, spells out."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(part for alias in node.names for part in alias.name.split("."))
        elif isinstance(node, ast.ImportFrom):
            names.update((node.module or "").split("."))
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            names.update(node.value.split("."))
    return names


def test_no_selector_module_ships() -> None:
    present = [path for path in _REMOVED_SELECTOR_PATHS if _holds_source(_PACKAGE_ROOT / path)]
    assert not present, f"removed selector modules are back: {present}"
    named = sorted(
        str(path.relative_to(_PACKAGE_ROOT))
        for path in _PACKAGE_ROOT.rglob("*")
        if "selector" in path.name and "__pycache__" not in path.parts and _holds_source(path)
    )
    assert not named, f"a module or directory name contains 'selector': {named}"
    stems = {Path(path).stem for path in _REMOVED_SELECTOR_PATHS}
    importers = sorted(
        str(path.relative_to(_PACKAGE_ROOT))
        for path in _PACKAGE_ROOT.rglob("*.py")
        if _dotted_names(ast.parse(path.read_text(encoding="utf-8"))) & stems
    )
    assert not importers, f"a module still names a removed selector module: {importers}"


_REMOVED_USEFULNESS_PATHS = (
    "repositories/usefulness.py",
    "repositories/usefulness_backfill.py",
    "repositories/usefulness_evidence.py",
    "repositories/usefulness_judgements.py",
    "repositories/usefulness_settlement.py",
    "repositories/usefulness_summary.py",
    "repositories/usefulness_tool_excerpt.py",
    "repositories/usefulness_training_export.py",
    "repositories/_builtin_erasure.py",
    "shared/usefulness_settings.py",
    "shared/usefulness_stats.py",
    "ingestion/tool_excerpt_capture.py",
)


def _imported_names(tree: ast.AST) -> set[str]:
    """Every module or name part that an import statement spells out, and every part of a dotted
    string such as a patch target. A plain string is a table name or a label and does not count."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(part for alias in node.names for part in alias.name.split("."))
        elif isinstance(node, ast.ImportFrom):
            names.update((node.module or "").split("."))
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and "." in node.value:
            names.update(node.value.split("."))
    return names


def test_no_usefulness_logic_ships() -> None:
    present = [path for path in _REMOVED_USEFULNESS_PATHS if (_PACKAGE_ROOT / path).exists()]
    assert not present, f"removed usefulness modules are back: {present}"
    named = sorted(
        str(path.relative_to(_PACKAGE_ROOT))
        for path in _PACKAGE_ROOT.rglob("*")
        if "usefulness" in path.name
        and "__pycache__" not in path.parts
        and _holds_source(path)
        and "migrations" not in path.parts
    )
    assert not named, f"a module or directory name contains 'usefulness': {named}"
    stems = {Path(path).stem for path in _REMOVED_USEFULNESS_PATHS}
    importers = sorted(
        str(path.relative_to(_PACKAGE_ROOT))
        for path in _PACKAGE_ROOT.rglob("*.py")
        if "migrations" not in path.parts
        and (tree := ast.parse(path.read_text(encoding="utf-8")))
        and _imported_names(tree) & stems
    )
    assert not importers, f"a module still names a removed usefulness module: {importers}"


@pytest.mark.parametrize("lock", ["requirements.lock", "requirements-dev.lock"])
def test_lockfiles_pin_every_package_with_hashes(lock: str) -> None:
    text = (_MEMORY_ROOT / lock).read_text(encoding="utf-8")
    pins = re.findall(r"^([A-Za-z0-9_.\-\[\]]+)==\S+ \\$", text, re.MULTILINE)
    assert pins, f"{lock} pins nothing"
    blocks = re.split(r"^(?=[A-Za-z0-9_.\-\[\]]+==)", text, flags=re.MULTILINE)[1:]
    unhashed = [block.split("==")[0] for block in blocks if "--hash=sha256:" not in block]
    assert not unhashed, f"{lock} pins without a hash: {unhashed}"
    assert "memtrunk-memory==" not in text and "memtrunk_memory==" not in text.lower()


def test_dev_lock_is_a_superset_of_the_runtime_lock() -> None:
    def names(lock: str) -> set[str]:
        return set(
            re.findall(
                r"^([A-Za-z0-9_.\-]+)==", (_MEMORY_ROOT / lock).read_text(encoding="utf-8"), re.M
            )
        )

    missing = sorted(names("requirements.lock") - names("requirements-dev.lock"))
    assert not missing, f"requirements-dev.lock dropped runtime pins: {missing}"


def test_alembic_reports_exactly_one_head_from_the_memory_directory() -> None:
    """The history is run from this directory with its own ini: `script_location` resolves
    relative to the ini file, so a stray `..` or an absolute host path would fail here."""
    for argv in (["heads"], ["-c", "alembic.ini", "heads"]):
        result = subprocess.run(
            [sys.executable, "-m", "alembic", *argv],
            capture_output=True,
            text=True,
            cwd=_MEMORY_ROOT,
            timeout=120,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        heads = [line for line in result.stdout.splitlines() if line.endswith("(head)")]
        assert len(heads) == 1, result.stdout


@pytest.mark.parametrize(
    "module",
    [
        "memtrunk_memory",
        "memtrunk_memory.shared.extensions",
    ],
)
def test_importing_the_package_loads_no_database_stack(module: str) -> None:
    """A process that does not touch the database must start without the database drivers. The
    extension seam and the package root therefore keep sqlalchemy, asyncpg and aiosqlite out of
    their import-time graph, so a type-only import sits under TYPE_CHECKING."""
    script = (
        "import importlib, sys\n"
        f"importlib.import_module({module!r})\n"
        "banned = {'sqlalchemy', 'asyncpg', 'aiosqlite'}\n"
        "print(sorted({name.split('.')[0] for name in sys.modules} & banned))\n"
    )
    clean_env = {"PATH": os.environ.get("PATH", ""), extensions.ENV_VAR: "off"}
    result = subprocess.run(
        [sys.executable, "-I", "-c", script],
        capture_output=True,
        text=True,
        env=clean_env,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]", f"{module} loaded the database stack: {result.stdout}"
