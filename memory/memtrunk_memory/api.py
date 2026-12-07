"""The single public surface of memtrunk_memory.

Every consumer OUTSIDE this package imports from here and from nothing else,
which leaves the package free to reorganize its internals without touching a
caller. Mechanically enforced by the host application's import-contract test, whose
inbound allowlist permits exactly one memory/ submodule name per importer:
``api``.

Deliberately NOT memory/__init__.py: re-exporting from the package __init__
would make importing any single memory submodule eagerly execute the whole
package — inflating boot cost for every consumer of a single submodule.

Consumers bind these names at module level (``from ..memory.api import
run_hop``), never by importing this module and dereferencing an attribute off it
per call. Two reasons, both hard: a per-call attribute lookup is pure loss on the
proxy hot path, and the suite patches the import site (e.g.
the host's ``run_hop``), which only exists as a patchable
attribute when the importer binds the name itself — patch an attribute hop and
the tests go vacuous, silently passing rather than failing.

Names are exported flat, so a function that is generic inside its own module
(``leave``, ``join``, ``requeue``, ``events``) carries a domain prefix here.

The names themselves live in memory/_facade/, one module per domain; this module only
re-exports them, so ``__all__`` is the concatenation of the domain modules' own, followed by
whatever names a registered extension exports (shared/extensions.py).
"""

from __future__ import annotations

from ._facade import admin as _admin
from ._facade import capture as _capture
from ._facade import data_migration as _data_migration
from ._facade import embedder as _embedder
from ._facade import erasure as _erasure
from ._facade import events as _events
from ._facade import hot_path as _hot_path
from ._facade import ingestion as _ingestion
from ._facade import knobs as _knobs
from ._facade import lifecycle as _lifecycle
from ._facade import policy as _policy
from ._facade import principals as _principals
from ._facade import projects as _projects
from ._facade import recall as _recall
from ._facade import runtime as _runtime
from ._facade import stats as _stats
from ._facade import summarizer as _summarizer
from ._facade.admin import *  # noqa: F403
from ._facade.capture import *  # noqa: F403
from ._facade.data_migration import *  # noqa: F403
from ._facade.embedder import *  # noqa: F403
from ._facade.erasure import *  # noqa: F403
from ._facade.events import *  # noqa: F403
from ._facade.hot_path import *  # noqa: F403
from ._facade.ingestion import *  # noqa: F403
from ._facade.knobs import *  # noqa: F403
from ._facade.lifecycle import *  # noqa: F403
from ._facade.policy import *  # noqa: F403
from ._facade.principals import *  # noqa: F403
from ._facade.projects import *  # noqa: F403
from ._facade.recall import *  # noqa: F403
from ._facade.runtime import *  # noqa: F403
from ._facade.stats import *  # noqa: F403
from ._facade.summarizer import *  # noqa: F403
from .shared.extensions import apply_api_exports

__all__: list[str] = [
    *_lifecycle.__all__,
    *_admin.__all__,
    *_capture.__all__,
    *_data_migration.__all__,
    *_hot_path.__all__,
    *_embedder.__all__,
    *_recall.__all__,
    *_knobs.__all__,
    *_ingestion.__all__,
    *_summarizer.__all__,
    *_projects.__all__,
    *_principals.__all__,
    *_policy.__all__,
    *_erasure.__all__,
    *_events.__all__,
    *_stats.__all__,
    *_runtime.__all__,
]

apply_api_exports(globals(), __all__)
