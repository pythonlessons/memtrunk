"""Long-term memory for MemTrunk.

The package turns the turns of its capture inbox into an embedded, concept-tagged,
hybrid-searchable memory index. Embedding runs on the device or on an embedder service that
you host. Digests use the built-in extractive summarizer. They call an LLM endpoint only when
you configure one.

Dependency rule: this package imports only itself and nothing from the application that hosts
it. Its models, engine, vector type and cache invalidation are its own (shared/models.py,
shared/platform/). It uses no web framework (fastapi, starlette) outside its HTTP entry point
(app.py and auth.py). Memory owns its settings (shared/settings.py, shared/knob_store.py).

The host decides by push or by registration, never by import. The host pushes its policy
(capture switch, manual price overrides) as the ``memory_gateway_policy`` row. The correlation id
and the no-persist state are bound in shared/request_context.py around each request. Memory
sends what it wants said through its own outbox (``memory_event``), which the host drains.
tests/test_package_self_contained.py enforces the outbound imports and the self-containment. The
host enforces its own inbound imports: it may import only ``api``.

Optional add-on packages plug in through shared/extensions.py. This module arms it first, so the
overlay finder is in place before any submodule import.
"""

from __future__ import annotations

from .shared.extensions import install_overlay_finder

__version__ = "0.27.0"

install_overlay_finder()
