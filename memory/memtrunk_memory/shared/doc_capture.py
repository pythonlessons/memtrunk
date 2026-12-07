"""Doc-capture size/count resolvers: admin-tunable ceilings on
the host application's ``extract_doc_events`` per-request work — how large one
harvested doc's body may be, and how many distinct docs one request's newest
turn may yield. Resolved here because the consumer lives in the host application, which
may reach only ``memory.api``; ``memory/api.py`` re-exports both and
the host's doc harvest imports them from there, keeping
``memory/shared/runtime_config.py`` as memory/'s sole settings window — the
same shape as ``chunking.py``'s ``effective_knowledge_chunk_chars``.

Both are ``int_setting``, not ``optional_int_setting``: a 0 byte cap or a 0
docs-per-request cap has no meaning of its own here (unlike e.g.
``memoryMaxPerSession``'s "0 = no cap") — it is pure data loss, silently
returning fewer or zero ``DocEvent``s with no error and no log. Proved by
running ``extract_doc_events`` itself: at cap=0, both the byte-size ``if
len(...) > cap: continue`` and the ``events[:0]`` slice are unconditionally
destructive — an empty result every time a qualifying doc exists — while a
working value returns the doc(s) unchanged. ``int_setting``'s own "replace"
policy (``admin or env_default``) already makes a literal stored 0
unreachable through the admin surface — it reads back as whatever the env
default is instead — so ``lo=1`` mainly floors a misconfigured *env*
default, the one path "admin or env_default" cannot protect.
"""

from __future__ import annotations

from .runtime_config import get_settings, int_setting


def effective_doc_capture_max_doc_bytes() -> int:
    """Effective max UTF-8 byte size for one harvested doc body; admin first, env fallback.

    ``hi=5_000_000`` is a judgement call, not derived — there is no structural ceiling (a
    stored value only decides which doc bodies get hashed/redacted/chunked), sized generously
    above the 262144-byte shipped default so no legitimate real-world markdown doc is ever
    excluded, while still bounding one event's worst-case redact/hash/chunk cost on this
    proxy-hot-path side-channel (see module docstring).
    """
    return int_setting(
        "memoryDocCaptureMaxDocBytes",
        env_default=get_settings().memory_doc_capture_max_doc_bytes,
        lo=1,
        hi=5_000_000,
    )


def effective_doc_capture_max_docs_per_request() -> int:
    """Effective max distinct docs harvested per request; admin first, env fallback.

    ``hi=200`` is a judgement call, not derived — mirrors this registry's existing
    per-request/per-session count ceilings (``memoryRecallK``, ``memoryMaxPerSession``,
    ``memoryMultihopMaxPerSession`` all ``hi=200``); no real single turn's tool_use count
    comes close, so this only bounds a pathological/adversarial request's worst-case harvest
    work.
    """
    return int_setting(
        "memoryDocCaptureMaxDocsPerRequest",
        env_default=get_settings().memory_doc_capture_max_docs_per_request,
        lo=1,
        hi=200,
    )


__all__ = ["effective_doc_capture_max_doc_bytes", "effective_doc_capture_max_docs_per_request"]
