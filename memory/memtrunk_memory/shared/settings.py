"""Memory-owned process settings: the env-level knobs the memory package reads.

Field names equal the env var names (``env_prefix=""``, case-insensitive), so existing ``.env``
files and compose environments keep working. No ``env_file`` is configured: like the host
``Settings``, a process picks values up from its environment only.
"""

from __future__ import annotations

import hashlib
import re
from functools import cache, lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal, get_args
from urllib.parse import unquote, urlsplit

from pydantic import Field, SecretStr, ValidationInfo, field_validator, model_validator
from pydantic_core import PydanticUseDefault
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL, make_url


_MEMORY_DATABASE_SUFFIX = "_memory"
_DATABASE_QUERY_KEYS = ("database", "dbname")
_CONNECTION_STRING_KEYS = ("dsn", "conninfo")
_ODD_KEY = re.compile(r"[\s=]")
_SKIPPED_BY_PARSERS = re.compile(r"[\x00-\x1f\x7f \\'\"]")
_EMPTY_IS_A_VALUE = frozenset({"memory_summarizer_model"})
_BLANK_IS_UNSET = frozenset(
    {
        "memory_embedding_provider",
        "memory_local_selection",
        "memory_injection_max_chars",
        "memory_max_per_session",
        "memory_mcp_default_k",
        "memory_mcp_max_k",
        "memory_fusion_rrf_k",
        "memory_selection_keep_floor",
        "memory_injection_max_row_chars",
        "memory_injection_row_excerpt",
        "memory_injection_row_cap_exempt_rows",
        "memory_local_service_idle_minutes",
    }
)

MemoryRole = Literal["api", "worker", "all"]
EmbeddingProvider = Literal["remote", "local", "fake", "none"]
LocalSelectionMode = Literal["on", "off"]
SummarizerProtocol = Literal["anthropic", "openai"]


# The guard refuses database names of another system that can share infrastructure with a
# deployment. Each pair holds a prefix length and the SHA-256 of the lowercase prefix, so the name
# stays out of the source. The digest is not a secret.
# Add a pair as the prefix length and `hashlib.sha256(prefix.lower().encode()).hexdigest()`.
_PREFIX_SHA256 = "0417ed8f6c040dfbef33db9ef6f907bfe663090d503c6845c5b22c5b5ec1fb44"
RESERVED_DATABASE_PREFIXES: tuple[tuple[int, str], ...] = ((8, _PREFIX_SHA256),)


def is_reserved_database_name(name: str) -> bool:
    """Whether the lowercase *name* starts with a pinned prefix."""
    lowered = name.lower()
    return any(
        len(lowered) >= length
        # surrogatepass: a name with a lone surrogate cannot match, so it must not raise.
        and hashlib.sha256(lowered[:length].encode(errors="surrogatepass")).hexdigest() == digest
        for length, digest in RESERVED_DATABASE_PREFIXES
    )


def _query_values(parsed: URL, key: str) -> tuple[str, ...]:
    value = parsed.query.get(key, ())
    return (value,) if isinstance(value, str) else tuple(value)


@cache
def _window_pattern(length: int) -> re.Pattern[bytes]:
    return re.compile(rb"(?=([a-z]{%d}))" % length)


def _reserved_window_in(text: str) -> str | None:
    """The first reserved window that the normal form of *text* holds, or None.

    The normal form is the text after up to three rounds of percent-decoding, in lower case,
    with the characters removed that a parser can skip inside a name: ASCII control characters,
    spaces, backslashes and quotes. A window is a run of ``length`` ASCII letters at any place of
    that text, and it is reserved when ``is_reserved_database_name`` accepts it. The scan hashes
    the window bytes at once, so a very long text stays fast. It reads no structure, so no parser
    difference can hide a name, and it also finds a name in a host, a user or a password.
    """
    for _ in range(3):
        if (decoded := unquote(text)) == text:
            break
        text = decoded
    letters = _SKIPPED_BY_PARSERS.sub("", text.lower()).encode("ascii", "replace")
    for length, digest in RESERVED_DATABASE_PREFIXES:
        target = bytes.fromhex(digest)
        windows = set(_window_pattern(length).findall(letters))
        if hit := next((w for w in windows if hashlib.sha256(w).digest() == target), None):
            return hit.decode()
    return None


def reachable_database_names(url: str) -> tuple[str, ...]:
    """The database names a PostgreSQL URL can reach, and none for any other dialect.

    A driver takes the database from the path, but a query key overrides it: ``database`` for
    asyncpg and ``dbname`` for libpq, each in lower case only. With no database the driver
    connects to the database named like the user, from the URL or from a ``user`` key. Every value
    counts, so a name cannot hide behind a repeated key or a driver choice.

    A ``dsn`` or ``conninfo`` value carries a whole connection string that a driver can parse in
    ways that differ from any reader here. So the text of the value, and the text of a query key
    that holds whitespace or an equal sign, get the blunt scan of ``_reserved_window_in``. It
    refuses more: a reserved name in the host, user or password of such a text is refused too.
    A hit adds the matched window to the names.
    """
    parsed = make_url(url)
    if not parsed.get_backend_name().startswith("postgresql"):
        return ()
    named = [
        name
        for name in (
            parsed.database,
            *(v for key in _DATABASE_QUERY_KEYS for v in _query_values(parsed, key)),
        )
        if name
    ]
    users = filter(None, (parsed.username, *_query_values(parsed, "user")))
    texts = [
        *(v for key in _CONNECTION_STRING_KEYS for v in _query_values(parsed, key)),
        *(
            f"{key}={value}"
            for key in parsed.query
            if _ODD_KEY.search(key)
            for value in _query_values(parsed, key)
        ),
    ]
    hits = filter(None, map(_reserved_window_in, texts))
    return (*(named or users), *hits)


def refuse_reserved_database(url: str) -> str:
    """Return *url*, or raise when it can reach a database that memory must never read or write.
    Additive only: a prefix match, so no later name with the same prefix slips through."""
    for database in reachable_database_names(url):
        if is_reserved_database_name(database):
            raise ValueError(
                f"refusing database {database!r}: this database name is reserved and off-limits"
            )
    return url


def derive_memory_database_url(gateway_url: str) -> str:
    """Memory's database for a gateway database URL: PostgreSQL gets ``<database>_memory`` on the
    same server and credentials; any other dialect (SQLite) keeps the gateway's own URL."""
    url = make_url(gateway_url)
    if not url.get_backend_name().startswith("postgresql"):
        return gateway_url
    refuse_reserved_database(gateway_url)
    if not url.database:
        return gateway_url
    return url.set(database=f"{url.database}{_MEMORY_DATABASE_SUFFIX}").render_as_string(
        hide_password=False
    )


def parse_service_auth_tokens(raw: str) -> dict[str, str]:
    """``name:token,name:token`` as a name -> token map; "" is no tokens. A malformed entry or a
    repeated name raises, naming only the setting: the message must never echo a token."""
    tokens: dict[str, str] = {}
    for entry in (part.strip() for part in raw.split(",")):
        if not entry:
            continue
        name, separator, token = entry.partition(":")
        if not (separator and name.strip() and token.strip()) or name.strip() in tokens:
            raise ValueError("memory_service_auth_tokens")
        tokens[name.strip()] = token.strip()
    return tokens


class MemorySettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="", extra="ignore", hide_input_in_errors=True)

    @field_validator("*", mode="before")
    @classmethod
    def empty_memory_setting_uses_default(cls, value: Any, info: ValidationInfo) -> Any:
        """A blank ``KEY=`` line in ``.env`` means "unset", never an empty value.

        Exact ``""`` only: whitespace still reaches the field's own validation and fails there.
        MEMORY_SUMMARIZER_MODEL="" is a deliberate sentinel (no candidate at all), so it is kept.
        A field whose own default is "" returns it directly: defaults are validated too, so
        raising for them would loop forever.
        """
        if (
            isinstance(value, str)
            and value == ""
            and info.field_name not in _EMPTY_IS_A_VALUE
            and cls.model_fields[str(info.field_name)].default != ""
        ):
            raise PydanticUseDefault()
        return value

    @model_validator(mode="before")
    @classmethod
    def blank_engine_choices_are_not_set(cls, data: Any) -> Any:
        """Drop a blank value of a setting that the local engine rules default, so
        ``model_fields_set`` names a choice only when a value was given. The rule settings are
        ``MEMORY_EMBEDDING_PROVIDER``, ``MEMORY_LOCAL_SELECTION``, ``MEMORY_INJECTION_MAX_CHARS``,
        ``MEMORY_MAX_PER_SESSION``, ``MEMORY_MCP_DEFAULT_K``, ``MEMORY_MCP_MAX_K``,
        ``MEMORY_FUSION_RRF_K``. The four opt-in settings ``MEMORY_SELECTION_KEEP_FLOOR``,
        ``MEMORY_INJECTION_MAX_ROW_CHARS``, ``MEMORY_INJECTION_ROW_EXCERPT`` and
        ``MEMORY_INJECTION_ROW_CAP_EXEMPT_ROWS`` also count a blank value as not set, because a host
        file may pass them blank. The local engine reads ``model_fields_set`` to tell a choice from
        a default."""
        if isinstance(data, dict):
            return {
                key: value
                for key, value in data.items()
                if not (key in _BLANK_IS_UNSET and value == "")
            }
        return data

    # Process-level inputs the host declares too: one env var feeds both classes, so neither
    # depends on the other.
    auth_enabled: bool = False
    port: int = 8081
    memtrunk_process_role: Literal[
        "all", "web", "proxy", "admin", "jobs", "memory-worker", "memory-service"
    ] = "all"
    memtrunk_config_dir: str | None = None
    database_url: str | None = None
    database_direct_url: str | None = None
    db_pool_recycle: int = 1800
    direct_db_pool_size: int = 3
    direct_db_max_overflow: int = 3
    direct_db_pool_timeout: int = 10

    # --- memory's own database --- ``MEMORY_DATABASE_URL`` / ``MEMORY_DATABASE_DIRECT_URL`` name
    # it. Unset on PostgreSQL, it is the application database's name plus ``_memory`` on the same
    # server (a database named ``app`` gets ``app_memory``);
    # unset on SQLite (tests, local use), memory shares the application's file.
    # The pool is smaller than the application's, with a hard Postgres statement_timeout
    # (``SET LOCAL`` per transaction) so a slow recall or worker query self-cancels instead of
    # pinning a connection; 0 disables the timeout.
    memory_database_url: str | None = None
    memory_database_direct_url: str | None = None
    memory_db_pool_size: int = 5
    memory_db_max_overflow: int = 5
    memory_db_pool_timeout: int = 10
    memory_db_statement_timeout_ms: int = 5000
    memory_db_pool_recycle: int = 1800
    embedder_health_sample_interval_sec: int = 60
    periodic_prune_max_batches_per_tick: Annotated[int, Field(gt=0)] = 20

    # Fail-open per-request recall deadline (ms); 0 = off. The default is 6000. When > 0 the
    # inline recall/injection await is bounded by asyncio.wait_for — past the
    # deadline recall is abandoned and the request proceeds with NO injection
    # (byte-identical to memory-off), incrementing the leak-free shed counter.
    memory_recall_deadline_ms: int = 6000

    @field_validator("memory_service_auth_tokens")
    @classmethod
    def validate_memory_service_auth_tokens(cls, value: SecretStr) -> SecretStr:
        parse_service_auth_tokens(value.get_secret_value())
        return value

    # --- memory-injection-event retention sweep (memory-injection-quality
    # instrument) — poll interval for the
    # background sweep that prunes memory_injection_event rows past
    # memoryInjectionEventRetentionDays; <= 0 disables the sweep, like
    # tool_event_sweep_interval_sec above. A DIFFERENT knob from the retention
    # window itself: this is how often the sweeper ticks, not how far back it
    # deletes.
    memory_injection_event_sweep_interval_sec: int = 3600
    # --- memory-injection outcome scorer (memory outcome-learning)
    # — poll interval for the background worker that scores
    # unscored memory_injection_event rows (rejection mode + per-memory attribution)
    # and folds the results into memory_label_stat; <= 0 disables the worker, like
    # memory_injection_event_sweep_interval_sec above. Env-only: no server-setting key,
    # no admin knob.
    memory_injection_signal_scan_interval_sec: int = 3600
    # --- memory-injection outcome scorer's own batch size ---
    # this worker used to read periodic_prune_batch_size, a knob documented for nine
    # unrelated single-row DELETE sweepers: a failing batch raised out of that fixed,
    # oversized batch's one shared commit, nothing committed, and the next tick's
    # select_unscored (ordered ts ASC, no offset) re-picked the identical head forever
    # -- a silent zero-progress wedge. Promoted to its own admin-tunable
    # memoryInjectionSignalBatchSize server setting, read fresh every tick so a
    # narrowed value takes effect with no redeploy; this env field is only its
    # inherited floor. Bounded [1, 5000] to match the resolver's own clamp.
    memory_injection_signal_batch_size: Annotated[int, Field(ge=1, le=5000)] = 500
    # --- memory: embedder + reranker config --- split
    # into two groups because they deploy independently: the sidecar image
    # only changes when embedder code/models/API change, so its knobs are
    # decoupled from how the gateway reaches it.

    # --- memory: embedder client ---
    # Provider seams: "remote" (embed/rerank POST to memory_embedder_url, the
    # memtrunk-embedder service or any stronger box running the embedder app),
    # "local" (embedding only: the same model as the service, run in this process
    # through the optional fastembed extra), "fake" (the test suite forces both to
    # this — deterministic in-process doubles, no network), or "none" (disabled).
    # The embedding provider defaults to "remote" and the reranker provider defaults
    # to "none". The shared bearer token authenticates both directions. Every
    # caller is fail-open (recall degrades to lexical/concept; enrichment stores a
    # null embedding and the re-embed sweep heals it once the embedder returns).
    memory_embedding_provider: EmbeddingProvider = "remote"

    @field_validator("memory_embedding_provider", mode="before")
    @classmethod
    def _known_embedding_provider(cls, value: Any) -> Any:
        # Name the variable and show the value: a hook prints only the exception type, and
        # the default Literal message names neither. The value is not a secret. A blank value
        # passes: the wildcard validator above turns it into the default.
        if value != "" and value not in get_args(EmbeddingProvider):
            raise ValueError(
                f"MEMORY_EMBEDDING_PROVIDER must be one of {', '.join(get_args(EmbeddingProvider))}"
                f", got {value!r}"
            )
        return value

    memory_reranker_provider: str = "none"
    # Model cache of the "local" provider: one per user, never relative to the working directory.
    # The provider expands "~" when it builds the embedder, not here: with no home directory it
    # logs one error and recall stays lexical, and these settings still load.
    memory_local_embedder_cache_dir: str = "~/.memtrunk/models"

    @field_validator("memory_local_embedder_cache_dir")
    @classmethod
    def _absolute_cache_dir(cls, value: str) -> str:
        if not (value.startswith("~") or Path(value).is_absolute()):
            raise ValueError(
                "MEMORY_LOCAL_EMBEDDER_CACHE_DIR must be an absolute path or start with ~, "
                f"got {value!r}"
            )
        return value

    # Opt-in vector cache of the "local" provider: one SQLite file. Empty means off. It keeps vectors
    # that derive from text and the user purge does not delete them, so serving leaves it off.
    memory_embedding_cache_path: str = ""

    @field_validator("memory_embedding_cache_path")
    @classmethod
    def _absolute_embedding_cache_path(cls, value: str) -> str:
        if value and not (value.startswith("~") or Path(value).is_absolute()):
            raise ValueError(
                "MEMORY_EMBEDDING_CACHE_PATH must be empty, an absolute path or start with ~, "
                f"got {value!r}"
            )
        return value

    # Thread cap of the "local" provider's ONNX Runtime pool. 0 leaves it uncapped (all cores).
    memory_local_embedder_threads: Annotated[int, Field(ge=0)] = 2
    # Local recall selection: "on" scores the recalled rows in this process, and only when a
    # verified artifact is installed. The HTTP service keeps "off". The local engine turns it on
    # when no value was given, the local embedder is in use, its model files are cached, numpy
    # imports and the artifact is present, the way it picks the embedding provider.
    memory_local_selection: LocalSelectionMode = "off"
    # The floor of the local gate. A gate that keeps one row or more, but fewer rows than the floor,
    # gets the rows that it dropped, in recall order, up to the floor. 0 adds no row. A gate that
    # keeps no row stays empty. Opt-in, off by default everywhere: the gate decides the context size,
    # and rows below its threshold are not the behavior of the product. It suits chat-history
    # memories and benchmarks, not coding sessions. Only the public local selection reads it, so an
    # add-on selector that holds the selection seat makes it inert. Env only.
    memory_selection_keep_floor: Annotated[int, Field(ge=0)] = 0
    # Minutes of idle time after which the warm local service of the hook commands exits. A work
    # request restarts the timer. 0 turns the service off. Only the local hook commands read this
    # value, and the HTTP service never starts the warm service. A float, so a test can use seconds.
    memory_local_service_idle_minutes: Annotated[float, Field(ge=0)] = 30.0

    @field_validator("memory_local_selection", mode="before")
    @classmethod
    def _known_local_selection(cls, value: Any) -> Any:
        if value != "" and value not in get_args(LocalSelectionMode):
            raise ValueError(
                f"MEMORY_LOCAL_SELECTION must be one of {', '.join(get_args(LocalSelectionMode))}"
                f", got {value!r}"
            )
        return value

    # Env-only seam; none preserves recall and fingerprint identity.
    memory_candidate_scorer_provider: Literal["none", "fake"] = "none"
    memory_embedder_url: str = ""
    memory_embedder_auth_token: str = ""
    # --- N-endpoint priority failover --- optional 2nd/3rd embedder
    # endpoints, tried in priority order after the primary above whenever a call to
    # a higher-priority endpoint is classified "unavailable" (the transport/
    # gateway-class-status/malformed-response bucket) — never on "rejected" (the
    # payload itself was refused; a different endpoint can't change that). An unset
    # slot is skipped entirely, preserving order (memory/clients/embedder_client.py:
    # effective_embedder_endpoints()). Superseded outright by the admin
    # memoryEmbedderEndpoints JSON array when that is non-empty — these are the
    # ops/env-only path, with no admin-settings equivalent of their own.
    memory_embedder_url_2: str | None = None
    memory_embedder_auth_token_2: str | None = None
    memory_embedder_url_3: str | None = None
    memory_embedder_auth_token_3: str | None = None
    memory_embedder_timeout_sec: float = 30.0
    # Timeouts of the shared egress client (shared/platform/http.py), read once when it is first
    # built: a change needs a restart.
    memory_http_connect_timeout_sec: Annotated[float, Field(gt=0)] = 10.0
    memory_http_read_timeout_sec: Annotated[float, Field(gt=0)] = 300.0
    memory_http_write_timeout_sec: Annotated[float, Field(gt=0)] = 30.0
    memory_service_auth_token: str = ""
    memory_service_port: int = Field(default=8084, ge=1, le=65535)
    # The standalone service's own half: ``memory_role`` picks whether a process serves the API,
    # runs the background workers, or both; ``memory_service_auth_tokens`` adds named bearer
    # credentials beside ``memory_service_auth_token`` (``name:token,name:token``) so a caller's
    # token can be rotated by adding the new one before dropping the old.
    memory_role: MemoryRole = "all"
    memory_service_auth_tokens: SecretStr = SecretStr("")
    # --- weighted concurrent embedder routing --- EMA smoothing factor
    # (alpha) embedder_weights.py blends observed real call latency with, for any
    # endpoint carrying no admin-pinned weight of its own. Lower = smoother/slower
    # to adapt (more history retained); higher = more reactive to the most recent
    # call. Admin-tunable via the memoryEmbedderAdaptiveWeightSmoothing knob; this
    # is only the env-level default.
    memory_embedder_adaptive_weight_smoothing: float = 0.2
    # rerank_top_n=10, NOT the candidate-pool size: the LongMemEval-S decision
    # matrix showed reranking only the top-10 fused
    # candidates is the accuracy/latency sweet spot on a small CPU host — recall@5
    # stays 1.000 and NDCG@10 loses ~0.02 vs reranking all 50, while the cross-
    # encoder cost (the hot-path bottleneck) drops ~5x (p50 ~19s -> ~3.5s).
    # Reranking depth is what makes live injection viable at all; 50 was
    # impractically slow. Raise only if a future faster reranker changes the math.
    # A FLOOR, not a cap: the reranker sees
    # max(memory_rerank_top_n, memory_recall_k) rows, so lowering this alone can no
    # longer shrink the pool below memory_recall_k (150) — lower MEMORY_RECALL_K with
    # it to actually cut rerank pairs. Raising it above memory_recall_k still deepens
    # the pool as it always did.
    memory_rerank_top_n: int = 10
    # Cap on the DOCUMENT text length (chars) fed to the cross-encoder per rerank
    # pair (attention cost is quadratic in sequence length and a memory snippet's
    # lead carries most of its relevance signal). Measured at 1000 chars (~250
    # tokens): on full-500 with jina-tiny + the graph stream the cap
    # costs nothing (NDCG@10 0.927 capped vs 0.921 uncapped-graphless) and cuts
    # p50 ~1.4x. The shipped default is 250, and the reranker is off by default. 0 = no cap.
    memory_rerank_max_chars: int = 250
    # Role-scoped SCORING-only cap for role='summary' (digest) rows, layered on
    # top of the all-rows cap above. Summary rows are a small share of a rerank
    # pool by row count but most of its total rerank char volume (a digest runs far
    # longer than a fact) -- cross-encoder cost is ~linear in
    # tokens/pair, so capping only the summary side cuts most of the rerank volume
    # while leaving non-summary rows untouched. Digests stay fully retrievable
    # and fully INJECTED either way; only what the cross-encoder scores them on
    # changes. Precedence in rerank.py's _doc_text, for role='summary' rows only:
    # chunk_text_by_id override (if any) -> memory_rerank_summary_first_sentence
    # (if on) -> this cap (if > 0) -> memory_rerank_max_chars above. 0 = off (the
    # shipped default -- byte-identical to pre-existing behavior).
    memory_rerank_summary_max_chars: Annotated[int, Field(ge=0)] = 0
    # Paired with the cap above: when True, a role='summary' row is scored on its
    # first sentence only -- cheaper still than a char cap when the digest's lead
    # sentence already carries the salient claim. Applied BEFORE
    # memory_rerank_summary_max_chars in the precedence above. Default off:
    # byte-identical to pre-existing behavior.
    memory_rerank_summary_first_sentence: bool = False
    # --- dedicated recall/rerank/embed thread pool ---
    # Python's default ThreadPoolExecutor (used implicitly by bare asyncio.to_thread)
    # is min(32, cpu_count + 4) -- 6 threads on a 2-vCPU host -- shared
    # indiscriminately with the host's password hashing and request-body decompression.
    # A stalled embedder call (bounded by memory_embedder_timeout_sec above, up to 30s) can
    # occupy every one of those 6 threads, starving login and proxying, not just
    # recall/enrichment. This pool is dedicated to embed/rerank hops only (recall.py's
    # dense-leg embed + rerank, and embedder_client.py's background-capture
    # embed_documents), so a stuck embedder can
    # only ever starve itself. Sized 4: small enough not to compete for the 2 vCPUs the
    # gateway process shares with the embedder sidecar CONTAINER (a separate process on
    # the same box), generous enough that a handful of concurrent recalls/enrichment
    # ticks don't queue behind each other on a single thread.
    memory_recall_executor_workers: Annotated[int, Field(gt=0)] = 4
    # The embedding MODEL + DIM are no longer gateway Settings. The model
    # identity is sourced from the embedder at runtime (memory/clients/embedder_client.py:
    # current_embedder_model — the /embed response + cached /healthz probe); the dim
    # is the single shared/platform/vector_type.py:VECTOR_DIM schema constant. A boot-time
    # validator asserts the live embedder's reported dim == VECTOR_DIM.

    # Background worker poll interval; <= 0 disables the worker entirely, like
    # tool_event_sweep_interval_sec above.
    memory_enrichment_interval_sec: int = 10
    # Unenriched session_content rows pulled per tick (kept under
    # memory_enrichment_batch_hard_cap below).
    memory_enrichment_batch_size: int = 16
    # OOM backstop on the AIMD batch: the worst-case embed tensor width is
    # this cap x the embedder's max sequence length. Clamps memory_enrichment_batch_size
    # and any admin override down at runtime; enrichment.py's _BATCH_HARD_CAP_MAX (64)
    # is the absolute ceiling neither this default nor a UI value may exceed.
    memory_enrichment_batch_hard_cap: int = 24
    # Duty-cycle throttle: pause this long between per-row embeds inside a batch
    # so the enrichment worker can't monopolize a small host's only core while a
    # backlog drains. 0 = off (right for >=2 vCPU); 150 is the recommended start
    # for a 1-vCPU deploy (caps enrichment at ~6-7 rows/s and leaves the proxy
    # responsive).
    memory_enrichment_throttle_ms: int = 0
    # Retention sweep (delete_old) runs every Nth enrichment tick rather than every
    # tick — deletes are far cheaper to batch than to run every 10s.
    memory_sweep_every_n_ticks: int = 360
    # Chunk backfill (_backfill_chunks) runs every Nth enrichment tick rather than
    # every tick — its fetch_chunk_stale selection is a full-corpus scan just like
    # the retention sweep's, and paying it on EVERY tick trips the DB statement
    # timeout on a small box. 6 ticks is ~1 min at the 10s default interval and ~6 min
    # on a box tuned to a 60s one; raise it alongside any interval cut, exactly as
    # memory_sweep_every_n_ticks needs.
    memory_chunk_backfill_every_n_ticks: int = 6
    # Quarantine backoff for a row the embedder REFUSES: without it the
    # re-embed sweep re-selects the same unembeddable row every tick forever. Doubles
    # per attempt from the base and is capped, so a permanently-bad row costs one
    # attempt a day instead of one a minute, and a transient refusal still retries soon.
    memory_embed_failure_backoff_base_sec: float = 300.0
    memory_embed_failure_backoff_max_sec: float = 86400.0
    # Priority lane — the share of each enrichment batch reserved for rows from
    # sessions that captured a turn within memory_enrichment_live_window_sec, and the
    # window itself. The reservation is one-way: the lane may never exceed its share (so
    # backfill can't starve), while slack it doesn't use raises the backlog leg's limit in
    # the same tick. 0 turns the lane off and restores pure-FIFO draining. The window's
    # floor is the recorder's flush debounce (a shorter window can't see a committed turn)
    # and its ceiling keeps the liveness query inside its verified index-served region.
    memory_enrichment_live_share_pct: int = 50
    memory_enrichment_live_window_sec: int = 300
    # Size trigger — unconsolidated chars that make a LIVE session eligible for
    # consolidation without waiting out memory_consolidation_idle_sec. The companion turn
    # threshold is DERIVED from digestChunkTurns rather than configured here, so a window is
    # always exactly one summarizer call. This char leg is a pathology guard for a few
    # outsized turns, sized well above an ordinary full 60-turn window;
    # 0 turns the whole size trigger off and restores idle-only draining.
    memory_consolidation_window_chars: int = 100_000
    # Consecutive re-embed ticks that select rows but write none before the sweep WARNs.
    # A fail-open sweep returns 0 both when the corpus is converged and when it is stuck,
    # so without this a permanent stall is silent. 10 ticks ~ 100 s at the default
    # interval — long enough to ride out an embedder restart.
    memory_reembed_stall_warn_ticks: int = 10
    # --- memory: hybrid recall() --- candidate pool
    # size fed into RRF from EACH of lexical/dense/concept_search; the fused
    # ranking's rerank-stage top-N (taken before cross-encoder rerank + time-aware
    # rescoring); the final top-k returned to the caller; and the recency-prior
    # weight blended into the final score for non-temporal-reasoning questions.
    memory_recall_candidates: int = 150
    memory_recall_k: int = 150
    memory_recency_weight: float = 0.1
    # Which FORM computes that recency term, not how strongly it is weighted. 0.0 (the
    # default) keeps the relative min-max form: ages normalized across the returned set, so
    # its freshest row always scores a full 1.0 however old the whole set is. A positive
    # half-life switches to absolute exp(-ln2*dt/t_half) decay from each row's own age,
    # which can score an entire stale set uniformly low. The two forms put the term on
    # different scales, so memory_recency_weight's calibration does not survive the switch.
    memory_recency_half_life_hours: float = 0.0
    # Auto-recall suppression (memory/shared/recall_suppression.py): neutral labels one
    # reader must accumulate on a memory, with zero attributions, before recall stops
    # surfacing it to them. 0 = off, and off means no label query runs at all.
    memory_recall_suppress_min_neutral: int = 0
    # Over-fetch multiplier on the fused-id slice handed to fetch_memories. The
    # rerank pool wants max(memory_rerank_top_n, memory_recall_k) SURVIVING rows,
    # but fetch_memories re-filters those ids on ownership/isLatest/tier/project, so
    # fetching exactly that many silently under-fills the pool — every dropped id is
    # a rerank slot that goes unused instead of being backfilled from deeper in the
    # fused list.
    # 3 buys headroom for that attrition; the slice is additionally capped at the
    # fused list's own length (bounded by 3 streams x memory_recall_candidates), and
    # it stays ONE indexed `id IN (...)` SELECT either way — the temporal
    # branch has always fetched memory_temporal_pool=50 ids through that same call.
    # The multiplier applies to max(memory_rerank_top_n, memory_recall_k) ONLY, and
    # the fetch is max()'d with the branch's pool: the temporal branch keeps its own
    # 50 rather than 3x it, so this knob cannot retune how often the
    # memory_temporal_min_results fallback fires. 1 = no over-fetch (the pre-fix fetch
    # depth on the plain branch). Observability:
    # recall_metrics_snapshot()["recallPool"] reports the realised drop/backfill.
    memory_recall_overfetch: Annotated[int, Field(ge=1)] = 3
    # Cap on rows KEPT per sessionId in recall()'s final result (best-ranked rows
    # kept, relative order preserved) — applied as the last step before the top-k
    # slice, so one chatty session can't crowd out the top-k and starve
    # multi-session-coverage questions of distinct sessions. 0 disables the cap
    # (unlimited per session). Matches agentmemory's own "max 3 per session"
    # diversity rule.
    memory_max_per_session: int = 3
    # Rows the memory_recall tool returns when the caller sends no k. The HTTP service keeps
    # 10. The local engine (hooks and `memtrunk mcp`) raises it to 150 by rule, see
    # hooks_cli.use_local_engine_recall_defaults, and MEMORY_MCP_DEFAULT_K=10 restores 10.
    # A value above memory_mcp_max_k is lowered to that maximum at the call. The limit 200 matches
    # the ceiling that effective_recall_k() applies to k. The field memory_recall_k has no bound of
    # its own. A k above the number of rows that recall can produce has no
    # effect. Without the gate, that number is MEMORY_RECALL_K rows from a per-leg pool of
    # MEMORY_RECALL_CANDIDATES (default 150, upper bound 500). With the gate, the pool is 150 rows
    # and these two settings do not change it. The delivered rows also stop at the character
    # budget MEMORY_INJECTION_MAX_CHARS.
    memory_mcp_default_k: Annotated[int, Field(ge=1, le=200)] = 10
    # Largest k that the memory_recall tool accepts and that the tool schema advertises. The HTTP
    # service keeps 50. The local engine raises it to 150 by rule. The same notes as for
    # memory_mcp_default_k apply: this maximum does not add rows that the pool does not hold.
    memory_mcp_max_k: Annotated[int, Field(ge=1, le=200)] = 50
    # 0 = off; 0<λ≤1 enables MMR re-selection at the final-k cut; env
    # `MEMORY_MMR_LAMBDA`. Trades relevance for diversity among near-duplicate
    # rows (greedy re-selection, see memory/retrieval/mmr.py). Ships inert -- default OFF
    # pending its own A/B measurement.
    memory_mmr_lambda: float = 0.0
    # --- multi-hop set coverage --- both levers below ship OFF pending a
    # pre-registered A/B on LoCoMo multi-hop `recall_all@5` (baseline 0.089 measured on
    # this corpus; flip on only at >= +5.0pp with McNemar p < 0.05 and no more than
    # -1.0pp on overall `recall_any@5`). They cannot be justified on ANSWER accuracy at
    # all: multi-hop is 282/1,540 LoCoMo questions and is answered correctly only ~0.416
    # of the time even when its evidence IS retrieved (single-hop: 0.929), so perfecting
    # multi-hop retrieval outright moves at most +0.75pp end-to-end — under the judge's
    # measured 0.85% noise floor. Retrieval metrics are the only honest gate here.
    #
    # 0 = off; 0 < beta <= 1 enables set-level complementarity re-selection at the
    # final-k cut (memory/retrieval/complementarity.py) — greedy coverage selection where a
    # candidate's marginal value is its rank relevance discounted multiplicatively by
    # its greatest similarity to what is already selected. TAKES PRECEDENCE over
    # memory_mmr_lambda when both are set: they occupy the same hook, and composing two
    # re-orderings would measure neither. Unlike MMR it reorders even when the pool fits
    # inside k (which at that hook it always does — that guard is why MMR measured
    # byte-identical at every lambda), so this knob is live where MMR was inert.
    # Calibration: rank i is worth 1/(1+i), so the rank-1 row falls below rank 2 exactly
    # when beta x cosine > 1/3 — beta 0.5 needs cosine > 0.67 to reorder the head,
    # 0.9 needs > 0.37. A pool of mutually dissimilar rows is untouched at any beta.
    memory_complementarity_beta: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0
    # Per-session cap used INSTEAD of memory_max_per_session for queries
    # query_construction.is_multi_hop_shaped flags (set-valued asks — "which countries
    # has James visited?" — P=0.935/R=0.255 on LoCoMo's 1,540; it over-fires on ordinary
    # list-shaped CODING turns, and this cap is the entire blast radius of that).
    # 0 = off (every query keeps memory_max_per_session, the shipped default). Any value
    # >= memory_recall_k is effectively "unlimited", since the pool reaching the cap is
    # at most max(memory_rerank_top_n, memory_recall_k) rows. Both directions are
    # deliberately expressible: RAISING it stops the cap deleting a gold turn that ranks
    # 4th within its own session, LOWERING it forces more distinct sessions into the
    # top-k — multi-hop evidence usually spans episodes, so which way helps is the
    # measurement, not an assumption. What raising it is NOT for: co-gold deletion.
    # Measured on LoCoMo, only 2 of 282 multi-hop questions (0.7%) have more than 3 gold
    # evidence turns in one session, so the cap can essentially only be dropping gold
    # that same-session NON-gold rows out-rank. An explicit max_per_session= argument to
    # recall() still wins over this.
    memory_multihop_max_per_session: Annotated[int, Field(ge=0)] = 0
    # --- recall-query construction (memory/retrieval/query_construction.py) --- cap in CHARS
    # on the query handed to recall, applied AFTER the harness-noise strip and
    # keeping the TAIL. 2000 chars is roughly the 512-token window all-MiniLM-L6-v2's
    # tokenizer_config declares, which is exactly where the query embed already
    # truncates -- silently, and tail-dropping, so without a cap an uncapped noisy
    # PREFIX decides what gets encoded. Capping to about the same size from the other
    # end hands the encoder the END of the turn, where the question is. The cap also
    # bounds the two consumers that never had one: the lexical tsquery/FTS5
    # predicate and the cross-encoder's QUERY side (memory_rerank_max_chars caps only
    # the document side).
    # 0 disables the cap (strip-only). Sizing caveat: 2000 assumes PROSE (~4-4.5 chars
    # per token). Coding agents send coding turns, and path/code-dense text runs
    # ~2.5-3 chars per token, so 2000 chars can still exceed 512 tokens and let the
    # embedder tail-drop part of the kept window. An operator seeing that moves this
    # DOWN (~1400 is the code-dense equivalent), not up.
    memory_query_max_chars: Annotated[int, Field(ge=0)] = 2000
    # --- dense-leg HNSW scan tuning --- pgvector applies an HNSW index scan
    # FIRST and the row filters (here `"userId"`) AFTER, so a per-tenant dense query
    # silently returns far fewer than its LIMIT, most of all for a tenant that holds a
    # small share of the rows. A higher ef_search alone is NOT enough for such a tenant,
    # and a very high one costs a large tenant latency for nothing. Both values
    # are f-string-interpolated into a `SET LOCAL` (Postgres SET rejects bind
    # parameters), so both are constrained here and re-checked at the interpolation
    # site: the int by Field(ge=1, le=1000), the mode by this Literal plus the
    # HNSW_ITERATIVE_SCAN_MODES whitelist in memory/repositories/session_memory.py.
    # 1..1000 is pgvector's own accepted range for hnsw.ef_search: an out-of-range
    # value is rejected by Postgres inside the savepoint on EVERY recall, leaving the
    # scan silently untuned behind one warn per recall — so it fails fast at boot.
    memory_hnsw_ef_search: Annotated[int, Field(ge=1, le=1000)] = 100
    # `relaxed_order` rather than `strict_order` because the dense leg's output is
    # re-ranked downstream anyway (RRF fusion + cross-encoder), so exact distance
    # ordering inside the scan buys nothing. `off` (pgvector's own default) disables
    # the second GUC entirely — ef_search still applies — and is the kill switch;
    # it is also what a pgvector < 0.8.0 server gets regardless, since the GUC does
    # not exist there (capability-probed, never assumed).
    memory_hnsw_iterative_scan: Literal["off", "relaxed_order", "strict_order"] = "relaxed_order"
    # The order in which the local gate hands its kept rows to the block packer. `density` puts
    # the rows with the most gate probability per charged character first, so the packer fits
    # more evidence into the budget, and the block lists the rows in that order. `score` keeps
    # the gate order, best probability first, and the block lists the rows by time.
    memory_packer_mode: Literal["score", "density"] = "density"
    # --- memory: <recalled_memory> injection
    # --- max characters of recalled content packed into the injected
    # block body (bounds the added request size). The block is part of the request
    # sent upstream, so its tokens are metered to the user by construction — only
    # the CONTENT is withheld from logs, never the token count.
    # A single deliberate cap, applied UNIFORMLY to every row class,
    # independent of row count or any row attribute (a former class-gated rule,
    # then briefly a row-count-gated one, both replaced). It
    # bounds what the per-row packing loop MAY spend, not what it always
    # spends: a small evidence set already renders in full well under this
    # value, so raising it costs nothing when there's little to recall and
    # only "spends more" when there's genuinely more evidence to render.
    # 8000 is the SHIPPED value and is UNCHANGED by the policy fix that
    # removed the class/row-count gate (no behavior change
    # at this default). At memory_recall_k=15 this cap never bound (typical rendered
    # usage ~3,500 chars). The default memory_recall_k is now 150, and that usage was
    # not measured again. Raising
    # this value is a PRECONDITION of enabling memory consolidation (the
    # memoryConsolidationEnabled server setting): validated consolidation
    # arms were budget-bound on most questions at 8000, and a controlled probe
    # gained accuracy moving 8000->24000 under consolidation.
    memory_injection_max_chars: int = 8000
    # Character cap for each captured conversation turn of the block. A digest, a fact or a
    # document row keeps the shipped ceiling. 0 keeps the shipped rule: a row ends at a quarter of
    # memory_injection_max_chars. A value above 0 lowers that ceiling, so more rows fit in the same
    # budget. It never raises the ceiling. Opt-in, off by default everywhere. It acts in the block
    # packer, for every selection provider. It was designed as one bundle with the keep floor, the
    # excerpt and the exempt rows, so turn them on together. Env only.
    memory_injection_max_row_chars: Annotated[int, Field(ge=0)] = 0
    # With True, a turn that the per-row ceiling cuts keeps the part around the words of the query,
    # not its head. False keeps the head cut. Opt-in, off by default everywhere. Env only.
    memory_injection_row_excerpt: bool = False
    # The first N captured turns of the packing order use the shipped ceiling of a quarter of the
    # budget, not the row cap. 0 exempts no turn. Opt-in, off by default everywhere. It has an
    # effect only with the row cap above 0. Env only.
    memory_injection_row_cap_exempt_rows: Annotated[int, Field(ge=0)] = 0
    memory_agent_reported_enabled: bool = True
    # Live-session awareness: a session sees a short status line for its OWN other live
    # sessions (same userId only — never cross-user) — short session id, workspace/branch,
    # last-activity age, and a structural tool/category focus, never prompt text or raw
    # content. Default OFF. Admin-tunable via the memoryLiveSessionsEnabled server setting;
    # this env field is only its "off unless an admin opts in" floor.
    memory_live_sessions_enabled: bool = False
    # --- memory: bounded evidence-loop ("loop reading")
    # at the answer stage --- deploy-time floor for memory/injection/loop_reading.py: the
    # admin-tunable memoryLoopReadingEnabled server setting can only raise this
    # further (OR'd together), never override an env-level True back to False.
    # Loop reading is OFF by default. Measured with it ON: LongMemEval-S full-470
    # 0.713 -> 0.800, +8.7; LoCoMo full-1,540 +5.1; no category regressed. An operator
    # turns it on through the server setting. This field is one-way: a True floor would
    # make the admin toggle unable to switch loop reading back off. Set
    # MEMORY_LOOP_READING_ENABLED=true only to pin it on for a deployment.
    memory_loop_reading_enabled: bool = False
    # Geometry of the <memory_search> hop sentinel, live-tunable through the
    # resolver (memoryLoopSentinelWindowChars / -Ms). Chars = how far into a reply the
    # opening tag may begin before the reply counts as prose rather than a hop request;
    # Ms = the wall-clock companion consumed by the streaming sniff, so the added
    # first-text delay stays bounded regardless of the model's generation rate. 200
    # comfortably covers the measured preamble shape ("Let me check that. ").
    memory_loop_sentinel_window_chars: int = 200
    memory_loop_sentinel_window_ms: int = 1500
    # --- per-session memory ledger (cache-resident re-injection): a small set of
    # recently recalled/injected facts re-injected on later turns without a fresh
    # retrieval, live-tunable through the same resolver pattern. Default ON.
    # Max entries / idle minutes bound the ledger's per-session footprint and lifetime.
    memory_ledger_enabled: bool = True
    memory_ledger_max_entries: int = 8
    memory_ledger_idle_minutes: int = 240
    # --- memory: tiered consolidation
    # (working -> episodic -> semantic -> procedural) --- background worker poll
    # interval; <= 0 disables the worker entirely (mirrors the enrichment worker).
    # The runtime gate is the memoryConsolidationEnabled server setting (default ON).
    memory_consolidation_interval_sec: int = 500
    # A session whose newest working turn is older than this is considered closed —
    # its turns are promoted working->episodic and digested into one summary row.
    memory_consolidation_idle_sec: int = 1800
    # Cosine at or above which a match is a verbatim restatement: the new text adds
    # nothing, so it is folded into the match and never stored — the one cheap fold that
    # needs no LLM. Everything from memory_dedup_candidate_floor up to this ceiling goes
    # to the adjudicator instead.
    # Over the shipped MiniLM-class embedder, entity-substitution updates score well
    # below this ceiling. The exact-casefold-text leg of the verbatim fold, once bypassed
    # whenever the indexed cosine leg matched first, is now closed in consolidation.py.
    # >=0.995 means "verbatim AND embedded in the same batch": byte-identical fact-length
    # text re-embeds across a wide cosine range because the embedder is not
    # batch-reproducible, so any retune needs a fresh measurement.
    memory_semantic_duplicate_ceiling: Annotated[float, Field(ge=0.0, le=1.0)] = 0.995
    # --- LLM-based semantic-fact dedup (adjudicator) ---
    # Cosine floor at which a candidate is RETRIEVED for the adjudicator. Retrieval only:
    # the floor never decides anything itself — it widens the candidate net past the cosine
    # bands so the LLM can catch a duplicate the bands would have inserted as distinct.
    memory_dedup_candidate_floor: Annotated[float, Field(gt=0.0, le=1.0)] = 0.78
    # Master switch for the LLM adjudicator step. Off (or unresolvable) means the pipeline
    # inserts every candidate claim and retires nothing.
    memory_dedup_adjudicator_enabled: bool = True
    # Confidence below which a non-DISTINCT verdict is downgraded to DISTINCT (store the
    # claim, retire nothing). DISTINCT itself is free of the bar; every other verdict
    # discards or retires durable knowledge.
    memory_dedup_adjudicator_confidence_bar: Annotated[float, Field(gt=0.0, le=1.0)] = 0.90
    # Max candidate facts sent to the adjudicator per new fact (bounds per-call spend).
    memory_dedup_candidates_per_fact: Annotated[int, Field(ge=1, le=25)] = 5
    # "Known facts" context shown to the adjudicator so it can compare a new fact
    # against what's already stored. Master switch.
    memory_known_facts_enabled: bool = True
    # Max known facts injected into the adjudicator context.
    memory_known_facts_k: Annotated[int, Field(ge=0, le=100)] = 20
    # Char budget for the known-facts context block.
    memory_known_facts_max_chars: Annotated[int, Field(ge=0, le=40_000)] = 4000
    # Reject a distilled fact below a quality bar before it ever reaches dedup.
    memory_fact_quality_gate_enabled: bool = True
    memory_contamination_shadow_enabled: bool = False
    # Outcome instrument v2 WRITER gate. OFF: injection events record exactly what
    # they always did. ON: events with rendered rows additionally record renderedChars and
    # scorerVersion=2 and are scored by the v2 path. Enable only after the migration has run
    # and every scoring worker understands v2 -- an older worker would stamp a v2 event under
    # the v1 rules before a v2 worker ever saw it. Env-only: no admin knob.
    memory_outcome_v2_enabled: bool = False
    # Invite the digest to emit type="pitfall" facts -- an approach observed to have been
    # tried and failed. Default ON, and it acts only when consolidation is enabled. A session
    # is digested once, so the acceptance gate is a paired offline replay of the same
    # sessions both ways, which needs OFF to stay reachable as its control.
    memory_digest_pitfall_enabled: bool = True
    # Background sweep that re-scans already-stored facts for cross-session duplicates
    # the per-ingest adjudicator never compared. Default ON -- spends LLM calls.
    memory_dedup_sweep_enabled: bool = True
    # Max clusters adjudicated per sweep invocation (bounds per-call LLM spend).
    memory_dedup_sweep_max_clusters_per_call: Annotated[int, Field(ge=1, le=200)] = 25
    # Daily USD spend cap for the sweep's LLM calls; 0 disables sweep spend outright
    # without disabling the sweep's non-LLM structural work.
    memory_dedup_sweep_daily_spend_cap_usd: Annotated[float, Field(ge=0.0)] = 1.00
    # Summarizer provider seam (mirrors the embedder/reranker seams): "api" (an LLM through
    # the configured endpoint, see memory_summarizer_api_key below) | "extractive" (explicit:
    # deterministic salience-ranked sentence extraction, zero deps, zero spend, no facts or
    # procedures) | "fake" (deterministic test double, no I/O). UNSET (default): "api" when an
    # instance endpoint key is configured, otherwise extractive marked DEGRADED -- never a
    # silent default. "claude" (the removed OAuth-pool summarizer) refuses to load.
    memory_summarizer_provider: str = ""

    @field_validator("memory_summarizer_provider")
    @classmethod
    def _claude_summarizer_is_removed(cls, value: str) -> str:
        if value.strip().lower() == "claude":
            raise ValueError(
                "MEMORY_SUMMARIZER_PROVIDER=claude was removed; use 'api' with MEMORY_SUMMARIZER_API_KEY"
            )
        return value

    # Default model for every summarizer call that carries no model of its own:
    # ApiSummarizer's env-default singleton and the adjudicator. A per-user config row's
    # own `model` overrides it. Haiku-class by default: summarization is a compression
    # task, not a reasoning one.
    memory_summarizer_model: str = "claude-haiku-4-5"
    # Char budget for one episodic digest's content.
    memory_summary_max_chars: int = 1200
    # Rendered-transcript characters one digest LLM call may carry. Replaces the
    # per-turn 4,000-char truncation that was the real ceiling on digest quality; 240,000
    # is exactly the former worst case (digestChunkTurns 60 x 4,000), so the per-call cost
    # is held flat while every turn now reaches the model whole. Resolved at the read site
    # (memory/ingestion/summarizer.effective_digest_chunk_chars).
    memory_digest_chunk_chars: int = 240_000
    # The SYNTHESIS tier: one extra LLM pass, at the idle reconciliation point,
    # over a session's WINDOW DIGESTS (never its raw turns), producing one coherent
    # roll-up that supersedes them. Default ON, and it acts only when consolidation is
    # enabled. It is a second call per idle session on a
    # separately configurable (and deliberately better) model, which is an operator's spend
    # decision. Resolved at the read site (memory/ingestion/consolidation.synthesis_enabled).
    memory_synthesis_enabled: bool = True
    # --- memory: doc-harvest capture --- per-user/per-project
    # knowledge-tier docs harvested straight out of proxied Claude Code conversation
    # payloads (Read/Write/Edit tool blocks) — supersedes the filesystem
    # scan for context-derived docs. An oversized doc is SKIPPED entirely rather
    # than truncated: hashing a truncated body would make the stored hash diverge
    # from the real file the moment an untruncated tail changes, silently wedging
    # change detection.
    memory_doc_capture_max_doc_bytes: int = 262144
    # Max distinct docs harvested per request (first N in tool-block order) — bounds
    # worst-case per-request harvest work regardless of how many files one turn touches.
    memory_doc_capture_max_docs_per_request: int = 8
    # Max chars per knowledge chunk — docs are split on markdown headings first, then
    # hard-split to stay under this (keeps chunks rerankable + injectable).
    memory_knowledge_chunk_chars: int = 1600
    # --- per-turn embedding chunking --- splits one long session_memory
    # row's content into overlapping session_memory_chunk rows so each sub-turn
    # slice gets its own dense embedding. Deploy-time floor: True short-circuits
    # on regardless of the memoryChunkingEnabled admin toggle (mirrors
    # memory_loop_reading_enabled). Default OFF — byte-identical to no chunking.
    memory_chunk_enabled: bool = False
    # Target chars per chunk (memory/shared/chunking.py::split_into_chunks).
    memory_chunk_target_chars: int = 900
    # Overlap chars carried into the next chunk, protecting boundary facts.
    memory_chunk_overlap_chars: int = 120
    # Only session_memory rows with content longer than this are chunked at all
    # — short rows already fit in one embedding, chunking them would just
    # duplicate the parent vector.
    memory_chunk_min_content_chars: int = 900
    # Captured turns shorter than this are never promoted
    # into a memory. 20 mirrors memory/observability/injection_signals._MIN_COMPARABLE_CHARS
    # — the attribution scorer's own comparison floor, below which a memory can never be
    # attributed, so storing it only spends a recall slot and an embedding. 0 disables.
    memory_min_content_chars: Annotated[int, Field(ge=0, le=1_000)] = 20
    # Per-turn embedding chunking (recall leg): candidate fan-out for the
    # chunk dense query BEFORE dedup-to-parent (GROUP BY memoryId taking the best
    # chunk) — wider than memory_recall_candidates because many chunks can belong
    # to few memories, and the post-dedup result is still capped at candidates.
    memory_chunk_recall_fanout: int = 200
    # Multiplier applied to chunk-leg similarities before the max-merge against the
    # parent-row leg (recall._dense_leg). 1.0 = no discount — a chunk hit competes
    # at its raw similarity (the default, byte-identical to before this
    # setting existed). <1.0 makes a chunk hit outrank a full-parent hit only when
    # it is meaningfully MORE similar, so a borderline chunk match stops displacing
    # a legitimate short-content (full-parent) hit while a strongly-matching chunk
    # still wins. Additive-safe: a memory's own dense score can never drop below
    # its parent-row similarity regardless of this value — the discount only ever
    # lowers what a chunk contributes, it never discounts an existing parent hit.
    # 0.70 is the default: short-content recall stays at the no-chunking baseline while
    # long-content recall keeps its gain. Raise toward 0.85 for more long-content recall at
    # a small short-content cost. 0.55 overcorrects and the long-content gain vanishes.
    # 1.0 means no mitigation and short-content recall regresses.
    memory_chunk_recall_discount: float = 0.70
    # rerank-chunk-awareness: when chunking is on, feed the reranker the
    # matching chunk's own text (instead of the memory_rerank_max_chars-truncated
    # parent) for chunk-surfaced candidates — lets a long memory's answer that
    # sits past the truncation cap in its parent still be scored via its chunk.
    # Default ON: byte-identical while chunking is OFF (the chunk leg short-circuits
    # before this is read); when chunking is enabled it completes the long-content
    # top-5 behavior automatically.
    memory_rerank_chunk_aware: bool = True
    # --- memory: weighted fusion ---
    # Optional comma-separated RRF weights for the three streams
    # (lexical,dense,concept). Empty (default) = all 1.0, the previous
    # behavior.
    memory_fusion_weights: str = ""
    # The constant k of reciprocal rank fusion: each list adds weight / (k + rank). A smaller k
    # gives the first ranks of each list more weight. The HTTP service keeps 60. The local engine
    # (hooks and `memtrunk mcp`) uses 10 by rule, see hooks_cli.use_local_engine_recall_defaults,
    # and MEMORY_FUSION_RRF_K=60 restores 60.
    memory_fusion_rrf_k: Annotated[int, Field(ge=1, le=1000)] = 60
    # --- memory: temporal candidate filter ---
    # When ON and the query carries an unambiguous time reference ("last week",
    # "in March 2023", "two days ago"), the fused candidate pool is hard-filtered
    # to that ts window before the rerank slice (falls back to unfiltered when
    # fewer than memory_temporal_min_results survive). The full-500
    # temporal-subset A/B landed (+3.1 recall@5 / +2.5 MRR)
    # -- default now ON.
    memory_temporal_filter: bool = True
    # How deep into the fused list the temporal filter may look for in-window
    # candidates (a wider fetch than rerank_top_n, still one indexed SELECT).
    memory_temporal_pool: int = 50
    # Below this many in-window survivors the filter falls back to the
    # unfiltered slice — a wrong/over-tight window must never empty recall.
    memory_temporal_min_results: int = 3
    # --- memory: access-reinforcement ---
    # Scoring weight of the access-based retrieval-strength bonus in the
    # time-aware stage (agentmemory's sigma term). 0.0 (default) = inert —
    # counters still record so the signal accumulates for when it's enabled.
    memory_access_weight: float = 0.0
    memory_row_class_raw_weight: float = Field(default=1.0, ge=0.0, le=1.0, allow_inf_nan=False)
    memory_row_class_doc_weight: float = Field(default=1.0, ge=1.0, le=3.0, allow_inf_nan=False)
    # Derived rows accessed within this many days are exempt from confidence
    # decay ("memories that keep getting used stop decaying"). <=0 disables.
    memory_decay_access_grace_days: int = 14
    # --- memory: session-vote join ---
    # When >=memory_session_vote_min of the top-3 recalled rows share one
    # sessionId, pull up to memory_session_vote_extra additional high-importance
    # turns from that session into the result — the reader gets the whole
    # episode, the only technique the field shows moving multi-session QA
    # (Hindsight 21->80). MEASURED on the full 121-question multi-session
    # subset, PAIRED e2e: 0.364 vs 0.314 baseline
    # accuracy (+5.0pts) -> default ON. (Non-multi-session types unmeasured;
    # the trigger — top-3 clustering in one session — makes the extra
    # same-session turns on-topic by construction.)
    memory_session_vote: bool = True
    memory_session_vote_min: int = 2
    memory_session_vote_extra: int = 5
    # Cross-validated aggregation levers (LoCoMo multi-hop
    # 0.32 ≈ LongMemEval multi-session 0.41 replicated the weak stage):
    # Fan-out: how many top-voted sessions the vote join expands. MEASURED
    # (aggregation ladder): fan-out=2 won LME
    # multi-session +14.1pts paired (0.554 vs 0.413) and was a wash on LoCoMo
    # multi-hop; combined full-470 shows no regression on any type -> default 2.
    memory_session_vote_sessions: int = 2
    # Temporal k-boost: when a query time-window parses, append up to this many
    # additional IN-WINDOW turns beyond top-k. MEASURED: +5.2pts paired on
    # LoCoMo temporal (0.688 vs 0.636, n=321); wash alone on LME temporal but
    # +13.4pts there IN COMBINATION with fan-out -> default 15.
    memory_temporal_k_boost: int = 15
    # --- memory: api-key summarizer (the API-key path) ---
    # Base URL for the Anthropic-compatible /v1/messages the "api" summarizer
    # provider POSTs to. Empty (default) = THIS MemTrunk instance's own gateway
    # (http://127.0.0.1:{port}) so the caller key's budgets/attribution govern
    # summarization spend; point it at api.anthropic.com (or any gateway) to go direct.
    memory_summarizer_base_url: str = ""
    # This instance's own gateway as the memory process reaches it: the base URL an "inbound-key"
    # or env-seed summarizer call POSTs /v1/messages to, and the one endpoint whose replies are
    # believed about their own cost. Empty (default) = the loopback address of this process
    # (http://127.0.0.1:{port}), right when memory runs inside the gateway process; set it when
    # memory runs in its own container and the gateway is reached over the network.
    memory_gateway_url: str = ""

    @field_validator("memory_gateway_url")
    @classmethod
    def _gateway_url_is_a_plain_http_base(cls, value: str) -> str:
        if not (stripped := value.strip()):
            return ""
        parts = urlsplit(stripped)
        try:
            port = parts.port
        except ValueError:
            port = -1
        if (
            any(ch.isspace() for ch in stripped)
            or parts.scheme not in {"http", "https"}
            or not parts.hostname
            or parts.username is not None
            or parts.password is not None
            or parts.query
            or parts.fragment
            or (port is not None and not 1 <= port <= 65535)
        ):
            raise ValueError(
                "MEMORY_GATEWAY_URL must be a plain http(s)://host[:port][/path] base URL"
                " (no credentials, query or fragment)"
            )
        return stripped.rstrip("/")

    # Caller/API key sent as x-api-key by the "api" summarizer provider. Never
    # logged. Empty: no instance endpoint, so an unset provider resolves to the degraded
    # extractive fallback and an explicit "api" disables LLM work.
    memory_summarizer_api_key: str = Field(default="", repr=False)
    # Wire protocol of the env summarizer: "anthropic" posts {base_url}/v1/messages with
    # x-api-key, "openai" posts {base_url}/chat/completions with a Bearer token. The openai
    # protocol never defaults to this instance's gateway, so it needs an explicit base URL.
    memory_summarizer_protocol: SummarizerProtocol = "anthropic"

    @field_validator("memory_summarizer_protocol")
    @classmethod
    def _openai_summarizer_names_its_host(
        cls, value: SummarizerProtocol, info: ValidationInfo
    ) -> SummarizerProtocol:
        if value == "openai" and not str(info.data.get("memory_summarizer_base_url", "")).strip():
            raise ValueError(
                "MEMORY_SUMMARIZER_BASE_URL must be set when MEMORY_SUMMARIZER_PROTOCOL is openai"
            )
        return value

    @model_validator(mode="after")
    def _openai_summarizer_names_its_model(self) -> MemorySettings:
        """An OpenAI-compatible endpoint does not know the default model, which is a Claude name."""
        given = "memory_summarizer_model" in self.model_fields_set
        if self.memory_summarizer_protocol == "openai" and not (
            given and self.memory_summarizer_model.strip()
        ):
            raise ValueError(
                "MEMORY_SUMMARIZER_MODEL must be set when MEMORY_SUMMARIZER_PROTOCOL is openai"
            )
        return self

    # Fernet key sealing every endpoint API key a user stores in user_summarizer_config
    # (apiKeyCiphertext). Memory-owned: never the host's PROXY_KEY_ENCRYPTION_KEY. Unset: a
    # new endpoint key is refused (no new plaintext at rest) and legacy plaintext rows stay
    # readable until it is set, when they are sealed at startup.
    memory_endpoint_encryption_key: SecretStr = SecretStr("")
    # Anchored weekly confidence decay runs every Nth consolidation
    # tick (288 x 300s = daily). <= 0 disables the sweep.
    memory_decay_every_n_ticks: int = 288

    @property
    def config_dir(self) -> Path:
        if self.memtrunk_config_dir:
            return Path(self.memtrunk_config_dir).expanduser()
        return Path.cwd() / "data"

    @property
    def effective_memory_database_url(self) -> str:
        if self.memory_database_url:
            return refuse_reserved_database(self.memory_database_url)
        if self.database_url:
            return derive_memory_database_url(self.database_url)
        return f"sqlite+aiosqlite:///{self.config_dir / 'memtrunk.db'}"

    @property
    def effective_memory_direct_database_url(self) -> str:
        if self.memory_database_direct_url:
            return refuse_reserved_database(self.memory_database_direct_url)
        if self.memory_database_url:
            return refuse_reserved_database(self.memory_database_url)
        if self.database_direct_url:
            return derive_memory_database_url(self.database_direct_url)
        return self.effective_memory_database_url


@lru_cache
def get_memory_settings() -> MemorySettings:
    return MemorySettings()
