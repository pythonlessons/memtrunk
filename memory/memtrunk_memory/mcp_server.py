"""Memory over MCP for callers with no gateway: JSON-RPC 2.0 over Streamable HTTP, stateless.

Every POST is one JSON-RPC message or a batch, answered inline as JSON (a notification-only POST
is a 202); there is no session id, no SSE stream and no ``GET``. The seven tools run through the
admin operations (``mcp.*``) as the authenticated user, whom no argument can replace. The
transport, the credential and the choice of user belong to ``app.py``; this module is the protocol.

Protocol faults are JSON-RPC errors in an HTTP 200 (-32700 parse, -32600 envelope, -32601 method,
-32602 params, -32603 internal). A tool that ran but was refused for a domain reason (a consent
opt-out, an oversize payload) is a normal result with ``isError: true`` so the model can read why.
Unlike the gateway's ``/mcp``, ``project`` is passed through as the caller wrote it: folding a
worktree path to its repository root is a gateway heuristic, so a standalone caller sends the
canonical project path itself.
"""

from __future__ import annotations

from typing import Any, Final

from . import __version__
from .admin.envelope import MemoryActor, MemoryAdminError
from .admin.mcp import MCP_INSTRUCTIONS
from .admin.registry import admin_call
from .admin.wire import K_ABOVE_MAXIMUM
from .shared.platform.logs import logger
from .shared.runtime_config import get_settings

LATEST_PROTOCOL: Final = "2025-03-26"
_PROTOCOL_VERSIONS: Final = (LATEST_PROTOCOL, "2024-11-05")
_MAX_BATCH: Final = 100

PARSE_ERROR: Final = -32700
_INVALID_REQUEST: Final = -32600
_METHOD_NOT_FOUND: Final = -32601
_INVALID_PARAMS: Final = -32602
INTERNAL_ERROR: Final = -32603

_NAMED_RULES: Final = frozenset({K_ABOVE_MAXIMUM})

_TOOL_OPS: Final = {
    "memory_recall": "mcp.recall",
    "memory_remember": "mcp.remember",
    "memory_capture_turn": "mcp.capture_turn",
    "memory_consolidate": "mcp.consolidate",
    "memory_entities": "mcp.entities",
    "memory_graph": "mcp.graph",
    "memory_status": "mcp.status",
}


class _RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _invalid_arguments(exc: MemoryAdminError) -> _RpcError:
    """Field paths and rules only: a pydantic message can embed the offending input value. The
    message of a rule in ``_NAMED_RULES`` is ours and names its limit."""
    if isinstance(exc.detail, str):
        return _RpcError(_INVALID_PARAMS, exc.detail)
    problems = "; ".join(
        f"{'.'.join(str(part) for part in err['loc'][1:])}: "
        f"{err['msg'] if err['type'] in _NAMED_RULES else err['type']}"
        for err in exc.detail
    )
    return _RpcError(_INVALID_PARAMS, f"Invalid arguments ({problems})")


async def _tools_call(actor: MemoryActor, api_key_id: str | None, params: dict[str, Any]) -> Any:
    if not isinstance(name := params.get("name"), str):
        raise _RpcError(_INVALID_PARAMS, "params.name must be a string")
    if not isinstance(arguments := params.get("arguments", {}), dict):
        raise _RpcError(_INVALID_PARAMS, "params.arguments must be an object")
    if (op := _TOOL_OPS.get(name)) is None:
        raise _RpcError(_INVALID_PARAMS, f"Unknown tool: {name}")
    try:
        return (
            await admin_call(op, actor, body={"arguments": arguments, "apiKeyId": api_key_id})
        ).body
    except MemoryAdminError as exc:
        if exc.status_code != 422:
            raise
        raise _invalid_arguments(exc) from exc


async def _dispatch(
    actor: MemoryActor, api_key_id: str | None, method: str, params: dict[str, Any]
) -> Any:
    match method:
        case "initialize":
            version = params.get("protocolVersion")
            return {
                "protocolVersion": version if version in _PROTOCOL_VERSIONS else LATEST_PROTOCOL,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "memtrunk-memory", "version": __version__},
                "instructions": MCP_INSTRUCTIONS,
            }
        case "ping":
            return {}
        case "tools/list":
            return (await admin_call("mcp.tools", actor)).body
        case "tools/call":
            return await _tools_call(actor, api_key_id, params)
        case _:
            raise _RpcError(_METHOD_NOT_FOUND, "Method not found")


def mcp_actor(user_id: str, *, request_path: str = "/mcp") -> MemoryActor:
    """The ordinary-user actor an MCP call runs as: scoped to *user_id*, never an administrator."""
    return MemoryActor(
        user_id=user_id,
        role="user",
        auth_enabled=get_settings().auth_enabled,
        can_read_all=False,
        is_master_admin=False,
        read_only=False,
        impersonating=False,
        request_path=request_path,
    )


def rpc_error(rpc_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": code, "message": message}}


def _valid_id(rpc_id: Any) -> bool:
    return isinstance(rpc_id, str | int) and not isinstance(rpc_id, bool)


async def _handle_message(
    actor: MemoryActor, api_key_id: str | None, message: Any
) -> dict[str, Any] | None:
    """The response for one JSON-RPC message, or None for a notification."""
    if not (
        isinstance(message, dict)
        and message.get("jsonrpc") == "2.0"
        and isinstance(method := message.get("method"), str)
    ):
        return rpc_error(None, _INVALID_REQUEST, "Invalid Request")
    if "id" not in message:
        return None
    if not _valid_id(rpc_id := message["id"]):
        return rpc_error(None, _INVALID_REQUEST, "Invalid Request")
    if not isinstance(params := message.get("params", {}), dict):
        return rpc_error(rpc_id, _INVALID_PARAMS, "params must be an object")
    try:
        return {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "result": await _dispatch(actor, api_key_id, method, params),
        }
    except _RpcError as exc:
        return rpc_error(rpc_id, exc.code, exc.message)
    except Exception as exc:  # noqa: BLE001 - a tool fault is one failed call, never a dropped batch
        logger.warn(f"[memory-mcp] {method} failed: {type(exc).__name__}", exc_info=True)
        return rpc_error(rpc_id, INTERNAL_ERROR, "Internal error")


async def handle_payload(
    actor: MemoryActor, api_key_id: str | None, payload: Any
) -> tuple[int, Any]:
    """The HTTP status and JSON body (None for an empty 202) answering one decoded POST body."""
    if not isinstance(payload, list):
        if (response := await _handle_message(actor, api_key_id, payload)) is None:
            return 202, None
        return 200, response
    if not payload or len(payload) > _MAX_BATCH:
        return 200, rpc_error(None, _INVALID_REQUEST, "Invalid Request")
    responses = [
        r for message in payload if (r := await _handle_message(actor, api_key_id, message))
    ]
    return (200, responses) if responses else (202, {})
