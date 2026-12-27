"""A local server that speaks the Anthropic messages protocol, for the QA runner tests.

It answers the reader, the judge, the memory summarizer (digest and adjudicator) and the preflight
prompts with canned replies, and it counts every call by kind. It binds a port above 18500 on
127.0.0.1. ``python -m tests.qa_stub PORT`` runs it as a process, and ``GET /__stats`` shows the
counters.

The option ``replies`` gives a fixed text for a kind of call, such as a judge that reasons. The
option ``stops`` gives a stop reason for a kind of call. A text longer than the limit is cut.

Two options copy the behavior of a current Claude model. ``reject_sampling`` answers HTTP 400 to a
request that carries ``temperature``, ``top_p`` or ``top_k``. ``thinking`` gives the thinking tokens
for each kind of call: the reply holds a ``thinking`` block before the text, the thinking tokens
count against ``max_tokens``, and a limit at or below them leaves a reply with no text block. A
request with ``thinking`` set to ``disabled`` gets no thinking.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import sys
import threading
from collections import Counter
from collections.abc import Callable, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from memtrunk_benchmarks import _qa_llm, _qa_preflight
from memtrunk_memory.ingestion import enrichment, summarizer
from memtrunk_memory.ingestion.summarizer import FakeSummarizer

MIN_PORT = 18501
SAMPLING_FIELDS = ("temperature", "top_p", "top_k")


def reset_process_state() -> None:
    """Clear the process-wide state that a run of the QA runner leaves in the test process.

    The adaptive enrichment batch shrinks after a failed embed call and the summarizer is a lazy
    singleton. A later test in the same worker would otherwise inherit both.
    """
    enrichment._reset_batch_state_for_testing()
    summarizer.reset_summarizer_for_testing()


DIGEST_MARKER = "You are a memory consolidation engine"
ADJUDICATOR_MARKER = "You are a memory deduplication adjudicator"
_NOT_FOUND = re.compile(r"Digest this session:\n\n(.*)", re.DOTALL)


def _run(coroutine: Any) -> Any:
    return asyncio.run(coroutine)


def classify(system: str, prompt: str) -> str:
    if system.startswith(DIGEST_MARKER):
        return "digest"
    if system.startswith(ADJUDICATOR_MARKER):
        return "adjudicator"
    if prompt.startswith("You answer a question about the earlier conversations"):
        return "reader"
    if "single word OK" in prompt:
        return "preflight"
    if prompt == _qa_preflight.REASONING_PROMPT:
        return "reasoning"
    if prompt == _qa_preflight.VERDICT_PROMPT:
        return "verdict"
    if "Question: " in prompt and _qa_llm._GOLD.search(
        prompt[prompt.rindex("Question: ") :] + "\n\n"
    ):
        return "judge"
    return "other"


def _digest(prompt: str) -> str:
    match = _NOT_FOUND.search(prompt)
    transcript = (match.group(1) if match else prompt).strip().splitlines()
    head = re.sub(r"[<>&]", "", transcript[0] if transcript else "")[:90]
    return (
        f"<digest><title>Stub digest</title><summary>Stub summary of a session that starts: "
        f'{head}</summary><fact type="fact" confidence="0.9">Stub fact from: {head}</fact>'
        f'<entity name="StubEntity" type="concept"></entity>'
        f'<relation source="StubEntity" target="StubOther" type="related_to"></relation>'
        f"<procedure>Stub procedure from: {head}</procedure></digest>"
    )


def _tokens(text: str) -> int:
    return math.ceil(len(text) / 4)


class AnthropicStub:
    def __init__(
        self,
        *,
        served_model: Callable[[str, str], str] | None = None,
        extra_input_tokens: Callable[[str, str], int] | None = None,
        fail: Callable[[str, int], int | None] | None = None,
        known_key: str | None = None,
        reject_auth: frozenset[str] = frozenset(),
        reject_sampling: bool = False,
        thinking: Callable[[str], int] | None = None,
        replies: Mapping[str, str] | None = None,
        stops: Mapping[str, str] | None = None,
    ) -> None:
        self.counts: Counter[str] = Counter()
        self.auth: dict[str, Counter[str]] = {}
        self.models: dict[str, Counter[str]] = {}
        self.prompts: dict[str, list[str]] = {}
        self.header_names: set[str] = set()
        self.header_values: list[str] = []
        self._served, self._extra, self._fail = served_model, extra_input_tokens, fail
        self._known_key = known_key
        self._reject_auth = reject_auth
        self._reject_sampling, self._thinking = reject_sampling, thinking
        self._replies, self._stops = replies or {}, stops or {}
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.server_port}/v1"

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "counts": dict(self.counts),
                "auth": {kind: dict(styles) for kind, styles in self.auth.items()},
                "models": {kind: dict(models) for kind, models in self.models.items()},
            }

    def __enter__(self) -> AnthropicStub:
        self.start(0)
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def start(self, port: int) -> None:
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                return

            def _send(self, status: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                self._send(200, stub.stats())

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                status, reply = stub.answer(self.path, dict(self.headers.items()), body)
                self._send(status, reply)

        self._server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        assert self._server.server_port > MIN_PORT - 1
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=120)

    def answer(
        self, path: str, headers: dict[str, str], body: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        lowered = {name.lower(): value for name, value in headers.items()}
        if path != "/v1/messages" or "anthropic-version" not in lowered:
            return 404, {"type": "error", "error": {"type": "not_found", "message": "no route"}}
        bearer = lowered.get("authorization", "").removeprefix("Bearer ")
        style, key = (
            ("x-api-key", lowered["x-api-key"]) if "x-api-key" in lowered else ("bearer", bearer)
        )
        if style in self._reject_auth:
            return 401, {
                "type": "error",
                "error": {
                    "type": "authentication_error",
                    "message": "this route refuses the key header",
                },
            }
        if self._known_key is not None and key != self._known_key:
            return 401, {
                "type": "error",
                "error": {"type": "authentication_error", "message": "bad key"},
            }
        system = body.get("system") or ""
        if isinstance(system, list):
            system = "".join(block.get("text", "") for block in system)
        prompt = body["messages"][0]["content"]
        kind, model = classify(system, prompt), body["model"]
        with self._lock:
            self.counts[kind] += 1
            number = self.counts[kind]
            self.auth.setdefault(kind, Counter())[style] += 1
            self.prompts.setdefault(kind, []).append(prompt)
            self.header_names |= {name for name in lowered if name.startswith("x-")}
            self.header_values += [
                v for n, v in lowered.items() if n.startswith("x-") and n != "x-api-key"
            ]
        if self._fail and (status := self._fail(kind, number)):
            return status, {
                "type": "error",
                "error": {"type": "api_error", "message": "stub failure"},
            }
        if self._reject_sampling and (
            field := next((f for f in SAMPLING_FIELDS if f in body), None)
        ):
            return 400, {
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": f"`{field}` is deprecated for this model.",
                },
            }
        served = self._served(kind, model) if self._served else model
        with self._lock:
            self.models.setdefault(kind, Counter())[served] += 1
        limit = body["max_tokens"]
        text = self._replies.get(kind) or self._text(kind, system, prompt, limit)
        extra = self._extra(kind, prompt) if self._extra else 0
        thought = self._thinking(kind) if self._thinking else 0
        if body.get("thinking") == {"type": "disabled"}:
            thought = 0
        content: list[dict[str, str]] = [{"type": "text", "text": text}]
        output, stop = max(1, _tokens(text)), self._stops.get(kind, "end_turn")
        block = {"type": "thinking", "thinking": "stub thinking", "signature": "stub-signature"}
        if thought >= limit:
            content, output, thought, stop = [block], limit, limit, "max_tokens"
        else:
            if thought + output > limit:
                content = [{"type": "text", "text": text[: (limit - thought) * 4]}]
                output, stop = limit - thought, "max_tokens"
            if thought:
                content, output = [block, *content], output + thought
        return 200, {
            "id": "msg_stub",
            "type": "message",
            "role": "assistant",
            "model": served,
            "content": content,
            "stop_reason": stop,
            "usage": {
                "input_tokens": _tokens(system + prompt) + extra,
                "output_tokens": output,
                "output_tokens_details": {"thinking_tokens": thought},
            },
        }

    @staticmethod
    def _text(kind: str, system: str, prompt: str, max_tokens: int) -> str:
        if kind == "digest":
            return _digest(prompt)
        if kind == "adjudicator":
            return _run(
                FakeSummarizer().complete_adjudication(system, prompt, max_tokens=max_tokens)
            )
        if kind == "reader":
            return _run(_qa_llm.SmokeReader().complete(prompt, max_tokens=max_tokens)).text
        if kind == "judge":
            return _run(_qa_llm.SmokeJudge().complete(prompt, max_tokens=max_tokens)).text
        return {"reasoning": "391", "verdict": "yes"}.get(kind, "OK")


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m tests.qa_stub")
    parser.add_argument("port", type=int)
    parser.add_argument("--reject-sampling", action="store_true")
    parser.add_argument("--think", type=int, default=0, metavar="TOKENS")
    args = parser.parse_args()
    port = args.port
    assert port >= MIN_PORT
    stub = AnthropicStub(
        reject_sampling=args.reject_sampling,
        thinking=(lambda kind: args.think) if args.think else None,
    )
    stub.start(port)
    print(f"stub listening on 127.0.0.1:{port}", flush=True)
    assert stub._thread is not None
    stub._thread.join()
    return 0


if __name__ == "__main__":
    sys.exit(main())
