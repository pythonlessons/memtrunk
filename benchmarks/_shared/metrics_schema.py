#!/usr/bin/env python3
"""The schema of ``metrics.json``, a small validator, and the rules that a schema cannot hold.

The schema is plain JSON Schema (draft 2020-12 keywords). The validator supports the keywords that
the schema uses: ``type``, ``required``, ``properties``, ``additionalProperties``, ``items``,
``minItems``, ``maxItems``, ``minimum``, ``maximum``, ``minLength``, ``enum``, ``const`` and
``$ref`` into ``$defs``. ``python metrics_schema.py --write`` writes ``metrics.schema.json``.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from stats_util import STAT_FIELDS, is_scalar, is_stat

SCHEMA_VERSION = 2
SCHEMA_FILE = Path(__file__).resolve().parent / "metrics.schema.json"
RECALL_STAGES = (
    "total", "gatherWall", "lexical", "queryEmbed", "denseParent", "denseChunk", "concept",
    "fusion", "fetchMemories", "rerank", "reselectEmbeddings", "finalize", "sessionVote",
    "temporalBoost", "gateScore", "render", "mcpOverhead",
)  # fmt: skip
SIZE_STATS = (
    "poolRows", "keptRows", "deliveredRows", "deliveredChars", "readerChars",
    "readerPromptTokens", "readerCompletionTokens", "readerThinkingTokens",
    "judgePromptTokens", "judgeCompletionTokens", "judgeThinkingTokens",
)  # fmt: skip
ROLES = ("consolidation", "synthesis", "adjudicator")
STAGE_NAMES = ("ingest", "recall", "read", "judge")


def ref(name: str) -> dict[str, str]:
    return {"$ref": f"#/$defs/{name}"}


def obj(
    properties: Mapping[str, Any], *, extra: bool = False, optional: Sequence[str] = ()
) -> dict[str, Any]:
    return {
        "type": "object",
        "required": [name for name in properties if name not in optional],
        "additionalProperties": extra,
        "properties": dict(properties),
    }


def keyed(value_schema: Mapping[str, Any]) -> dict[str, Any]:
    return {"type": "object", "additionalProperties": dict(value_schema)}


def scalar_def(kind: Any, **extra: Any) -> dict[str, Any]:
    kinds = kind if isinstance(kind, list) else [kind]
    value = {"type": [*kinds, "null"], **extra}
    return obj({"value": value, "nullReason": {"type": ["string", "null"]}})


NUMBER = {"type": "number", "minimum": 0}
COUNT = {"type": "integer", "minimum": 0}
TEXT = {"type": "string"}
MAYBE_NUMBER = {"type": ["number", "null"], "minimum": 0}


def build_schema() -> dict[str, Any]:
    defs: dict[str, Any] = {
        "scalarNumber": scalar_def("number", minimum=0),
        "scalarInteger": scalar_def("integer", minimum=0),
        "scalarString": scalar_def("string"),
        "scalarBoolean": scalar_def("boolean"),
        "scalarObject": scalar_def("object"),
        "scalarLoad": scalar_def(
            "array", minItems=3, maxItems=3, items={"type": "number", "minimum": 0}
        ),
        "stat": obj(
            {
                "count": COUNT,
                **{name: MAYBE_NUMBER for name in STAT_FIELDS},
                "nullReason": {"type": ["string", "null"]},
                "approximate": {"type": "boolean"},
            }
        ),
        "score": obj(
            {
                "questions": COUNT,
                "correct": COUNT,
                "accuracy": {"type": ["number", "null"], "minimum": 0, "maximum": 1},
                "ci95": {
                    "type": ["object", "null"],
                    "required": ["method", "low", "high"],
                    "additionalProperties": False,
                    "properties": {
                        "method": {"const": "wilson"},
                        "low": {"type": "number", "minimum": 0, "maximum": 1},
                        "high": {"type": "number", "minimum": 0, "maximum": 1},
                    },
                },
            }
        ),
        "costStage": obj(
            {
                "promptTokens": ref("scalarInteger"),
                "completionTokens": ref("scalarInteger"),
                "usd": ref("scalarNumber"),
            }
        ),
    }
    stat_ref = ref("stat")
    price = {"type": ["array", "null"], "minItems": 2, "maxItems": 2, "items": NUMBER}
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "MemTrunk benchmark metrics",
        "type": "object",
        "$defs": defs,
        **obj(
            {
                "schemaVersion": {"const": SCHEMA_VERSION},
                "run": obj(
                    {
                        "runId": {"type": "string", "minLength": 1},
                        "benchmark": {"type": "string", "minLength": 1},
                        "mode": {"enum": ["raw", "llm"]},
                        "preset": {"type": "string", "minLength": 1},
                        "smoke": {"type": "boolean"},
                        "historical": {"type": "boolean"},
                        "subset": {"type": ["object", "null"]},
                    },
                    optional=("historical",),
                ),
                "scores": obj(
                    {
                        "overall": ref("score"),
                        "byCategory": keyed(ref("score")),
                        "bySplit": keyed(ref("score")),
                        "abstention": ref("scalarNumber"),
                        "answerable": ref("scalarObject"),
                        "taskAveraged": ref("scalarNumber"),
                        "errors": obj(
                            {
                                key: COUNT
                                for key in (
                                    "read",
                                    "judge",
                                    "judgeUnparsed",
                                    "truncated",
                                    "refused",
                                    "incomplete",
                                )
                            }
                        ),  # fmt: skip
                    }
                ),
                "latencyMs": obj(
                    {
                        "basis": TEXT,
                        "recallEndToEnd": stat_ref,
                        "recallStages": obj({name: stat_ref for name in RECALL_STAGES}),
                        "ingestPerTurn": obj({"capture": stat_ref, "remember": stat_ref}),
                        "ingestConsolidatePerSession": stat_ref,
                        "consolidationCall": obj({role: stat_ref for role in ROLES}),
                        "reader": stat_ref,
                        "judge": stat_ref,
                        "chainPerQuestion": stat_ref,
                    }
                ),
                "size": obj({name: stat_ref for name in SIZE_STATS}),
                "cost": obj(
                    {
                        "basis": TEXT,
                        "pricePerMillion": obj(
                            {"reader": price, "judge": price, "summarizer": price}
                        ),
                        "stages": obj(
                            {
                                "ingestSummarizer": ref("costStage"),
                                "reader": ref("costStage"),
                                "judge": ref("costStage"),
                            }
                        ),
                        "totalUsd": ref("scalarNumber"),
                        "meterUsd": ref("scalarNumber"),
                        "carriedSummarizerCalls": {"type": "integer", "minimum": 0},
                    },
                    optional=("carriedSummarizerCalls",),
                ),
                "calls": obj(
                    {
                        "byRole": obj(
                            {name: ref("scalarInteger") for name in (*ROLES, "reader", "judge")}
                        ),
                        "writePathLlmCalls": ref("scalarInteger"),
                        "retries": obj(
                            {
                                name: ref("scalarInteger")
                                for name in ("reader", "judge", "summarizer")
                            }
                        ),
                        "failures": obj(
                            {
                                name: ref("scalarInteger")
                                for name in ("reader", "judge", "summarizer")
                            }
                        ),
                    }
                ),
                "retrieval": obj(
                    {
                        "basis": TEXT,
                        "k": ref("scalarInteger"),
                        "hitK": ref("scalarInteger"),
                        "recallAny5": ref("scalarObject"),
                        "recallAll5": ref("scalarObject"),
                        "ndcg10": ref("scalarNumber"),
                        "mrr": ref("scalarNumber"),
                        "abstentionProxy": ref("scalarObject"),
                    }
                ),
                "store": obj(
                    {
                        "turnsIngested": ref("scalarInteger"),
                        "rowsByTier": ref("scalarObject"),
                        "rowsByRole": ref("scalarObject"),
                        "digestRows": ref("scalarInteger"),
                        "factRows": ref("scalarInteger"),
                        "procedureRows": ref("scalarInteger"),
                        "databaseBytes": ref("scalarInteger"),
                        "embedding": obj(
                            {
                                "provider": {"type": ["string", "null"]},
                                "dimension": ref("scalarInteger"),
                                "modelHash": ref("scalarString"),
                            }
                        ),
                        "embeddingRowsPerSecond": ref("scalarNumber"),
                        "ingestWallSeconds": ref("scalarNumber"),
                        "consolidationWallSeconds": ref("scalarNumber"),
                        "undigestedSessions": ref("scalarInteger"),
                    },
                    optional=("undigestedSessions",),
                ),
                "resources": obj(
                    {
                        "peakRssMiB": obj({name: ref("scalarNumber") for name in STAGE_NAMES}),
                        "cpu": obj({"count": ref("scalarInteger"), "model": ref("scalarString")}),
                        "os": ref("scalarString"),
                        "python": ref("scalarString"),
                        "packages": keyed({"type": ["string", "null"]}),
                        "loadAverage": obj(
                            {
                                name: ref("scalarLoad")
                                for name in ("ingestStart", "ingestEnd", "recallStart", "recallEnd")
                            }
                        ),
                        "concurrentJobs": ref("scalarInteger"),
                        "quietHost": ref("scalarBoolean"),
                        "quietHostRule": TEXT,
                    }
                ),
                "reproducibility": obj(
                    {
                        "treeSha": ref("scalarString"),
                        "dirty": ref("scalarBoolean"),
                        "preset": {"type": "string", "minLength": 1},
                        "configHash": {"type": "string", "minLength": 1},
                        "datasetSha256": ref("scalarString"),
                        "promptHashes": keyed({"type": "string"}),
                        "weightsHash": ref("scalarString"),
                        "weightsHashSource": {"type": "string", "minLength": 1},
                        "sourceRunId": ref("scalarString"),
                        "sourceManifestSha256": ref("scalarString"),
                        "recallDeadlineMs": ref("scalarInteger"),
                        "recallDeadlineIsDefault": ref("scalarBoolean"),
                        "recallDeadlineSource": {"enum": ["manifest", "addendum", None]},
                        "render": {"enum": ["product"]},
                        "injectionMaxRowChars": {"type": "integer", "minimum": 1},
                        "injectionRowExcerpt": {"type": "boolean", "const": True},
                        "injectionRowCapExemptRows": {"type": "integer", "minimum": 1},
                        "selectionKeepFloor": {"type": "integer", "minimum": 1},
                        "packerMode": {"enum": ["score", "density"]},
                        "missingShards": {
                            "type": "array",
                            "items": {"type": "integer", "minimum": 1},
                            "minItems": 1,
                        },
                        "modelDifference": {"const": True},
                        "seeds": obj({"sample": {"type": ["integer", "null"]}, "bootstrap": COUNT}),
                        "runId": {"type": "string", "minLength": 1},
                    },
                    optional=(
                        "recallDeadlineMs",
                        "recallDeadlineIsDefault",
                        "recallDeadlineSource",
                        "render",
                        "injectionMaxRowChars",
                        "injectionRowExcerpt",
                        "injectionRowCapExemptRows",
                        "selectionKeepFloor",
                        "packerMode",
                        "missingShards",
                        "modelDifference",
                    ),
                ),
            }
        ),
    }


TYPES: dict[str, Any] = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
}


def validate(
    data: Any, schema: Mapping[str, Any], root: Mapping[str, Any] | None = None, path: str = "$"
) -> list[str]:
    """The problems of ``data`` against ``schema``. An empty list means valid."""
    root = root or schema
    if "$ref" in schema:
        return validate(data, root["$defs"][schema["$ref"].rsplit("/", 1)[-1]], root, path)
    problems: list[str] = []
    if "const" in schema and data != schema["const"]:
        return [f"{path}: must equal {schema['const']!r}"]
    if "enum" in schema and data not in schema["enum"]:
        return [f"{path}: must be one of {schema['enum']!r}"]
    if wanted := schema.get("type"):
        kinds = wanted if isinstance(wanted, list) else [wanted]
        if not any(TYPES[kind](data) for kind in kinds):
            return [f"{path}: must be {' or '.join(kinds)}, not {type(data).__name__}"]
    if isinstance(data, Mapping):
        problems += [
            f"{path}: the key {key!r} is missing"
            for key in schema.get("required", [])
            if key not in data
        ]
        properties = schema.get("properties", {})
        extra = schema.get("additionalProperties", True)
        for key, value in data.items():
            if key in properties:
                problems += validate(value, properties[key], root, f"{path}.{key}")
            elif extra is False:
                problems.append(f"{path}: the key {key!r} is not allowed")
            elif isinstance(extra, Mapping):
                problems += validate(value, extra, root, f"{path}.{key}")
    elif isinstance(data, list):
        if (low := schema.get("minItems")) is not None and len(data) < low:
            problems.append(f"{path}: needs at least {low} items")
        if (high := schema.get("maxItems")) is not None and len(data) > high:
            problems.append(f"{path}: allows at most {high} items")
        for index, item in enumerate(data):
            if items := schema.get("items"):
                problems += validate(item, items, root, f"{path}[{index}]")
    elif isinstance(data, str):
        if len(data) < schema.get("minLength", 0):
            problems.append(f"{path}: must not be empty")
    elif TYPES["number"](data):
        if (low := schema.get("minimum")) is not None and data < low:
            problems.append(f"{path}: {data} is below the minimum {low}")
        if (high := schema.get("maximum")) is not None and data > high:
            problems.append(f"{path}: {data} is above the maximum {high}")
    return problems


def walk(node: Any, path: str = "$") -> list[tuple[str, Any]]:
    found = [(path, node)]
    if isinstance(node, Mapping):
        for key, value in node.items():
            found += walk(value, f"{path}.{key}")
    return found


def semantic_problems(data: Mapping[str, Any]) -> list[str]:
    """The rules that the schema cannot state: null reasons, order of percentiles, interval order."""
    problems: list[str] = []
    for path, node in walk(data):
        if is_scalar(node):
            missing = node["value"] is None
            if missing and not node["nullReason"]:
                problems.append(f"{path}: a null value needs a nullReason")
            if not missing and node["nullReason"] is not None:
                problems.append(f"{path}: a value must not carry a nullReason")
        elif is_stat(node):
            numbers = [node[name] for name in STAT_FIELDS]
            if (None in numbers) != bool(node["nullReason"]):
                problems.append(
                    f"{path}: a null number needs a nullReason, and a full stat has none"
                )
            if node["count"] == 0 and any(n is not None for n in numbers):
                problems.append(f"{path}: a stat with count 0 holds no number")
            if node["approximate"] and (node["nullReason"] or None in numbers):
                problems.append(f"{path}: an approximate stat holds every number and no nullReason")
            ordered = [node[name] for name in ("p50", "p90", "p95", "p99", "max")]
            if None not in ordered and ordered != sorted(ordered):
                problems.append(f"{path}: p50 <= p90 <= p95 <= p99 <= max does not hold")
            if None not in (node["mean"], node["max"]) and node["mean"] > node["max"] + 1e-9:
                problems.append(f"{path}: the mean is above the maximum")
        elif (
            isinstance(node, Mapping)
            and {"accuracy", "ci95", "questions", "correct"} <= node.keys()
        ):
            if node["correct"] > node["questions"]:
                problems.append(f"{path}: correct is above questions")
            if (ci := node["ci95"]) and node["accuracy"] is not None:
                if not ci["low"] - 1e-9 <= node["accuracy"] <= ci["high"] + 1e-9:
                    problems.append(f"{path}: the accuracy is outside its interval")
    return problems


def metrics_problems(data: Any) -> list[str]:
    schema = build_schema()
    problems = validate(data, schema)
    return problems if problems else semantic_problems(data)


def write_schema_file(path: Path = SCHEMA_FILE) -> None:
    path.write_text(json.dumps(build_schema(), indent=2) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments == ["--write"]:
        write_schema_file()
        return 0
    print("usage: metrics_schema.py --write", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
