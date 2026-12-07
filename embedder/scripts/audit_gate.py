#!/usr/bin/env python3
"""Enforces audit-exceptions.json against `pip-audit -r requirements.lock --no-deps --disable-pip`.

Same pass/fail bar as plain pip-audit (any advisory fails the job) with a scoped,
expiring, self-cleaning allowlist instead of a blanket suppression. Fail-closed: a
pip-audit run that does not yield a JSON report, a malformed exceptions file, or a
duplicate exception id all abort with a non-zero exit instead of degrading into a pass.
Exceptions key on pip-audit's own `id` field only (no alias matching), so an advisory
whose id changes fails loudly instead of silently matching. The script imports only the
standard library; pip-audit must be on PATH.

--disable-pip: requirements.lock is fully hashed (--generate-hashes), and without the flag
pip-audit builds an ephemeral venv whose ensurepip step aborts in restricted environments.
"""

import json
import os
import re
import subprocess
import sys
from datetime import UTC, date, datetime
from pathlib import Path

EMBEDDER_DIR = Path(__file__).resolve().parent.parent
EXCEPTIONS_PATH = EMBEDDER_DIR / "audit-exceptions.json"
AUDIT_ARGV = [
    "pip-audit",
    "-r",
    "requirements.lock",
    "--no-deps",
    "--disable-pip",
    "--format",
    "json",
]
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _canon(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _is_iso_date(value: object) -> bool:
    if not isinstance(value, str) or not DATE_RE.match(value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def load_report() -> dict:
    """AUDIT_JSON_FILE replays a saved report without depending on the live advisory DB."""
    if override := os.environ.get("AUDIT_JSON_FILE"):
        print(
            f"OVERRIDE: AUDIT_JSON_FILE={override} -- reading a saved report instead of live pip-audit"
        )
        report = json.loads(Path(override).read_text(encoding="utf-8"))
        exit_code = 0
    else:
        # pip-audit exits 1 whenever findings exist; the report is still on stdout.
        proc = subprocess.run(
            AUDIT_ARGV, cwd=EMBEDDER_DIR, stdout=subprocess.PIPE, text=True, check=False
        )
        exit_code = proc.returncode
        if exit_code not in (0, 1):
            raise RuntimeError(f"pip-audit exited {exit_code} without a usable report")
        try:
            report = json.loads(proc.stdout)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"pip-audit (exit {exit_code}) produced no JSON report: {e}") from e
    if not isinstance(report, dict) or not isinstance(report.get("dependencies"), list):
        raise ValueError('audit report has no "dependencies" list')
    if exit_code == 1 and not any(dep.get("vulns") for dep in report["dependencies"]):
        raise RuntimeError("pip-audit exited 1 but its report lists no vulnerabilities")
    return report


def resolve_exceptions_path() -> Path:
    """AUDIT_EXCEPTIONS_FILE swaps the allowlist for tests, announced so a CI log never silently reads the wrong file."""
    if override := os.environ.get("AUDIT_EXCEPTIONS_FILE"):
        print(
            f"OVERRIDE: AUDIT_EXCEPTIONS_FILE={override} -- reading exceptions from this file instead of {EXCEPTIONS_PATH}"
        )
        return Path(override)
    return EXCEPTIONS_PATH


def load_exceptions(path: Path) -> list[dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{path}: expected a JSON array of exceptions, got {type(raw).__name__}")
    seen: set[str] = set()
    for index, entry in enumerate(raw):
        advisory_id = entry.get("id") if isinstance(entry, dict) else None
        label = advisory_id if isinstance(advisory_id, str) else f"entry {index}"
        if not isinstance(advisory_id, str) or not advisory_id or re.search(r"\s", advisory_id):
            raise ValueError(
                f'{path}: {label} has a missing or invalid "id" field (expected a non-empty advisory id without whitespace)'
            )
        if not isinstance(entry.get("package"), str) or not entry["package"]:
            raise ValueError(f'{path}: {label} has a missing or invalid "package" field')
        if not _is_iso_date(entry.get("reviewBy")):
            raise ValueError(
                f'{path}: {label} has a missing or invalid "reviewBy" field (expected YYYY-MM-DD)'
            )
        if advisory_id in seen:
            raise ValueError(
                f'{path}: duplicate "id" {advisory_id} -- each advisory may only have one exception entry'
            )
        seen.add(advisory_id)
    return raw


def evaluate(report: dict, exceptions: list[dict], today: str) -> tuple[list[str], int, int]:
    """Returns (output lines incl. summary, failure count, excepted count). `today` is an ISO date string."""
    by_id = {e["id"]: e for e in exceptions}
    lines: list[str] = []
    reported: set[str] = set()
    failures = excepted = found = skipped = 0
    for dep in report["dependencies"]:
        name, version = dep["name"], dep.get("version", "?")
        if "skip_reason" in dep:
            lines.append(f"SKIPPED {name} {version}: {dep['skip_reason']}")
            skipped += 1
            continue
        for vuln in dep.get("vulns", []):
            found += 1
            advisory_id = vuln["id"]
            reported.add(advisory_id)
            fix = ", ".join(vuln.get("fix_versions") or []) or "none"
            exception = by_id.get(advisory_id)
            if exception is None:
                lines.append(f"FAIL UNEXCEPTED {name} {version} {advisory_id} (fix: {fix})")
                failures += 1
            elif _canon(exception["package"]) != _canon(name):
                lines.append(
                    f"FAIL UNEXCEPTED {name} {version} {advisory_id} (fix: {fix}) -- exception is for package {exception['package']}, not {name}"
                )
                failures += 1
            elif exception["reviewBy"] < today:
                lines.append(
                    f"FAIL EXPIRED {name} {version} {advisory_id} -- exception reviewBy {exception['reviewBy']} has passed"
                )
                failures += 1
            else:
                lines.append(
                    f"EXCEPTED {name} {version} {advisory_id} (fix: {fix}) reviewBy={exception['reviewBy']} -- {exception.get('reason', '')}"
                )
                excepted += 1
    for exception in exceptions:
        if exception["id"] not in reported:
            lines.append(
                f"FAIL UNUSED exception {exception['id']} -- no longer reported; delete it"
            )
            failures += 1
    parts = [f"{found} advisories found"]
    if skipped:
        parts.append(f"{skipped} skipped")
    parts += [f"{excepted} excepted", f"{failures} failing"]
    lines.append(f"\n{', '.join(parts)}.")
    return lines, failures, excepted


def main() -> int:
    try:
        report = load_report()
        exceptions = load_exceptions(resolve_exceptions_path())
        lines, failures, _ = evaluate(report, exceptions, datetime.now(UTC).date().isoformat())
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as e:
        print(
            f"FATAL: {e!r}" if isinstance(e, (KeyError, TypeError)) else f"FATAL: {e}",
            file=sys.stderr,
        )
        return 1
    print("\n".join(lines))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
