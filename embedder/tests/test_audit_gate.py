"""embedder/scripts/audit_gate.py: the per-advisory, expiring exception gate for the embedder lock.

The script lives in scripts/ (not a package), so it is loaded by file path; evaluate() is
pure, so most cases need no subprocess or clock. The lockfile floor test is hermetic (no
network) so the existing `Embedder tests` CI step enforces it on every pull request.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "audit_gate.py"
COMMITTED_EXCEPTIONS = SCRIPT.parent.parent / "audit-exceptions.json"
EMBEDDER_DIR = SCRIPT.parent.parent
LOCK_FLOORS = {
    "certifi": (2026, 10, 19),
    "anyio": (4, 14, 2),
    "urllib3": (2, 8, 0),
    "pillow": (13, 0, 0),
    "filelock": (4, 2, 1),
}
TODAY = "2026-10-22"

_spec = importlib.util.spec_from_file_location("audit_gate", SCRIPT)
audit_gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit_gate)


def vuln(advisory_id: str, fix: str = "13.0.0") -> dict:
    return {"id": advisory_id, "fix_versions": [fix], "aliases": [], "description": "d"}


def report(*deps: dict) -> dict:
    return {"dependencies": [*deps, {"name": "click", "version": "8.5.0", "vulns": []}]}


def pillow(*ids: str) -> dict:
    return {"name": "pillow", "version": "12.3.0", "vulns": [vuln(i) for i in ids]}


def exc(advisory_id: str, *, package: str = "pillow", review_by: str = "2026-11-20") -> dict:
    return {"id": advisory_id, "package": package, "reason": "capped", "reviewBy": review_by}


def locked_version(lock: Path, package: str) -> tuple[int, ...]:
    match = re.search(rf"^{package}==([\d.]+) ", lock.read_text(encoding="utf-8"), re.MULTILINE)
    assert match, f"{package} is not pinned in {lock.name}"
    return tuple(int(part) for part in match.group(1).split("."))


class TestEvaluate:
    def test_excepted_advisory_passes(self) -> None:
        lines, failures, excepted = audit_gate.evaluate(
            report(pillow("CVE-A")), [exc("CVE-A")], TODAY
        )

        assert failures == 0
        assert excepted == 1
        assert any(
            line.startswith("EXCEPTED pillow 12.3.0 CVE-A (fix: 13.0.0) reviewBy=2026-11-20")
            for line in lines
        )
        assert lines[-1].strip() == "1 advisories found, 1 excepted, 0 failing."

    def test_expired_exception_fails(self) -> None:
        lines, failures, excepted = audit_gate.evaluate(
            report(pillow("CVE-A")), [exc("CVE-A", review_by="2026-10-20")], TODAY
        )

        assert (failures, excepted) == (1, 0)
        assert (
            "FAIL EXPIRED pillow 12.3.0 CVE-A -- exception reviewBy 2026-10-20 has passed" in lines
        )

    def test_exception_expiring_today_still_holds(self) -> None:
        _, failures, excepted = audit_gate.evaluate(
            report(pillow("CVE-A")), [exc("CVE-A", review_by=TODAY)], TODAY
        )

        assert (failures, excepted) == (0, 1)

    def test_unexcepted_advisory_fails_even_with_pillow_exceptions_present(self) -> None:
        certifi = {
            "name": "certifi",
            "version": "2026.7.22",
            "vulns": [vuln("PYSEC-2026-4320", "2026.10.19")],
        }
        lines, failures, excepted = audit_gate.evaluate(
            report(pillow("CVE-A"), certifi), [exc("CVE-A")], TODAY
        )

        assert (failures, excepted) == (1, 1)
        assert "FAIL UNEXCEPTED certifi 2026.7.22 PYSEC-2026-4320 (fix: 2026.10.19)" in lines

    def test_unused_exception_fails(self) -> None:
        lines, failures, excepted = audit_gate.evaluate(
            report(pillow("CVE-A")), [exc("CVE-A"), exc("CVE-GONE")], TODAY
        )

        assert (failures, excepted) == (1, 1)
        assert "FAIL UNUSED exception CVE-GONE -- no longer reported; delete it" in lines

    def test_exception_for_wrong_package_does_not_suppress(self) -> None:
        lines, failures, excepted = audit_gate.evaluate(
            report(pillow("CVE-A")), [exc("CVE-A", package="certifi")], TODAY
        )

        assert (failures, excepted) == (1, 0)
        assert any(
            line.startswith("FAIL UNEXCEPTED pillow 12.3.0 CVE-A")
            and "exception is for package certifi, not pillow" in line
            for line in lines
        )

    def test_package_match_is_name_normalised(self) -> None:
        dep = {"name": "Typing_Extensions", "version": "4.0", "vulns": [vuln("CVE-A")]}

        _, failures, excepted = audit_gate.evaluate(
            report(dep), [exc("CVE-A", package="typing-extensions")], TODAY
        )

        assert (failures, excepted) == (0, 1)

    def test_alias_does_not_match_an_exception(self) -> None:
        dep = pillow("CVE-NEW")
        dep["vulns"][0]["aliases"] = ["GHSA-old"]

        lines, failures, _ = audit_gate.evaluate(report(dep), [exc("GHSA-old")], TODAY)

        assert failures == 2
        assert "FAIL UNEXCEPTED pillow 12.3.0 CVE-NEW (fix: 13.0.0)" in lines
        assert "FAIL UNUSED exception GHSA-old -- no longer reported; delete it" in lines

    def test_advisory_without_a_fix_version_reports_none(self) -> None:
        dep = {"name": "pillow", "version": "1", "vulns": [{"id": "CVE-A", "fix_versions": []}]}

        lines, _, _ = audit_gate.evaluate(report(dep), [], TODAY)

        assert "FAIL UNEXCEPTED pillow 1 CVE-A (fix: none)" in lines

    def test_skipped_dependency_is_noted_not_failed(self) -> None:
        skipped = {"name": "localpkg", "skip_reason": "Dependency not found on PyPI"}

        lines, failures, _ = audit_gate.evaluate(report(skipped), [], TODAY)

        assert failures == 0
        assert "SKIPPED localpkg ?: Dependency not found on PyPI" in lines
        assert lines[-1].strip() == "0 advisories found, 1 skipped, 0 excepted, 0 failing."

    def test_clean_report_with_no_exceptions_passes(self) -> None:
        lines, failures, excepted = audit_gate.evaluate(report(), [], TODAY)

        assert (failures, excepted) == (0, 0)
        assert lines[-1].strip() == "0 advisories found, 0 excepted, 0 failing."


class TestLoadExceptions:
    def write(self, tmp_path: Path, payload: object) -> Path:
        path = tmp_path / "exceptions.json"
        path.write_text(json.dumps(payload))
        return path

    def test_valid_file_loads(self, tmp_path: Path) -> None:
        entries = [exc("CVE-A"), exc("CVE-B")]

        assert audit_gate.load_exceptions(self.write(tmp_path, entries)) == entries

    @pytest.mark.parametrize(
        ("payload", "message"),
        [
            ({"id": "CVE-A"}, "expected a JSON array"),
            ([{"id": "CVE-A", "package": "pillow"}], '"reviewBy"'),
            ([exc("CVE-A", review_by="soon")], '"reviewBy"'),
            ([exc("CVE-A", review_by="2026-13-45")], '"reviewBy"'),
            ([{"package": "pillow", "reviewBy": "2026-11-20"}], '"id"'),
            ([exc("")], '"id"'),
            ([exc("CVE A")], '"id"'),
            ([{"id": "CVE-A", "reviewBy": "2026-11-20"}], '"package"'),
            (["CVE-A"], '"id"'),
            ([exc("CVE-A"), exc("CVE-A")], "duplicate"),
        ],
        ids=[
            "not-array",
            "missing-reviewBy",
            "non-date-reviewBy",
            "impossible-date",
            "missing-id",
            "empty-id",
            "whitespace-id",
            "missing-package",
            "non-object-entry",
            "duplicate-id",
        ],
    )
    def test_malformed_file_raises(self, tmp_path: Path, payload: object, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            audit_gate.load_exceptions(self.write(tmp_path, payload))


class TestCommittedExceptions:
    def test_committed_file_holds_only_the_reviewed_exceptions(self) -> None:
        entries = audit_gate.load_exceptions(COMMITTED_EXCEPTIONS)

        assert [(e["id"], e["package"], e["reviewBy"]) for e in entries] == [
            ("CVE-2026-137940", "pillow", "2027-01-22")
        ]

    def test_committed_entries_are_fully_documented_with_valid_dates(self) -> None:
        for entry in audit_gate.load_exceptions(COMMITTED_EXCEPTIONS):
            assert entry["reason"]
            assert entry["upstream"]
            assert audit_gate._is_iso_date(entry["addedOn"])
            assert audit_gate._is_iso_date(entry["reviewBy"])
            assert entry["addedOn"] < entry["reviewBy"]


class TestLockfileFloors:
    @pytest.mark.parametrize("lock_name", ["requirements.lock", "requirements-dev.lock"])
    def test_requirements_locks_pin_patched_network_dependencies(self, lock_name: str) -> None:
        lock = EMBEDDER_DIR / lock_name

        for package, floor in LOCK_FLOORS.items():
            assert locked_version(lock, package) >= floor, f"{package} below patched {floor}"

    def test_audit_runs_without_pip_so_hashed_locks_need_no_ensurepip(self) -> None:
        assert "--disable-pip" in audit_gate.AUDIT_ARGV
        assert "--no-deps" in audit_gate.AUDIT_ARGV


class TestEndToEnd:
    def run(self, tmp_path: Path, exceptions: list[dict]) -> subprocess.CompletedProcess[str]:
        report_path = tmp_path / "report.json"
        report_path.write_text(json.dumps(report(pillow("CVE-A", "CVE-B"))))
        exceptions_path = tmp_path / "exceptions.json"
        exceptions_path.write_text(json.dumps(exceptions))
        env = {"AUDIT_JSON_FILE": str(report_path), "AUDIT_EXCEPTIONS_FILE": str(exceptions_path)}
        return subprocess.run(
            [sys.executable, str(SCRIPT)], env=env, capture_output=True, text=True, check=False
        )

    def test_excepted_report_exits_zero(self, tmp_path: Path) -> None:
        proc = self.run(
            tmp_path, [exc("CVE-A", review_by="2999-01-01"), exc("CVE-B", review_by="2999-01-01")]
        )

        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "OVERRIDE: AUDIT_JSON_FILE=" in proc.stdout
        assert "OVERRIDE: AUDIT_EXCEPTIONS_FILE=" in proc.stdout
        assert "2 advisories found, 2 excepted, 0 failing." in proc.stdout

    def test_empty_exceptions_exits_one(self, tmp_path: Path) -> None:
        proc = self.run(tmp_path, [])

        assert proc.returncode == 1
        assert "FAIL UNEXCEPTED pillow 12.3.0 CVE-A" in proc.stdout
        assert "2 advisories found, 0 excepted, 2 failing." in proc.stdout

    def test_expired_exception_exits_one(self, tmp_path: Path) -> None:
        proc = self.run(
            tmp_path, [exc("CVE-A", review_by="2000-01-01"), exc("CVE-B", review_by="2999-01-01")]
        )

        assert proc.returncode == 1
        assert "FAIL EXPIRED pillow 12.3.0 CVE-A" in proc.stdout

    def test_malformed_exceptions_file_is_fatal(self, tmp_path: Path) -> None:
        proc = self.run(tmp_path, {"not": "an array"})

        assert proc.returncode == 1
        assert "FATAL:" in proc.stderr
        assert "advisories found" not in proc.stdout


class TestLivePipAuditFailClosed:
    """No AUDIT_JSON_FILE: the script runs `pip-audit` from PATH, here a fake shell script."""

    def run(
        self, tmp_path: Path, *, fake: str | None, exceptions: list[dict] | None = None
    ) -> subprocess.CompletedProcess[str]:
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        if fake is not None:
            exe = bin_dir / "pip-audit"
            exe.write_text(f"#!/bin/sh\n{fake}\n")
            exe.chmod(0o755)
        env = {"PATH": str(bin_dir)}
        if exceptions is not None:
            exceptions_path = tmp_path / "exceptions.json"
            exceptions_path.write_text(json.dumps(exceptions))
            env["AUDIT_EXCEPTIONS_FILE"] = str(exceptions_path)
        return subprocess.run(
            [sys.executable, str(SCRIPT)], env=env, capture_output=True, text=True, check=False
        )

    @staticmethod
    def emit(payload: object, exit_code: int) -> str:
        return f"printf '%s' {shlex.quote(json.dumps(payload))}\nexit {exit_code}"

    def assert_fatal(self, proc: subprocess.CompletedProcess[str], message: str) -> None:
        assert proc.returncode == 1, proc.stdout + proc.stderr
        assert "FATAL:" in proc.stderr
        assert message in proc.stderr
        assert "advisories found" not in proc.stdout

    def test_exit_one_with_empty_stdout_is_fatal(self, tmp_path: Path) -> None:
        self.assert_fatal(
            self.run(tmp_path, fake="exit 1", exceptions=[]), "produced no JSON report"
        )

    def test_exit_two_with_valid_json_is_fatal(self, tmp_path: Path) -> None:
        fake = self.emit(report(pillow("CVE-A")), 2)

        proc = self.run(tmp_path, fake=fake, exceptions=[exc("CVE-A", review_by="2999-01-01")])

        self.assert_fatal(proc, "pip-audit exited 2 without a usable report")

    def test_non_json_stdout_with_exit_zero_is_fatal(self, tmp_path: Path) -> None:
        proc = self.run(tmp_path, fake="echo 'not json'", exceptions=[])

        self.assert_fatal(proc, "produced no JSON report")

    def test_missing_pip_audit_binary_is_fatal(self, tmp_path: Path) -> None:
        self.assert_fatal(self.run(tmp_path, fake=None, exceptions=[]), "pip-audit")

    def test_exit_one_with_no_vulnerabilities_is_fatal(self, tmp_path: Path) -> None:
        fake = self.emit(report(), 1)

        self.assert_fatal(
            self.run(tmp_path, fake=fake, exceptions=[]),
            "exited 1 but its report lists no vulnerabilities",
        )

    def test_report_without_dependencies_list_is_fatal(self, tmp_path: Path) -> None:
        report_path = tmp_path / "report.json"
        report_path.write_text(json.dumps({"foo": 1}))
        exceptions_path = tmp_path / "exceptions.json"
        exceptions_path.write_text("[]")
        env = {"AUDIT_JSON_FILE": str(report_path), "AUDIT_EXCEPTIONS_FILE": str(exceptions_path)}

        proc = subprocess.run(
            [sys.executable, str(SCRIPT)], env=env, capture_output=True, text=True, check=False
        )

        self.assert_fatal(proc, 'no "dependencies" list')

    def test_exit_one_with_excepted_vuln_passes(self, tmp_path: Path) -> None:
        fake = self.emit(report(pillow("CVE-A")), 1)

        proc = self.run(tmp_path, fake=fake, exceptions=[exc("CVE-A", review_by="2999-01-01")])

        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "1 advisories found, 1 excepted, 0 failing." in proc.stdout
        assert "OVERRIDE: AUDIT_JSON_FILE" not in proc.stdout

    def test_exit_one_with_unexcepted_vuln_fails(self, tmp_path: Path) -> None:
        fake = self.emit(report(pillow("CVE-A")), 1)

        proc = self.run(tmp_path, fake=fake, exceptions=[])

        assert proc.returncode == 1
        assert "FAIL UNEXCEPTED pillow 12.3.0 CVE-A" in proc.stdout
