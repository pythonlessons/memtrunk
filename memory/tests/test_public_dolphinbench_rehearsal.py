"""Kill-and-resume rehearsal of the DolphinBench runner. It uses the real runner and the real apps.

The model is a loopback stub in its own process, so no test makes a paid call or any external
network call. The rehearsal needs a DolphinBench clone and it is slow, so it runs only when
``DOLPHINBENCH_ROOT`` names the clone and ``DOLPHINBENCH_REHEARSAL`` is ``1``. Run one scenario at
a time. Each scenario starts the detached chain through the command line, kills or stops it, and
checks the files on disk. A full ingestion has 13,539 sessions, so every scenario stops the run
after a few dozen interactions. Every child process starts with an empty environment plus a short
list of names. The key is a marker string, and the last check of each scenario looks for it in
every file and every recorded command line.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest

CLONE = os.environ.get("DOLPHINBENCH_ROOT")
if not CLONE or os.environ.get("DOLPHINBENCH_REHEARSAL") != "1":
    pytest.skip(
        "the kill-and-resume rehearsal needs DOLPHINBENCH_ROOT (the clone) and DOLPHINBENCH_REHEARSAL=1",
        allow_module_level=True,
    )
pytest.importorskip("mcp", reason="the real app servers need the mcp package")
pytest.importorskip("yaml", reason="the official runner needs PyYAML")

from memtrunk_benchmarks.dolphinbench import adapter, ledger, rundir, runs  # noqa: E402

KEY = "MARKER-rehearsal-key-7f3a91c2d0"
SERVER = Path(__file__).with_name("dolphinbench_rehearsal_server.py")
MODEL = "claude-haiku-5-5"
CALL_NANO = 100 * 100 + 20 * 500 + 10 * 100 + 5 * 125
ROWS_PER_INTERACTION = 2
NO_ARGUMENT_TOOLS = ("list_inbox", "list_open_prs", "list_invoices")
STAGE_NAMES = ("harness.runner", "dolphinbench.partial_run")


def _pairs(text: str) -> list[tuple[int, int, str]]:
    rows = []
    for line in text.splitlines():
        pid, pgid, command = line.split(None, 2)
        rows.append((int(pid), int(pgid), command))
    return rows


class Rehearsal:
    """One scenario: a stub process, a run directory, the commands and the process checks."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.work = root / "work"
        self.home = root / "home"
        self.run_root = root / "run"
        self.output = self.run_root / "output"
        self.config = self.run_root / "run.yaml"
        self.stub_dir = root / "stub"
        self.log = self.stub_dir / "requests.jsonl"
        for folder in (self.work, self.home, self.stub_dir):
            folder.mkdir(parents=True)
        self.stub: subprocess.Popen[bytes] | None = None
        self.port = 0
        self.argvs: list[list[str]] = []
        self.snapshots: list[str] = []
        self.notes: list[str] = []
        self.started = time.monotonic()
        self.baseline = {pid for pid, _, _ in self._table() if "mock_mcp/server.py" in _}

    def env(self, *, model_names: bool = False) -> dict[str, str]:
        names = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(self.home),
            "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "MEMTRUNK_MEMORY_EXTENSIONS": "off",
            "MEMORY_EMBEDDING_PROVIDER": "none",
            "MEMORY_RERANKER_PROVIDER": "none",
        }
        if model_names:
            names |= {
                "MEMTRUNK_DOLPHINBENCH_BASE_URL": f"http://127.0.0.1:{self.port}",
                "MEMTRUNK_DOLPHINBENCH_API_KEY": KEY,
            }
        return names

    def _table(self) -> list[tuple[int, int, str]]:
        done = subprocess.run(
            ["ps", "-axo", "pid=,pgid=,command="],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
            env=self.env(),
            cwd=self.work,
        )
        return _pairs(done.stdout)

    def processes(self) -> list[tuple[int, int, str]]:
        """The processes of this run: the chain, its stage and the app servers."""
        found = [
            row
            for row in self._table()
            if row[0] != os.getpid()
            and (str(self.run_root) in row[2] or "mock_mcp/server.py" in row[2])
            and row[0] not in self.baseline
        ]
        self.snapshots += [f"{pid} {pgid} {command}" for pid, pgid, command in found]
        return found

    def stages(self) -> list[tuple[int, int, str]]:
        return [
            row
            for row in self.processes()
            if any(name in row[2] for name in STAGE_NAMES) and "run_dolphinbench.sh" not in row[2]
        ]

    def start_stub(self, *, delay: float, tool_every: int = 0) -> None:
        command = [sys.executable, str(SERVER), "--port-file", str(self.stub_dir / "port")]
        command += ["--log", str(self.log), "--delay", str(delay), "--tool-every", str(tool_every)]
        for name in NO_ARGUMENT_TOOLS:
            command += ["--tool", name]
        self.stub = subprocess.Popen(
            command,
            env=self.env(),
            cwd=self.work,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )

        def listening() -> bool:
            text = (self.stub_dir / "port").read_text() if (self.stub_dir / "port").exists() else ""
            self.port = int(text) if text.isdigit() else 0
            return bool(self.port)

        self.wait(listening, 15, "the stub to listen")

    def cli(
        self, *args: str, model_names: bool = True, timeout: float = 60
    ) -> subprocess.CompletedProcess[str]:
        command = [sys.executable, "-m", "memtrunk_benchmarks.dolphinbench", *args]
        self.argvs.append(command)
        return subprocess.run(
            command,
            env=self.env(model_names=model_names),
            cwd=self.work,
            capture_output=True,
            text=True,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
            check=False,
        )

    def init(self) -> None:
        done = self.cli("init", "--dolphinbench", str(CLONE), "--run-dir", str(self.run_root))
        assert done.returncode == 0, done.stderr

    def start(self, budget: str = "5") -> subprocess.CompletedProcess[str]:
        done = self.cli(
            "run",
            "--config",
            str(self.config),
            "--budget-usd",
            budget,
            "--yes",
            "--grading",
            "partial",
        )
        assert done.returncode == 0, done.stdout + done.stderr
        return done

    def wait(self, check: Callable[[], bool], seconds: float, what: str, step: float = 0.2) -> None:
        deadline = time.monotonic() + seconds
        while not check():
            if time.monotonic() > deadline:
                pytest.fail(f"gave up after {seconds} s waiting for {what}\n{self.log_tail()}")
            time.sleep(step)

    def log_tail(self) -> str:
        path = self.output / "run.log"
        return (
            "\n".join(path.read_text(errors="replace").splitlines()[-12:]) if path.exists() else ""
        )

    def evidence(self) -> list[Path]:
        return sorted(self.output.glob("ingestion/*/*.json"))

    def markers(self) -> list[Path]:
        return sorted(self.output.glob("ingestion/*/*.inflight"))

    def state(self) -> dict[str, Any]:
        path = self.output / "state.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def chain_pid(self) -> int:
        return int(os.readlink(self.output / ".run.lock"))

    def requests(self) -> list[dict[str, Any]]:
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text().splitlines() if line]

    def gone(self, pids: Sequence[int], seconds: float = 8) -> None:
        def check() -> bool:
            alive = {pid for pid, _, _ in self._table()}
            return not alive & set(pids)

        self.wait(check, seconds, f"processes {list(pids)} to end")

    def kill_group(self) -> list[tuple[int, int, str]]:
        """SIGKILL the whole process group of the chain, like a machine crash."""
        group = os.getpgid(self.chain_pid())
        os.killpg(group, signal.SIGKILL)
        self.wait(lambda: not [r for r in self._table() if r[1] == group], 8, "the group to end")
        time.sleep(1.0)
        return self.processes()

    def mark(self, text: str) -> None:
        self.notes.append(text)

    def rows(self) -> list[dict[str, Any]]:
        lines = (self.output / "ledger.jsonl").read_text().splitlines()
        return [json.loads(line) for line in lines]

    def cleanup(self) -> None:
        for _ in range(5):
            if not (alive := self.processes()):
                break
            for pid, _, _ in alive:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)
            time.sleep(0.5)
        if self.stub is not None and self.stub.poll() is None:
            self.stub.terminate()
            try:
                self.stub.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.stub.kill()
                self.stub.wait(timeout=5)


@pytest.fixture
def rehearsal(tmp_path: Path, request: pytest.FixtureRequest) -> Iterator[Rehearsal]:
    scenario = Rehearsal(tmp_path)
    try:
        yield scenario
    finally:
        seconds = time.monotonic() - scenario.started
        scenario.cleanup()
        left = scenario.processes()
        reporter = request.config.pluginmanager.get_plugin("terminalreporter")
        lines = [f"[rehearsal] {request.node.name}: wall time {seconds:.1f} s", *scenario.notes]
        if reporter is not None:
            reporter.write_line("")
            for line in lines:
                reporter.write_line(line)
        assert not left, f"processes left after cleanup: {left}"


def valid_evidence(files: Sequence[Path]) -> dict[str, dict[str, Any]]:
    """Every evidence file as JSON, by persona and id. Two files for one interaction fail."""
    found: dict[str, dict[str, Any]] = {}
    for path in files:
        data = json.loads(path.read_text())
        assert {"settings", "row", "attempts"} <= set(data), path
        key = f"{path.parent.name}/{path.stem}"
        assert key not in found, f"evidence twice for {key}"
        assert data["row"]["session_id"] == path.stem
        found[key] = data
    return found


def captured(output: Path) -> dict[str, dict[str, int]]:
    """The captured turns of each persona store, counted for each session."""
    result: dict[str, dict[str, int]] = {}
    for database in sorted(output.glob("memtrunk/stores/*/benchmark.db")):
        query = "SELECT sessionId, count(*) FROM memory_capture_turn GROUP BY sessionId"
        with contextlib.closing(
            sqlite3.connect(f"file:{database}?mode=ro", uri=True)
        ) as connection:
            result[database.parent.name] = dict(connection.execute(query).fetchall())
    return result


def assert_no_secret(scenario: Rehearsal) -> None:
    needle = KEY.encode()
    hits = [
        str(path)
        for folder in (scenario.root,)
        for path in folder.rglob("*")
        if path.is_file() and path.name != "port" and needle in path.read_bytes()
    ]
    assert not hits, f"the key marker is in files: {hits}"
    assert not any(KEY in part for argv in scenario.argvs for part in argv)
    assert not any(KEY in line for line in scenario.snapshots)


def worst_case_nano() -> int:
    price = ledger.price_of(MODEL)
    return ledger.worst_case_nano(MODEL, price.long_prompt_tokens + 1, runs.MAX_TOKENS)


def interrupted_rows(scenario: Rehearsal) -> list[dict[str, Any]]:
    return [
        r for r in scenario.rows() if r["basis"] == "worst_case" and r["error"] == "interrupted"
    ]


def ledger_invariants(scenario: Rehearsal) -> int:
    """The ledger parses, its total adds up and the adapter reports the same total."""
    rows = scenario.rows()
    total = sum(row["cost_nano"] for row in rows)
    harness = adapter.MemTrunkHarness({}, scenario.output)
    assert round(harness.total_cost_usd("ingestion") * ledger.NANO) == total
    assert round(rundir.spent_usd(rows) * ledger.NANO) == total
    return total


def status_text(scenario: Rehearsal) -> str:
    done = scenario.cli("status", "--config", str(scenario.config), model_names=False)
    assert done.returncode == 0, done.stderr
    return done.stdout


def count_reached(scenario: Rehearsal, number: int) -> Callable[[], bool]:
    return lambda: len(scenario.evidence()) >= number


@pytest.mark.timeout(150)
def test_a_crash_and_resume(rehearsal: Rehearsal) -> None:
    """Two crashes with SIGKILL and a graceful stop, with a reconcile after each crash."""
    scenario = rehearsal
    scenario.start_stub(delay=0.3)
    scenario.init()
    scenario.start()
    scenario.wait(count_reached(scenario, 20), 60, "20 evidence files")
    fingerprint = (scenario.output / "run.json").read_text()
    kills = 0
    cleared = 0

    for round_number in (1, 2):
        if round_number == 2:
            scenario.wait(
                lambda: len(scenario.requests()) > len(scenario.evidence()),
                20,
                "a request in flight",
                step=0.02,
            )
        leftovers = scenario.kill_group()
        kills += 1
        scenario.mark(f"round {round_number}: processes after kill -9 of the group: {leftovers}")
        files = scenario.evidence()
        valid_evidence(files)
        markers = scenario.markers()
        scenario.mark(
            f"round {round_number}: evidence files {len(files)}, markers {len(markers)}, "
            f"returned files without evidence "
            f"{sum(not p.with_suffix('.json').exists() for p in scenario.output.glob('ingestion/*/*.returned'))}"
        )
        text = status_text(scenario)
        assert "chain process: none is running" in text
        assert f"markers of uncertain interactions: {len(markers)}" in text
        taken = {n: c for per in captured(scenario.output).values() for n, c in per.items()}
        for marker in markers:
            rows = [r for r in scenario.rows() if r["interaction"] == marker.stem]
            scenario.mark(
                f"round {round_number}: marker {marker.stem} has {len(rows)} ledger rows and "
                f"{taken.get(f'ingestion-{marker.parent.name}-{marker.stem}', 0)} captured turns; "
                f"stub requests {len(scenario.requests())} for {len(files)} evidence files"
            )
        assert "WARNING" not in text

        if round_number == 1:
            scenario.start()
            if markers:
                scenario.wait(
                    lambda: scenario.state().get("status") == "failed", 60, "the marker stop"
                )
                assert "Uncertain interaction" in scenario.log_tail()
                scenario.mark(
                    "round 1: log line on a leftover marker: "
                    + next(
                        line
                        for line in scenario.log_tail().splitlines()
                        if "Uncertain interaction" in line
                    )
                )
            else:
                scenario.cli("stop", "--config", str(scenario.config))

        listing = scenario.cli("reconcile", "--config", str(scenario.config), model_names=False)
        assert listing.returncode == 0, listing.stderr
        assert f"markers of uncertain interactions: {len(markers)}" in listing.stdout
        before = len(interrupted_rows(scenario))
        done = scenario.cli(
            "reconcile", "--config", str(scenario.config), "--clear-interrupted", model_names=False
        )
        assert done.returncode == 0, done.stderr
        added = interrupted_rows(scenario)[before:]
        assert len(added) == len(markers)
        assert {r["interaction"] for r in added} == {m.stem for m in markers}
        assert all(r["cost_nano"] == worst_case_nano() for r in added)
        assert not scenario.markers()
        cleared += len(added)
        scenario.mark(f"round {round_number}: worst-case rows added by reconcile: {len(added)}")

        reached = len(scenario.evidence()) + 20
        scenario.start()
        if round_number == 1:
            scenario.wait(count_reached(scenario, reached), 70, "20 more evidence files")

    scenario.wait(
        count_reached(scenario, len(scenario.evidence()) + 3), 45, "3 more evidence files"
    )
    stopped = scenario.cli(
        "stop", "--config", str(scenario.config), "--wait", "30", model_names=False
    )
    assert stopped.returncode == 0, stopped.stdout + stopped.stderr
    assert scenario.state()["status"] == "stopped"
    final_markers = scenario.markers()
    scenario.mark(
        f"graceful stop: markers left {len(final_markers)}, stage processes {scenario.stages()}"
    )
    stops = 1
    if final_markers:
        assert "reconcile --clear-interrupted" in stopped.stdout, stopped.stdout
        scenario.start()
        scenario.wait(lambda: scenario.state().get("status") == "failed", 60, "the marker stop")
        assert "Uncertain interaction" in scenario.log_tail()
        before = len(interrupted_rows(scenario))
        done = scenario.cli(
            "reconcile", "--config", str(scenario.config), "--clear-interrupted", model_names=False
        )
        assert done.returncode == 0, done.stderr
        cleared += len(interrupted_rows(scenario)) - before
        scenario.start()
        scenario.wait(
            count_reached(scenario, len(scenario.evidence()) + 2), 45, "2 more evidence files"
        )
        again = scenario.cli(
            "stop", "--config", str(scenario.config), "--wait", "30", model_names=False
        )
        assert again.returncode == 0, again.stdout + again.stderr
        stops += 1
        final_markers = scenario.markers()
        scenario.mark(f"second graceful stop: markers left {len(final_markers)}")

    files = scenario.evidence()
    found = valid_evidence(files)
    assert (scenario.output / "run.json").read_text() == fingerprint
    total = ledger_invariants(scenario)
    rows = scenario.rows()
    usage = [r for r in rows if r["basis"] == "usage"]
    asked = scenario.requests()
    assert len(interrupted_rows(scenario)) == cleared
    assert total >= len(asked) * CALL_NANO
    assert 0 <= len(asked) - len(usage) <= kills + stops
    assert total == len(usage) * CALL_NANO + cleared * worst_case_nano()

    counts = captured(scenario.output)
    sessions = {f"ingestion-{key.replace('/', '-')}": key for key in found}
    taken = {name: n for per_persona in counts.values() for name, n in per_persona.items()}
    assert all(taken.get(name) == ROWS_PER_INTERACTION for name in sessions), taken
    extra = sorted(set(taken) - set(sessions))
    marker_sessions = {f"ingestion-{m.parent.name}-{m.stem}" for m in final_markers}
    cleared_sessions = {
        f"ingestion-{r['persona']}-{r['interaction']}" for r in interrupted_rows(scenario)
    }
    assert set(extra) <= marker_sessions | cleared_sessions
    assert all(taken[name] <= ROWS_PER_INTERACTION for name in extra)
    scenario.mark(
        f"evidence {len(files)}, captured sessions {len(taken)}, extra captures {extra}, "
        f"ledger rows {len(rows)} ({len(usage)} usage), stub requests {len(asked)}, "
        f"total {total / ledger.NANO:.6f} USD"
    )
    assert_no_secret(scenario)


@pytest.mark.timeout(150)
def test_b_chain_only_kill(rehearsal: Rehearsal) -> None:
    """A kill -9 of the chain alone leaves an orphan stage. The commands must refuse and warn."""
    scenario = rehearsal
    scenario.start_stub(delay=0.1)
    scenario.init()
    scenario.start()
    scenario.wait(count_reached(scenario, 3), 60, "3 evidence files")
    chain = scenario.chain_pid()
    os.kill(chain, signal.SIGKILL)
    scenario.gone([chain])
    time.sleep(1.0)
    stages = scenario.stages()
    assert stages, "the stage did not survive the kill of the chain"
    scenario.mark(
        f"orphan stage processes after kill -9 of the chain: {[(p, c[-60:]) for p, _, c in stages]}"
    )
    seen = len(scenario.requests())
    scenario.wait(lambda: len(scenario.requests()) > seen, 20, "the orphan stage to keep asking")

    text = status_text(scenario)
    assert "chain process: none is running" in text
    assert runs.ORPHAN_WARNING in text
    refused = scenario.cli(
        "run",
        "--config",
        str(scenario.config),
        "--budget-usd",
        "5",
        "--yes",
        "--grading",
        "partial",
    )
    assert refused.returncode == 2
    assert "another process holds the ledger" in refused.stderr
    cleared = scenario.cli(
        "reconcile", "--config", str(scenario.config), "--clear-interrupted", model_names=False
    )
    assert cleared.returncode == 2
    assert "another process holds the ledger" in cleared.stderr
    scenario.mark(f"run refused with: {refused.stderr.strip()[:160]}")
    scenario.mark(f"reconcile --clear-interrupted refused with: {cleared.stderr.strip()[:160]}")

    for pid, _, _ in stages:
        os.kill(pid, signal.SIGKILL)
    scenario.gone([pid for pid, _, _ in stages])
    time.sleep(1.0)
    scenario.mark(f"processes after the stage kill: {scenario.processes()}")
    text = status_text(scenario)
    assert runs.ORPHAN_WARNING not in text
    markers = scenario.markers()
    scenario.mark(f"markers after the orphan kill: {len(markers)}")
    done = scenario.cli(
        "reconcile", "--config", str(scenario.config), "--clear-interrupted", model_names=False
    )
    assert done.returncode == 0, done.stderr
    assert not scenario.markers()
    reached = len(scenario.evidence()) + 3
    scenario.start()
    scenario.wait(count_reached(scenario, reached), 60, "the run to continue")
    stopped = scenario.cli(
        "stop", "--config", str(scenario.config), "--wait", "30", model_names=False
    )
    assert stopped.returncode == 0, stopped.stdout + stopped.stderr
    valid_evidence(scenario.evidence())
    ledger_invariants(scenario)
    assert_no_secret(scenario)


def budget_stop(scenario: Rehearsal, budget: str, fingerprint: str | None) -> str:
    """Start with a ceiling that must stop the run. Check the stop and clear the marker."""
    before = (len(scenario.requests()), len(scenario.evidence()))
    scenario.start(budget)
    scenario.wait(lambda: scenario.state().get("status") == "failed", 60, "the budget stop")
    assert scenario.state()["stage"] == "ingest"
    message = f"the ceiling of {float(budget):.4f} USD would pass"
    assert message in (scenario.output / "run.log").read_text(), scenario.log_tail()
    assert message in scenario.log_tail(), "the status log tail does not show the budget message"
    assert "stage ingest failed" in scenario.log_tail()
    asked, files, markers = scenario.requests(), scenario.evidence(), scenario.markers()
    rows = scenario.rows() if (scenario.output / "ledger.jsonl").exists() else []
    usage = [r for r in rows if r["basis"] == "usage"]
    assert len(asked) == len(usage) == len(files), (len(asked), len(usage), len(files))
    assert len(markers) == 1
    assert not [r for r in rows if r["interaction"] == markers[0].stem and r["basis"] == "usage"]
    scenario.mark(
        f"ceiling {budget}: stopped after {len(asked) - before[0]} new requests and "
        f"{len(files) - before[1]} new evidence files, marker {markers[0].stem}, ledger rows "
        f"{len(rows)}, spent {rundir.spent_usd(rows):.6f} USD"
    )
    done = scenario.cli(
        "reconcile", "--config", str(scenario.config), "--clear-interrupted", model_names=False
    )
    assert done.returncode == 0, done.stderr
    assert not scenario.markers()
    now = (scenario.output / "run.json").read_text()
    assert fingerprint is None or now == fingerprint
    return now


@pytest.mark.timeout(150)
def test_c_budget_stop(rehearsal: Rehearsal) -> None:
    """A ceiling stops the chain before a request. A larger ceiling resumes the same run."""
    scenario = rehearsal
    scenario.start_stub(delay=0.05)
    scenario.init()
    fingerprint = budget_stop(scenario, "0.0056", None)
    assert len(scenario.requests()) == 0, "a request left before the first refusal"
    assert len(interrupted_rows(scenario)) == 1

    later = f"{rundir.spent_usd(scenario.rows()) + 0.0062:.5f}"
    budget_stop(scenario, later, fingerprint)
    assert len(scenario.requests()) >= 1, "the second ceiling did not allow a request"
    assert len(interrupted_rows(scenario)) == 2

    reached = len(scenario.evidence()) + 5
    scenario.start("5")
    scenario.wait(
        count_reached(scenario, reached), 60, "the run to continue after the budget change"
    )
    assert (scenario.output / "run.json").read_text() == fingerprint
    assert scenario.state()["budget_usd"] == 5
    stopped = scenario.cli(
        "stop", "--config", str(scenario.config), "--wait", "30", model_names=False
    )
    assert stopped.returncode == 0, stopped.stdout + stopped.stderr
    valid_evidence(scenario.evidence())
    ledger_invariants(scenario)
    assert_no_secret(scenario)


def captured_without_evidence(scenario: Rehearsal) -> list[str]:
    """The ids of interactions whose turn is in the store while no evidence file exists."""
    done = {f"ingestion-{path.parent.name}-{path.stem}" for path in scenario.evidence()}
    taken = {n: c for per in captured(scenario.output).values() for n, c in per.items()}
    return sorted(
        name for name, rows in taken.items() if rows >= ROWS_PER_INTERACTION and name not in done
    )


@pytest.mark.timeout(150)
def test_a2_replay_after_capture(rehearsal: Rehearsal) -> None:
    """A kill after the memory capture and before the evidence must not capture the turn twice."""
    scenario = rehearsal
    scenario.start_stub(delay=0.05)
    scenario.init()
    scenario.start()
    scenario.wait(count_reached(scenario, 3), 60, "3 evidence files")
    scenario.wait(lambda: bool(captured_without_evidence(scenario)), 60, "a capture", step=0.003)
    scenario.kill_group()
    names = captured_without_evidence(scenario)
    markers = scenario.markers()
    assert names, "the evidence file arrived before the kill"
    assert {f"ingestion-{m.parent.name}-{m.stem}" for m in markers} == set(names)
    stuck = markers[0].stem
    stuck_rows = [r for r in scenario.rows() if r["interaction"] == stuck]
    scenario.mark(
        f"killed after the capture of {stuck}: ledger rows {[r['basis'] for r in stuck_rows]}, "
        f"evidence file: {markers[0].with_suffix('.json').exists()}, "
        f"returned file: {markers[0].with_suffix('.returned').exists()}"
    )
    done = scenario.cli(
        "reconcile", "--config", str(scenario.config), "--clear-interrupted", model_names=False
    )
    assert done.returncode == 0, done.stderr
    scenario.start()
    scenario.wait(lambda: markers[0].with_suffix(".json").exists(), 60, "the replay of the marker")
    scenario.wait(
        count_reached(scenario, len(scenario.evidence()) + 2), 45, "2 more evidence files"
    )
    stopped = scenario.cli(
        "stop", "--config", str(scenario.config), "--wait", "30", model_names=False
    )
    assert stopped.returncode == 0, stopped.stdout + stopped.stderr
    found = valid_evidence(scenario.evidence())
    taken = {n: c for per in captured(scenario.output).values() for n, c in per.items()}
    assert taken[f"ingestion-{markers[0].parent.name}-{stuck}"] == ROWS_PER_INTERACTION
    assert all(
        taken.get(f"ingestion-{key.replace('/', '-')}") == ROWS_PER_INTERACTION for key in found
    )
    rows = scenario.rows()
    usage = [r for r in rows if r["basis"] == "usage"]
    total = ledger_invariants(scenario)
    assert total == len(usage) * CALL_NANO + len(interrupted_rows(scenario)) * worst_case_nano()
    scenario.mark(
        f"replay of {stuck}: captured rows {taken[f'ingestion-{markers[0].parent.name}-{stuck}']}, "
        f"usage rows for it {len([r for r in usage if r['interaction'] == stuck])}, "
        f"total {total / ledger.NANO:.6f} USD"
    )
    assert_no_secret(scenario)


@pytest.mark.timeout(150)
def test_d_tool_bridge(rehearsal: Rehearsal) -> None:
    """The model asks for an app tool. The real app server answers through the thread bridge."""
    scenario = rehearsal
    scenario.start_stub(delay=0.05, tool_every=2)
    scenario.init()
    scenario.start()
    scenario.wait(count_reached(scenario, 6), 60, "6 evidence files")
    stopped = scenario.cli(
        "stop", "--config", str(scenario.config), "--wait", "30", model_names=False
    )
    assert stopped.returncode == 0, stopped.stdout + stopped.stderr
    found = valid_evidence(scenario.evidence())
    called = {
        key: [
            m for m in data["row"]["messages"] if m["role"] == "assistant" and m.get("tool_calls")
        ]
        for key, data in found.items()
    }
    with_calls = [key for key, turns in called.items() if turns]
    assert len(with_calls) >= 3, called
    for key in with_calls:
        data = found[key]
        names = [c["name"] for m in called[key] for c in m["tool_calls"]]
        assert set(names) <= set(NO_ARGUMENT_TOOLS)
        ids = {c["id"] for m in called[key] for c in m["tool_calls"]}
        results = [m for m in data["row"]["messages"] if m["role"] == "tool"]
        assert {m["tool_call_id"] for m in results} == ids
        assert all(m["content"] and not m["content"].startswith("ToolNotOffered") for m in results)
        assert [t["name"] for t in data["settings"]["tools"]], "the settings carry no tools"
        assert names[0] in {t["name"] for t in data["settings"]["tools"]}
        app_calls = data["row"].get("app_calls") or []
        assert [c["tool"] for c in app_calls] == names, (key, app_calls)
    logs = [
        p for p in scenario.output.glob("apps/*/ingestion/calls.jsonl") if p.read_text().strip()
    ]
    scenario.mark(
        f"interactions with a tool call: {len(with_calls)} of {len(found)}; "
        f"app logs with content: {len(logs)}; stub requests with a tool result: "
        f"{sum(r['tool_result'] for r in scenario.requests())}"
    )
    assert logs, "no app log shows a call"
    first = json.loads(logs[0].read_text().splitlines()[0])
    assert first["tool"] in NO_ARGUMENT_TOOLS
    assert any(r["tool_result"] for r in scenario.requests())
    ledger_invariants(scenario)
    assert_no_secret(scenario)
