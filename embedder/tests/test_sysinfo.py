"""sysinfo: stdlib /proc + cgroup v2 readers, no psutil.

Every reader degrades to None per-value rather than raising — mirrors the
gateway's system-metrics gauge collection and its all-sources-failing behavior.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from embedder_service import sysinfo


class TestReadProcess:
    def test_all_none_when_proc_files_missing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(sysinfo, "_PROC_STATUS", tmp_path / "no-status")
        monkeypatch.setattr(sysinfo, "_PROC_STAT", tmp_path / "no-stat")

        assert sysinfo.read_process() == {
            "rssBytes": None,
            "cpuUserSec": None,
            "cpuSystemSec": None,
        }

    def test_parses_rss_and_cpu_times(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        status = tmp_path / "status"
        status.write_text("Name:\tpython3\nVmRSS:\t    2048 kB\n")
        stat = tmp_path / "stat"
        # After rpartition(")")[2].split(): index 0=state ... 11=utime, 12=stime.
        stat.write_text("12345 (python3) S 1 1 1 0 -1 0 0 0 0 0 500 200\n")
        monkeypatch.setattr(sysinfo, "_PROC_STATUS", status)
        monkeypatch.setattr(sysinfo, "_PROC_STAT", stat)

        out = sysinfo.read_process()

        assert out["rssBytes"] == 2048 * 1024
        assert out["cpuUserSec"] == pytest.approx(500 / sysinfo._CLOCK_TICKS)
        assert out["cpuSystemSec"] == pytest.approx(200 / sysinfo._CLOCK_TICKS)

    def test_missing_vmrss_line_leaves_rss_none(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        status = tmp_path / "status"
        status.write_text("Name:\tpython3\n")
        monkeypatch.setattr(sysinfo, "_PROC_STATUS", status)
        monkeypatch.setattr(sysinfo, "_PROC_STAT", tmp_path / "no-stat")

        assert sysinfo.read_process()["rssBytes"] is None


class TestReadCgroup:
    def test_all_none_when_cgroup_missing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(sysinfo, "_CGROUP", tmp_path / "no-cgroup")

        assert sysinfo.read_cgroup() == {
            "memCurrentBytes": None,
            "memMaxBytes": None,
            "memPeakBytes": None,
            "cpuUsageSec": None,
            "cpuQuota": None,
        }

    def test_parses_memory_and_cpu_counters(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        cgroup = tmp_path / "cgroup"
        cgroup.mkdir()
        (cgroup / "memory.current").write_text("104857600\n")
        (cgroup / "memory.max").write_text("209715200\n")
        (cgroup / "memory.peak").write_text("150994944\n")
        (cgroup / "cpu.stat").write_text("usage_usec 5000000\nnr_periods 10\n")
        (cgroup / "cpu.max").write_text("150000 100000\n")
        monkeypatch.setattr(sysinfo, "_CGROUP", cgroup)

        out = sysinfo.read_cgroup()

        assert out["memCurrentBytes"] == 104857600
        assert out["memMaxBytes"] == 209715200
        assert out["memPeakBytes"] == 150994944
        assert out["cpuUsageSec"] == pytest.approx(5.0)
        assert out["cpuQuota"] == pytest.approx(1.5)

    def test_memory_max_literal_returns_none(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        cgroup = tmp_path / "cgroup"
        cgroup.mkdir()
        (cgroup / "memory.max").write_text("max\n")
        monkeypatch.setattr(sysinfo, "_CGROUP", cgroup)

        assert sysinfo.read_cgroup()["memMaxBytes"] is None

    def test_cpu_max_unlimited_returns_none_quota(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        cgroup = tmp_path / "cgroup"
        cgroup.mkdir()
        (cgroup / "cpu.max").write_text("max 100000\n")
        monkeypatch.setattr(sysinfo, "_CGROUP", cgroup)

        assert sysinfo.read_cgroup()["cpuQuota"] is None


def test_no_cpu_percent_function() -> None:
    """The embedder reports cumulative counters only — the gateway sampler
    derives every rate, so this dead code must not come back."""
    assert not hasattr(sysinfo, "cpu_percent")
