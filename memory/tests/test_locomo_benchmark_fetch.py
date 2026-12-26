"""``fetch_dataset.sh`` and ``collect_env.py``."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from tests import locomo_benchmark_support as support

support.require_folder()
collect = support.load_script("collect_env")

SCRIPT = support.SCRIPTS / "fetch_dataset.sh"
PINNED = (support.SCRIPTS / "locomo10.sha256").read_text(encoding="utf-8")


def fetch(script_dir: Path, target: Path, source: Path | None) -> subprocess.CompletedProcess[str]:
    env = {**os.environ}
    if source is not None:
        env["MEMTRUNK_LOCOMO_URL"] = source.as_uri()
    return subprocess.run(
        ["bash", str(script_dir / "fetch_dataset.sh"), "--dir", str(target)],
        env=env, capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip


@pytest.fixture
def pinned_copy(tmp_path: Path) -> tuple[Path, Path]:
    """A copy of the script with the pin of a small file, so that the tests need no download."""
    scripts = tmp_path / "benchmarks" / "locomo" / "scripts"
    scripts.mkdir(parents=True)
    shutil.copy(SCRIPT, scripts / "fetch_dataset.sh")
    shared = tmp_path / "benchmarks" / "_shared"
    shared.mkdir()
    shutil.copy(support.SHARED / "fetch_dataset.sh", shared / "fetch_dataset.sh")
    good = tmp_path / "good.json"
    good.write_text('{"small": "file"}', encoding="utf-8")
    digest = hashlib.sha256(good.read_bytes()).hexdigest()
    (scripts / "locomo10.sha256").write_text(f"{digest}  locomo10.json\n", encoding="utf-8")
    return scripts, good


def test_the_pin_is_a_sha256sum_line() -> None:
    digest, name = PINNED.split()
    assert len(digest) == 64 and int(digest, 16) >= 0
    assert name == "locomo10.json"


def test_a_matching_download_is_written(pinned_copy: tuple[Path, Path], tmp_path: Path) -> None:
    scripts, good = pinned_copy
    result = fetch(scripts, tmp_path / "data", good)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "data" / "locomo10.json").read_bytes() == good.read_bytes()
    assert "CC BY-NC 4.0" in result.stdout
    assert "https://creativecommons.org/licenses/by-nc/4.0/" in result.stdout
    assert "https://github.com/snap-research/locomo" in result.stdout


def test_a_hash_mismatch_is_refused_and_writes_nothing(
    pinned_copy: tuple[Path, Path], tmp_path: Path
) -> None:
    scripts, _ = pinned_copy
    bad = tmp_path / "bad.json"
    bad.write_text('{"changed": "file"}', encoding="utf-8")
    result = fetch(scripts, tmp_path / "data", bad)
    assert result.returncode == 1
    assert "SHA-256 mismatch" in result.stderr
    assert not (tmp_path / "data" / "locomo10.json").exists()


def test_the_real_pin_refuses_a_small_file(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    result = fetch(support.SCRIPTS, tmp_path / "data", bad)
    assert result.returncode == 1
    assert "SHA-256 mismatch" in result.stderr
    assert not (tmp_path / "data" / "locomo10.json").exists()


def test_a_file_that_is_already_right_needs_no_download(
    pinned_copy: tuple[Path, Path], tmp_path: Path
) -> None:
    scripts, good = pinned_copy
    target = tmp_path / "data"
    target.mkdir()
    shutil.copy(good, target / "locomo10.json")
    result = fetch(scripts, target, tmp_path / "absent.json")
    assert result.returncode == 0
    assert "dataset ok" in result.stdout and "downloading" not in result.stdout


@support.needs_git
def test_a_directory_in_a_work_tree_that_git_does_not_ignore_is_refused(
    pinned_copy: tuple[Path, Path], tmp_path: Path
) -> None:
    scripts, good = pinned_copy
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    result = fetch(scripts, repo / "data", good)
    assert result.returncode == 1
    assert "git does not ignore it" in result.stderr
    (repo / ".gitignore").write_text("data/\n", encoding="utf-8")
    assert fetch(scripts, repo / "data", good).returncode == 0


def test_an_unknown_option_is_refused(tmp_path: Path) -> None:
    result = subprocess.run(
        ["bash", str(SCRIPT), "--nope"], capture_output=True, text=True, check=False
    )
    assert result.returncode == 2


def test_the_environment_report_has_the_documented_parts() -> None:
    report = collect.collect()
    assert {"python", "packages", "system", "git", "hashes"} <= report.keys()
    prompts = report["hashes"]["prompts"]
    assert {"reader_v2", "reader_v3", "reader_product", "judge"} <= prompts.keys()
    assert all(len(value) == 16 for value in prompts.values())
    assert report["hashes"]["gate_weights"]
    assert all(len(value) == 16 for value in report["hashes"]["gate_weights"].values())
    assert report["git"]["dirty"] in (True, False, None)


def test_the_environment_report_names_no_user_and_no_path() -> None:
    text = json.dumps(collect.collect())
    assert str(Path.home()) not in text
    assert "/Us" + "ers/" not in text and "/ho" + "me/" not in text


def test_the_environment_report_goes_to_a_file(tmp_path: Path) -> None:
    target = tmp_path / "env.json"
    assert collect.main(["--out", str(target)]) == 0
    assert json.loads(target.read_text(encoding="utf-8"))["python"]
