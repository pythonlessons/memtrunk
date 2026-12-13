"""``environment_is_restored_after_each_module`` gives each module the environment of its start."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

LEAKER = textwrap.dedent(
    """
    import os


    def test_leaves_a_new_a_changed_and_a_deleted_variable():
        os.environ["ENV_RESTORE_NEW"] = "left"
        os.environ["ENV_RESTORE_CHANGED"] = "changed"
        del os.environ["ENV_RESTORE_DELETED"]
    """
)
WITNESS = textwrap.dedent(
    """
    import os


    def test_sees_the_environment_of_the_start():
        assert "ENV_RESTORE_NEW" not in os.environ
        assert os.environ["ENV_RESTORE_CHANGED"] == "original"
        assert os.environ["ENV_RESTORE_DELETED"] == "original"
    """
)
CONFTEST = "from tests.environment_support import environment_is_restored_after_each_module  # noqa: F401\n"


def test_a_module_that_changes_the_environment_does_not_change_it_for_the_next_module(
    tmp_path: Path,
) -> None:
    (tmp_path / "conftest.py").write_text(CONFTEST)
    (tmp_path / "test_a_leaker.py").write_text(LEAKER)
    (tmp_path / "test_b_witness.py").write_text(WITNESS)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "ENV_RESTORE_"))}
    env |= {
        "ENV_RESTORE_CHANGED": "original",
        "ENV_RESTORE_DELETED": "original",
        "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
    }
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "--rootdir", str(tmp_path), "-p", "no:cacheprovider"]
        + ["-q", "test_a_leaker.py", "test_b_witness.py"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "2 passed" in done.stdout
