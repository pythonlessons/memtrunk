"""Checks on how ``knob_defaults`` is put together from its topic modules.

A later group of a dict union overrides an earlier one without an error, so repeats need a test.
"""

from __future__ import annotations

from collections import Counter
from types import ModuleType

import pytest

from memtrunk_memory.shared import (
    knob_defaults,
    knob_defaults_consolidation,
    knob_defaults_ingest,
    knob_defaults_lifecycle,
    knob_defaults_recall,
    knob_defaults_recall_content,
    knob_defaults_recall_limits,
)


def test_no_key_is_in_two_groups() -> None:
    counts = Counter(key for group in knob_defaults.KNOB_DEFAULT_GROUPS for key in group)

    assert [key for key, count in counts.items() if count > 1] == []


@pytest.mark.parametrize(
    "module",
    [
        knob_defaults_consolidation,
        knob_defaults_ingest,
        knob_defaults_lifecycle,
        knob_defaults_recall,
        knob_defaults_recall_content,
        knob_defaults_recall_limits,
    ],
)
def test_every_group_of_a_topic_module_is_composed(module: ModuleType) -> None:
    groups = [value for name, value in vars(module).items() if name.endswith("_KNOB_DEFAULTS")]

    assert groups
    assert all(any(g is c for c in knob_defaults.KNOB_DEFAULT_GROUPS) for g in groups)
