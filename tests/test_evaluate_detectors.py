"""The detector comparison counts events the way the pipeline publishes them."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from evaluate_detectors import events  # noqa: E402


def test_one_event_per_new_track():
    assert events([[1], [1], [1, 2], [2], []], fps=10) == 2


def test_untracked_detections_fire_at_most_once_a_second():
    assert events([[None]] * 25, fps=10) == 3          # t = 0, 1.1, 2.2 s
    assert events([[None], [], [None]], fps=10) == 1
