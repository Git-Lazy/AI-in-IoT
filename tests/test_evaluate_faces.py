"""The face evaluation's replay of the pipeline's 3-of-5 vote."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from app.vision.recognizer import Match

spec = importlib.util.spec_from_file_location(
    "evaluate_faces", Path(__file__).resolve().parent.parent / "scripts" / "evaluate_faces.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def m(pid):
    return Match(person_id=pid, name="x" if pid else "unknown", distance=0.3)


def test_three_of_five_agreeing_frames_decide():
    assert ev.vote([m(1), m(None), m(1), m(1)]) == (1, 3)


def test_scattered_matches_never_settle():
    assert ev.vote([m(1), m(None), m(None), m(2), m(1), m(None), m(None), m(2)]) == (None, None)


def test_old_frames_fall_out_of_the_window():
    # Two early matches, then three unknowns push them out; one more match isn't enough.
    assert ev.vote([m(1), m(1), m(None), m(None), m(None), m(None), m(1)]) == (None, None)
