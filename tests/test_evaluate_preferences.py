"""The learned-vs-saved evaluation script: small run, same conclusions."""

from __future__ import annotations

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "evaluate_preferences", Path(__file__).resolve().parent.parent / "scripts" / "evaluate_preferences.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def test_learning_beats_saved_preferences_on_future_arrivals():
    homes = [ev.Household(weeks=6, noise=0.1, seed=s) for s in range(3)]
    score = {s: sum(ev.rates(h.score(s))["right"] for h in homes) / 3 for s in ev.STRATEGIES}
    assert score["learned"] > score["saved"] + 0.2
    assert score["learned"] <= score["habit"] + 0.02        # can't beat the habit it's learning
    assert ev.rates(homes[0].score("nothing"))["wrong"] == 0  # doing nothing is never *wrong*, only missed


def test_future_arrivals_are_after_the_history():
    h = ev.Household(weeks=4, noise=0.1, seed=0)
    assert max(w for w, _, _ in h.history) < min(w for w, _, _ in h.future)


def test_too_little_history_means_no_model():
    h = ev.Household(weeks=1, noise=0.1, seed=0)
    if len(h.history) < ev.MIN_SAMPLES:
        assert h.models == {}
        assert ev.rates(h.score("learned")) == ev.rates(h.score("nothing"))
