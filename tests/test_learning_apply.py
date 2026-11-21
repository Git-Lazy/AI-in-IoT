"""Learned preferences, piece 3: acting on what was learned when someone arrives."""

from __future__ import annotations

import asyncio
from datetime import datetime

import pytest

from app.config import settings
from app.db import session_scope
from app.db.models import Device, PreferenceSample
from app.events import Event, EventType, bus
from app.learning import LEAVE, demo
from app.learning.model import learner
from tests.test_platform import _setup_house, client  # noqa: F401  (fixture)

WEEKDAY_EVENING = datetime(2026, 11, 18, 20, 0).astimezone()     # a Wednesday, 8pm local
WEEKDAY_MORNING = datetime(2026, 11, 18, 9, 0).astimezone()
# Generated history depends on its dates; pin them so results don't change day to day.
SEED_UNTIL = datetime(2026, 11, 17, 23, 0).astimezone()


@pytest.fixture
def heard(monkeypatch):
    """Everything the house says (notifications) and the preferences_applied events."""
    from app.notifications import notifier

    out = {"messages": [], "applied": []}
    monkeypatch.setattr(notifier, "send", lambda msg, *a, **kw: out["messages"].append(msg))

    async def grab(event):
        out["applied"].append(event.payload)

    bus.subscribe(grab, {EventType.PREFERENCES_APPLIED})
    return out


def _indoor(temp: float) -> None:
    with session_scope() as s:
        sensor = s.get(Device, "sensor.living_room_temp")
        sensor.state = {**(sensor.state or {}), "temperature": temp}


def _arrive(person_id: int, when: datetime, name: str = "Sam") -> None:
    asyncio.run(bus.publish(Event(type=EventType.PRESENCE_ARRIVED, source="vision:front_door",
                                  person_id=person_id, payload={"name": name}, timestamp=when)))


def _states(client) -> dict:
    return {d["id"]: d["state"] for d in client.get("/api/devices").json()}


def _learned_house(client) -> dict:
    ids = _setup_house(client)
    demo.seed(ids["sam"], weeks=6, now=SEED_UNTIL)
    learner.train()
    return ids


def test_arrival_applies_confident_learned_settings_and_says_why(client, heard):
    ids = _learned_house(client)
    _indoor(84)
    _arrive(ids["sam"], WEEKDAY_EVENING)

    s = _states(client)
    assert s["light.living_room"] == {**s["light.living_room"], "state": "ON", "brightness": 60}
    assert s["light.entry"]["brightness"] == 100 and s["light.entry"]["state"] == "ON"
    assert s["thermostat.main"]["mode"] == "cool"
    assert s["switch.tv"]["state"] == "ON"

    [payload] = heard["applied"]
    living = next(a for a in payload["applied"] if a["device"] == "Living Room Light")
    assert living["learned"] and living["because"] == ["after 6pm", "on a weekday"]
    assert living["confidence"] >= settings.learning_min_confidence
    assert "you usually do this after 6pm, on a weekday" in heard["messages"][-1]


def test_learned_leave_alone_means_nothing_happens(client, heard):
    ids = _learned_house(client)
    _indoor(71)
    _arrive(ids["sam"], WEEKDAY_MORNING)

    s = _states(client)
    # Before: the no-preferences default would have switched lights on. Now the
    # model knows Sam leaves them off on weekday mornings.
    assert s["light.living_room"]["state"] == "OFF" and s["light.entry"]["state"] == "OFF"
    assert s["switch.tv"]["state"] == "OFF" and s["thermostat.main"]["mode"] == "off"
    assert heard["applied"] == []


def test_saved_preference_beats_learned(client, heard):
    ids = _learned_house(client)
    client.put(f"/api/admin/people/{ids['sam']}/preferences/light.living_room",
               json={"payload": {"brightness": 40}}, headers=ids["admin"])
    _arrive(ids["sam"], WEEKDAY_EVENING)

    assert _states(client)["light.living_room"]["brightness"] == 40
    living = next(a for a in heard["applied"][0]["applied"] if a["device"] == "Living Room Light")
    assert living == {"saved": True, "device": "Living Room Light", "wording": "on at 40%"}


def test_unsure_guess_is_held_back(client, heard):
    ids = _setup_house(client)
    with session_scope() as s:                       # TV on 6 of 10 arrivals: a coin flip, nearly
        for i in range(10):
            s.add(PreferenceSample(
                person_id=ids["sam"], before={},
                features={"hour": 20, "weekend": 0, "temp_f": 72, "others_home": 0},
                labels={"switch.tv": "ON" if i < 6 else LEAVE},
            ))
    learner.train()
    _arrive(ids["sam"], WEEKDAY_EVENING)

    assert _states(client)["switch.tv"]["state"] == "OFF"
    [payload] = heard["applied"]
    assert payload["unsure"][0]["device"] == "TV" and payload["unsure"][0]["confidence"] == 0.6


def test_learned_settings_respect_permissions(client, heard):
    ids = _setup_house(client)
    demo.seed(ids["kid"], weeks=6, now=SEED_UNTIL)
    learner.train()
    _indoor(84)
    _arrive(ids["kid"], WEEKDAY_EVENING, name="Kid")

    s = _states(client)
    assert s["light.living_room"]["state"] == "ON"            # children may use lights
    assert s["thermostat.main"]["mode"] == "off"              # ...but not the AC
    assert "Not allowed: AC" in heard["messages"][-1]


def test_learning_can_be_switched_off(client, heard, monkeypatch):
    ids = _learned_house(client)
    monkeypatch.setattr(settings, "learning_apply", False)
    _indoor(71)
    _arrive(ids["sam"], WEEKDAY_MORNING)
    # Back to the old default: lights on, nothing learned applied.
    assert _states(client)["light.entry"]["state"] == "ON"
    assert not any(a.get("learned") for p in heard["applied"] for a in p["applied"])
