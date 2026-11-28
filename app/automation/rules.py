"""The decision layer: events in, device commands and notifications out.

This is where the Capstone's central claim lives -- that an AI layer sitting
between vision and IoT can combine both into decisions neither could make alone.
Right now the rules are explicit and declarative. Weeks 6-7 extend this with
dwell-time logic, confidence gating, and LLM-assisted interpretation of ambiguous
events; keeping rules as data makes that extension additive.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable

from app import access, learning
from app.config import settings
from app.db import session_scope
from app.db.models import Device, EventLog, Person, Preference
from app.events import Event, EventType, bus
from app.iot import devices, mqtt_bridge
from app.notifications import notifier

log = logging.getLogger(__name__)


@dataclass
class Rule:
    name: str
    when: EventType
    condition: Callable[[Event], bool]
    action: Callable[[Event], Awaitable[None]]
    description: str = ""


# ----------------------------------------------------------------- persistence


async def log_event(event: Event) -> None:
    """Every event on the bus gets written to the database (MVP #6)."""
    with session_scope() as session:
        session.add(
            EventLog(
                type=event.type.value,
                source=event.source,
                payload=event.payload,
                confidence=event.confidence,
                person_id=event.person_id,
                device_id=event.device_id,
                timestamp=event.timestamp,
            )
        )


async def sync_device_state(event: Event) -> None:
    """Keep the devices table current from MQTT and simulator state reports."""
    if event.device_id is None:
        return
    state = {k: v for k, v in event.payload.items() if k != "kind"}
    with session_scope() as session:
        device = session.get(Device, event.device_id)
        if device is None:
            # An unknown device announced itself over MQTT: register it as real hardware.
            device = Device(
                id=event.device_id,
                name=event.device_id,
                kind=event.payload.get("kind", "sensor"),
                transport="mqtt",
            )
            session.add(device)
        elif device.transport == "simulated" and event.source.startswith("mqtt:"):
            # Real hardware (or a retained message) for a device we're still
            # simulating -- the simulator owns its state until the admin switches it.
            log.debug("ignoring MQTT state for simulated device %s", device.id)
            return
        device.state = state
        device.online = True
        device.last_update = event.timestamp


async def mirror_to_mqtt(event: Event) -> None:
    """Republish vision events so Home Assistant can subscribe to them."""
    if event.source.startswith("vision:"):
        mqtt_bridge.announce(event)


# ------------------------------------------------------------ presence tracking

def presence_timeout() -> timedelta:
    """How long without a sighting before we call someone "left".

    Without a door line, not being seen is the only clue, so it's short. With
    one, walking out is seen directly and the timeout is only a backup for exits
    the camera missed -- short would mark people "left" while they sit on the
    couch out of view.
    """
    minutes = (settings.door_presence_timeout_minutes if _door_cameras()
               else settings.presence_timeout_minutes)
    return timedelta(minutes=minutes)


async def track_presence(event: Event) -> None:
    """Turn repeated recognitions into arrive/leave transitions (MVP #5).

    A single recognition is noisy; a transition is meaningful. Debouncing here is
    the main defense against the false-positive problem named in the proposal.

    A camera with a door line doesn't turn sightings into arrivals: being in view
    of the entry camera isn't the same as coming home. There, only walking in
    across the line counts (arrive_through_door).
    """
    if event.person_id is None:
        return
    door_camera = event.payload.get("camera") in _door_cameras()

    with session_scope() as session:
        person = session.get(Person, event.person_id)
        if person is None:
            return

        now = event.timestamp
        was_home = person.is_home
        person.last_seen = now
        if not was_home and door_camera:
            return
        person.is_home = True
        name = person.name

    if not was_home:
        await bus.publish(
            Event(
                type=EventType.PRESENCE_ARRIVED,
                source=event.source,
                person_id=event.person_id,
                payload={"name": name},
            )
        )


async def arrive_through_door(event: Event) -> None:
    """Someone walked in across a door line: that's an arrival, with their name."""
    if event.person_id is None:
        return                      # nobody recognized -- see the unknown_entered rule
    with session_scope() as session:
        person = session.get(Person, event.person_id)
        if person is None:
            return
        was_home = person.is_home
        person.is_home = True
        person.last_seen = event.timestamp
        name = person.name

    if was_home:
        log.info("%s walked in but was already home", name)
        return
    await bus.publish(
        Event(
            type=EventType.PRESENCE_ARRIVED,
            source=event.source,
            person_id=event.person_id,
            confidence=event.confidence,
            payload={"name": name, "via": "door", "camera": event.payload.get("camera")},
        )
    )


async def leave_through_door(event: Event) -> None:
    """Someone walked out across a door line: they've left, right now.

    People leave with their back to the camera, so the track may never have
    shown a face. Then, if exactly one person is home and no camera can see
    them anywhere else, it must have been them (marked "guessed").
    """
    camera = event.payload.get("camera")
    person_id, guessed = event.person_id, False
    if person_id is None:
        person_id = _only_one_home()
        guessed = person_id is not None
        if person_id is None:
            log.info("someone walked out at %s; can't tell who", camera)
            return

    with session_scope() as session:
        person = session.get(Person, person_id)
        if person is None:
            return
        was_home = person.is_home
        person.is_home = False
        name = person.name

    if not was_home:
        return
    await bus.publish(
        Event(
            type=EventType.PRESENCE_LEFT,
            source=event.source,
            person_id=person_id,
            confidence=event.confidence,
            payload={"name": name, "via": "door", "camera": camera, "guessed": guessed},
        )
    )


def _only_one_home() -> int | None:
    from app.vision import cameras

    with session_scope() as session:
        home = [p.id for p in session.query(Person).filter(Person.is_home.is_(True))]
    if len(home) != 1:
        return None
    still_seen = {match.person_id for match, _ in cameras.present_anywhere()}
    return None if home[0] in still_seen else home[0]


def _door_cameras() -> set[str]:
    from app.vision.doorway import door_lines

    return set(door_lines())


async def expire_presence() -> None:
    """Mark people as gone once they haven't been seen for presence_timeout().

    Called on a timer by the scheduler in main.py.
    """
    cutoff = datetime.now(timezone.utc) - presence_timeout()
    departed: list[tuple[int, str]] = []

    with session_scope() as session:
        for person in session.query(Person).filter(Person.is_home.is_(True)).all():
            last = person.last_seen
            if last is None:
                continue
            if last.tzinfo is None:                     # SQLite drops tzinfo
                last = last.replace(tzinfo=timezone.utc)
            if last < cutoff:
                person.is_home = False
                departed.append((person.id, person.name))

    for person_id, name in departed:
        await bus.publish(
            Event(
                type=EventType.PRESENCE_LEFT,
                source="presence:timeout",
                person_id=person_id,
                payload={"name": name},
            )
        )


# ------------------------------------------------------------------ the rules


def _camera_room(event: Event) -> str:
    """Room of the camera that produced a vision event ("vision:<camera>")."""
    from app.vision import cameras

    camera = event.payload.get("camera") or event.source.removeprefix("vision:")
    return cameras.room_of(camera)


def _camera_snapshot(event: Event) -> bytes | None:
    """JPEG of what the event's camera sees right now, boxes drawn in."""
    import cv2

    from app.vision import cameras

    pipeline = cameras.get(event.payload.get("camera"))
    frame = pipeline.latest_preview() if pipeline else None
    if frame is None:
        return None
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return buf.tobytes() if ok else None


async def _command(device_id: str, payload: dict[str, Any], source: str, actor: str | None = None) -> bool:
    try:
        await devices.send(device_id, payload, source=source, actor=actor)
        return True
    except (LookupError, devices.CommandError) as exc:
        log.warning("automation skipped %s: %s", device_id, exc)
        return False


def _device_ids(kinds: tuple[str, ...], room: str | None = None) -> list[str]:
    with session_scope() as session:
        query = session.query(Device).filter(Device.kind.in_(kinds))
        if room:
            query = query.filter(Device.room == room)
        return [d.id for d in query]


@dataclass
class _Step:
    device_id: str
    payload: dict[str, Any]
    source: str                          # automation:arrival | automation:learned
    detail: dict[str, Any]               # what the feed shows about it


async def welcome_home(event: Event) -> None:
    """Set the house up for the person who just walked in.

    In order of authority:
      1. Saved preferences -- what they told us, always applied.
      2. Learned preferences -- what they usually do in this situation, applied
         only where the model beats "do the usual" and is confident (see
         learning.model). "Usually leaves it alone" counts: then nothing happens.
      3. Neither (nothing saved, nothing learned yet): lights on in the room
         where they were seen.
    Everything is limited to what the person is allowed to control.
    """
    from app.learning.model import learner
    from app.learning.samples import current_features, setting_of

    models = learner.models(event.person_id) if settings.learning_apply else []
    with session_scope() as session:
        person = session.get(Person, event.person_id)
        if person is None:
            return
        name = person.name
        saved = {p.device_id: p.payload for p in
                 session.query(Preference).filter(Preference.person_id == person.id)}
        features = current_features(session, person.id, event.timestamp)

        steps: list[_Step] = [
            _Step(d, payload, "automation:arrival", {"saved": True}) for d, payload in saved.items()
        ]
        unsure: list[dict[str, Any]] = []
        for model in models:
            if model.device_id in saved:
                continue
            guess = model.predict(features)
            device = session.get(Device, model.device_id)
            verdict = model.decide(guess)
            if verdict == "leave" or device is None:
                continue
            already = setting_of(device.kind, device.state or {}) == guess.setting
            info = {
                "device": device.name, "wording": guess.wording, "because": guess.because,
                "confidence": round(guess.confidence, 2), "support": guess.support,
            }
            if verdict == "unsure":
                unsure.append(info)
            elif not already:
                steps.append(_Step(model.device_id, learning.payload_for(device.kind, guess.setting),
                                   "automation:learned", {**info, "learned": True}))
        if not saved and not models:
            room = _camera_room(event)
            steps = [_Step(d, {"state": "ON"}, "automation:arrival", {"default": True})
                     for d in _device_ids(("light",), room)]

        plan: list[_Step] = []
        not_allowed: list[str] = []
        for step in steps:
            device = session.get(Device, step.device_id)
            if device is None:
                continue
            if access.can_control(session, person, device)[0]:
                step.detail.setdefault("device", device.name)
                step.detail.setdefault("wording", _wording(device.kind, device.state or {}, step.payload))
                plan.append(step)
            else:
                not_allowed.append(device.name)

    applied = [s.detail for s in plan if await _command(s.device_id, s.payload, s.source, name)]

    learned = [d for d in applied if d.get("learned")]
    message = f"Welcome home, {name}."
    if learned:
        message += " " + " ".join(
            f"{d['device']} {d['wording']} — you usually do this "
            f"{', '.join(d['because']) or 'when you get home'} "
            f"({round(d['confidence'] * d['support'])} of {d['support']} times)."
            for d in learned
        )
    from_saved = sum(1 for d in applied if d.get("saved"))
    if from_saved:
        message += f" Set {from_saved} device(s) to your saved preferences."
    if any(d.get("default") for d in applied):
        message += " Lights on."
    if not_allowed:
        message += f" Not allowed: {', '.join(not_allowed)}."
    notifier.send(message)

    if applied or unsure:
        await bus.publish(Event(
            type=EventType.PREFERENCES_APPLIED, source="automation:arrival",
            person_id=event.person_id,
            payload={"name": name, "applied": applied, "unsure": unsure, "features": features},
        ))


def _wording(kind: str, state: dict[str, Any], payload: dict[str, Any]) -> str:
    """A command in words ("on at 60%"), as the device will be once it's applied."""
    from app.learning.samples import LEARNABLE_KINDS, describe, setting_of

    try:
        after = {**state, **devices.normalize(kind, payload, state)}
    except devices.CommandError:
        after = {**state, **payload}
    if kind == "light" and str(after.get("state")).upper() == "ON":
        return f"on at {after.get('brightness', 100)}%"     # exact, not the learning bucket
    if kind in LEARNABLE_KINDS:
        return describe(kind, setting_of(kind, after))
    return str(after.get("state", "")).lower()


async def away_shutdown(event: Event) -> None:
    """Once the last person has left, switch off lights and plugs and the AC."""
    name = event.payload.get("name", "Someone")
    with session_scope() as session:
        anyone_home = session.query(Person).filter(Person.is_home.is_(True)).count() > 0
    if anyone_home:
        notifier.send(f"{name} left the house.")
        return

    for device_id in _device_ids(("light", "switch")):
        await _command(device_id, {"state": "OFF"}, "automation:away")
    for device_id in _device_ids(("thermostat",)):
        await _command(device_id, {"mode": "off"}, "automation:away")
    notifier.send(f"{name} left -- nobody is home. Lights and AC are off.")


async def unknown_at_door(event: Event) -> None:
    """Light up the room an unrecognized person is in, and raise an alert."""
    room = _camera_room(event)
    for device_id in _device_ids(("light",), room):
        await _command(device_id, {"state": "ON", "brightness": 100}, "automation:security")
    camera = event.payload.get("camera", "a camera")
    notifier.send(
        f"Unrecognized person at {camera}.",
        priority="high",
        title="Unknown person",
        image=_camera_snapshot(event) if settings.alert_snapshots else None,
        key=f"unknown:{camera}",
    )


async def unknown_entered(event: Event) -> None:
    """Someone came in through the door and wasn't recognized."""
    camera = event.payload.get("camera", "a camera")
    seen = "an unrecognized face" if event.payload.get("face") == "unknown" else "no face seen"
    notifier.send(
        f"Someone came in at {camera} ({seen}).",
        priority="high",
        title="Unknown person entered",
        image=_camera_snapshot(event) if settings.alert_snapshots else None,
        key=f"unknown:{camera}",         # shares the cooldown with unknown_at_door
    )


RULES: list[Rule] = [
    Rule(
        name="welcome_home",
        when=EventType.PRESENCE_ARRIVED,
        condition=lambda e: e.person_id is not None,
        action=welcome_home,
        description="Apply the arriving person's saved preferences (MVP #9).",
    ),
    Rule(
        name="away_shutdown",
        when=EventType.PRESENCE_LEFT,
        condition=lambda e: True,
        action=away_shutdown,
        description="Power down lights and AC once the last person leaves.",
    ),
    Rule(
        name="unknown_at_door",
        when=EventType.UNKNOWN_PERSON,
        condition=lambda e: True,
        action=unknown_at_door,
        description="Light the room and alert on an unrecognized face (MVP #7).",
    ),
    Rule(
        name="unknown_entered",
        when=EventType.PERSON_ENTERED,
        condition=lambda e: e.person_id is None,
        action=unknown_entered,
        description="Alert when someone walks in through a door without being recognized.",
    ),
]


async def evaluate_rules(event: Event) -> None:
    for rule in RULES:
        if rule.when != event.type:
            continue
        try:
            if rule.condition(event):
                log.info("rule fired: %s", rule.name)
                await rule.action(event)
        except Exception:
            log.exception("rule %s failed", rule.name)


# ---------------------------------------------------------------- registration


def register_handlers() -> None:
    """Wire every consumer onto the bus. Called once at startup."""
    bus.subscribe(log_event)
    bus.subscribe(sync_device_state, {EventType.DEVICE_STATE, EventType.SENSOR_READING})
    bus.subscribe(mirror_to_mqtt)
    bus.subscribe(track_presence, {EventType.PERSON_RECOGNIZED, EventType.PERSON_SEEN})
    bus.subscribe(arrive_through_door, {EventType.PERSON_ENTERED})
    bus.subscribe(leave_through_door, {EventType.PERSON_EXITED})
    # Before evaluate_rules: the learning snapshot must see the house as the
    # person found it, not after welcome_home / away_shutdown changed it.
    bus.subscribe(learning.on_arrival, {EventType.PRESENCE_ARRIVED})
    bus.subscribe(learning.on_left, {EventType.PRESENCE_LEFT})
    bus.subscribe(evaluate_rules)
    log.info("automation handlers registered (%d rules)", len(RULES))
