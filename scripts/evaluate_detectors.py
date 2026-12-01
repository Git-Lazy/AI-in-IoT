"""YOLO vs. the motion baseline, on the same footage.

    python scripts/evaluate_detectors.py

Replays the face-evaluation clips through both person detectors the backend
can run (DETECTOR_BACKEND=yolo / motion), at the pipeline's frame rate:

  * clips of the enrolled person (data/eval/<name>/<condition>/): someone is in
    view, so every frame *should* have a detection; in "walk-in" clips the
    person is only in view part of the time, so those are reported separately;
  * empty-room clips (data/eval/_empty/): any detection is a false alarm.

Also counts how many "person detected" events the pipeline would publish per
clip (YOLO: one per new track; motion has no tracks, so one per second while
anything moves) -- that's what drives alerts and the event log.

The motion detector is warmed up on an empty-room clip first, so it starts the
way it would live: with a learned background and nobody in it.
Writes results/detectors/. Clips stay in data/ (gitignored).
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from app.config import settings  # noqa: E402
from app.vision.detector import MotionDetector, YoloDetector  # noqa: E402

EVAL = ROOT / "data" / "eval"
OUT = ROOT / "results" / "detectors"
VIDEO = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
ARRIVAL = {"walk-in"}                # the person enters during the clip
DETECTORS = ("yolo", "motion")
UNTRACKED_EVENT_GAP = 1.0            # pipeline: at most one untracked event per second

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"  # YOLO (the system) / motion (the baseline)


def frames(path: Path) -> list:
    """The frames the pipeline would process, at CAMERA_FPS."""
    cap = cv2.VideoCapture(str(path))
    step = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 15) / settings.camera_fps))
    out, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            out.append(frame)
        i += 1
    cap.release()
    return out


def events(per_frame: list[list], fps: float) -> int:
    """How many PERSON_DETECTED events the pipeline publishes for this sequence.

    per_frame: per frame, the track IDs detected (None = untracked)."""
    seen, n, last_untracked = set(), 0, -1e9
    for i, ids in enumerate(per_frame):
        t = i / fps
        for tid in ids:
            if tid is None:
                if t - last_untracked > UNTRACKED_EVENT_GAP:
                    n, last_untracked = n + 1, t
            elif tid not in seen:
                seen.add(tid)
                n += 1
    return n


def make(kind: str, warmup: list):
    if kind == "yolo":
        return YoloDetector(settings.yolo_model_path, settings.detection_confidence)   # fresh tracker
    det = MotionDetector()
    for f in warmup:
        det.detect(f)
    return det


def score(kind: str, clip: list, warmup: list) -> dict:
    det = make(kind, warmup)
    ids, ms = [], []
    for f in clip:
        t0 = time.perf_counter()
        found = det.detect(f)
        ms.append((time.perf_counter() - t0) * 1000)
        ids.append([d.track_id for d in found if d.label in ("person", "motion")])
    hit = [bool(x) for x in ids]
    first = next((i for i, h in enumerate(hit) if h), None)
    return {"frames": len(clip), "detected": sum(hit), "events": events(ids, settings.camera_fps),
            "first_s": None if first is None else first / settings.camera_fps,
            "ms": statistics.median(ms[1:] or ms)}     # skip the first call (model warm-up)


def run(name: str) -> list[dict]:
    you = EVAL / name.lower().replace(" ", "_")
    empty = sorted(f for f in (EVAL / "_empty").glob("*") if f.suffix.lower() in VIDEO)
    if not empty:
        sys.exit("need at least one empty-room clip in data/eval/_empty/ (record_eval_clip.py --empty)")
    empty_frames = [frames(f) for f in empty]
    clips = [(c.name, f) for c in sorted(d for d in you.iterdir() if d.is_dir())
             for f in sorted(c.iterdir()) if f.suffix.lower() in VIDEO]
    rows = []
    for cond, f in clips:
        fr = frames(f)
        for kind in DETECTORS:
            rows.append({"clip": f.name, "condition": cond, "detector": kind,
                         **score(kind, fr, empty_frames[0])})
            print(f"  {kind:6} {cond:8} {rows[-1]['detected']}/{rows[-1]['frames']} frames, "
                  f"{rows[-1]['events']} event(s)")
    for k, (f, fr) in enumerate(zip(empty, empty_frames)):
        warm = empty_frames[(k + 1) % len(empty_frames)] if len(empty) > 1 else fr[: len(fr) // 2]
        test = fr if len(empty) > 1 else fr[len(fr) // 2:]
        for kind in DETECTORS:
            rows.append({"clip": f.name, "condition": "empty", "detector": kind, **score(kind, test, warm)})
            print(f"  {kind:6} empty    {rows[-1]['detected']}/{rows[-1]['frames']} frames, "
                  f"{rows[-1]['events']} event(s)")
    return rows


def totals(rows, kind, pred):
    rs = [r for r in rows if r["detector"] == kind and pred(r)]
    return {"clips": len(rs), "frames": sum(r["frames"] for r in rs), "detected": sum(r["detected"] for r in rs),
            "events": sum(r["events"] for r in rs),
            "ms": statistics.median(r["ms"] for r in rs) if rs else 0}


def pct(a, b):
    return "–" if not b else f"{a / b:.0%}"


def write(rows: list[dict], name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    present = lambda r: r["condition"] not in ARRIVAL | {"empty"}   # noqa: E731
    arrive = lambda r: r["condition"] in ARRIVAL                     # noqa: E731
    empty = lambda r: r["condition"] == "empty"                      # noqa: E731
    T = {k: {"present": totals(rows, k, present), "arrive": totals(rows, k, arrive),
             "empty": totals(rows, k, empty), "all": totals(rows, k, lambda r: True)} for k in DETECTORS}
    y, m = T["yolo"], T["motion"]

    L = ["# Person detection: YOLO vs. motion baseline", "",
         f"Same clips, same frame rate ({settings.camera_fps}/s), both detectors exactly as the backend runs them "
         f"(`yolo11n`, confidence {settings.detection_confidence:g}; OpenCV MOG2 background subtraction, "
         "warmed up on an empty room).", "",
         "| | YOLO11 | Motion baseline |", "|---|---|---|",
         f"| **{name} in view**: frames with a detection | {pct(y['present']['detected'], y['present']['frames'])} "
         f"| {pct(m['present']['detected'], m['present']['frames'])} |",
         f"| **{name} walks in and out** ({y['arrive']['clips']} clip): frames flagged | "
         f"{y['arrive']['detected']} of {y['arrive']['frames']} | {m['arrive']['detected']} of {m['arrive']['frames']} |",
         f"| **Empty room**: frames with a false detection | {pct(y['empty']['detected'], y['empty']['frames'])} "
         f"({y['empty']['detected']} of {y['empty']['frames']}) | {pct(m['empty']['detected'], m['empty']['frames'])} "
         f"({m['empty']['detected']} of {m['empty']['frames']}) |",
         f"| **Empty room**: false \"person detected\" events | {y['empty']['events']} | {m['empty']['events']} |",
         f"| \"Person detected\" events while {name} stood in view (ideally 1 per clip) | {y['present']['events']} over "
         f"{y['present']['clips']} clips | {m['present']['events']} over {m['present']['clips']} clips |",
         f"| Time per frame (CPU, median) | {y['all']['ms']:.0f} ms | {m['all']['ms']:.1f} ms |",
         f"| Knows it's a *person* (not a pet, a curtain, a light change) | yes | no |",
         f"| Tracks one person across frames (needed for face voting, door lines) | yes | no |", "",
         "## By condition", "",
         "| Condition | YOLO frames detected | Motion frames detected | YOLO events | Motion events |",
         "|---|---|---|---|---|"]
    for cond in dict.fromkeys(r["condition"] for r in rows):
        a = totals(rows, "yolo", lambda r: r["condition"] == cond)
        b = totals(rows, "motion", lambda r: r["condition"] == cond)
        L.append(f"| {cond} | {pct(a['detected'], a['frames'])} | {pct(b['detected'], b['frames'])} "
                 f"| {a['events']} | {b['events']} |")
    L += ["", "*Events:* ideally 1 per clip with a person (one person, one appearance) and 0 for an empty room. "
              "YOLO publishes one per new track; motion has no identity, so it publishes one per second while "
              "anything moves.",
          "", "## Caveats", "",
          f"- One person, one room, a few clips (about {y['all']['frames']} frames per detector). Indicative, not precise.",
          "- Walk-in clips have no frame-by-frame ground truth (the person is only in view for part of the clip), "
          "so they are left out of the detection rate; compare the frames flagged by each detector.",
          "- One empty-room clip: the motion detector warms up on its first half and is scored on the second.",
          "- Motion is scored generously: a moving blob counts as a detection even if it isn't the person.",
          "", "Generated by `scripts/evaluate_detectors.py`.", ""]
    (OUT / "summary.md").write_text("\n".join(L), encoding="utf-8")
    chart(rows)
    print("\n".join(L))


def chart(rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10})
    conds = list(dict.fromkeys(r["condition"] for r in rows))
    ev = {k: [totals(rows, k, lambda r: r["condition"] == c and r["detector"] == k)["events"] for c in conds]
          for k in DETECTORS}
    labels = [{"empty": "empty room", "walk-in": "walk in\nand out"}.get(c, c) for c in conds]

    fig, ax = plt.subplots(figsize=(9, 4.8), facecolor=SURFACE)
    x = np.arange(len(conds))
    wd = 0.36
    for j, (k, color, label) in enumerate((("yolo", BLUE, "YOLO11"), ("motion", ORANGE, "Motion baseline"))):
        bars = ax.bar(x + (j - 0.5) * (wd + 0.03), ev[k], wd, color=color, label=label, zorder=2)
        for b, v in zip(bars, ev[k]):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.3, str(v), ha="center", va="bottom",
                    fontsize=9, color=INK2)
    end = len(conds) - 1.5 if conds[-1] == "empty" else len(conds) - 0.5     # stop before the empty room
    ax.hlines(1, -0.5, end, color=INK2, linewidth=1, linestyle=(0, (4, 3)), zorder=1,
              label="ideal: one person = one event")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, max(ev["motion"] + ev["yolo"]) * 1.15 + 1)
    ax.set_ylabel('"Person detected" events per clip', color=INK2)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=10, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Motion fires an event every second; YOLO fires one per person", loc="left",
                 fontsize=14, color=INK, pad=26, fontweight="bold")
    ax.text(0, 1.02, "Same 15-22 s clips, same frame rate · each event is a log entry the rules engine reacts to",
            transform=ax.transAxes, fontsize=10, color=INK2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, handlelength=3, frameon=False, fontsize=9, labelcolor=INK2)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.82, bottom=0.2)
    fig.savefig(OUT / "events.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="Samuel")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    print("Comparing detectors...")
    write(run(args.name), args.name)
    print(f"Wrote {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
