"""Record a short test clip for the face-recognition evaluation.

    python scripts/record_eval_clip.py --name Samuel --condition near
    python scripts/record_eval_clip.py --name Samuel --condition far --seconds 20 --source 1
    python scripts/record_eval_clip.py --empty                       # nobody in view

Saves to data/eval/<name>/<condition>/<timestamp>.mp4 (data/ is gitignored, so
clips never end up in the repo). Shows a preview; Q or ESC stops early.
Only record people who have agreed to it.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from app.config import settings  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", help="who is in the clip, e.g. Samuel")
    parser.add_argument("--condition", default="near",
                        help="near | far | dim | side | door | glasses ... (any label)")
    parser.add_argument("--empty", action="store_true", help="a clip with nobody in view")
    parser.add_argument("--seconds", type=float, default=15)
    parser.add_argument("--source", help="camera index or URL (default: CAMERA_SOURCE)")
    args = parser.parse_args()
    if not args.empty and not args.name:
        parser.error("--name is required (or --empty)")

    raw = args.source
    source = settings.camera_index_or_url if raw is None else (int(raw) if raw.isdigit() else raw)
    folder = ROOT / "data" / "eval" / ("_empty" if args.empty else args.name.lower().replace(" ", "_"))
    if not args.empty:
        folder = folder / args.condition
    folder.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"could not open camera source {source!r} -- try --source 1")
        return 1
    ok, frame = cap.read()
    if not ok:
        print("camera opened but gave no frame")
        return 1
    h, w = frame.shape[:2]
    path = folder / f"{time.strftime('%Y%m%d-%H%M%S')}.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))

    print(f"recording {args.seconds:.0f}s from {source!r} -> {path.relative_to(ROOT)}")
    start, frames = time.monotonic(), 0
    while time.monotonic() - start < args.seconds:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        frames += 1
        left = args.seconds - (time.monotonic() - start)
        preview = frame.copy()
        cv2.putText(preview, f"REC {left:4.1f}s  (Q to stop)", (12, 32), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 0, 255), 2)
        cv2.imshow("record eval clip", preview)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
    writer.release()
    cap.release()
    cv2.destroyAllWindows()
    print(f"saved {frames} frames")
    return 0


if __name__ == "__main__":
    sys.exit(main())
