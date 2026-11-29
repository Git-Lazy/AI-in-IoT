"""How accurate is face recognition? Measured with one real person plus a public dataset.

    python scripts/evaluate_faces.py                 uses data/eval/<you>/ clips if there are any
    python scripts/evaluate_faces.py --name Samuel   whose enrollment photos / clips to use

Three questions, each answered with the backend's own pipeline (MTCNN + quality
gates + FaceNet + FaceGallery threshold/margin + 3-of-5 voting):

  1. Does it recognise you?          Your clips in data/eval/<name>/<condition>/
                                     (record with scripts/record_eval_clip.py),
                                     matched against your enrollment photos in
                                     data/faces/<name>/. With no clips yet, falls
                                     back to leave-one-out on the enrollment photos.
  2. Does it mistake strangers       Photos of people who were never enrolled, from
     for you or your household?      LFW (Labeled Faces in the Wild, a public
                                     research dataset of 13k photos of 5.7k public
                                     figures, downloaded once by scikit-learn).
  3. Does it confuse household       Five LFW people are enrolled as stand-in
     members with each other?        household members (5 photos each) alongside
                                     you; their other photos are the test.

Plus, if there are clips in data/eval/_empty/: how often a face is "seen" when
nobody is there.

Writes results/faces/: summary.md, results.csv and two charts. Only numbers go
there -- no face images. Embeddings are cached in data/eval/cache/ so re-runs
(e.g. after recording more clips) only embed what's new.
"""

from __future__ import annotations

import argparse
import csv
import random
import statistics
import sys
from collections import Counter, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from app.config import settings  # noqa: E402
from app.vision.recognizer import FaceGallery, FaceRecognizer  # noqa: E402

OUT = ROOT / "results" / "faces"
EVAL = ROOT / "data" / "eval"
CACHE = EVAL / "cache"
VIDEO = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMAGE = {".jpg", ".jpeg", ".png", ".bmp"}

HOUSEHOLD = 5                 # LFW stand-in household members
ENROLL_PER_MEMBER = 5
STRANGER_PHOTOS = 1500        # single photos of different never-enrolled people
STRANGER_SEQUENCES = 300      # never-enrolled people with 5+ photos, shown as a "visit"
SEQ_LEN = 10                  # photos per stranger visit (like frames of one track)
SAMPLE_FPS = 5                # video frames scored per second (the pipeline embeds ~this often)
THRESHOLDS = [round(x, 2) for x in np.arange(0.25, 0.751, 0.05)]
YOU = 1                       # person ids in the gallery; household members are 2..


# ------------------------------------------------------------------ embedding


class Embedder:
    """recognizer.embed_image with an on-disk cache. None = no usable face."""

    def __init__(self, recognizer: FaceRecognizer, name: str):
        self.rec = recognizer
        # The quality gates decide which frames get an embedding at all, so they're part of the key.
        gates = f"min{settings.face_min_size}-p{settings.face_min_confidence}-s{settings.face_min_sharpness:g}"
        self.path = CACHE / f"{name}-{recognizer.model_name.replace('/', '_')}-{gates}.npz"
        self.store: dict[str, np.ndarray | None] = {}
        if self.path.exists():
            data = np.load(self.path, allow_pickle=True)
            self.store = dict(data["store"].item())
        self.dirty = False

    def __call__(self, key: str, image_bgr) -> np.ndarray | None:
        if key not in self.store:
            img = image_bgr() if callable(image_bgr) else image_bgr
            self.store[key] = None if img is None else self.rec.embed_image(img)
            self.dirty = True
        return self.store[key]

    def save(self) -> None:
        if self.dirty:
            CACHE.mkdir(parents=True, exist_ok=True)
            np.savez(self.path, store=np.array(self.store, dtype=object))


def video_frames(path: Path):
    """(key, frame) at about SAMPLE_FPS."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 15
    step = max(1, round(fps / SAMPLE_FPS))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            yield f"{path.relative_to(ROOT)}#{i}", frame
        i += 1
    cap.release()


def clip_sequences(folder: Path, embed: Embedder) -> list[tuple[str, list[np.ndarray | None]]]:
    """Each clip (video, or a folder of images) as an ordered list of embeddings."""
    out = []
    for f in sorted(folder.iterdir()) if folder.exists() else []:
        if f.suffix.lower() in VIDEO:
            out.append((f.name, [embed(k, fr) for k, fr in video_frames(f)]))
    images = sorted(f for f in folder.iterdir() if f.suffix.lower() in IMAGE) if folder.exists() else []
    if images:
        out.append(("photos", [embed(str(f.relative_to(ROOT)), lambda f=f: cv2.imread(str(f)))
                               for f in images]))
    return out


# ------------------------------------------------------------------ data


def load_lfw():
    from sklearn.datasets import fetch_lfw_people
    print("  loading LFW (downloads ~200 MB the first time)...")
    d = fetch_lfw_people(color=True, resize=1.0, slice_=None, min_faces_per_person=0)
    return d.images, d.target, d.target_names


def lfw_bgr(images, i: int):
    return cv2.cvtColor((images[i] * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


# ------------------------------------------------------------------ matching + voting


def vote(matches: list) -> tuple[int | None, int | None]:
    """Replay the pipeline's 3-of-5 vote over one track's usable frames.

    Returns (first person_id the track was trusted as -- None means "unknown",
    or no decision; the frame index it happened at)."""
    window = deque(maxlen=settings.face_vote_window)
    for i, m in enumerate(matches):
        window.append(m.person_id)
        winner, n = Counter(window).most_common(1)[0]
        if n >= settings.face_votes_required and winner is not None:
            return winner, i
    return None, None


def build_gallery(entries, threshold: float) -> FaceGallery:
    g = FaceGallery(threshold, settings.face_match_margin)
    g.load(entries)
    return g


# ------------------------------------------------------------------ evaluation


def run(name: str) -> dict:
    rng = random.Random(0)
    rec = FaceRecognizer()
    embed = Embedder(rec, "faces")
    res: dict = {"name": name, "model": rec.model_name}

    # Your enrollment photos.
    enroll_dir = ROOT / "data" / "faces" / name.lower().replace(" ", "_")
    enroll_files = sorted(f for f in enroll_dir.glob("*") if f.suffix.lower() in IMAGE)
    mine = [embed(str(f.relative_to(ROOT)), lambda f=f: cv2.imread(str(f))) for f in enroll_files]
    mine = [v for v in mine if v is not None]
    if not mine:
        sys.exit(f"no usable enrollment photos in {enroll_dir} -- run scripts/capture_faces.py first")
    print(f"  {len(mine)} enrollment photo(s) of {name}")

    # LFW: household stand-ins, strangers.
    images, target, names = load_lfw()
    by_person: dict[int, list[int]] = {}
    for i, t in enumerate(target):
        by_person.setdefault(int(t), []).append(i)
    many = [p for p, idx in by_person.items() if len(idx) >= 12]
    household = rng.sample(many, HOUSEHOLD)
    others = [p for p in by_person if p not in household]
    seq_people = rng.sample([p for p in others if len(by_person[p]) >= 5], STRANGER_SEQUENCES)
    single_people = rng.sample([p for p in others if p not in seq_people], STRANGER_PHOTOS)

    def lfw(i: int):
        return embed(f"lfw#{i}", lambda: lfw_bgr(images, i))

    print("  embedding LFW photos (cached after the first run)...")
    gallery = [(YOU, name, v) for v in mine]
    member_tests: list[tuple[int, np.ndarray | None]] = []
    for k, p in enumerate(household):
        pid = YOU + 1 + k
        idx = by_person[p]
        enrolled = [v for v in (lfw(i) for i in idx[:ENROLL_PER_MEMBER]) if v is not None]
        gallery += [(pid, f"member{k + 1}", v) for v in enrolled]
        member_tests += [(pid, lfw(i)) for i in idx[ENROLL_PER_MEMBER:ENROLL_PER_MEMBER + 15]]
    strangers = [lfw(by_person[p][0]) for p in single_people]
    visits = [[lfw(i) for i in by_person[p][:SEQ_LEN]] for p in seq_people]

    # You: clips, or leave-one-out on the enrollment photos.
    you_dir = EVAL / name.lower().replace(" ", "_")
    conditions: dict[str, list[tuple[str, list]]] = {}
    if you_dir.exists():
        for cond in sorted(d for d in you_dir.iterdir() if d.is_dir()):
            seqs = clip_sequences(cond, embed)
            if seqs:
                conditions[cond.name] = seqs
    empty = clip_sequences(EVAL / "_empty", embed)
    embed.save()
    res["leave_one_out"] = not conditions

    def matches_for(gallery_entries, vectors, threshold):
        g = build_gallery(gallery_entries, threshold)
        return [None if v is None else g.match(v) for v in vectors]

    t0 = settings.face_match_threshold
    res["threshold"], res["margin"] = t0, settings.face_match_margin
    res["votes"] = f"{settings.face_votes_required} of {settings.face_vote_window}"

    # ---- 1. You
    def score_you(threshold: float) -> dict:
        frames = usable = right = wrong = 0
        tracks = trusted_you = trusted_other = 0
        seconds = []
        if conditions:
            groups = conditions
        else:   # each enrollment photo against the other nine
            groups = {"enrollment photos (leave-one-out)": [("photo", [v]) for v in mine]}
        per = {}
        for cond, seqs in groups.items():
            c = Counter()
            for clip, vecs in seqs:
                if conditions:
                    g = build_gallery(gallery, threshold)
                    ms = [None if v is None else g.match(v) for v in vecs]
                else:
                    held = vecs[0]
                    rest = [e for e in gallery if not (e[0] == YOU and e[2] is held)]
                    ms = [build_gallery(rest, threshold).match(held)]
                good = [m for m in ms if m is not None]
                c["frames"] += len(ms)
                c["usable"] += len(good)
                c["right"] += sum(m.person_id == YOU for m in good)
                c["wrong"] += sum(m.person_id not in (YOU, None) for m in good)
                if conditions:
                    c["tracks"] += 1
                    who, at = vote(good)
                    if who == YOU:
                        c["trusted_you"] += 1
                        # frames until trusted, in seconds (counting skipped frames too)
                        used = [i for i, m in enumerate(ms) if m is not None][at]
                        seconds.append((used + 1) / SAMPLE_FPS)
                        c["seconds_sum"] += (used + 1) / SAMPLE_FPS
                    elif who is not None:
                        c["trusted_other"] += 1
            per[cond] = dict(c)
            frames += c["frames"]; usable += c["usable"]; right += c["right"]; wrong += c["wrong"]  # noqa: E702
            tracks += c["tracks"]; trusted_you += c["trusted_you"]; trusted_other += c["trusted_other"]  # noqa: E702
        return {"frames": frames, "usable": usable, "right": right, "wrong": wrong, "tracks": tracks,
                "trusted_you": trusted_you, "trusted_other": trusted_other,
                "median_seconds": statistics.median(seconds) if seconds else None, "per": per}

    # ---- 2. Strangers
    def score_strangers(threshold: float) -> dict:
        ms = [m for m in matches_for(gallery, strangers, threshold) if m is not None]
        fa_you = sum(m.person_id == YOU for m in ms)
        fa_any = sum(m.person_id is not None for m in ms)
        g = build_gallery(gallery, threshold)
        trusted = trusted_you = any_accept = 0
        n_visits = 0
        for vecs in visits:
            good = [g.match(v) for v in vecs if v is not None]
            if len(good) < settings.face_votes_required:
                continue
            n_visits += 1
            any_accept += any(x.person_id is not None for x in good)     # no voting: one match is enough
            who, _ = vote(good)
            trusted += who is not None
            trusted_you += who == YOU
        return {"photos": len(ms), "false_accept_any": fa_any, "false_accept_you": fa_you,
                "visits": n_visits, "visits_trusted": trusted, "visits_any": any_accept, "visits_trusted_you": trusted_you}

    # ---- 3. Household members
    def score_members(threshold: float) -> dict:
        g = build_gallery(gallery, threshold)
        c = Counter()
        for pid, v in member_tests:
            if v is None:
                c["unusable"] += 1
                continue
            m = g.match(v)
            c["usable"] += 1
            c["right" if m.person_id == pid else "unknown" if m.person_id is None else "confused"] += 1
        return dict(c)

    # ---- Empty room
    def score_empty(threshold: float) -> dict:
        g = build_gallery(gallery, threshold)
        frames = sum(len(v) for _, v in empty)
        faces = [g.match(x) for _, vecs in empty for x in vecs if x is not None]
        return {"frames": frames, "faces_found": len(faces),
                "accepted": sum(m.person_id is not None for m in faces)}

    print("  scoring...")
    res["you"] = score_you(t0)
    res["strangers"] = score_strangers(t0)
    res["members"] = score_members(t0)
    res["empty"] = score_empty(t0) if empty else None
    res["sweep"] = {t: {"you": score_you(t), "strangers": score_strangers(t), "members": score_members(t)}
                    for t in THRESHOLDS}

    # Distances to the nearest enrolled face, for the histogram.
    G = np.vstack([e[2] for e in gallery])
    you_rows = [i for i, e in enumerate(gallery) if e[0] == YOU]

    def nearest_you(v, exclude=None):
        d = 1 - G[you_rows] @ v
        if exclude is not None:
            d = np.delete(d, exclude)
        return float(d.min())

    if conditions:
        res["dist_you"] = [nearest_you(v) for seqs in conditions.values() for _, vecs in seqs
                           for v in vecs if v is not None]
    else:
        res["dist_you"] = [nearest_you(v, exclude=i) for i, v in enumerate(mine)]
    res["dist_strangers"] = [nearest_you(v) for v in strangers if v is not None]
    res["counts"] = {"strangers": len(strangers), "visits": len(visits), "member_tests": len(member_tests),
                     "gallery": len(gallery), "household": HOUSEHOLD}
    return res


# ------------------------------------------------------------------ output


def pct(a: int, b: int) -> str:
    return "–" if not b else f"{a / b:.1%}" if a / b < 0.1 and a else f"{a / b:.0%}"


def write_summary(r: dict) -> str:
    y, s, m = r["you"], r["strangers"], r["members"]
    loo = r["leave_one_out"]
    L = [
        "# Face recognition accuracy",
        "",
        f"Pipeline: `{r['model']}`, threshold {r['threshold']}, margin {r['margin']}, "
        f"voting {r['votes']} frames. Everything below uses the backend's own detector, quality gates, "
        "matcher and voting rule.",
        "",
        f"**Gallery:** {r['name']}'s enrollment photos plus {r['counts']['household']} stand-in household "
        f"members from LFW ({ENROLL_PER_MEMBER} photos each), {r['counts']['gallery']} faces in all.",
        "",
    ]
    if loo:
        L += ["> **Preliminary:** no test clips recorded yet, so *you* is measured leave-one-out on the "
              "enrollment photos (each photo matched against the other nine). Record clips with "
              "`scripts/record_eval_clip.py` and re-run for real numbers.", ""]
    L += ["## At the current settings", "", "| Test | Result |", "|---|---|"]
    L.append(f"| **{r['name']}**: frames with a usable face | {pct(y['usable'], y['frames'])} "
             f"({y['usable']} of {y['frames']}) |")
    L.append(f"| **{r['name']}**: usable frames recognised | {pct(y['right'], y['usable'])} |")
    L.append(f"| **{r['name']}**: frames named as someone else | {y['wrong']} |")
    if not loo:
        L.append(f"| **{r['name']}**: clips identified after voting | {pct(y['trusted_you'], y['tracks'])} "
                 f"({y['trusted_you']} of {y['tracks']}) |")
        if y["median_seconds"] is not None:
            L.append(f"| **{r['name']}**: median time to identify | {y['median_seconds']:.1f} s |")
        L.append(f"| **{r['name']}**: clips trusted as someone else | {y['trusted_other']} |")
    L.append(f"| **Strangers**, single photo: accepted as anyone enrolled | "
             f"{pct(s['false_accept_any'], s['photos'])} ({s['false_accept_any']} of {s['photos']}) |")
    L.append(f"| **Strangers**, single photo: accepted as {r['name']} | {s['false_accept_you']} of {s['photos']} |")
    L.append(f"| **Strangers**, {SEQ_LEN}-photo visit, no voting (one match is enough): accepted | "
             f"{pct(s['visits_any'], s['visits'])} ({s['visits_any']} of {s['visits']}) |")
    L.append(f"| **Strangers**, {SEQ_LEN}-photo visit with voting: trusted as anyone | "
             f"{pct(s['visits_trusted'], s['visits'])} ({s['visits_trusted']} of {s['visits']}) |")
    L.append(f"| **Household members**: recognised correctly | {pct(m.get('right', 0), m.get('usable', 0))} |")
    L.append(f"| **Household members**: confused with another member | {m.get('confused', 0)} of {m.get('usable', 0)} |")
    L.append(f"| **Household members**: left as unknown | {pct(m.get('unknown', 0), m.get('usable', 0))} |")
    if r["empty"]:
        e = r["empty"]
        L.append(f"| **Empty room**: frames where a face was found | {e['faces_found']} of {e['frames']} "
                 f"({e['accepted']} accepted as someone) |")

    if y["per"] and not loo:
        L += ["", f"## {r['name']}, by condition", "",
              "| Condition | Clips | Usable face | Recognised (of usable) | Identified after voting | Named as someone else |",
              "|---|---|---|---|---|---|"]
        for cond, c in y["per"].items():
            L.append(f"| {cond} | {c.get('tracks', 0)} | {pct(c.get('usable', 0), c.get('frames', 0))} | "
                     f"{pct(c.get('right', 0), c.get('usable', 0))} | "
                     f"{pct(c.get('trusted_you', 0), c.get('tracks', 0))} | {c.get('wrong', 0)} |")

    L += ["", "## Choosing the threshold", "",
          "Lower threshold = stricter. The goal is the loosest setting that still keeps strangers out.", "",
          f"| Threshold | {r['name']} recognised (frames) | Strangers accepted (single photo) | "
          f"Stranger visits accepted, no voting | Stranger visits trusted, with voting | Household members right | Household members confused |",
          "|---|---|---|---|---|---|---|"]
    for t, row in r["sweep"].items():
        yy, ss, mm = row["you"], row["strangers"], row["members"]
        mark = " (current)" if abs(t - r["threshold"]) < 1e-9 else ""
        L.append(f"| {t:.2f}{mark} | {pct(yy['right'], yy['usable'])} | {pct(ss['false_accept_any'], ss['photos'])} | "
                 f"{pct(ss['visits_any'], ss['visits'])} | {pct(ss['visits_trusted'], ss['visits'])} | {pct(mm.get('right', 0), mm.get('usable', 0))} | "
                 f"{mm.get('confused', 0)} |")

    dy, ds = r["dist_you"], r["dist_strangers"]
    L += ["", "## Distances", "",
          f"Cosine distance to {r['name']}'s nearest enrollment photo: {r['name']} median "
          f"{statistics.median(dy):.3f} (worst {max(dy):.3f}); strangers median {statistics.median(ds):.3f} "
          f"(closest {min(ds):.3f}). Accepted if under {r['threshold']}.",
          "", "## Caveats", "",
          "- One real person. Strangers and household stand-ins are LFW press photos: sharper and better "
          "lit than a home camera, which makes them *easier* to recognise and to tell apart from each other. "
          "Real false-match rates at a door camera could differ.",
          "- LFW visits are different photos of the same person, not consecutive video frames, so they vary "
          "more than a real track would.",
          "", "Generated by `scripts/evaluate_faces.py`.", ""]
    return "\n".join(L)


def write_csv(r: dict) -> None:
    with (OUT / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["threshold", "you_usable", "you_right", "you_wrong", "strangers_photos",
                    "strangers_accepted", "strangers_accepted_as_you", "visits", "visits_trusted",
                    "members_usable", "members_right", "members_confused", "members_unknown"])
        for t, row in r["sweep"].items():
            y, s, m = row["you"], row["strangers"], row["members"]
            w.writerow([t, y["usable"], y["right"], y["wrong"], s["photos"], s["false_accept_any"],
                        s["false_accept_you"], s["visits"], s["visits_trusted"], m.get("usable", 0),
                        m.get("right", 0), m.get("confused", 0), m.get("unknown", 0)])


SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"      # you / strangers, in both charts


def _style(ax, title: str, subtitle: str) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=10, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=14, color=INK, pad=26, fontweight="bold")
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=10, color=INK2)


def charts(r: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10})
    name = r["name"]

    # 1. Distance histogram: you vs strangers, with the threshold.
    fig, ax = plt.subplots(figsize=(9, 4.8), facecolor=SURFACE)
    bins = np.linspace(0, 1.2, 49)
    for d, color, label in ((r["dist_strangers"], ORANGE, f"strangers (LFW, n={len(r['dist_strangers'])})"),
                            (r["dist_you"], BLUE, f"{name} (n={len(r['dist_you'])})")):
        w = np.ones(len(d)) / len(d)
        ax.hist(d, bins=bins, weights=w, color=color, alpha=0.85, label=label,
                edgecolor=SURFACE, linewidth=1)
    ax.axvline(r["threshold"], color=INK, linewidth=1.2, linestyle=(0, (4, 3)))
    ax.text(r["threshold"], ax.get_ylim()[1] * 0.97, f"  threshold {r['threshold']}\n  accepted ←",
            fontsize=9, color=INK, va="top")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel(f"Cosine distance to {name}'s nearest enrollment photo (lower = more alike)", color=INK2)
    ax.set_ylabel("Share of faces", color=INK2)
    sub = "leave-one-out on enrollment photos (preliminary)" if r["leave_one_out"] else "test clips vs. enrollment photos"
    _style(ax, "Your face and strangers' faces land far apart", f"{name}: {sub} · strangers: never-enrolled LFW photos")
    ax.legend(loc="upper right", frameon=False, fontsize=9, labelcolor=INK2)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.82, bottom=0.13)
    fig.savefig(OUT / "distances.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)

    # 2. Threshold sweep: you recognised vs strangers accepted (single photo, and with voting).
    fig, ax = plt.subplots(figsize=(9, 4.8), facecolor=SURFACE)
    ts = list(r["sweep"])
    you = [row["you"]["right"] / max(row["you"]["usable"], 1) for row in r["sweep"].values()]
    fa = [row["strangers"]["false_accept_any"] / max(row["strangers"]["photos"], 1) for row in r["sweep"].values()]
    fv = [row["strangers"]["visits_trusted"] / max(row["strangers"]["visits"], 1) for row in r["sweep"].values()]
    ax.plot(ts, you, color=BLUE, linewidth=2.2, marker="o", markersize=6, markeredgecolor=SURFACE,
            markeredgewidth=1.5, label=f"{name} recognised (per frame)")
    fa = [row["strangers"]["visits_any"] / max(row["strangers"]["visits"], 1) for row in r["sweep"].values()]
    ax.plot(ts, fa, color=ORANGE, linewidth=2.2, marker="o", markersize=6, markeredgecolor=SURFACE,
            markeredgewidth=1.5, label="stranger visits accepted, no voting")
    ax.plot(ts, fv, color=ORANGE, linewidth=1.5, linestyle=(0, (4, 3)), marker="o", markersize=6,
            markerfacecolor=SURFACE, label="stranger visits trusted, with 3-of-5 voting")
    ends = sorted([(you[-1], f"{name} recognised"), (fa[-1], "strangers, no voting"),
                   (fv[-1], "strangers, with voting")], reverse=True)
    last = None
    for yv, text in ends:
        if last is not None and last - yv < 0.06:
            yv = last - 0.06
        ax.annotate(text, (ts[-1], yv), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=10, color=INK)
        last = yv
    ax.axvline(r["threshold"], color=INK2, linewidth=1, linestyle=":")
    ax.text(r["threshold"], 1.02, " current", fontsize=9, color=INK2, va="bottom")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Match threshold (max cosine distance accepted; higher = looser)", color=INK2)
    _style(ax, "The threshold keeps strangers out without missing you",
           f"Strangers: {r['counts']['visits']} never-enrolled LFW people, {SEQ_LEN} photos each, shown as one visit")
    ax.legend(loc="upper center", bbox_to_anchor=(0.62, -0.14), ncol=3, frameon=False, fontsize=9,
              labelcolor=INK2, handlelength=3)
    fig.subplots_adjust(left=0.08, right=0.76, top=0.82, bottom=0.22)
    fig.savefig(OUT / "threshold.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="Samuel", help="the enrolled person to test (default Samuel)")
    parser.add_argument("--min-face", type=int, help="override FACE_MIN_SIZE (px) to test a looser size gate")
    parser.add_argument("--out", help="write results here instead of results/faces/")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    global OUT
    if args.min_face is not None:
        settings.face_min_size = args.min_face
    if args.out:
        OUT = ROOT / args.out
    OUT.mkdir(parents=True, exist_ok=True)
    print("Evaluating face recognition...")
    r = run(args.name)
    summary = write_summary(r)
    (OUT / "summary.md").write_text(summary, encoding="utf-8")
    write_csv(r)
    charts(r)
    print()
    print(summary)
    print(f"Wrote {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
