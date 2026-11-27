"""Does learning beat saved preferences? Replay future arrivals and count.

    python scripts/evaluate_preferences.py                  full run (about a minute)
    python scripts/evaluate_preferences.py --seeds 5        quicker, noisier numbers

For each simulated household (one random seed) it generates `weeks` of history
from the hidden habits in app/learning/demo.py, then the *next* 4 weeks of
arrivals, which nothing was trained on. Every future arrival is replayed with
four ways of setting the house up:

  nothing   the house does nothing; the person sets everything by hand
  saved     saved preferences: one fixed setting per device, applied on every
            arrival. To be fair to it, each device gets the single setting that
            was most often right in the same history the model learns from --
            the best saved preferences anyone could have picked
  learned   the model, exactly as the backend uses it (DeviceModel.decide):
            acts only when it beats "do the usual" and enough similar past
            arrivals agree; otherwise leaves the device alone
  habit     the hidden habit itself -- the ceiling. The person doesn't follow
            their own habit 100% of the time (demo.NOISE), so nothing can be
            right every time

Each (arrival, device) ends one of three ways:
  right     the device ended how the person wanted it
  wrong     the house changed it to the wrong thing -- the person has to undo it
  missed    the house left it, but the person wanted a change -- they do it themselves

Writes results/preferences/: summary.md (tables), results.csv and three charts.
No database is touched; it's all in memory.
"""

from __future__ import annotations

import argparse
import csv
import random
import statistics
import sys
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402
from app.learning.demo import NOISE, generate, habit  # noqa: E402
from app.learning.model import MIN_SAMPLES, DeviceModel, train_one  # noqa: E402
from app.learning.samples import LEAVE  # noqa: E402

OUT = ROOT / "results" / "preferences"

# The demo house's learnable devices: (id, kind, room, name).
DEVICES = [
    ("light.living_room", "light", "Living Room", "Living Room Light"),
    ("light.entry", "light", "Entry", "Entry Light"),
    ("climate.ac", "thermostat", "Living Room", "AC"),
    ("switch.tv", "switch", "Living Room", "TV"),
]
GEN_DEVICES = [(d, kind, room) for d, kind, room, _ in DEVICES]
NAMES = {d: name for d, _, _, name in DEVICES}

TEST_WEEKS = 4
HISTORY_WEEKS = [1, 2, 3, 4, 6, 8]
NOISE_LEVELS = [0.0, 0.1, 0.2, 0.3]
THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9]
MAIN_WEEKS = 6                       # the "after six weeks of living with it" headline
STRATEGIES = ["nothing", "saved", "learned", "habit"]
LABEL = {"nothing": "Do nothing", "saved": "Saved preferences", "learned": "Learned (as deployed)",
         "habit": "Hidden habit (ceiling)"}
# Training ends at midnight, so the future window never overlaps it.
TRAIN_END = datetime(2026, 9, 7, 0, 0).astimezone()


# ------------------------------------------------------------------ one household


class Household:
    """One simulated person: their history, the models and saved preferences
    built from it, and their next four weeks of arrivals."""

    def __init__(self, weeks: int, noise: float, seed: int):
        rng = random.Random(seed)
        self.history = generate(GEN_DEVICES, weeks, rng, TRAIN_END, noise)
        self.future = generate(GEN_DEVICES, TEST_WEEKS, random.Random(seed + 10_000),
                               TRAIN_END + timedelta(weeks=TEST_WEEKS), noise)
        self.models: dict[str, DeviceModel] = {}
        self.saved: dict[str, str] = {}
        for device_id, kind, _, name in DEVICES:
            rows = [(f, labels[device_id]) for _, f, labels in self.history]
            if rows:
                labels = [label for _, label in rows]
                self.saved[device_id] = max(set(labels), key=labels.count)
            if len(rows) >= MIN_SAMPLES:       # the backend's rule: too few, no model
                tree, accuracy, baseline = train_one(rows)
                self.models[device_id] = DeviceModel(
                    person_id=1, person="sim", device_id=device_id, device=name, kind=kind,
                    tree=tree, samples=len(rows), accuracy=accuracy, baseline=baseline)

    def outcome(self, strategy: str, device_id: str, features: dict) -> str:
        """What the house leaves this device at, before the person touches it."""
        if strategy == "nothing":
            return LEAVE
        if strategy == "saved":
            return self.saved.get(device_id, LEAVE)
        if strategy == "habit":
            _, kind, room, _ = next(d for d in DEVICES if d[0] == device_id)
            return habit(features, kind, room)
        model = self.models.get(device_id)
        if model is None:
            return LEAVE
        guess = model.predict(features)
        return guess.setting if model.decide(guess) == "apply" else LEAVE

    def score(self, strategy: str) -> dict:
        """Totals over the future arrivals, overall and per device."""
        out = {"arrivals": len(self.future), "right": 0, "wrong": 0, "missed": 0, "perfect": 0,
               "devices": {d: {"right": 0, "n": 0} for d in NAMES}}
        for _, features, wanted in self.future:
            fixes = 0
            for device_id, want in wanted.items():
                got = self.outcome(strategy, device_id, features)
                per = out["devices"][device_id]
                per["n"] += 1
                if got == want:
                    out["right"] += 1
                    per["right"] += 1
                elif got != LEAVE:
                    out["wrong"] += 1
                    fixes += 1
                else:
                    out["missed"] += 1
                    fixes += 1
            out["perfect"] += fixes == 0
        return out


@contextmanager
def min_confidence(value: float):
    old = settings.learning_min_confidence
    settings.learning_min_confidence = value
    try:
        yield
    finally:
        settings.learning_min_confidence = old


def rates(score: dict) -> dict:
    n_dev = score["right"] + score["wrong"] + score["missed"]
    a = score["arrivals"] or 1
    return {
        "right": score["right"] / n_dev,
        "fixes": (score["wrong"] + score["missed"]) / a,
        "wrong": score["wrong"] / a,
        "missed": score["missed"] / a,
        "perfect": score["perfect"] / a,
    }


def summarize(runs: list[dict]) -> dict:
    """Mean and standard deviation of each rate across households."""
    keys = runs[0].keys()
    return {k: (statistics.mean(r[k] for r in runs),
                statistics.pstdev(r[k] for r in runs)) for k in keys}


# ------------------------------------------------------------------ experiments


def run(seeds: int) -> dict:
    homes: dict[tuple[int, float], list[Household]] = {}

    def get(weeks: int, noise: float) -> list[Household]:
        if (weeks, noise) not in homes:
            homes[weeks, noise] = [Household(weeks, noise, s) for s in range(seeds)]
        return homes[weeks, noise]

    results: dict = {"history": {}, "noise": {}, "threshold": {}, "devices": {}}
    default = settings.learning_min_confidence

    with min_confidence(default):
        for weeks in HISTORY_WEEKS:
            print(f"  history: {weeks} week(s)")
            hs = get(weeks, NOISE)
            results["history"][weeks] = {s: summarize([rates(h.score(s)) for h in hs]) for s in STRATEGIES}
        for noise in NOISE_LEVELS:
            print(f"  noise: {noise:.0%}")
            hs = get(MAIN_WEEKS, noise)
            results["noise"][noise] = {s: summarize([rates(h.score(s)) for h in hs]) for s in STRATEGIES}
        hs = get(MAIN_WEEKS, NOISE)
        for s in STRATEGIES:
            totals = {d: [0, 0] for d in NAMES}
            for h in hs:
                for d, per in h.score(s)["devices"].items():
                    totals[d][0] += per["right"]
                    totals[d][1] += per["n"]
            results["devices"][s] = {d: r / n for d, (r, n) in totals.items()}
        results["model_vs_baseline"] = {
            d: (statistics.mean(h.models[d].accuracy for h in hs if d in h.models),
                statistics.mean(h.models[d].baseline for h in hs if d in h.models))
            for d in NAMES}

    print("  confidence threshold sweep")
    for t in THRESHOLDS:
        with min_confidence(t):
            results["threshold"][t] = summarize([rates(h.score("learned")) for h in hs])
    results["arrivals_per_week"] = statistics.mean(len(h.history) for h in hs) / MAIN_WEEKS
    results["future_arrivals"] = statistics.mean(len(h.future) for h in hs)
    results["seeds"] = seeds
    results["default_threshold"] = default
    return results


# ------------------------------------------------------------------ output


def pct(x: float) -> str:
    return f"{x:.0%}"


def pm(mean_sd: tuple[float, float], fmt=pct) -> str:
    return f"{fmt(mean_sd[0])} ± {fmt(mean_sd[1])}"


def write_tables(r: dict) -> str:
    n2 = lambda x: f"{x:.2f}"  # noqa: E731
    main = r["history"][MAIN_WEEKS]
    lines = [
        "# Learned vs. saved preferences",
        "",
        f"{r['seeds']} simulated households. Each has {MAIN_WEEKS} weeks of history "
        f"(about {r['arrivals_per_week']:.0f} arrivals a week), then is tested on the next "
        f"{TEST_WEEKS} weeks (about {r['future_arrivals']:.0f} arrivals) that nothing was trained on. "
        f"The person goes against their own habit {NOISE:.0%} of the time. "
        f"Four devices: two lights, the AC and the TV. Values are mean ± standard deviation across households.",
        "",
        "*Saved preferences* means the best fixed setting per device, picked from the same history "
        "the model learns from. *Learned* uses the backend's own decision rule "
        f"(acts only when it beats the usual and at least {r['default_threshold']:.0%} of similar "
        "arrivals agree).",
        "",
        f"## Headline: after {MAIN_WEEKS} weeks",
        "",
        "| Approach | Devices right | Manual fixes per arrival | House did the wrong thing (per arrival) | Missed, done by hand (per arrival) | Arrivals needing no fixes |",
        "|---|---|---|---|---|---|",
    ]
    for s in STRATEGIES:
        m = main[s]
        lines.append(f"| {LABEL[s]} | {pm(m['right'])} | {pm(m['fixes'], n2)} | {pm(m['wrong'], n2)} "
                     f"| {pm(m['missed'], n2)} | {pm(m['perfect'])} |")

    lines += ["", "## How much history it needs", "",
              "Devices right, by weeks of history. Under 8 arrivals per device the backend doesn't train a model at all, so *learned* does nothing.",
              "", "| Weeks of history | " + " | ".join(LABEL[s] for s in STRATEGIES) + " |",
              "|---|" + "---|" * len(STRATEGIES)]
    for w, row in r["history"].items():
        lines.append(f"| {w} | " + " | ".join(pm(row[s]["right"]) for s in STRATEGIES) + " |")

    lines += ["", "## How consistent the person is", "",
              f"Devices right after {MAIN_WEEKS} weeks, by how often the person goes against their own habit.",
              "", "| Goes against habit | " + " | ".join(LABEL[s] for s in STRATEGIES) + " |",
              "|---|" + "---|" * len(STRATEGIES)]
    for nz, row in r["noise"].items():
        lines.append(f"| {nz:.0%} | " + " | ".join(pm(row[s]["right"]) for s in STRATEGIES) + " |")

    lines += ["", "## Per device", "",
              f"Devices right after {MAIN_WEEKS} weeks, pooled across households, plus the model's own "
              "cross-validated accuracy vs. always choosing the usual.", "",
              "| Device | " + " | ".join(LABEL[s] for s in STRATEGIES) + " | Model CV accuracy | Always-the-usual |",
              "|---|" + "---|" * (len(STRATEGIES) + 2)]
    for d, name in NAMES.items():
        acc, base = r["model_vs_baseline"][d]
        lines.append(f"| {name} | " + " | ".join(pct(r["devices"][s][d]) for s in STRATEGIES)
                     + f" | {pct(acc)} | {pct(base)} |")

    lines += ["", "## Choosing the confidence threshold", "",
              "Learned, after 6 weeks, with different `LEARNING_MIN_CONFIDENCE` values. Higher means it "
              "acts less often: fewer wrong actions, more things left for the person to do.", "",
              "| Threshold | Devices right | Wrong actions per arrival | Missed per arrival | Manual fixes per arrival |",
              "|---|---|---|---|---|"]
    for t, m in r["threshold"].items():
        mark = " (current)" if abs(t - r["default_threshold"]) < 1e-9 else ""
        lines.append(f"| {t:.0%}{mark} | {pm(m['right'])} | {pm(m['wrong'], n2)} | {pm(m['missed'], n2)} | {pm(m['fixes'], n2)} |")
    lines += ["", "Generated by `scripts/evaluate_preferences.py`.", ""]
    return "\n".join(lines)


def write_csv(r: dict, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["experiment", "weeks", "noise", "threshold", "strategy", "metric", "mean", "sd"])
        for weeks, row in r["history"].items():
            for s, m in row.items():
                for k, (mean, sd) in m.items():
                    w.writerow(["history", weeks, NOISE, r["default_threshold"], s, k, round(mean, 4), round(sd, 4)])
        for nz, row in r["noise"].items():
            for s, m in row.items():
                for k, (mean, sd) in m.items():
                    w.writerow(["noise", MAIN_WEEKS, nz, r["default_threshold"], s, k, round(mean, 4), round(sd, 4)])
        for t, m in r["threshold"].items():
            for k, (mean, sd) in m.items():
                w.writerow(["threshold", MAIN_WEEKS, NOISE, t, "learned", k, round(mean, 4), round(sd, 4)])


# Charts: light surface for slides. Colour follows the approach in every chart.
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COLOR = {"learned": "#2a78d6", "saved": "#eb6834", "nothing": "#8a8984", "habit": INK2}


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

    # 1. Devices right vs. weeks of history.
    fig, ax = plt.subplots(figsize=(9, 5.2), facecolor=SURFACE)
    weeks = list(r["history"])
    # End labels, nudged apart where lines finish close together.
    ends = sorted(((r["history"][weeks[-1]][s]["right"][0], s) for s in STRATEGIES), reverse=True)
    label_y, last = {}, None
    for y, s in ends:
        if last is not None and last - y < 0.03:
            y = last - 0.03
        label_y[s] = last = y
    for s in ["habit", "nothing", "saved", "learned"]:
        mean = [r["history"][w][s]["right"][0] for w in weeks]
        sd = [r["history"][w][s]["right"][1] for w in weeks]
        ref = s in ("habit", "nothing")
        ax.plot(weeks, mean, color=COLOR[s], linewidth=1.5 if ref else 2.2,
                linestyle=(0, (4, 3)) if ref else "-", marker=None if ref else "o",
                markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.5, label=LABEL[s], zorder=3)
        if not ref:
            ax.fill_between(weeks, [m - e for m, e in zip(mean, sd)], [m + e for m, e in zip(mean, sd)],
                            color=COLOR[s], alpha=0.12, linewidth=0, zorder=2)
        ax.annotate(f"{LABEL[s]}  {mean[-1]:.0%}", (weeks[-1], label_y[s]), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=10, color=INK)
    ax.axvline(MAIN_WEEKS, color=GRID, linewidth=1, zorder=1)
    ax.set_xticks(weeks)
    ax.set_xlabel("Weeks of history the house has learned from", color=INK2)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylim(0.4, 1.0)
    ax.set_xlim(weeks[0] - 0.2, weeks[-1] + 0.2)
    _style(ax, "Learning pulls ahead within two weeks; saved preferences don't beat doing nothing",
           f"Share of devices already how the person wanted on arrival · next {TEST_WEEKS} weeks, "
           f"{r['seeds']} simulated households, band = ±1 SD")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4, frameon=False, fontsize=9,
              labelcolor=INK2, handlelength=3)
    fig.subplots_adjust(left=0.08, right=0.72, top=0.84, bottom=0.2)
    fig.savefig(OUT / "accuracy_vs_history.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)

    # 2. Manual fixes per arrival, after MAIN_WEEKS: wrong (solid) vs missed (hatched).
    fig, ax = plt.subplots(figsize=(9, 3.8), facecolor=SURFACE)
    order = ["nothing", "saved", "learned", "habit"]
    main = r["history"][MAIN_WEEKS]
    for i, s in enumerate(order):
        y = len(order) - 1 - i
        wrong, missed = main[s]["wrong"][0], main[s]["missed"][0]
        ax.barh(y, wrong, height=0.55, color=COLOR[s], edgecolor=SURFACE, linewidth=2)
        ax.barh(y, missed, left=wrong, height=0.55, color=SURFACE, edgecolor=COLOR[s], hatch="////",
                linewidth=1.2)
        ax.text(wrong + missed + 0.03, y, f"{wrong + missed:.2f}", va="center", fontsize=10, color=INK)
    ax.set_yticks(range(len(order)), [LABEL[s] for s in reversed(order)])
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_xlabel("Devices the person has to fix by hand, per arrival (out of 4)", color=INK2)
    _style(ax, f"Fewer things to fix by hand after {MAIN_WEEKS} weeks",
           "Solid: the house did the wrong thing, so the person undoes it · "
           "Hatched: the house left it, so the person does it")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(main[s]["fixes"][0] for s in order) * 1.15)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=INK2, label="did the wrong thing"),
                       Patch(facecolor=SURFACE, edgecolor=INK2, hatch="////", label="left it, done by hand")],
              loc="lower right", frameon=False, fontsize=9, labelcolor=INK2)
    fig.subplots_adjust(left=0.22, right=0.97, top=0.78, bottom=0.17)
    fig.savefig(OUT / "fixes_per_arrival.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)

    # 3. Confidence threshold trade-off: wrong actions vs things left undone.
    fig, ax = plt.subplots(figsize=(9, 4.6), facecolor=SURFACE)
    ts = list(r["threshold"])
    wrong = [r["threshold"][t]["wrong"][0] for t in ts]
    missed = [r["threshold"][t]["missed"][0] for t in ts]
    ax.plot(ts, wrong, color=COLOR["learned"], linewidth=2.2, marker="o", markersize=6,
            markeredgecolor=SURFACE, markeredgewidth=1.5, label="did the wrong thing")
    ax.plot(ts, missed, color=COLOR["learned"], linewidth=1.5, linestyle=(0, (4, 3)), marker="o",
            markersize=6, markerfacecolor=SURFACE, label="left it, done by hand")
    ax.annotate("did the wrong thing", (ts[-1], wrong[-1]), xytext=(8, 0), textcoords="offset points",
                va="center", fontsize=10, color=INK)
    ax.annotate("left it, done by hand", (ts[-1], missed[-1]), xytext=(8, 0), textcoords="offset points",
                va="center", fontsize=10, color=INK)
    ax.axvline(r["default_threshold"], color=INK2, linewidth=1, linestyle=":")
    ax.text(r["default_threshold"], ax.get_ylim()[1], " current setting", fontsize=9, color=INK2, va="top")
    ax.set_xticks(ts, [f"{t:.0%}" for t in ts])
    ax.set_xlabel("Share of similar past arrivals that must agree before the house acts", color=INK2)
    ax.set_ylabel("Per arrival", color=INK2)
    _style(ax, "A higher bar for acting trades wrong actions for manual work",
           f"Learned preferences after {MAIN_WEEKS} weeks, next {TEST_WEEKS} weeks of arrivals")
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK2, handlelength=4)
    fig.subplots_adjust(left=0.09, right=0.78, top=0.82, bottom=0.14)
    fig.savefig(OUT / "confidence_threshold.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=20, help="simulated households per setting (default 20)")
    parser.add_argument("--no-charts", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)

    print(f"Simulating {args.seeds} households per setting...")
    r = run(args.seeds)
    summary = write_tables(r)
    (OUT / "summary.md").write_text(summary, encoding="utf-8")
    write_csv(r, OUT / "results.csv")
    if not args.no_charts:
        charts(r)
    print()
    print(summary)
    print(f"Wrote {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
