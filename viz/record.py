"""Backup recordings in case the live demo fails (required by the handout).

  python -m viz.record                  # all four views -> results/demo_*.gif
  python -m viz.record --only Episode   # just the integrated episode

The recordings use the same App and views as the live window, so they show
exactly what the live demo would. The Episode recording is one full
integrated episode (60 turns at 1.5 s = 90 s, under the 3-minute limit).
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
from matplotlib.animation import PillowWriter

from .app import App

PLANS = {
    #  view          settings                                   ms per frame  max frames
    "Search":    (dict(difficulty="hard", seed="1"),              250, 80),
    "CSP":       (dict(seed="0", solver="Plain backtracking"),    120, 300),
    "Game tree": (dict(difficulty="medium", seed="1"),            700, 40),
    "MDP":       (dict(seed="1"),                                 700, 30),
    "Q-learning": (dict(seed="1"),                                250, 45),
    "Bayes net": (dict(seed="3"),                                1500, 8),
    "Episode":   (dict(difficulty="hard", seed="303"),           1500, 60),
}


def record(view: str, out_dir: str = "results", dpi: int = 70) -> str:
    settings, ms, max_frames = PLANS[view]
    app = App(view)
    # set everything through the real widgets, as a person would
    app.t_seed.set_val(settings["seed"])
    app.radio_map.set_active(["easy", "medium", "hard"].index(settings.get("difficulty", "hard")))
    if "solver" in settings:
        radio = app.view_controls["CSP"][1][0]
        radio.set_active([t.get_text() for t in radio.labels].index(settings["solver"]))
    path = os.path.join(out_dir, f"demo_{view.replace(' ', '_').lower()}.gif")
    writer = PillowWriter(fps=1000 / ms)
    with writer.saving(app.fig, path, dpi=dpi):
        writer.grab_frame()
        for _ in range(max_frames):
            if not app.step():
                break
            writer.grab_frame()
        for _ in range(3):          # hold the last frame
            writer.grab_frame()
    return path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(PLANS))
    args = ap.parse_args(argv)
    os.makedirs("results", exist_ok=True)
    for v in ([args.only] if args.only else PLANS):
        print("saved", record(v))


if __name__ == "__main__":
    main()
