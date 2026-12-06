"""Live visualization for the demo.

  python -m viz.app                 # opens the window (Search view)
  python -m viz.app --view Episode  # start on another view

Controls (bottom of the window):
  View             Search | CSP | Game tree | MDP | Q-learning | Bayes net | Episode
  Step / Play / Reset, keyboard: right arrow = step, space = play/pause, r = reset
  Seed box         type a seed and press Enter (the instructor's seed)
  Speed slider     milliseconds per step while playing
  Map              easy | medium | hard
  Two settings per view (shown for the current view only):
    Search   heuristic (Euclidean / Landmark) and heuristic weight (x1.0 .. x2.0)
    CSP      solver and number of incidents
    Game     move ordering on/off and number of ambulances
    MDP      gamma and move cost (Value Iteration sweep by sweep)
    Q-learn  exploration strategy and the seed box
    Bayes    query node and drone delay cost (VPI)
    Episode  agent (full: Bayes net + VPI + MDP staging, or baseline)  [+ the Map setting]
  Search view: click a node to see its g, h and f.
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
from matplotlib.widgets import Button, RadioButtons, Slider, TextBox

from .views import SOLVERS, CSPView, EpisodeView, GameView, SearchView
from .views_b import BNView, MDPView, RLView

MAIN = (0.03, 0.25, 0.94, 0.65)   # region the views draw into (x, y, w, h)


class App:
    def __init__(self, view="Search"):
        self.fig = plt.figure(figsize=(15, 8.6))
        self.fig.canvas.manager.set_window_title("CIS475 Dispatch Agent: live visualization") \
            if getattr(self.fig.canvas, "manager", None) else None
        self.views = {"Search": SearchView(), "CSP": CSPView(), "Game tree": GameView(),
                      "MDP": MDPView(), "Q-learning": RLView(), "Bayes net": BNView(),
                      "Episode": EpisodeView()}
        self.params = dict(seed="1", difficulty="hard", heuristic="Landmark", weight=1.0,
                           solver="MRV + AC-3", incidents=6, ordered="on", ambulances=2, agent="Full agent",
                           gamma=0.92, move_cost=0.35, strategy="epsilon_greedy", drone_cost=2.0,
                           query="Severity")
        self.playing = False
        self.timer = self.fig.canvas.new_timer(interval=400)
        self.timer.add_callback(self._tick)
        self._build_controls()
        self.view_name = view
        self.radio_view.set_active(list(self.views).index(view))
        self.fig.canvas.mpl_connect("key_press_event", self._key)
        self.fig.canvas.mpl_connect("button_press_event", self._click)

    # ------------------------------------------------------------ controls
    def _ax(self, rect):
        ax = self.fig.add_axes(rect)
        self._controls.append(ax)
        return ax

    def _build_controls(self):
        self._controls = []
        f = self.fig
        self.fig.text(0.01, 0.205, "View", fontsize=8, weight="bold")
        self.radio_view = RadioButtons(self._ax([0.01, 0.01, 0.09, 0.19]), list(self.views))
        self.radio_view.on_clicked(self.set_view)
        self.b_step = Button(self._ax([0.12, 0.14, 0.07, 0.05]), "Step ▶|")
        self.b_play = Button(self._ax([0.20, 0.14, 0.07, 0.05]), "Play ▶")
        self.b_reset = Button(self._ax([0.28, 0.14, 0.07, 0.05]), "Reset ⟲")
        self.b_step.on_clicked(lambda _: self.step())
        self.b_play.on_clicked(lambda _: self.toggle_play())
        self.b_reset.on_clicked(lambda _: self.reset())
        self.t_seed = TextBox(self._ax([0.16, 0.07, 0.06, 0.045]), "Seed ", initial=self.params["seed"])
        self.t_seed.on_submit(lambda s: self._set("seed", s.strip()))
        self.s_speed = Slider(self._ax([0.16, 0.025, 0.19, 0.03]), "ms/step", 50, 1500, valinit=400, valstep=50)
        self.s_speed.on_changed(lambda v: setattr(self.timer, "interval", int(v)))
        self.fig.text(0.375, 0.205, "Map", fontsize=8, weight="bold")
        self.radio_map = RadioButtons(self._ax([0.37, 0.03, 0.07, 0.17]), ["easy", "medium", "hard"], active=2)
        self.radio_map.on_clicked(lambda v: self._set("difficulty", v))

        # view-specific settings: (axes list, widgets) per view
        self.view_controls = {}
        a1 = self._ax([0.47, 0.08, 0.11, 0.12])
        r_h = RadioButtons(a1, ["Landmark", "Euclidean"])
        r_h.on_clicked(lambda v: self._set("heuristic", v))
        a2 = self._ax([0.64, 0.12, 0.2, 0.03])
        s_w = Slider(a2, "h weight", 1.0, 2.0, valinit=1.0, valstep=0.25)
        s_w.on_changed(lambda v: self._set("weight", float(v)))
        self.view_controls["Search"] = ([a1, a2], [r_h, s_w])

        b1 = self._ax([0.47, 0.03, 0.17, 0.17])
        r_s = RadioButtons(b1, list(SOLVERS), active=list(SOLVERS).index("MRV + AC-3"))
        r_s.on_clicked(lambda v: self._set("solver", v))
        b2 = self._ax([0.72, 0.12, 0.15, 0.03])
        s_n = Slider(b2, "incidents", 4, 10, valinit=6, valstep=2)
        s_n.on_changed(lambda v: self._set("incidents", int(v)))
        self.view_controls["CSP"] = ([b1, b2], [r_s, s_n])

        c1 = self._ax([0.47, 0.08, 0.11, 0.12])
        r_o = RadioButtons(c1, ["on", "off"])
        r_o.on_clicked(lambda v: self._set("ordered", v))
        c2 = self._ax([0.70, 0.12, 0.12, 0.03])
        s_a = Slider(c2, "ambulances", 2, 3, valinit=2, valstep=1)
        s_a.on_changed(lambda v: self._set("ambulances", int(v)))
        self.view_controls["Game tree"] = ([c1, c2], [r_o, s_a])

        d1 = self._ax([0.47, 0.08, 0.13, 0.12])
        r_d = RadioButtons(d1, ["Full agent", "Baseline"])
        r_d.on_clicked(lambda v: self._set("agent", v))
        self.view_controls["Episode"] = ([d1], [r_d])

        e1 = self._ax([0.50, 0.12, 0.15, 0.03])
        s_g = Slider(e1, "gamma", 0.5, 0.99, valinit=0.92, valstep=0.01)
        s_g.on_changed(lambda v: self._set("gamma", float(v)))
        e2 = self._ax([0.73, 0.12, 0.15, 0.03])
        s_m = Slider(e2, "move cost", 0.0, 40.0, valinit=0.35, valstep=0.05)
        s_m.on_changed(lambda v: self._set("move_cost", float(v)))
        self.view_controls["MDP"] = ([e1, e2], [s_g, s_m])

        f1 = self._ax([0.47, 0.08, 0.14, 0.12])
        r_st = RadioButtons(f1, ["epsilon_greedy", "optimistic"])
        r_st.on_clicked(lambda v: self._set("strategy", v))
        self.view_controls["Q-learning"] = ([f1], [r_st])

        g1 = self._ax([0.47, 0.08, 0.13, 0.12])
        r_q = RadioButtons(g1, ["Severity", "CriticalTrauma", "HighwayPileup"])
        r_q.on_clicked(lambda v: self._set("query", v))
        g2 = self._ax([0.70, 0.12, 0.15, 0.03])
        s_dc = Slider(g2, "drone cost", 0.0, 2.5, valinit=2.0, valstep=0.05)
        s_dc.on_changed(lambda v: self._set("drone_cost", float(v)))
        self.view_controls["Bayes net"] = ([g1, g2], [r_q, s_dc])
        self.labels = {"Search": "Heuristic", "CSP": "Solver", "Game tree": "Move ordering",
                       "Episode": "Agent", "MDP": "Value Iteration settings",
                       "Q-learning": "Exploration (+ seed box)", "Bayes net": "Query node"}
        self.setting_label = self.fig.text(0.47, 0.205, "", fontsize=8, weight="bold")
        self.status = self.fig.text(0.01, 0.955, "", fontsize=10, weight="bold")

    # ------------------------------------------------------------ actions
    def _set(self, key, value):
        self.params[key] = value
        self.reset()

    def set_view(self, name):
        self.view_name = name
        for v, (axes, _) in self.view_controls.items():
            for ax in axes:
                ax.set_visible(v == name)
        self.setting_label.set_text(self.labels[name])
        self.reset()

    @property
    def view(self):
        return self.views[self.view_name]

    def reset(self):
        self.pause()
        p = dict(self.params)
        p["seed"] = int(p["seed"]) if str(p["seed"]).lstrip("-").isdigit() else 1
        if self.view_name == "Episode":
            p["seed"] = None if self.params["seed"] in ("", "default") else p["seed"]
        self.view.reset(**p)
        self.redraw()

    def step(self):
        moved = self.view.step()
        self.redraw()
        if not moved:
            self.pause()
        return moved

    def toggle_play(self):
        self.pause() if self.playing else self.play()

    def play(self):
        self.playing = True
        self.b_play.label.set_text("Pause ❚❚")
        self.timer.start()

    def pause(self):
        self.playing = False
        if hasattr(self, "b_play"):
            self.b_play.label.set_text("Play ▶")
        self.timer.stop()

    def _tick(self):
        if self.playing:
            self.step()

    def _key(self, e):
        if e.key == "right":
            self.step()
        elif e.key == " ":
            self.toggle_play()
        elif e.key == "r":
            self.reset()

    def _click(self, e):
        if e.inaxes is not None and hasattr(self.view, "click") and e.xdata is not None:
            self.view.click(e.inaxes, e.xdata, e.ydata)
            self.redraw()

    # ------------------------------------------------------------ drawing
    def redraw(self):
        for ax in list(self.fig.axes):
            if ax not in self._controls:
                ax.remove()
        self.view.draw(self.fig, MAIN)
        self.status.set_text(f"{self.view.status()}    |    seed {self.params['seed']}    |    "
                             f"{'playing' if self.playing else 'paused'}")
        self.fig.canvas.draw_idle()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", default="Search",
                    choices=["Search", "CSP", "Game tree", "MDP", "Q-learning", "Bayes net", "Episode"])
    args = ap.parse_args(argv)
    App(args.view)
    plt.show()


if __name__ == "__main__":
    main()
