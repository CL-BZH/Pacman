"""
Learning curves of tabular Q-learning and SARSA on the reduced Pacman game
(course, chapter 5, figure of the success probability against the number of
episodes). Same seed and same runs as td_escape.py: evaluating the greedy
policy draws no random numbers, so the extra checkpoints do not change the
runs, and the values at 1000, 5000 and 20000 episodes are those of the
table of the course. About 3 minutes; the curves are saved in
td_escape_curve.json, and the figure is redrawn from it if it exists.
"""
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import td_escape as t

def runs():
    cps = tuple(sorted(set(np.unique(np.round(np.logspace(2, np.log10(20_000), 28)).astype(int)))
                       | {1_000, 5_000, 20_000}))
    curves = {}
    for method in ("q-learning", "sarsa"):
        # 200,000 episodes as in td_escape.py, so that SARSA starts from the same
        # random state as there
        _, res = t.run(method, 200_000, checkpoints=cps)
        curves[method] = res
        print(method, " ".join(f"{e}:{p:.3f}" for e, p in res if e in (1000, 5000, 20000)),
              flush=True)
    return curves


def plot(curves, out):
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    for method, col in (("q-learning", "#4c78a8"), ("sarsa", "#f58518")):
        e, p = zip(*curves[method])
        ax.plot(e, p, color=col, lw=1.8, marker="o", ms=3,
                label="Q-learning" if method == "q-learning" else "SARSA")
    ax.axhline(0.679, color="#888888", lw=1, ls="--")
    ax.text(2600, 0.60, "shortest path,\nignoring the ghost (0.679)", fontsize=8,
            color="#666666", va="top")
    ax.set_xscale("log")
    ax.set_xlabel("episodes played")
    ax.set_ylabel("success probability\nof the greedy policy")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "../../Media/td_escape_curve.png"
    data = os.path.join(os.path.dirname(os.path.abspath(__file__)), "td_escape_curve.json")
    if os.path.exists(data):          # the runs are saved: only redraw
        curves = json.load(open(data))
    else:
        curves = runs()
        json.dump(curves, open(data, "w"))
    plot(curves, out)
