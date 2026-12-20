"""
The chain of the course (chapter 13, "Why dithering fails"): states 0..n,
action right moves from k to k+1, action left returns to 0, the reward 1 is
at n, which ends the episode. Number of steps needed to reach n for the first
time:
  * the uniform random policy: exactly 2^(n+1) - 2 in expectation (the
    proposition of the course), and an average over simulated runs;
  * a greedy Q-learning agent with optimistic initial values (Q = 1 / (1 -
    gamma), the largest possible value), step size 1, ties broken towards
    left, the worse action: deterministic.
Usage: python3 chain_exploration.py [figure.png]
"""
import sys
import numpy as np

GAMMA = 0.9


def optimistic_steps(n):
    q = np.full((n, 2), 1 / (1 - GAMMA))       # actions: 0 = left, 1 = right
    s, steps = 0, 0
    while True:
        a = 0 if q[s, 0] >= q[s, 1] else 1      # greedy, ties towards left
        s2 = 0 if a == 0 else s + 1
        steps += 1
        if s2 == n:
            return steps
        q[s, a] = 0 + GAMMA * q[s2].max()       # Q-learning, step size 1
        s = s2


def random_steps(n, rng):
    s, steps = 0, 0
    while s < n:
        s = s + 1 if rng.random() < 0.5 else 0
        steps += 1
    return steps


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    ns = list(range(2, 21, 2))
    opt = [optimistic_steps(n) for n in ns]
    sim = [np.mean([random_steps(n, rng) for _ in range(200)])
           if n <= 14 else np.nan for n in ns]
    for n, o, r in zip(ns, opt, sim):
        print(f"n = {n:2d}: optimistic {o:5d} steps, random "
              f"{2 ** (n + 1) - 2:8d} expected ({r:.0f} simulated)")
    if len(sys.argv) > 1:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.4, 3.0))
        ax.plot(ns, [2 ** (n + 1) - 2 for n in ns], color="#e45756", lw=1.8,
                label="random policy: $2^{n+1} - 2$")
        ax.plot(ns, sim, "o", color="#e45756", ms=4,
                label="random policy, simulated (200 runs)")
        ax.plot(ns, opt, "s-", color="#4c78a8", lw=1.8, ms=4,
                label="greedy with optimistic values")
        ax.set_yscale("log")
        ax.set_xticks(ns)
        ax.set_xlabel("length of the chain $n$")
        ax.set_ylabel("steps to reach the reward")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(sys.argv[1], dpi=150)
        print("saved", sys.argv[1])
