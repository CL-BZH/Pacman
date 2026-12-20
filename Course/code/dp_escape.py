"""
Dynamic programming on a reduced Pacman game (course, chapter 4).
Usage: python3 dp_escape.py [figure.png]   (with a file name, also draws the
optimal values for one ghost position and the convergence of value
iteration)

Maze pacman_map3 of game v1, Pacman and ONE ghost (aggressiveness 0.74),
no cookies. Pacman must reach a power cookie placed in a corner; reaching it
gives +10 and ends the episode, being eaten gives -35 and ends it, and each
move costs -0.15. Order of a step (as for the ghosts 1, 2, ... of the game):
Pacman moves, then the ghost; Pacman is eaten if both are on the same cell
after either move. The ghost chases with probability 0.74 (to a next cell of
a shortest path, uniformly if there are several), and otherwise moves
uniformly to a cell reachable in one move (including its own cell).

The state is (Pacman's cell, ghost's cell): 77 x 77 = 5929 states.
"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from pacman_maps import pacman_map3 as M

GAMMA, LIVING, GOAL_R, DEAD_R, AGGR = 0.99, -0.15, 10.0, -35.0, 0.74
MOVES = {"E": (0, 1), "N": (-1, 0), "W": (0, -1), "S": (1, 0), "I": (0, 0)}
ACTIONS = list(MOVES)
cells = sorted(M.rooms)
idx = {c: k for k, c in enumerate(cells)}
n = len(cells)
GOAL = (9, 13)                       # bottom right corner of the maze

def step(c, d):
    t = (c[0] + d[0], c[1] + d[1])
    return t if t in M.rooms else c

nbrs = [sorted({step(c, d) for d in MOVES.values()}) for c in cells]
# maze distances (BFS)
dist = np.full((n, n), np.inf)
for k, c in enumerate(cells):
    dist[k, k] = 0; front = [c]
    while front:
        new = []
        for x in front:
            for y in nbrs[idx[x]]:
                if dist[k, idx[y]] == np.inf:
                    dist[k, idx[y]] = dist[k, idx[x]] + 1; new.append(y)
        front = new

def ghost_dist(g, p):
    """Distribution of the ghost's next cell (ghost at g, Pacman at p)."""
    out = {}
    nb = nbrs[idx[g]]
    best = min(dist[idx[x], idx[p]] for x in nb)
    chase = [x for x in nb if dist[idx[x], idx[p]] == best]
    for x in chase:
        out[x] = out.get(x, 0) + AGGR / len(chase)
    for x in nb:
        out[x] = out.get(x, 0) + (1 - AGGR) / len(nb)
    return out

S = [(p, g) for p in cells for g in cells]
sid = {s: k for k, s in enumerate(S)}
nS, nA = len(S), len(ACTIONS)
# Transitions: for each (s, a) a list of (prob, reward, next state or -1 if terminal)
T = [[None] * nA for _ in range(nS)]
for k, (p, g) in enumerate(S):
    for a, act in enumerate(ACTIONS):
        if p == g or p == GOAL:       # terminal states (absorbing, value 0)
            T[k][a] = [(1.0, 0.0, -1)]; continue
        p2 = step(p, MOVES[act])
        if p2 == g:
            T[k][a] = [(1.0, LIVING + DEAD_R, -1)]; continue
        if p2 == GOAL:
            T[k][a] = [(1.0, LIVING + GOAL_R, -1)]; continue
        out = []
        for g2, pr in ghost_dist(g, p2).items():
            if g2 == p2:
                out.append((pr, LIVING + DEAD_R, -1))
            else:
                out.append((pr, LIVING, sid[(p2, g2)]))
        T[k][a] = out

def backup(v, k, a):
    return sum(pr * (r + (GAMMA * v[s2] if s2 >= 0 else 0.0)) for pr, r, s2 in T[k][a])

def value_iteration(tol=1e-8, history=None):
    v = np.zeros(nS); it = 0
    while True:
        it += 1
        new = np.array([max(backup(v, k, a) for a in range(nA)) for k in range(nS)])
        delta = np.max(np.abs(new - v)); v = new
        if history is not None:
            history.append(v.copy())
        if delta < tol:
            return v, it

def greedy(v):
    return np.array([max(range(nA), key=lambda a: backup(v, k, a)) for k in range(nS)])

def evaluate(pi, tol=1e-10):
    v = np.zeros(nS)
    while True:
        new = np.array([backup(v, k, pi[k]) for k in range(nS)])
        if np.max(np.abs(new - v)) < tol:
            return new
        v = new

def policy_iteration():
    pi = np.full(nS, ACTIONS.index("I")); it = 0
    while True:
        it += 1
        v = evaluate(pi)
        new = greedy(v)
        if np.array_equal(new, pi):
            return pi, v, it
        pi = new

def success_probability(pi, tol=1e-12):
    """Probability of reaching the goal (gamma = 1, reward 1 at the goal)."""
    v = np.zeros(nS)
    while True:
        new = np.zeros(nS)
        for k in range(nS):
            p, g = S[k]
            if p == g or p == GOAL:
                continue
            for pr, r, s2 in T[k][pi[k]]:
                new[k] += pr * ((1.0 if r > 0 else 0.0) if s2 < 0 else v[s2])
        if np.max(np.abs(new - v)) < tol:
            return new
        v = new

def expected_moves(pi, tol=1e-9):
    """Expected number of moves until the end of the episode under pi."""
    v = np.zeros(nS)
    while True:
        new = np.zeros(nS)
        for k in range(nS):
            p, g = S[k]
            if p == g or p == GOAL:
                continue
            new[k] = sum(pr * (1 + (v[s2] if s2 >= 0 else 0)) for pr, r, s2 in T[k][pi[k]])
        if np.max(np.abs(new - v)) < tol:
            return new
        v = new


if __name__ == "__main__":
    print("Solving the reduced game by value and policy iteration (about 15 seconds)...",
          flush=True)
    history = []
    v, it_vi = value_iteration(history=history)
    pi_vi = greedy(v)
    pi_pi, v_pi, it_pi = policy_iteration()
    print(f"{nS} states; value iteration: {it_vi} sweeps; "
          f"policy iteration: {it_pi} iterations")
    print(f"max |v_VI - v_PI| = {np.max(np.abs(v - v_pi)):.1e}; "
          f"the policies differ in {np.sum(pi_vi != pi_pi)} states")
    # Naive policy: shortest path to the goal, ignoring the ghost
    naive = np.array([min(range(nA), key=lambda a: (
        dist[idx[step(p, MOVES[ACTIONS[a]])], idx[GOAL]], a)) for (p, g) in S])
    ps_opt, ps_naive = success_probability(pi_vi), success_probability(naive)
    live = [k for k, (p, g) in enumerate(S) if p != g and p != GOAL]
    print(f"success probability over the non-terminal states: optimal "
          f"min {ps_opt[live].min():.4f} mean {ps_opt[live].mean():.4f}; "
          f"shortest path mean {ps_naive[live].mean():.4f}")
    k = sid[((5, 7), (7, 12))]
    em_opt = expected_moves(pi_vi)
    print(f"start Pacman (5, 7), ghost (7, 12): v* = {v[k]:.2f}; success optimal "
          f"{ps_opt[k]:.3f} in {em_opt[k]:.1f} moves on average, "
          f"shortest path {ps_naive[k]:.3f}")

    if len(sys.argv) > 1:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        G0, P0 = (7, 12), (5, 7)
        H, W = max(c[0] for c in cells) + 2, max(c[1] for c in cells) + 2
        val = np.full((H, W), np.nan)
        arrows = []
        for c in cells:
            if c in (G0, GOAL):
                continue
            kk = sid[(c, G0)]
            val[c] = v[kk]
            d = MOVES[ACTIONS[pi_vi[kk]]]
            arrows.append((c[1], c[0], d[1], -d[0]))
        fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.4),
                                gridspec_kw={"width_ratios": [1.25, 1]})
        ax = axs[0]
        wall = np.where(np.isnan(val), 1.0, np.nan)
        for c in (G0, GOAL):
            wall[c] = np.nan
        ax.imshow(wall, cmap="Greys", vmin=0, vmax=1.4)
        im = ax.imshow(val, cmap="Blues", vmin=-10, vmax=10)
        for x, y, dx, dy in arrows:
            if dx == 0 and dy == 0:
                ax.plot(x, y, "o", ms=2.5, color="#e45756")
            else:
                ax.annotate("", (x + 0.32 * dx, y - 0.32 * dy),
                            (x - 0.32 * dx, y + 0.32 * dy),
                            arrowprops=dict(arrowstyle="->", lw=0.9,
                                            color="#e45756"))
        ax.text(G0[1], G0[0], "G", ha="center", va="center", fontsize=9,
                fontweight="bold", color="#b22222")
        ax.text(GOAL[1], GOAL[0], "C", ha="center", va="center", fontsize=9,
                fontweight="bold", color="#2e7d32")
        ax.plot(P0[1], P0[0], "s", ms=11, mfc="none", mec="#f28e2b", mew=1.6)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title("optimal values and moves, ghost at (7, 12)", fontsize=9)
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        cb.ax.tick_params(labelsize=7)
        cb.set_label(r"$v_\star$", fontsize=8)
        ax = axs[1]
        err = [np.max(np.abs(h - v_pi)) for h in history]
        k = np.arange(1, len(err) + 1)
        e0 = np.max(np.abs(v_pi))
        ax.semilogy(k, err, "o-", ms=3, color="#4c78a8",
                    label=r"$\|v_k - v_\star\|_\infty$")
        ax.semilogy(k, e0 * GAMMA ** k, "--", color="#999999",
                    label=r"bound $\gamma^k \|v_0 - v_\star\|_\infty$")
        ax.set_xlabel("sweep $k$")
        ax.set_ylabel("largest error")
        ax.set_title("value iteration", fontsize=9)
        ax.legend(frameon=False, fontsize=8, loc="lower left")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(sys.argv[1], dpi=150)
        print("errors after 10, 20, 40 sweeps:",
              [f"{err[i - 1]:.2e}" for i in (10, 20, 40)],
              f"bound after 40: {e0 * GAMMA ** 40:.1f}")
        print("saved", sys.argv[1])
