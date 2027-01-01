'''
Figures of the course, the README and the logbook for game v2, made from the repository's data (and, for the
summary charts, from the evaluation results reported in the logbook, copied below).

    python3 Tools/course_figures.py danger      Media/v2_danger_map.png
    python3 Tools/course_figures.py planes      Media/v2_distance_planes.png
    python3 Tools/course_figures.py ghostmodel  Media/v2_ghost_model.png
    python3 Tools/course_figures.py agreement   Media/v2_planner_agreement.png
    python3 Tools/course_figures.py plateau     Media/v2_plateau.png
    python3 Tools/course_figures.py copying     Media/v2_copying.png
    python3 Tools/course_figures.py lostgames   Media/v2_lost_games.png
    python3 Tools/course_figures.py judge       Media/v2_judge.png
    python3 Tools/course_figures.py exits       Media/v2_exits.png
    python3 Tools/course_figures.py power_habit Media/v2_power_habit.png
    python3 Tools/course_figures.py attempts    Media/v2_attempts.png
    python3 Tools/course_figures.py ceiling     Media/v2_ceiling.png
    python3 Tools/course_figures.py signtest    Media/stats_sign_test.png
    python3 Tools/course_figures.py power       Media/stats_power.png
    python3 Tools/course_figures.py nested      Media/stats_nested.png
    python3 Tools/course_figures.py posterior   Media/ghost_posterior.png
    python3 Tools/course_figures.py all         (all of them, in Media/)

danger: the dangers of run 12's heat-map shaping (Trainings/A2C/PPO_v2/run12_heat.npz).
planes, ghostmodel: one position of a game played by run 6 (seed 60001); the distance planes of
    that position, and the distribution of a ghost's next cell under the true rules (3000
    simulations of the game's code) and under the learned model (Trainings/ghost_model_v2.npz).
agreement, plateau: the results of Tools/planner_agreement.py and of the 3000-game evaluations.
copying: the search's corrections made in new games and the games won, for the network that copies
    the search without playing (Tools/teacher_offline.py) and for run 20.
lostgames: the risk of capture in the real-time player's lost games, move by move before the capture
    (Tools/lost_games.py, Trainings/A2C/PPO_v2/lost_games_*.jsonl).
judge: how well a coming capture is announced by the network's value and by the judge learnt from the
    search's games (Tools/judge.py), and the games won by the search with each.
exits: the exit rule on a position, and the games won with it (Tools/exit_rule.py,
    Trainings/A2C/PPO_v2/exit_rule.jsonl).
power_habit: when the last power cookie is eaten, and the games won, with and without a reward for it
    (Tools/power_habit.py, Trainings/A2C/PPO_v2/power_habit.npz).
attempts: the last attempts at a stronger Pacman, alone and with the real-time search (exit_rule.jsonl
    and the search_*.jsonl files of Trainings/A2C/PPO_v2).
signtest, power: the sign test and the games it needs (course, appendix A).
nested: the nested Monte Carlo estimate of the mean entropy (course, appendix B).
'''
import sys, os, json
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

CHECKPOINT = os.path.join(REPO, "Trainings/A2C/PPO_v2/pacman_a2c_100M.pth")
GHOST_MODEL = os.path.join(REPO, "Trainings/ghost_model_v2.npz")
HEAT = os.path.join(REPO, "Trainings/A2C/PPO_v2/run12_heat.npz")
WALL, HOUSE, INK, MUTED = "#333333", "#bbbbbb", "#222222", "#666666"
GHOST_COLOURS = ["#d62728", "#c44fc4", "#1f9bb4"]   # ghosts 0, 1, 2 (also told apart by their number)
PACMAN_COLOUR = "#f2c400"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})


def board():
    from pacman_training import GAMES
    from pacman_env import PacmanEnvironment
    env = PacmanEnvironment(GAMES["v2"])
    env.reset()
    return env


def masks(env):
    m = env.map
    walls = np.ones(m.map.shape, dtype=bool)
    for c in m.rooms:
        walls[c] = False
    house = np.zeros_like(walls)
    for c in m.house:
        house[c] = True
    walls &= ~house
    return walls, house


def draw_maze(ax, env, values=None, cmap=None, vmin=0, vmax=None, numbers=None, fmt="{:.0f}",
              fontsize=5.5):
    '''The maze: walls dark, the ghosts' house grey, the open cells coloured by 'values'.'''
    walls, house = masks(env)
    if values is not None:
        im = ax.imshow(np.ma.masked_where(walls | house, values), cmap=cmap, vmin=vmin, vmax=vmax)
    else:
        im = None
        ax.imshow(np.ma.masked_where(walls | house, np.zeros(walls.shape)), cmap=ListedColormap(["white"]))
    ax.imshow(np.ma.masked_where(~walls, walls), cmap=ListedColormap([WALL]))
    ax.imshow(np.ma.masked_where(~house, house), cmap=ListedColormap([HOUSE]))
    if numbers is not None:
        for (i, j), v in np.ndenumerate(numbers):
            if not walls[i, j] and not house[i, j] and np.isfinite(v):
                dark = values is not None and vmax and ((cmap == "Blues_r" and v < 0.3 * vmax)
                                                        or (cmap == "Reds" and v > 0.6 * vmax))
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=fontsize,
                        color="white" if dark else INK)
    ax.set_xticks([])
    ax.set_yticks([])
    return im


def draw_pieces(ax, env, cookies=True, ghosts=True, ms=1.0):
    if cookies:
        for (i, j) in env.cookies:
            ax.plot(j, i, "o", color="#e0a020", ms=2 * ms)
        for (i, j) in env.power_cookies:
            ax.plot(j, i, "o", color="#2ca02c", ms=5 * ms)
    i, j = env.current_pacman_pos
    ax.plot(j, i, "o", color=PACMAN_COLOUR, ms=9 * ms, mec=INK, mew=0.8)
    ax.text(j, i, "P", ha="center", va="center", fontsize=6.5 * ms, color=INK, weight="bold",
            clip_on=True)
    if ghosts:
        for g in env.ghosts:
            i, j = g.pos
            ax.plot(j, i, "s", color=GHOST_COLOURS[g.id], ms=9 * ms, mec=INK, mew=0.8)
            ax.text(j, i, str(g.id), ha="center", va="center", fontsize=6.5 * ms, color="white",
                    weight="bold", clip_on=True)


# ---------------------------------------------------------------------------------------------
def danger(out):
    env = board()
    h = np.load(HEAT)
    p = float(h["L"]) / float(h["N"])
    d = np.maximum(0., (h["l"] + 20 * p) / (h["n"] + 20) - p)
    fig, ax = plt.subplots(figsize=(4.6, 4.3))
    shown = np.where(100 * d >= 0.05, 100 * d, np.nan)   # (no number where the danger is 0)
    im = draw_maze(ax, env, 100 * d, cmap="Reds", vmax=100 * d.max(), numbers=shown, fmt="{:.1f}",
                   fontsize=5)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cb.set_label("danger (points of loss rate)")
    ax.set_title(f"Danger of each cookie, run 12 ({int(h['seen']):,} games;\n"
                 f"loss rate {100 * p:.1f}% with 20 cookies left)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("saved", out)


# ---------------------------------------------------------------------------------------------
def position(seed=60001, want_ghost=2, max_dist=3):
    '''A position of a game played by run 6 where ghost 'want_ghost' is near Pacman and may go
    several ways: (env, agent, action).'''
    import torch
    import pacman_play as pp
    from pacman_search import neighbour_cells
    torch.set_num_threads(1)
    sys.argv = ["pacman_play.py", "-g", "v2", "-a", "a2c", "-f", "2"]
    args = pp.parse_args()
    env, agent, _, _ = pp.make_player(args, CHECKPOINT, quiet=True)
    state = pp.new_game(agent, seed)
    n = 0
    while not env.end and n < 800:
        n += 1
        _, action = agent.select_action(state, stockastic=False)
        pi, pj = env.current_pacman_pos
        for g in env.ghosts:
            if (g.id == want_ghost and env.power_credit == 0 and n > 20
                    and abs(g.pos[0] - pi) + abs(g.pos[1] - pj) <= max_dist
                    and len(neighbour_cells(env, tuple(int(c) for c in g.pos))) >= 3
                    and len(env.ghosts) == 3):
                return env, agent, action, n
        env.step(action)
        state = agent.observe(0)
    raise RuntimeError("no such position")


def planes(out):
    from pacman_agents import distance_image, DISTANCE_SCALE
    env, agent, action, n = position()
    d = distance_image(env)
    walls, house = masks(env)
    full = lambda a: np.pad(a, 1, constant_values=np.nan)   # (the planes have no border)
    titles = ["Pacman's distance", "ghost 0's distance", "ghost 1's distance", "ghost 2's distance",
              "Pacman's safe cells (green)"]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.6))
    axes = axes.ravel()
    draw_maze(axes[0], env)
    draw_pieces(axes[0], env)
    axes[0].set_title(f"The position (seed 60001, move {n})")
    for k, ax in enumerate(axes[1:]):
        if k < 4:
            v = full(d[:, :, k] * DISTANCE_SCALE)
            v[walls] = np.nan
            im = draw_maze(ax, env, v, cmap="Blues_r", vmax=DISTANCE_SCALE, numbers=v, fontsize=5)
        else:
            v = full(d[:, :, 4])
            draw_maze(ax, env, v, cmap=ListedColormap(["#f3f3f3", "#7fc97f"]), vmax=1)
        draw_pieces(ax, env, cookies=False, ghosts=True, ms=0.8)
        ax.set_title(titles[k])
    fig.tight_layout()
    fig.colorbar(im, ax=list(axes), fraction=0.02, pad=0.02, label="maze distance (moves)")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("saved", out)


def ghostmodel(out, K=3000):
    from collections import Counter
    import ghost_model as gm
    env, agent, action, n = position()
    ghost = [g for g in env.ghosts if g.id == 2][0]
    pos = tuple(int(c) for c in ghost.pos)
    sit = gm.situation(env, action)
    model = gm.GhostModel.load(GHOST_MODEL)
    cells, cum = model.distribution(env, ghost.id, pos, ghost.heading, sit)
    q = np.diff(np.concatenate([[0.], cum]))
    true = Counter()
    state = np.random.get_state()
    for k in range(K):
        np.random.seed(k)
        sim = env.clone()
        sim.step(action)
        for g in sim.ghosts:
            if g.id == 2:
                true[tuple(int(c) for c in g.pos)] += 1
    np.random.set_state(state)
    total = sum(true.values())
    p = {c: true[c] / total for c in cells}
    # the board, and a zoom on the ghost's neighbourhood
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(8.6, 4.0), gridspec_kw={"width_ratios": [1.3, 1]})
    draw_maze(ax0, env)
    draw_pieces(ax0, env)
    i0, j0 = pos
    pi, pj = env.current_pacman_pos
    box = (max(0, min(i0, pi) - 1), min(env.map.rows - 1, max(i0, pi) + 1),
           max(0, min(j0, pj) - 2), min(env.map.columns - 1, max(j0, pj) + 2))
    ax0.add_patch(Rectangle((box[2] - 0.5, box[0] - 0.5), box[3] - box[2] + 1, box[1] - box[0] + 1,
                            fill=False, ec="#1f77b4", lw=1.6))
    ax0.set_title(f"Game of seed 60001, move {n}: Pacman (P) moves {action}")
    draw_maze(ax1, env)
    draw_pieces(ax1, env, cookies=False, ms=1.6)
    for c in cells:
        ax1.add_patch(Rectangle((c[1] - 0.5, c[0] - 0.5), 1, 1, fill=False, ec="#1f77b4", lw=1.4))
        dx = 0.62 if c == pos else 0.   # (beside the ghost when it stays)
        ax1.text(c[1] + dx, c[0], f"{100 * p[c]:.0f}%\n{100 * q[cells.index(c)]:.0f}%",
                 ha="left" if dx else "center", va="center", fontsize=8, color=INK,
                 bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
    ax1.set_xlim(box[2] - 0.5, box[3] + 0.5)
    ax1.set_ylim(box[1] + 0.5, box[0] - 0.5)
    ax1.set_title("Zoom: ghost 2's next cell, true rules (top)\nand learned model (bottom)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("saved", out, {c: (round(p[c], 3), round(float(q[cells.index(c)]), 3)) for c in cells})


# ---------------------------------------------------------------------------------------------
def agreement(out):
    '''Results of Tools/planner_agreement.py (LOGBOOK, "A ghost model learned from watched games").'''
    from scipy.stats import binomtest
    # (agreeing positions, positions) with the first exact search, 100 simulations
    groups = ["all positions\n(990)", "the first exact search\noverrides the agent (89)",
              "it keeps the agent's\nmove (901)"]
    exact2 = [(932, 990), (57, 89), (875, 901)]
    learned = [(924, 990), (60, 89), (864, 901)]
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(9.0, 3.4), gridspec_kw={"width_ratios": [1.6, 1]})
    x = np.arange(3)
    for k, (name, data, colour) in enumerate([("second exact search", exact2, "#4c78a8"),
                                              ("search with the learned model", learned, "#f58518")]):
        rates = np.array([a / b for a, b in data])
        ci = [binomtest(a, b).proportion_ci(0.95) for a, b in data]
        err = np.array([[r - c.low for r, c in zip(rates, ci)], [c.high - r for r, c in zip(rates, ci)]])
        ax0.bar(x + (k - 0.5) * 0.36, 100 * rates, 0.34, color=colour, label=name,
                yerr=100 * err, capsize=3, error_kw=dict(ecolor=INK, lw=0.8))
        for xi, r in zip(x, rates):
            ax0.text(xi + (k - 0.5) * 0.36, 2, f"{100 * r:.0f}", ha="center", va="bottom", fontsize=8,
                     color="white", weight="bold")
    ax0.set_xticks(x, groups)
    ax0.set_ylim(0, 100)
    ax0.set_ylabel("same move as the first exact search (%)")
    ax0.set_title("100 simulations, 990 positions (95% intervals)")
    ax0.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=8)
    ax0.spines[["top", "right"]].set_visible(False)
    # 100 against 400 simulations, two exact searches, on the same 89 positions
    ax1.bar([0, 1], [64.0, 77.5], 0.55, color=["#4c78a8", "#2a4f7a"])
    for xi, v in zip([0, 1], [64.0, 77.5]):
        ax1.text(xi, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax1.set_xticks([0, 1], ["100 simulations", "400 simulations"])
    ax1.set_ylim(0, 100)
    ax1.set_title("Two exact searches agree, on the 89\npositions where the first overrides "
                  "(p = 0.02)")
    ax1.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("saved", out)


def plateau(out):
    '''The last four checkpoints of runs 9 to 15 on the same 3000 games (LOGBOOK tables), and the
    fine-tuning of run 6 with the search as teacher (run 17) and without it (run 18), the
    second round of the teacher (run 19, run 17 + 15M steps) and the stronger teacher (run 20,
    run 6 + 15M steps).'''
    runs = [("run 9\n1 frame", [60.4, 60.8, 62.9, 65.8]),
            ("run 10\nγ = 0.995", [57.4, 61.7, 60.8, 59.2]),
            ("run 11\n= run 9", [58.4, 62.6, 60.5, 61.4]),
            ("run 12\nshaping", [64.9, 61.6, 61.8, 63.8]),
            ("run 13\nshaping ×3", [62.7, 61.8, 66.0, 63.7]),
            ("run 14\ndeeper net", [52.8, None, None, 55.1]),
            ("run 15\ndistances", [61.1, 62.3, 62.6, 61.0])]
    swa = {3: 63.9, 4: 64.3, 6: 63.5}   # runs 12, 13, 15 (LOGBOOK, "Averaging the last checkpoints")
    # Run 6 fine-tuned for 15M steps (LOGBOOK, "The search as teacher inside PPO"): 13M, 14M, 15M
    tuned = [("run 18\nno teacher", [64.9]), ("run 17\nsearch as\nteacher", [68.2, 68.0, 69.1]),
             ("run 19\nsecond\nround", [69.6, 67.8, 67.7]),   # run 17 + 15M steps, new targets
             ("run 20\nstronger\nteacher", [69.3, 69.3, 70.3])]   # run 6 + 15M, 400 simulations
    fig, ax = plt.subplots(figsize=(9.6, 3.4))
    ax.axhspan(60, 64, color="#eeeeee", zorder=0)
    ax.text(5.0, 64.2, "60–64%", ha="center", va="bottom", fontsize=8, color=MUTED)
    for k, (name, vals) in enumerate(runs):
        v = [x for x in vals if x is not None]
        ax.plot([k] * len(v), v, "o", ms=6, color="#4c78a8", mec="white", mew=1, zorder=3,
                label="checkpoints at 57M to 60M steps" if k == 0 else None)
        m = np.mean(v)
        ax.plot([k - 0.25, k + 0.25], [m, m], color=INK, lw=2, zorder=4, label="mean" if k == 0 else None)
        if k in swa:   # the network whose weights are the average of the 4 checkpoints
            ax.plot(k + 0.32, swa[k], "D", ms=6, color="#f58518", mec="white", mew=1, zorder=5,
                    label="average of the 4 checkpoints' weights" if k == 3 else None)
    x0 = len(runs) + 0.5   # the fine-tunings of run 6, after a gap
    ax.axvline(x0 - 0.5, color=MUTED, lw=0.8, ls=":")
    for j, (name, vals) in enumerate(tuned):
        ax.plot([x0 + j] * len(vals), vals, "s", ms=6, color="#54a24b", mec="white", mew=1, zorder=3,
                label="+15M steps (runs 17, 19, 20: 13M to 15M; run 18: 15M)" if j == 1 else None)
        m = np.mean(vals)
        ax.plot([x0 + j - 0.25, x0 + j + 0.25], [m, m], color=INK, lw=2, zorder=4)
    # The expert-iteration agent (the default of game v2), on the same games
    ax.axhline(67.2, color="#54a24b", lw=1, ls="--", zorder=1)
    ax.text(x0 - 0.45, 67.4, "expert iteration agent, 67.2%", ha="right", va="bottom", fontsize=8,
            color=MUTED)
    ax.set_xticks(list(range(len(runs))) + [x0 + j for j in range(len(tuned))],
                  [r[0] for r in runs] + [t[0] for t in tuned])
    ax.set_ylabel("games won (%), same 3000 games")
    ax.set_ylim(50, 72)
    ax.set_title("Training alone stops at the same level; the search as teacher goes above it")
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("saved", out)


def ceiling(out):
    '''Results of Tools/ceiling.py (LOGBOOK, "Were the agent's losses already lost?").'''
    from scipy.stats import binomtest
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(8.6, 3.0), gridspec_kw={"width_ratios": [1.3, 1]})
    names = ["agent alone", "agent with the search\n(100 simulations, horizon 10)"]
    saved = [91, 93]
    for k, (n, v) in enumerate(zip(names, saved)):
        ci = binomtest(v, 120).proportion_ci(0.95)
        ax0.barh(k, 100 * v / 120, 0.55, color="#4c78a8",
                 xerr=[[100 * (v / 120 - ci.low)], [100 * (ci.high - v / 120)]], capsize=3,
                 error_kw=dict(ecolor=INK, lw=0.8))
        ax0.text(2, k, f"{v} of 120", va="center", color="white", fontsize=8.5, weight="bold")
    ax0.set_yticks([0, 1], names)
    ax0.invert_yaxis()
    ax0.set_xlim(0, 100)
    ax0.set_xlabel("playouts saved (%), 95% intervals")
    ax0.set_title("From 8 moves before the agent was caught")
    ax0.spines[["top", "right"]].set_visible(False)
    ax1.barh(0, 5, 0.55, color="#4c78a8", label="saved")
    ax1.barh(0, 22, 0.55, left=5, color="#cccccc", label="lost")
    ax1.text(2.5, 0, "5", ha="center", va="center", color="white", fontsize=8.5, weight="bold")
    ax1.text(16, 0, "22", ha="center", va="center", color=INK, fontsize=8.5)
    ax1.set_yticks([0], ["much stronger search\n(400 simulations,\nhorizon 30)"])
    ax1.set_xlim(0, 27)
    ax1.set_xlabel("playouts")
    ax1.set_title("On the 27 playouts the first search lost")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=2, frameon=False, fontsize=8)
    ax1.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("saved", out)


def signtest(out):
    '''The sign test on two comparisons of the logbook: the law of the number of games won only by
    the first player when the two are equally strong, Bin(m, 1/2), with the observed split and the
    two tails that make the p-value (course, appendix A).'''
    from scipy.stats import binom
    cases = [(632, 595, "stronger teacher against\nfirst teacher round"),
             (679, 585, "stronger teacher against\nexpert iteration agent")]
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.0), gridspec_kw={"width_ratios": [1, 1, 0.6]})
    for ax, (x, y, title) in zip(axes[:2], cases):
        m = x + y
        k = np.arange(int(m / 2 - 70), int(m / 2 + 71))
        pk = binom.pmf(k, m, 0.5)
        hi, lo = max(x, y), m - max(x, y)
        tail = (k >= hi) | (k <= lo)
        ax.bar(k[~tail], pk[~tail], width=1.0, color="#c9d6e8", lw=0)
        ax.bar(k[tail], pk[tail], width=1.0, color="#e45756", lw=0)
        ax.axvline(m / 2, color=MUTED, lw=0.8, ls=":")
        ax.axvline(x, color=INK, lw=1.2)
        p = min(1., 2 * binom.sf(hi - 1, m, 0.5))
        top = pk.max()
        ax.annotate(f"{x}", xy=(x, top * 0.62), xytext=(x + 8, top * 0.9), fontsize=8.5,
                    color=INK, arrowprops=dict(arrowstyle="-", color=INK, lw=0.6))
        ptxt = f"{p:.2f}" if p >= 0.01 else f"{p:.4f}"
        ax.text(0.02, 0.97, f"m = {m}\n\np = {ptxt}",
                transform=ax.transAxes, ha="left", va="top", fontsize=8.5, color=INK)
        ax.set_ylim(0, top * 1.12)
        if p < 0.05:   # the tails are thin: a zoom on the right one, in the third panel
            kz = (k >= hi - 6) & (k <= hi + 16)
            z = axes[2]
            z.bar(k[kz & ~tail], pk[kz & ~tail], width=1.0, color="#c9d6e8", lw=0)
            z.bar(k[kz & tail], pk[kz & tail], width=1.0, color="#e45756", lw=0)
            z.axvline(x, color=INK, lw=1.2)
            z.set_title(f"zoom: its right tail\n({hi - 6} to {hi + 16})")
            z.set_xlabel("won only by the first")
            z.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("won only by the first")
        ax.set_title(title)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("probability if equally strong")
    fig.tight_layout(w_pad=2.5)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("saved", out)


def power(out):
    '''Games needed to detect a difference d of win rates with the sign test (two-sided, 5%), with
    probability 80%: n = 7.84 q / d^2, q the share of games won by only one of the two players
    (course, appendix A).'''
    d = np.linspace(0.008, 0.08, 300)
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    for q, col in [(0.41, "#4c78a8"), (0.25, "#54a24b")]:
        ax.plot(100 * d, 7.84 * q / d ** 2, color=col, lw=1.8, label=f"q = {q}")
    ax.axhline(3000, color=MUTED, lw=0.9, ls="--")
    ax.text(7.9, 3300, "3000 games", ha="right", va="bottom", fontsize=8, color=MUTED)
    ax.plot([1.2], [7.84 * 0.41 / 0.012 ** 2], "o", color="#e45756", ms=6, mec="white", zorder=5)
    ax.annotate("1.2 points, q = 0.41:\nabout 22,000 games", xy=(1.2, 7.84 * 0.41 / 0.012 ** 2),
                xytext=(2.3, 30000), fontsize=8, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.6))
    ax.set_yscale("log")
    ax.set_xlim(0.8, 8)
    ax.set_ylim(150, 80000)
    ax.set_xlabel("true difference of the win rates (points)")
    ax.set_ylabel("games needed")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("saved", out)


def nested(out):
    '''The standard deviation of the nested Monte Carlo estimate of the mean entropy of run 6's
    policy, for N states and M actions per state, or the inner sum exact (course, appendix B).
    The two variances were measured on 5911 states of 20 games played by run 6: Var(g(S)) =
    0.4579^2 between the states, E[Var(f(S, A) | S)] = 0.7671^2 - 0.4579^2 within a state.'''
    v_out = 0.4579 ** 2
    v_in = 0.7671 ** 2 - v_out
    n = np.logspace(np.log10(16), np.log10(4096), 200)
    fig, ax = plt.subplots(figsize=(5.6, 3.1))
    for m, col, lab in [(1, "#e45756", "M = 1 action per state"), (5, "#f58518", "M = 5 actions per state"),
                        (None, "#4c78a8", "inner sum exact (M = ∞)")]:
        v = v_out + (v_in / m if m else 0.)
        ax.plot(n, np.sqrt(v / n), color=col, lw=1.8, label=lab)
    ax.axvline(512, color=MUTED, lw=0.8, ls=":")
    ax.text(530, 0.12, "N = 512\n(a mini-batch)", fontsize=8, color=MUTED, va="top")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([16, 64, 256, 512, 1024, 4096], ["16", "64", "256", "512", "1024", "4096"])
    ax.set_xlabel("number of states N")
    ax.set_ylabel("standard deviation\nof the estimate")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("saved", out)


def copying(out):
    '''PPO without the teacher (run 18), the teacher without playing (Tools/teacher_offline.py) and
    both (run 20): the corrections made on the 16,531 held-out positions of round 3, and the points
    gained over run 6 with their 95% intervals, from the games won by one network only.'''
    rows = [("PPO alone\n(run 18)", None, 687, 688), ("copying alone", 54.0, 672, 659),
            ("both\n(run 20)", 52.6, 760, 587)]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 1.95), gridspec_kw={"wspace": 0.55})
    left, right = axes
    for k, (name, made, x, y) in enumerate(rows):
        if made is None:
            left.text(2, k, "not measured", va="center", fontsize=8.5, color=MUTED)
        else:
            left.barh(k, made, height=0.45, color="#4c78a8")
            left.text(made + 1.5, k, f"{made:.1f}%", va="center", color=INK)
        d = (x - y) / 3000
        h = 1.96 * np.sqrt(((x + y) / 3000 - d * d) / 3000)
        right.plot([100 * (d - h), 100 * (d + h)], [k, k], color="#54a24b", lw=2)
        right.plot(100 * d, k, "o", ms=7, color="#54a24b", mec="white", mew=1)
        right.text(100 * (d + h) + 0.4, k, f"{100 * d:+.1f}".replace("-0.0", "0.0"), va="center", color=INK)
    left.set_xlim(0, 100)
    left.set_xlabel("corrections made in new games (%)")
    left.set_title("The search's moves are copied as well", loc="left")
    right.axvline(0, color=MUTED, lw=0.9, ls=":")
    right.set_xlim(-4, 11)
    right.set_xticks([0, 5, 10])
    right.set_xlabel("points gained over run 6 (3000 games)")
    right.set_title("The games are not won as often", loc="left")
    for ax in axes:
        ax.set_yticks(range(len(rows)), [r[0] for r in rows])
        ax.set_ylim(len(rows) - 0.5, -0.6)
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.03)
    print("saved", out)


def lostgames(out):
    '''Left: the risk of capture within 40 moves, 2 to 40 moves before the capture, of the move played,
    of the other moves (mean) and in games won. Right: in how many of the lost games with all eight
    positions the risk was last below 20% at each of these distances.'''
    import glob
    import json
    sys.path.insert(0, os.path.join(REPO, "Tools"))
    from lost_games import BACK, position_risk
    rows = [json.loads(line) for f in sorted(glob.glob(os.path.join(
        REPO, "Trainings/A2C/PPO_v2/lost_games_*.jsonl"))) for line in open(f)]
    rows = [r for r in rows if "kind" in r]
    rng = np.random.default_rng(0)
    played, others, games = {b: [] for b in BACK}, {b: [] for b in BACK}, {}
    won = np.mean([position_risk(r)[0] for r in rows if r["kind"] == "won"])
    for r in rows:
        if r["kind"] == "lost":
            risk = position_risk(r)[0]
            played[r["back"]].append(risk)
            games.setdefault(r["of"], {})[r["back"]] = risk
            o = [100 * np.mean(np.array(v) > 0) for m, v in r["caught"].items() if int(m) != r["played"]]
            if o:
                others[r["back"]].append(np.mean(o))
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.4, 2.9), gridspec_kw={"wspace": 0.4})
    for data, color, name in ((others, "#e45756", "other moves (mean)"), (played, "#4c78a8", "move played")):
        m = np.array([np.mean(data[b]) for b in BACK])
        ci = np.array([np.percentile(np.array(data[b])[rng.integers(len(data[b]), size=(4000, len(data[b])))].mean(1),
                                     [2.5, 97.5]) for b in BACK])
        left.fill_between(BACK, ci[:, 0], ci[:, 1], color=color, alpha=0.2, lw=0)
        left.plot(BACK, m, "o-", color=color, ms=4, lw=1.6, label=name)
    left.axhline(won, color=MUTED, ls=":", lw=1.2, label="games won")
    left.set_xlim(41.5, 0.5)
    left.set_ylim(0, 100)
    left.set_xticks([40, 30, 22, 16, 11, 7, 4, 2])
    left.set_xlabel("moves before the capture")
    left.set_ylabel("risk (%)")
    left.set_title("The risk rises late", loc="left")
    left.legend(frameon=False, loc="upper left", fontsize=8.5)
    full = [g for g in games.values() if len(g) == len(BACK)]
    last = [min(b for b in g if g[b] < 20) for g in full]
    n = [last.count(b) for b in BACK[::-1]]
    right.bar(range(len(BACK)), n, width=0.7, color="#4c78a8")
    for k, v in enumerate(n):
        right.text(k, v + 1, v, ha="center", va="bottom", color=INK, fontsize=8.5)
    right.set_xticks(range(len(BACK)), BACK[::-1])
    right.set_ylim(0, max(n) + 7)
    right.set_xlabel("moves before the capture")
    right.set_ylabel("lost games")
    right.set_title("Last position with a risk below 20%", loc="left")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.03)
    print("saved", out, len(full), "games on the right")


def judge(out):
    '''Left: the AUC of the network's value and of the judge for a capture within 10, 20 and 40 moves
    (output of Tools/judge.py on the 480 games held out). Right: the points gained over the search with
    the value, with their 95% intervals, on the games of search_judge_*.jsonl played by all.'''
    import glob
    import json
    value, new = (0.875, 0.801, 0.727), (0.936, 0.876, 0.758)
    won = {}
    for f in glob.glob(os.path.join(REPO, "Trainings/A2C/PPO_v2/search_judge_*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            key = "alone" if r["config"] == "agent" else r["judge"] or "value"
            won.setdefault(key, {})[r["seed"]] = r["won"]
    seeds = sorted(set.intersection(*map(set, won.values())))
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.4, 2.1), gridspec_kw={"wspace": 0.5})
    for k, (v, n) in enumerate(zip(value, new)):
        left.plot([v, n], [k, k], color=MUTED, lw=1, zorder=1)
        left.plot(v, k, "o", ms=7, color="#e45756", label="network's value" if k == 0 else None)
        left.plot(n, k, "o", ms=7, color="#4c78a8", label="judge" if k == 0 else None)
        left.text(v - 0.015, k, f"{v:.2f}", ha="right", va="center", color=INK, fontsize=9)
        left.text(n + 0.015, k, f"{n:.2f}", ha="left", va="center", color=INK, fontsize=9)
    left.set_yticks(range(3), ["10 moves", "20 moves", "40 moves"])
    left.set_xlim(0.5, 1.0)
    left.set_ylim(2.5, -0.5)
    left.set_xlabel("AUC, capture within ... (0.5: chance)")
    left.set_title("The danger is seen better", loc="left")
    left.legend(frameon=False, loc="upper left", fontsize=8.5, handletextpad=0.1, borderaxespad=0)
    for k, key in enumerate(("return", "win")):
        x = sum(won[key][s] and not won["value"][s] for s in seeds)
        y = sum(won["value"][s] and not won[key][s] for s in seeds)
        d = (x - y) / len(seeds)
        h = 1.96 * np.sqrt(((x + y) / len(seeds) - d * d) / len(seeds))
        right.plot([100 * (d - h), 100 * (d + h)], [k, k], color="#4c78a8", lw=2)
        right.plot(100 * d, k, "o", ms=7, color="#4c78a8", mec="white", mew=1)
        right.text(100 * (d + h) + 0.3, k, f"{100 * d:+.1f}", va="center", color=INK, fontsize=9)
    right.axvline(0, color=MUTED, lw=0.9, ls=":")
    right.set_yticks((0, 1), ["judge,\n\"return\"", "judge,\n\"win\""])
    right.set_xlim(-5, 5)
    right.set_ylim(1.6, -0.6)
    right.set_xlabel(f"points gained over the value ({len(seeds)} games)")
    right.set_title("No more games are won", loc="left")
    for ax in (left, right):
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.03)
    print("saved", out)


def exits(out):
    '''Left: the ways out of a crossing, with the moves of Pacman and of the ghost to the crossing at the
    end of each. Right: the points gained by the agent alone with the exit rule, 95% intervals.'''
    sys.path.insert(0, os.path.join(REPO, "Tools"))
    import exit_rule
    env = board()
    dist = env.maze_distances()
    pac, ghost = (15, 8), (9, 1)
    near = lambda x: [y for y in ((x[0], x[1] + 1), (x[0] - 1, x[1]), (x[0], x[1] - 1), (x[0] + 1, x[1]))
                      if y in dist]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.2, 3.2),
                                      gridspec_kw={"wspace": 0.75, "width_ratios": [1.25, 1]})
    draw_maze(left, env)
    for first in near(pac):
        path = [pac, first]
        while len(near(path[-1])) == 2:
            path.append(next(z for z in near(path[-1]) if z != path[-2]))
        moves, needs = len(path) - 1, dist[ghost][path[-1]]
        safe = needs > moves
        colour = "#2a7f3f" if safe else "#d62728"
        ys, xs = zip(*path)
        left.plot(xs, ys, color=colour, lw=2.4, ls="-" if safe else (0, (2, 1.2)), zorder=3)
        left.plot(xs[-1], ys[-1], "o" if safe else "X", ms=8, color=colour, mec="white", mew=0.8, zorder=4)
        x, y = {(15, 7): (4.2, 14), (14, 8): (10, 12), (15, 9): (10.5, 16)}[first]      # (in the walls)
        left.text(x, y, f"P {moves}, G {needs}", color="white", fontsize=8.5, ha="center", va="center")
        print(first, "crossing", path[-1], "Pacman", moves, "ghost", needs, "safe" if safe else "not safe")
    left.plot(pac[1], pac[0], "o", ms=11, color=PACMAN_COLOUR, mec=INK, mew=0.8, zorder=5)
    left.plot(ghost[1], ghost[0], "s", ms=10, color=GHOST_COLOURS[2], mec=INK, mew=0.8, zorder=5)
    left.text(pac[1], pac[0], "P", color=INK, fontsize=8, ha="center", va="center_baseline", zorder=6)
    left.text(ghost[1], ghost[0], "G", color="white", fontsize=8, ha="center", va="center_baseline", zorder=6)
    left.set_ylim(16.5, 7.5)
    left.set_title("Which ways are safe?", loc="left")
    res = exit_rule.games(exit_rule.OUT)
    pool = [res[s] for s in (940001, 980001)]
    rows = [("always (3000 games)", [res[930001]], "1:1:1:0:1"),
            ("if he hesitates (3000)", [res[930001]], "1:1:1:0.3:1"),
            ("the same, new games (15000)", pool, "1:1:1:0.3:1"),
            ("2 crossings ahead (5000)", pool[1:], "1:1:1:0.3:2"),
            ("3 crossings ahead (5000)", pool[1:], "1:1:1:0.3:3"),
            ("4 crossings ahead (5000)", pool[1:], "1:1:1:0.3:4")]
    for k, (label, sets, v) in enumerate(rows):
        d, h, p = exit_rule.gain(np.concatenate([s[v] for s in sets]),
                                 np.concatenate([s[exit_rule.NONE] for s in sets]))
        print(f"{label}: {d:+.2f} ({d - h:+.2f} to {d + h:+.2f}) p = {p:.2g}")
        main = k == 2
        right.plot([d - h, d + h], [k, k], color="#4c78a8", lw=3 if main else 1.6)
        right.plot(d, k, "o", ms=8 if main else 6, color="#4c78a8", mec="white", mew=1)
        right.text(d + h + 0.35, k, f"{d:+.1f}".replace("-", "\u2212"), va="center",
                   color=INK, fontsize=9)
    right.axvline(0, color=MUTED, lw=0.9, ls=":")
    right.set_yticks(range(len(rows)), [r[0] for r in rows])
    right.set_ylim(len(rows) - 0.4, -0.6)
    right.set_xlim(-8, 6)
    right.set_xticks(range(-8, 7, 2))
    right.set_xlabel("points gained by run 20 alone")
    right.set_title("The rule, taken ...", loc="left")
    right.tick_params(axis="y", length=0, labelcolor=INK)
    right.spines[["top", "right"]].set_visible(False)
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.03)
    print("saved", out)


def power_habit(out):
    '''Left: share of the 3000 games in which the 4th power cookie has been eaten, against the move. Right:
    the games won by the checkpoints of the two trainings, with their 95% intervals.'''
    z = np.load(os.path.join(REPO, "Trainings/A2C/PPO_v2/power_habit.npz"))
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.2, 3.1), gridspec_kw={"wspace": 0.35})
    t = np.arange(0, 301)
    for name, label, colour, ls in (("run 20", "run 20", INK, ":"),
                                    ("run 6, 100M", "run 6: reward 1.3", "#4c78a8", "-"),
                                    ("run 21, 100M", "run 21: reward 0", "#d95f02", "--")):
        last = z[name + "/eaten"][:, 3]
        share = [100 * ((last > 0) & (last <= m)).mean() for m in t]
        left.plot(t, share, color=colour, ls=ls, lw=2, label=label)
        print(name, "eaten by move 50, 100, 150, 200:", [round(share[m], 1) for m in (50, 100, 150, 200)])
    left.legend(frameon=False, loc="lower right", fontsize=9)
    left.set_xlabel("move of the game")
    left.set_ylabel("last power cookie eaten\n(% of the games)")
    left.set_xlim(0, 300)
    left.set_ylim(0, 100)
    for run, steps, colour, mark, ls, label in (
            (6, (60, 80, 90, 100), "#4c78a8", "o", "-", "run 6: reward 1.3"),
            (21, (74, 97, 98, 99, 100), "#d95f02", "s", "--", "run 21: reward 0")):
        won = np.array([z[f"run {run}, {m}M/won"].mean() for m in steps])
        err = 1.96 * np.sqrt(won * (1 - won) / 3000)
        right.errorbar(steps, 100 * won, yerr=100 * err, color=colour, marker=mark, ls=ls, ms=6, lw=1.6,
                       elinewidth=1, label=label)
        print(run, dict(zip(steps, (100 * won).round(1))))
    right.legend(frameon=False, loc="lower right", fontsize=9)
    right.set_xlabel("training steps (millions)")
    right.set_ylabel("games won, network alone (%)")
    right.set_ylim(48, 68)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.03)
    print("saved", out)


def attempts(out):
    '''Points gained by each of the last attempts, 95% intervals: top, against run 20 alone; bottom,
    against the real-time player (run 20 and its search).'''
    sys.path.insert(0, os.path.join(REPO, "Tools"))
    import exit_rule
    folder = os.path.join(REPO, "Trainings/A2C/PPO_v2")

    def pairs(files, player, reference):
        won = {True: {}, False: {}}
        for name in files:
            for line in open(os.path.join(folder, name)):
                r = json.loads(line)
                for which, chosen in ((True, player), (False, reference)):
                    if chosen(r):
                        won[which][r["seed"]] = r["won"]
        seeds = sorted(set(won[True]) & set(won[False]))
        return [np.array([won[w][s] for s in seeds]) for w in (True, False)]

    def search(**kind):
        return lambda r: r["config"] == "search" and all((r.get(k) or 0) == (v or 0) for k, v in kind.items())

    rule = exit_rule.games(exit_rule.OUT)
    run21 = ["search_run21_131001.jsonl", "search_run21_141001.jsonl"]
    judges = ["search_judge_91001.jsonl", "search_judge_93001.jsonl"]
    exits_ = ["search_exits_111001.jsonl", "search_exits_121001.jsonl"]
    net = lambda n, c: lambda r: r["net"] == "pacman_a2c_" + n and r["config"] == c
    alone = [("exit rule, if he hesitates", [np.concatenate([rule[s][v] for s in (940001, 980001)])
                                            for v in ("1:1:1:0.3:1", exit_rule.NONE)])]
    alone += [("run 21 in place of run 20", pairs(run21, net("run21", "agent"), net("teacher_r3", "agent")))]
    penalty = ["search_penalty_cpu_1300.jsonl"]
    player = [(f"capture costs {p}, not 35", pairs(penalty, search(penalty=p), search(penalty=0)))
              for p in (70, 140)]
    player += [(f"better judge ({j})", pairs(judges, search(judge=j), search(judge="")))
               for j in ("return", "win")]
    player += [("exit rule in the search", pairs(exits_, search(exits="nrt"), search(exits="")))]
    player += [("run 21 in place of run 20", pairs(run21, net("run21", "search"), net("teacher_r3", "search")))]
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 4.0), sharex=True,
                             gridspec_kw={"hspace": 0.45, "height_ratios": [len(alone), len(player)]})
    for ax, rows, title in ((axes[0], alone, "Network alone"), (axes[1], player, "With the real-time search")):
        print(title)
        for k, (label, (a, b)) in enumerate(rows):
            d, h, p = exit_rule.gain(a, b)
            print(f"  {label:36s} {len(a)} games {d:+.1f} ({d - h:+.1f} to {d + h:+.1f}) p = {p:.2g}")
            clear = abs(d) > h
            ax.plot([d - h, d + h], [k, k], color="#4c78a8", lw=2)
            ax.plot(d, k, "o", ms=7, mfc="#4c78a8" if clear else "white", mec="#4c78a8", mew=1.6)
        ax.axvline(0, color=MUTED, lw=0.9, ls=":")
        ax.set_yticks(range(len(rows)), [r[0] for r in rows])
        ax.set_ylim(len(rows) - 0.4, -0.6)
        ax.set_xlim(-9, 5)
        ax.set_xticks(range(-8, 5, 2))
        ax.set_title(title, loc="left")
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_xlabel("points gained")
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.03)
    print("saved", out)


def knowledge(out):
    '''Games won by run 20 according to what its search knows of the ghosts (95% Wilson intervals): no search,
    a model learnt by watching (the real-time player), the rules (100 simulations), the coming random draws.'''
    import glob
    folder = os.path.join(REPO, "Trainings/A2C/PPO_v2")
    net = "pacman_a2c_teacher_r3"
    alone, final, rules, dice = {}, {}, {}, {}
    for path in sorted(glob.glob(os.path.join(folder, "search_*.jsonl"))):
        for line in open(path):
            r = json.loads(line)
            if r.get("net") != net or "won" not in r or "config" not in r:
                continue
            if r["config"] == "agent":
                if r.get("sparse") or "cpu" in path:
                    alone[r["seed"]] = r["won"]
            elif r.get("model") == "clairvoyant":
                dice[r["seed"]] = r["won"]
            elif r.get("model") == "exact":
                rules[r["seed"]] = r["won"]
            elif (r.get("model") == "ghost_model_v3" and r.get("sims") == 25 and r.get("count_once")
                  and r.get("untried") == "parent" and r.get("batch_size", 1) == 1
                  and not (r.get("penalty") or r.get("judge") or r.get("exits"))):
                final[r["seed"]] = r["won"]
    both = set(alone) & set(final)
    rows = [("no search", [alone[s] for s in both]), ("a model learnt by watching\n(the real-time player)",
            [final[s] for s in both]), ("the ghosts' rules", list(rules.values())),
            ("the coming dice", list(dice.values()))]
    fig, ax = plt.subplots(figsize=(6.4, 2.3))
    for k, (label, won) in enumerate(rows):
        n, w, z = len(won), np.mean(won), 1.96
        mid, half = (w + z * z / 2 / n) / (1 + z * z / n), z * (w * (1 - w) / n + z * z / 4 / n / n) ** 0.5 / (1 + z * z / n)
        print(f"  {label!r}: {sum(won)}/{n} = {100 * w:.1f}% ({100 * (mid - half):.1f} to {100 * (mid + half):.1f})")
        color = "#e45756" if k == 3 else "#4c78a8"
        ax.plot([100 * (mid - half), 100 * (mid + half)], [k, k], color=color, lw=2)
        ax.plot(100 * w, k, "s" if k == 3 else "o", ms=7, color=color)
        ax.text(100 * w, k - 0.27, f"{100 * w:.1f}%", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.8)
    ax.set_xlim(60, 101)
    ax.set_xlabel("games won (%)")
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.03)
    print("saved", out)


def escape_map(out):
    '''A decision of a game lost by run 20 alone. Left: for each cell, the probability that Pacman would be caught
    from there, if he only tried to escape (cpp/escape.py). Right: the network's preferences and the table's.'''
    sys.path.insert(0, os.path.join(REPO, "Tools"))
    from escape import decision
    from cpp.escape import TABLE, cells_of
    env = board()
    cells = cells_of(env)
    N = len(cells)
    table = np.memmap(TABLE, np.uint16, "r", shape=(N, N + 1, N + 1, N + 1))
    index = {c: i for i, c in enumerate(cells)}
    pacman, ghosts, wanted, escape, played, left = decision()
    risk = np.full(env.map.map.shape, np.nan)
    for c, i in index.items():
        if c not in ghosts.values():
            risk[c] = 100 * (1 - table[i, index[ghosts[1]], index[ghosts[2]], index[ghosts[0]]] / 65535.)
    fig, (ax, bars) = plt.subplots(1, 2, figsize=(7.4, 3.5), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.35})
    numbers = risk.copy()
    numbers[pacman] = np.nan
    draw_maze(ax, env, np.nan_to_num(risk), "Reds", 0, 100, numbers=numbers, fontsize=5)
    for k, (i, j) in ghosts.items():
        ax.plot(j, i, "s", color=GHOST_COLOURS[k], ms=9, mec=INK, mew=0.8)
        ax.text(j, i, str(k), ha="center", va="center", fontsize=6.5, color="white", weight="bold")
    ax.plot(pacman[1], pacman[0], "o", color=PACMAN_COLOUR, ms=9, mec=INK, mew=0.8)
    ax.text(pacman[1], pacman[0], "P", ha="center", va="center", fontsize=6.5, color=INK, weight="bold")
    ax.set_axis_off()
    ax.set_title("Caught from this cell (%)", loc="left")
    names = ["right", "up", "left", "down", "stay"]       # (E, N, W, S, I)
    cell = {0: (0, 1), 1: (-1, 0), 2: (0, -1), 3: (1, 0), 4: (0, 0)}
    show = [m for m in (2, 0, 1, 4) if (pacman[0] + cell[m][0], pacman[1] + cell[m][1]) in index]
    for y, m in enumerate(show):
        for dy, v, color, label in ((-0.19, wanted[m], "#4c78a8", "the network wants it"),
                                    (0.19, escape[m], "#2ca02c", "Pacman can escape after it")):
            bars.barh(y + dy, 100 * v, 0.34, color=color, label=label if y == 0 else None)
            bars.text(100 * v + 2, y + dy, f"{100 * v:.0f}", va="center", fontsize=8, color=INK)
    bars.set_yticks(range(len(show)), [names[m] for m in show])
    bars.invert_yaxis()
    bars.set_xlim(0, 112)
    bars.set_xticks([0, 50, 100])
    bars.set_xlabel("%")
    bars.tick_params(axis="y", length=0, labelcolor=INK)
    bars.spines[["top", "right"]].set_visible(False)
    bars.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=1)
    print("Pacman", pacman, "ghosts", ghosts, "network", wanted.round(3), "escape", escape.round(3), "played", names[played],
          "moves before the end", left)
    fig.savefig(out, dpi=220, bbox_inches="tight", pad_inches=0.03)
    print("saved", out)


def escape_results(out):
    '''Games won by run 20 alone, with the veto of the escape table and with the prices (the same 10,000 games), by the
    final player (10,000 other games) and by the real-time search (its own 14,040 games).'''
    folder = os.path.join(REPO, "Trainings/A2C/PPO_v2")
    won = {}
    for name in ("escape_201001.jsonl", "escape_800001.jsonl"):
        for line in open(os.path.join(folder, name)):
            r = json.loads(line)
            won.setdefault(r["player"], []).append(r["won"])
    final = won["prices:0.001:0.002:4:500:0.003:3"]
    rows = [("network alone", np.mean(won["agent"]), len(won["agent"])),
            ("network and real-time search", 10560 / 14040, 14040),
            ("network and escape table: veto", np.mean(won["veto:0.01"]), len(won["veto:0.01"])),
            ("network and escape table: prices", np.mean(won["prices:0.001:0.002"]), len(won["prices:0.001:0.002"])),
            ("the final player", np.mean(final), len(final))]
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    for k, (label, w, n) in enumerate(rows):
        h = 1.96 * (w * (1 - w) / n) ** 0.5
        print(f"  {label}: {100 * w:.1f}% of {n} games (+/- {100 * h:.1f})")
        color = "#4c78a8" if k < 2 else "#2ca02c"
        ax.plot([100 * (w - h), 100 * (w + h)], [k, k], color=color, lw=2)
        ax.plot(100 * w, k, "o" if k < 2 else "D", ms=7 if k < 2 else 6, color=color)
        ax.text(100 * w, k - 0.27, f"{100 * w:.1f}%", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.8)
    ax.set_xlim(60, 100)
    ax.set_xlabel("games won (%)")
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.03)
    print("saved", out)


def escape_ruler(out):
    '''The losses of two players on the same 2000 games, counted and without the surprise of the account.'''
    rows = [json.loads(line) for line in open(os.path.join(REPO, "Trainings/A2C/PPO_v2/escape_risks_230001.jsonl"))]
    players = [("prices:0.001:0.002:1", "first version", "#4c78a8", "o"),
               ("prices:0.001:0.002:4:500:0.003", "improved player", "#2ca02c", "D")]
    fig, ax = plt.subplots(figsize=(6.4, 2.2))
    for k, (name, label, color, marker) in enumerate(players):
        games = [r for r in rows if r["player"] == name]
        for y, x in ((0, [r["lost"] for r in games]), (1, [r["start"] + r["accepted"] + r["horizon"] for r in games])):
            m, h = 100 * np.mean(x), 196 * np.std(x) / len(x) ** 0.5
            print(f"  {label}, {'counted' if y == 0 else 'without the luck'}: {m:.2f}% (+/- {h:.2f})")
            at = y + 0.26 * k - 0.13
            ax.plot([m - h, m + h], [at, at], color=color, lw=2, solid_capstyle="butt")
            ax.plot(m, at, marker, ms=6, color=color, label=label if y == 0 else None)
    ax.set_yticks([0, 1], ["losses counted", "without the luck"])
    ax.set_ylim(1.5, -0.5)
    ax.set_xlim(3, 9)
    ax.set_xlabel("games lost (%)")
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1., 0.5), fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.03)
    print("saved", out)


def escape_patience(out):
    '''The price of a step in the final player (EscapeRule: walk, patience).'''
    t = np.arange(801)
    fig, ax = plt.subplots(figsize=(4.6, 2.4))
    ax.plot(t, 0.1 * np.clip(t / 500, 0.25, 4.), color="#2ca02c", lw=2)
    ax.axhline(0.1, color="#4c78a8", lw=1.5, ls="--")
    ax.text(20, 0.106, "first version", color="#4c78a8", fontsize=9)
    ax.text(330, 0.05, "final player", color="#2ca02c", fontsize=9, ha="left", va="top")
    ax.set_xlim(0, 800)
    ax.set_ylim(0, 0.18)
    ax.set_xlabel("moves played")
    ax.set_ylabel("risk for one step (%)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.03)
    print("saved", out)


def escape_depth(out):
    '''The search of several moves with the escape table: the games won, and the time of a move (one core).'''
    won = {}
    for line in open(os.path.join(REPO, "Trainings/A2C/PPO_v2/escape_plan_620001.jsonl")):
        r = json.loads(line)
        if r["player"].startswith("prices:0.001:0.002:"):
            won.setdefault(int(r["player"].split(":")[-1]), []).append(r["won"])
    time = {1: 0.05, 2: 0.14, 3: 0.4, 4: 1.3, 5: 4.7, 6: 20.}        # ms, measured on the same machine
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.3))
    for n, w in sorted(won.items()):
        m, h = 100 * np.mean(w), 196 * (np.mean(w) * (1 - np.mean(w)) / len(w)) ** 0.5
        axes[0].errorbar(n, m, yerr=h, fmt="D", color="#2ca02c", ms=6, lw=1.8)
        print(f"  {n} moves: {m:.1f}% of {len(w)} games (+/- {h:.1f})")
    axes[0].set_ylim(92, 97)
    axes[0].set_ylabel("games won (%)")
    axes[1].plot(list(time), list(time.values()), "o-", color="#4c78a8", ms=5, lw=1.8)
    axes[1].set_yscale("log")
    axes[1].set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
    axes[1].set_ylim(0.03, 40)
    axes[1].grid(axis="y", color="0.9", lw=0.8)
    axes[1].minorticks_off()
    axes[1].set_ylabel("time of a move (ms)")
    for ax in axes:
        ax.set_xlim(0.5, 6.5)
        ax.set_xticks(range(1, 7))
        ax.set_xlabel("moves ahead")
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=4)
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.03)
    print("saved", out)


def escape_power(out):
    '''The probability of the riskier of two moves, when the danger is in the policy with the power k (E^k times pi).'''
    risk, safe = np.linspace(0, 2, 401), 0.999
    fig, ax = plt.subplots(figsize=(5.0, 2.5))
    for k, color, style, x, y, text in ((1, "#4c78a8", "--", 1.45, 52.5, "$k = 1$ (Yang et al.)"),
                                        (100, "#e07b39", "-.", 1.45, 24, "$k = 100$"),
                                        (500, "#2ca02c", "-", 0.5, 11.5, "$k = 500$ (our player)")):
        ratio = lambda r: ((safe - r / 100) / safe) ** k
        ax.plot(risk, 100 * ratio(risk) / (1 + ratio(risk)), style, color=color, lw=2)
        ax.text(x, y, text, color=color, fontsize=9, ha="left", va="bottom" if k == 1 else "center")
        if k != 100:
            ax.plot(0.4, 100 * ratio(0.4) / (1 + ratio(0.4)), "o", color=color, ms=6, clip_on=False)
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 60)
    ax.set_xlabel("risk added by the move (%)")
    ax.set_ylabel("probability of playing it (%)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.03)
    print("saved", out)


def escape_training(out):
    '''The two trainings with the escape table (runs 22 and 23): the reward goes up, the games won go down.'''
    import csv
    rows = list(csv.DictReader(open(os.path.join(REPO, "Trainings/A2C/PPO_v2/escape_training.csv"))))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.0))
    for run, label, color, style in (("22", "run 22 (from run 20)", "#4c78a8", "-"),
                                     ("23", "run 23 (a new network)", "#e07b39", "--")):
        r = [x for x in rows if x["run"] == run]
        step, games = np.array([int(x["step"]) for x in r]) / 1e6, np.array([int(x["games"]) for x in r])
        for ax, key, scale in ((axes[0], "reward", 1.), (axes[1], "won", 100.)):
            y = scale * np.array([float(x[key]) for x in r])
            k = np.ones(5)                                  # (mean over 5 bins of 250,000 steps, weighted by the games)
            y = np.convolve(y * games, k, "valid") / np.convolve(games, k, "valid")
            ax.plot(step[4:], y, style, color=color, lw=1.8, label=label)
    axes[0].set_ylabel("reward per game")
    axes[0].set_ylim(100, 122)
    axes[1].set_ylabel("training games won (%)")
    axes[1].set_ylim(85, 100)
    for ax in axes:
        ax.set_xlabel("million steps")
        ax.set_xlim(0, 40)
        ax.axvspan(0, 8, color="0.93", lw=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout(w_pad=3)
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.03)
    print("saved", out)


def escape_door(out):
    '''The trap of the door: Pacman stands on it, the three ghosts are in the house. Left: the position. Right: the
    probability of escaping after each move, by the table of the old rule (Pacman blocks the door) and of the new one.'''
    from cpp import bridge
    from cpp.build import load
    from cpp.escape import load_table
    env, pc = board(), load()
    env.reset()
    door = tuple(int(c) for c in env.map.house_door)
    env.current_pacman_pos = door
    new = load_table(env).escape(bridge.game_from_env(pc, env))
    old = {2: 0.9141, 0: 0.9141, 4: 1.}                     # (the table of the old rule: commit 6b8a71f)
    fig, (ax, bars) = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.35})
    draw_maze(ax, env)
    for k, (i, j) in enumerate(env.map.house):
        ax.plot(j, i, "s", color=GHOST_COLOURS[k], ms=13, mec=INK, mew=0.8)
        ax.text(j, i, str(k), ha="center", va="center", fontsize=8, color="white", weight="bold")
    ax.plot(door[1], door[0], "o", color=PACMAN_COLOUR, ms=14, mec=INK, mew=0.8)
    ax.text(door[1], door[0], "P", ha="center", va="center", fontsize=8, color=INK, weight="bold")
    ax.set_xlim(door[1] - 4.5, door[1] + 4.5)
    ax.set_ylim(door[0] + 3.5, door[0] - 2.5)
    ax.set_axis_off()
    names = {2: "left", 0: "right", 4: "stay"}
    for y, a in enumerate(names):
        for dy, v, color, label in ((-0.19, old[a], "#4c78a8", "old rule"), (0.19, new[a], "#2ca02c", "new rule")):
            bars.barh(y + dy, 100 * v, 0.34, color=color, label=label if y == 0 else None)
            bars.text(100 * v + 1, y + dy, f"{100 * v:.0f}", va="center", fontsize=8, color=INK)
        print("  ", names[a], old[a], round(new[a], 4))
    bars.set_yticks(range(3), list(names.values()))
    bars.invert_yaxis()
    bars.set_xlim(0, 112)
    bars.set_xticks([0, 50, 100])
    bars.set_xlabel("probability of escaping (%)")
    bars.tick_params(axis="y", length=0, labelcolor=INK)
    bars.spines[["top", "right"]].set_visible(False)
    bars.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2)
    fig.savefig(out, dpi=220, bbox_inches="tight", pad_inches=0.03)
    print("saved", out)


def posterior(out):
    """The posterior of a ghost's chase probability p (course, chapter 11,
    Proposition "Estimating a ghost's chase probability") after 0, 5, 20 and
    100 simulated moves of a ghost with p = 0.74, each move having a random
    share q of its reachable cells that go towards Pacman."""
    rng = np.random.default_rng(3)
    p_true = 0.74
    grid = np.linspace(0.0005, 0.9995, 1000)
    logpost = np.log(grid * (1 - grid))                 # Beta(2, 2) prior
    shown = {0: None, 5: None, 20: None, 100: None}
    for i in range(101):
        if i in shown:
            post = np.exp(logpost - logpost.max())
            shown[i] = post / (post.sum() * (grid[1] - grid[0]))
        if i == 100:
            break
        n = rng.choice([2, 3, 4])                       # reachable cells
        m = rng.integers(1, n)                          # of which towards Pacman
        q = m / n
        towards = rng.random() < p_true + (1 - p_true) * q
        logpost += np.log(grid + (1 - grid) * q) if towards else np.log((1 - grid) * (1 - q))
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    for (k, dens), col in zip(shown.items(), ["#bbbbbb", "#9ecae9", "#4c78a8", "#1f3b63"]):
        ax.plot(grid, dens, color=col, lw=1.8, label=f"{k} moves" if k else "prior Beta(2, 2)")
    ax.axvline(p_true, color="#e45756", lw=1, ls="--")
    ax.text(0.85, 4.6, "true p = 0.74\n(dashed)", color="#e45756", fontsize=8)
    ax.set_xlabel("chase probability p")
    ax.set_ylabel("posterior density")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("saved", out)


FIGURES = {"danger": ("v2_danger_map.png", danger), "planes": ("v2_distance_planes.png", planes),
           "ghostmodel": ("v2_ghost_model.png", ghostmodel),
           "agreement": ("v2_planner_agreement.png", agreement), "plateau": ("v2_plateau.png", plateau),
           "copying": ("v2_copying.png", copying),
           "lostgames": ("v2_lost_games.png", lostgames),
           "judge": ("v2_judge.png", judge),
           "exits": ("v2_exits.png", exits),
           "power_habit": ("v2_power_habit.png", power_habit),
           "attempts": ("v2_attempts.png", attempts),
           "escape_map": ("v2_escape_map.png", escape_map),
           "escape_results": ("v2_escape_results.png", escape_results),
           "escape_ruler": ("v2_escape_ruler.png", escape_ruler),
           "escape_patience": ("v2_escape_patience.png", escape_patience),
           "escape_depth": ("v2_escape_depth.png", escape_depth),
           "escape_power": ("v2_escape_power.png", escape_power),
           "escape_training": ("v2_escape_training.png", escape_training),
           "escape_door": ("v2_escape_door.png", escape_door),
           "knowledge": ("v2_knowledge.png", knowledge),
           "ceiling": ("v2_ceiling.png", ceiling), "signtest": ("stats_sign_test.png", signtest),
           "power": ("stats_power.png", power), "nested": ("stats_nested.png", nested),
           "posterior": ("ghost_posterior.png", posterior)}

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what == "all":
        for name, (f, fn) in FIGURES.items():
            fn(os.path.join(REPO, "Media", f))
    else:
        FIGURES[what][1](sys.argv[2] if len(sys.argv) > 2 else os.path.join(REPO, "Media", FIGURES[what][0]))
