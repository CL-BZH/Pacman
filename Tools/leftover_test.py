'''
Does it matter WHICH cookies are left for the end of the game? A test without training.

The agent plays games alone; when --left cookies remain, the game is copied, and the end of the
game is played from the same position (Pacman, ghosts, power cookies) with three placements of the
normal cookies left:
    own    where the agent left them;
    hot    moved, on the cells the agent usually leaves for the end (HOT);
    other  moved, on none of these cells.
The two moved placements keep the number of cookies and the sizes of their groups (cells side by
side), and are chosen among random ones so that a walk eating all the cookies (nearest cookie first,
then improved by reversals) is about as long as with the agent's own ones. Every placement is played
--repeats times, with the same random seeds for the three. 'hot' against 'other' is the fair
comparison: both are placements that the agent did not make.

Usage (from the repository's root):
    python3 Tools/leftover_test.py CHECKPOINT --games 1000 --part 0/2 --out A.jsonl
    python3 Tools/leftover_test.py --summary A.jsonl B.jsonl
'''
import sys, os, json, argparse, contextlib, io, random
from collections import deque
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np

# The cells that are among the last 10 cookies in at least 12% of the games won by run 20 (400
# games, seeds 16001 on; the map averaged with its mirror image)
HOT = {(1, 3), (1, 15), (3, 2), (3, 3), (3, 15), (3, 16), (5, 2), (5, 3), (5, 7), (5, 8), (5, 10),
       (5, 11), (5, 15), (5, 16), (6, 8), (6, 10), (9, 9), (12, 4), (12, 14), (13, 3), (13, 4),
       (13, 14), (13, 15)}
ARMS = ("own", "hot", "other")


def neighbours(c):
    return ((c[0] + 1, c[1]), (c[0] - 1, c[1]), (c[0], c[1] + 1), (c[0], c[1] - 1))


def distances(cells):
    '''Number of moves between every two cells of the maze.'''
    cells, D = set(cells), {}
    for s in cells:
        d, queue = {s: 0}, deque([s])
        while queue:
            c = queue.popleft()
            for n in neighbours(c):
                if n in cells and n not in d:
                    d[n] = d[c] + 1
                    queue.append(n)
        D[s] = d
    return D


def groups(cells):
    '''Sizes of the groups of cells side by side.'''
    left, sizes = set(cells), []
    while left:
        queue, n = [left.pop()], 0
        while queue:
            c = queue.pop()
            n += 1
            for x in neighbours(c):
                if x in left:
                    left.remove(x)
                    queue.append(x)
        sizes.append(n)
    return sorted(sizes, reverse=True)


def walk(start, cells, D):
    '''Length of a short walk from 'start' through all the cells.'''
    path, left = [start], set(cells)
    while left:
        c = min(left, key=lambda x: (D[path[-1]][x], x))
        path.append(c)
        left.remove(c)
    n, better = len(path), True
    while better:
        better = False
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                gain = D[path[i - 1]][path[i]] - D[path[i - 1]][path[j]]
                if j + 1 < n:
                    gain += D[path[j]][path[j + 1]] - D[path[i]][path[j + 1]]
                if gain > 0:
                    path[i:j + 1] = path[i:j + 1][::-1]
                    better = True
    return sum(D[a][b] for a, b in zip(path, path[1:]))


def place(sizes, free, hot, rng):
    '''Groups of these sizes at random: on the HOT cells first (hot), or on none of them.'''
    free = set(free) if hot else set(free) - HOT
    chosen = set()
    for size in sizes:
        def pick(cells):
            cells = sorted(cells)
            preferred = [c for c in cells if c in HOT] if hot else []
            return rng.choice(preferred or cells)
        group = {pick(free)}
        free -= group
        while len(group) < size:
            border = {n for c in group for n in neighbours(c) if n in free}
            c = pick(border or free)
            group.add(c)
            free.remove(c)
        chosen |= group
    return sorted(chosen)


def play(a):
    import torch
    torch.set_num_threads(1)
    import pacman_play as pp
    from pacman_training import GAMES
    from pacman_env import PacmanEnvironment
    from pacman_agents import A2C_PacmanAgent
    env = PacmanEnvironment(GAMES["v2"])
    with contextlib.redirect_stdout(io.StringIO()):
        agent = A2C_PacmanAgent([env], n_frames=a.frames)
        agent.load(a.checkpoint)
    rooms = {tuple(map(int, c)) for c in env.map.rooms}
    part, parts = map(int, a.part.split("/"))
    with open(a.out, "w") as out:
        for g in range(part, a.games, parts):
            agent.pacman_envs[0] = env
            state = pp.new_game(agent, a.seed + g)
            D = distances(rooms | {tuple(map(int, env.current_pacman_pos))}) if g == part else D
            n = 0
            while not env.end and len(env.cookies) + len(env.power_cookies) > a.left and n < 800:
                env.step(agent.actions[agent.select_action(state)[0]])
                state = agent.observe(0)
                n += 1
            if env.end or n >= 800:
                continue
            rng = random.Random(a.seed + g)
            pacman = tuple(map(int, env.current_pacman_pos))
            power = [tuple(map(int, c)) for c in env.power_cookies]
            own = [tuple(map(int, c)) for c in env.cookies]
            sizes, free = groups(own), rooms - set(power) - {pacman}
            length = lambda cells: walk(pacman, cells + power, D)
            closest = lambda hot, target: min((place(sizes, free, hot, rng) for _ in range(a.tries)),
                                              key=lambda c: abs(length(c) - target))
            arms = {"own": own}
            arms["hot"] = closest(True, length(own))
            arms["other"] = closest(False, length(arms["hot"]))
            rec = {"seed": a.seed + g, "groups": sizes, "power": len(power)}
            for arm, cells in arms.items():
                rec[arm] = {"walk": length(cells), "hot": len(HOT & set(cells)), "won": [], "moves": []}
                for k in range(a.repeats):
                    e = env.clone()
                    e.cookies = list(cells)
                    agent.pacman_envs[0] = e
                    pp.set_seed(10 ** 6 + 1000 * g + k)
                    state, m = agent.observe(0, reset=True), 0
                    while not e.end and m < 600:
                        e.step(agent.actions[agent.select_action(state)[0]])
                        state = agent.observe(0)
                        m += 1
                    rec[arm]["won"].append(bool(e.end and not e.dead))
                    rec[arm]["moves"].append(m)
            out.write(json.dumps(rec) + "\n")
            out.flush()


def summary(files):
    R = [json.loads(line) for f in files for line in open(f)]
    n = len(R[0]["own"]["won"])
    print(f"{len(R)} positions, each placement played {n} times")
    W = {arm: np.array([np.mean(r[arm]["won"]) for r in R]) for arm in ARMS}
    for arm in ARMS:
        moves = [m for r in R for m, w in zip(r[arm]["moves"], r[arm]["won"]) if w]
        w = W[arm]
        print(f"{arm:>6}: won {100 * w.mean():.1f}% (+/- {100 * w.std(ddof=1) / len(R) ** 0.5:.1f}); "
              f"walk {np.mean([r[arm]['walk'] for r in R]):.1f} moves, "
              f"{np.mean([r[arm]['hot'] for r in R]):.1f} cookies on the hot cells, "
              f"{np.mean(moves):.0f} moves when won")
    for a, b in (("other", "hot"), ("other", "own"), ("hot", "own")):
        d = W[a] - W[b]
        s = d.std(ddof=1) / len(R) ** 0.5
        print(f"{a} - {b}: {100 * d.mean():+.1f} points (95%: {100 * (d.mean() - 1.96 * s):+.1f} to "
              f"{100 * (d.mean() + 1.96 * s):+.1f})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", nargs="?")
    p.add_argument("--games", type=int, default=1000)
    p.add_argument("--part", default="0/1", help="i/n: this process plays the games i, i + n, ...")
    p.add_argument("--left", type=int, default=25, help="cookies left when the game is copied")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--tries", type=int, default=30, help="random placements to choose from")
    p.add_argument("--frames", type=int, default=2)
    p.add_argument("--seed", type=int, default=17001)
    p.add_argument("--out", default="leftover.jsonl")
    p.add_argument("--summary", nargs="+", help="files to summarise")
    a = p.parse_args()
    summary(a.summary) if a.summary else play(a)


if __name__ == "__main__":
    main()
