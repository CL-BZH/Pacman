'''
The cookies that Pacman leaves alone: how many, what they cost, and what eating them at once would
bring. A test without training, on the games of the agent alone.

A cookie is LEFT ALONE when Pacman, next to it, goes elsewhere while no other cookie is next to it
(he ate its last neighbour, or it had none): one move would have eaten it.

Three players, on the same seeds (--players):
    agent   the agent alone;
    rule    the agent, but when it is about to leave a cookie alone and every ghost is more than
            --safe moves away from that cookie (or Pacman has power left for the way), it eats it;
    free    the agent, and the cookies left alone disappear, eaten at no cost: not a player, but the
            most that eating them at the right moment could bring.

Usage (from the repository's root):
    python3 Tools/lone_cookies.py CHECKPOINT --games 1000 --part 0/2 --out A.jsonl
    python3 Tools/lone_cookies.py --summary A.jsonl B.jsonl
'''
import sys, os, json, argparse, contextlib, io
from collections import deque
from math import comb
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np


def neighbours(c):
    return ((c[0] + 1, c[1]), (c[0] - 1, c[1]), (c[0], c[1] + 1), (c[0], c[1] - 1))


def distances(cells):
    '''Number of moves between every two cells of the maze.'''
    D = {}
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


def cell(p):
    return int(p[0]), int(p[1])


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
    D = distances({cell(c) for c in env.map.rooms})
    part, parts = map(int, a.part.split("/"))
    target = lambda m: cell(env.map_actions[env.current_pacman_pos[0], env.current_pacman_pos[1],
                                            env.actions[agent.actions[m]][0]])
    with open(a.out, "w") as out:
        for g in range(part, a.games, parts):
            for player in a.players:
                agent.weights = np.ones_like(agent.weights)
                state = pp.new_game(agent, a.seed + g)
                moves = dry = 0             # dry: moves since the last cookie eaten
                left, rule_used = {}, 0     # cookies left alone: {cell: move number}
                events, waits = [], {"alone": [0, 0], "others": [0, 0]}    # [cookies, dry moves]
                while not env.end and moves < 800:
                    m = agent.select_action(state)[0]
                    cookies = {cell(c) for c in env.cookies} | {cell(c) for c in env.power_cookies}
                    here = cell(env.current_pacman_pos)
                    single = [c for c in neighbours(here) if c in cookies and c not in left
                              and not any(n in cookies for n in neighbours(c))]
                    single = [c for c in single if c in {cell(x) for x in env.cookies}]
                    ghosts = [cell(x.pos) for x in env.ghosts if cell(x.pos) in D]
                    gap = lambda c: min([D[x][c] for x in ghosts], default=99)
                    leaves = [c for c in single if target(m) != c]
                    if player == "rule" and leaves:
                        c = max(leaves, key=gap)
                        if gap(c) > a.safe or env.power_credit > 2:
                            for k in range(len(agent.actions)):
                                if target(k) == c:
                                    m, rule_used = k, rule_used + 1
                                    leaves = [x for x in leaves if x != c]
                                    break
                    for c in leaves:
                        events.append([moves, gap(c), len(cookies)])
                        left[c] = moves
                    n = len(cookies)
                    if player == "free" and leaves:
                        env.cookies = [c for c in env.cookies if cell(c) not in leaves]
                        # (the last cookies of the game stay: the game ends on Pacman's own move)
                        if not env.cookies and not env.power_cookies:
                            env.cookies = [leaves[0]]
                        n = len(env.cookies) + len(env.power_cookies)
                    env.step(agent.actions[m])
                    state = agent.observe(0)
                    moves += 1
                    dry += 1
                    if len(env.cookies) + len(env.power_cookies) < n:
                        c = cell(env.current_pacman_pos) if not env.dead else here
                        kind = "alone" if c in left else "others"
                        waits[kind][0] += 1
                        waits[kind][1] += dry - 1
                        dry = 0
                out.write(json.dumps({"seed": a.seed + g, "player": player, "won": bool(env.end and not env.dead),
                                      "moves": moves, "left_alone": events, "waits": waits,
                                      "rule_used": rule_used}) + "\n")
                out.flush()


def summary(files):
    R = {}
    for f in files:
        for line in open(f):
            r = json.loads(line)
            R.setdefault(r["player"], {})[r["seed"]] = r
    seeds = sorted(set.intersection(*(set(v) for v in R.values())))
    print(f"{len(seeds)} games")
    for p, v in R.items():
        G = [v[s] for s in seeds]
        won = [r for r in G if r["won"]]
        ev = [e for r in G for e in r["left_alone"]]
        w = {k: np.sum([r["waits"][k] for r in won], axis=0) for k in ("alone", "others")}
        print(f"{p:>5}: won {100 * len(won) / len(G):.1f}%, {np.mean([r['moves'] for r in won]):.0f} moves "
              f"per game won; {len(ev) / len(G):.1f} cookies left alone per game; rule used "
              f"{np.mean([r['rule_used'] for r in G]):.1f} times per game")
        for k in ("alone", "others"):
            if w[k][0]:
                print(f"       games won, cookies {'left alone before' if k == 'alone' else 'not left alone'}: "
                      f"{w[k][0] / len(won):.1f} per game, {w[k][1] / len(won):.0f} moves without eating before "
                      f"them, {w[k][1] / w[k][0]:.1f} per cookie")
        if p == "agent":
            gap = np.array([e[1] for e in ev])
            print("       nearest ghost to the cookie when it is left alone: "
                  + ", ".join(f"{100 * np.mean((gap > a) & (gap <= b)):.0f}% at {a + 1}-{b}" if b < 99 else
                              f"{100 * np.mean(gap > a):.0f}% beyond {a}"
                              for a, b in ((-1, 3), (3, 6), (6, 10), (10, 99))))
    for p in R:
        if p == "agent" or "agent" not in R:
            continue
        x = np.array([R[p][s]["won"] for s in seeds], float) - [R["agent"][s]["won"] for s in seeds]
        b, c = int((x > 0).sum()), int((x < 0).sum())
        pv = min(1, 2 * sum(comb(b + c, i) for i in range(min(b, c) + 1)) / 2 ** (b + c)) if b + c else 1
        s = x.std(ddof=1) / len(x) ** 0.5
        print(f"{p} - agent: {100 * x.mean():+.1f} points (95%: {100 * (x.mean() - 1.96 * s):+.1f} to "
              f"{100 * (x.mean() + 1.96 * s):+.1f}); {b} games won only by {p}, {c} only by the agent, p = {pv:.3g}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", nargs="?")
    p.add_argument("--games", type=int, default=1000)
    p.add_argument("--part", default="0/1", help="i/n: this process plays the games i, i + n, ...")
    p.add_argument("--players", nargs="+", default=["agent", "rule", "free"])
    p.add_argument("--safe", type=int, default=6)
    p.add_argument("--frames", type=int, default=2)
    p.add_argument("--seed", type=int, default=19001)
    p.add_argument("--out", default="lone_cookies.jsonl")
    p.add_argument("--summary", nargs="+", help="files to summarise")
    a = p.parse_args()
    summary(a.summary) if a.summary else play(a)


if __name__ == "__main__":
    main()
