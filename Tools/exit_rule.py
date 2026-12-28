'''
Before entering a corridor, can Pacman be out of it before a ghost closes it? The agent alone, with and
without the exit rule (ExitRule in cpp/src/mcts.hpp), on the same games.

A way out of Pacman's cell is followed to its next crossing (a cell with three ways or more). It is safe
if the closest ghost needs at least MARGIN moves more than Pacman to be there (distances in the maze).
If the way chosen by the agent is not safe, Pacman takes the safe way of highest probability (the
agent's network), if it has at least RATIO times the probability of the agent's move. No rule while
Pacman has the power.

A variant is WHERE:CELLS:MARGIN:RATIO:DEPTH:
    WHERE    1: only at the crossings; 2: at every cell;
    CELLS    only before a corridor of at least this many cells (between the two crossings);
    MARGIN   the moves the ghost must need more than Pacman;
    RATIO    0: the safe way is always taken; 0.3: if the agent gives it at least 0.3 times the
             probability of his move;
    DEPTH    the crossings ahead: 1, the next one; 2, a safe way must also go on from there; ...

Usage (from the repository's root; about 2 minutes for 3000 games of a variant on two CPU cores):
    python3 Tools/exit_rule.py NET.pth --variants 1:1:1:0:1 1:1:1:0.3:1 [--games 3000] [--seed 930001]
        [--threads 2] [--out exit_rule.jsonl]
    python3 Tools/exit_rule.py --summary [--out exit_rule.jsonl]
    python3 Tools/exit_rule.py --entries Trainings/A2C/PPO_v2/search_games_100001.jsonl [--groups 480]
--entries: in the games of the real-time player (Tools/search_games.py), each time Pacman leaves a
crossing for a corridor without the power, was a ghost able to be at the other end first, and was he
caught within 20 moves?
Each line of --out: a variant, its first seed and its games ("1": won, "0": lost, in the order of the
seeds). The games already played are not played again.
'''
import sys, os, json, argparse
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "Tools"))
from search_nets import sign_test

NONE = "0:1:1:0:1"
OUT = os.path.join(ROOT, "Trainings/A2C/PPO_v2/exit_rule.jsonl")


def name(v):
    where, cells, margin, ratio, depth = v.split(":")
    if where == "0":
        return "no rule"
    return (("at the crossings" if where == "1" else "everywhere")
            + (", the next cell too" if cells == "0" else "")
            + (f", corridors of {cells}+ cells" if int(cells) > 1 else "")
            + (f", margin {margin}" if margin != "1" else "")
            + (", always" if float(ratio) == 0 else f", ratio {ratio}")
            + (f", {depth} crossings ahead" if depth != "1" else ""))


def games(path):
    '''{first seed: {variant: array of bool}}.'''
    out = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            out.setdefault(r["seed"], {})[r["variant"]] = np.array([c == "1" for c in r["won"]])
    return out


def gain(won, base):
    '''Points gained over the games without the rule, half their 95% interval, p of the sign test.'''
    x, y, n = int((won & ~base).sum()), int((base & ~won).sum()), len(won)
    d = (x - y) / n
    return 100 * d, 196 * np.sqrt(((x + y) / n - d * d) / n), sign_test(x, y)


def summary(path):
    for seed, res in games(path).items():
        base = res[NONE]
        print(f"{len(base)} games, seeds from {seed}")
        for v, won in res.items():
            d, h, p = gain(won, base)
            print(f"  {name(v):50s} won {100 * won.mean():.1f}%"
                  + ("" if v == NONE else f"  {d:+.1f} ({d - h:+.1f} to {d + h:+.1f}), p = {p:.2g}"))


def entries(path, groups, threads):
    import argparse
    import search_games
    player = search_games.make_player(argparse.Namespace(
        checkpoint=os.path.join(ROOT, "Trainings/A2C/PPO_v2/pacman_a2c_teacher_r3.pth"),
        ghost_model=os.path.join(ROOT, "Trainings/ghost_model_v3.npz"), sims=25, threads=threads))
    dist = player.agent.pacman_envs[0].maze_distances()

    def near(x):
        return [y for y in ((x[0], x[1] + 1), (x[0] - 1, x[1]), (x[0], x[1] - 1), (x[0] + 1, x[1])) if y in dist]

    def end(x, y):
        moves = 1
        while len(near(y)) == 2:
            x, y, moves = y, next(z for z in near(y) if z != x), moves + 1
        return y, moves

    rows, last, lost = [], [], 0                 # (cells, margin, another safe way, caught in 20 moves)
    G = search_games.groups(path)[:groups]
    for g in G:
        for r, pos, _ in search_games.positions(player, g):
            mine = []
            for k, (game, _) in enumerate(pos):
                s, a = game.get_state(), int(r["actions"][k])
                x, y = tuple(s["pacman"]), tuple(game.target(a))
                if len(near(x)) < 3 or x == y or s["power_credit"] > 0 or not s["ghosts"]:
                    continue

                def margin(first):
                    crossing, moves = end(x, first)
                    return min(dist[tuple(q["pos"])][crossing] for q in s["ghosts"]) - moves
                cells = end(x, y)[1] - 1
                if cells:
                    mine.append((cells, margin(y), any(margin(z) >= 1 for z in near(x) if z != y),
                                 r["lost"] and len(pos) - k <= 20))
            rows += mine
            lost += r["lost"]
            if r["lost"] and mine:
                last.append(mine[-1])
    n = sum(len(g) for g in G)
    c, m, other, caught = np.array(rows, dtype=float).T
    print(f"{n} games, {lost} lost, {len(rows) / n:.1f} entries into a corridor per game")
    for what, size in (("corridors of 1 or 2 cells", c < 3), ("corridors of 3 cells or more", c >= 3)):
        print(what)
        for name_, k in (("a ghost needs 4 moves more or +", m >= 4), ("1 to 3 moves more", (m >= 1) & (m < 4)),
                         ("a ghost can be first at the exit", m < 1),
                         ("   and another way was safe", (m < 1) & (other == 1)),
                         ("   and no other way was safe", (m < 1) & (other == 0))):
            k = k & size
            print(f"  {name_:34s} {k.sum() / n:5.2f} per game, caught within 20 moves: "
                  f"{100 * caught[k].mean():.2f}%")
    c, m, other, _ = np.array(last, dtype=float).T
    print(f"Last entry of {len(last)} lost games: a ghost could be first at the exit in "
          f"{100 * (m < 1).mean():.0f}%, and another way was safe in {100 * other[m < 1].mean():.0f}% of these")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", nargs="?",
                   default=os.path.join(ROOT, "Trainings/A2C/PPO_v2/pacman_a2c_teacher_r3.pth"))
    p.add_argument("--variants", nargs="+", default=["1:1:1:0.3:1"])
    p.add_argument("--games", type=int, default=3000)
    p.add_argument("--seed", type=int, default=930001)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", default=OUT)
    p.add_argument("--summary", action="store_true")
    p.add_argument("--entries")
    p.add_argument("--groups", type=int, default=10**9)
    a = p.parse_args()
    if a.entries:
        return entries(a.entries, a.groups, a.threads)
    if not a.summary:
        from teacher_offline import load_agent
        from cpp.play import CppPlayer
        agent = load_agent(a.checkpoint)
        for v in [NONE] + a.variants:
            if v in games(a.out).get(a.seed, {}):
                continue
            player = CppPlayer(agent, lanes=a.threads, threads=a.threads, sparse=True)
            e = player.config.exits
            where, cells, margin, ratio, depth = v.split(":")
            e.where, e.cells, e.margin, e.ratio, e.depth = (int(where), int(cells), int(margin),
                                                            float(ratio), int(depth))
            starts = player.starts([range(k, min(k + 10, a.games)) for k in range(0, a.games, 10)], a.seed)
            recs = player.pc.play_games(player.net, starts, player.config, None, None)[0]
            won = "".join("01"[not r["dead"] and not r["aborted"]] for r in recs)
            with open(a.out, "a") as f:
                f.write(json.dumps({"seed": a.seed, "variant": v, "won": won,
                                    "changed": round(float(np.mean([r["exits"] for r in recs])), 2),
                                    "moves": round(float(np.mean([r["moves"] for r in recs])), 1)}) + "\n")
            print(f"{name(v)}: won {won.count('1')}/{len(won)}", flush=True)
    summary(a.out)


if __name__ == "__main__":
    main()
