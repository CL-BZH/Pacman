'''
Where does the learnt ghost model (ghost_model.py) go wrong?

The agent plays games alone. Each time a ghost moves, two distributions of its next cell are
computed at that very moment of the game: the true one, from the ghosts' rules
(ghost_agents.PacmanGhost.move, written out exactly: with probability "aggressiveness" the chase,
otherwise the random move, or the flight when Pacman has his power), and the learnt model's. For
each move are recorded:
    kl     KL(true || model) = sum_c p(c) log(p(c) / q(c)): the log-likelihood the model loses on
           average on this move, compared with the true rules (in nats);
    gain   sum_c p(c) log(p(c) / u(c)), u uniform over the candidate cells: what the true rules
           gain over a uniform guess. 1 - sum kl / sum gain is the share of the "predictable
           log-likelihood" that the model captures;
    tv     the total-variation distance between the two distributions;
and the situation: ghost, power, maze distance to Pacman, number of candidate cells, and, for the
chasing ghosts 0 and 1, whether several moves shorten the maze distance to Pacman (the ghost's A*
path then picks one of them, by its own tie-break).
The report splits the total KL by situation: where the model's error is.

Usage (from the repository's root):
    python3 Tools/ghost_errors.py CHECKPOINT [--games 200] [--seed 30001] [--model
        Trainings/ghost_model_v2.npz] [--workers 2] [--out ghost_errors.json]
    python3 Tools/ghost_errors.py --report ghost_errors.json
'''
import sys, os, json, math, argparse, multiprocessing
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import numpy as np
from collections import defaultdict

_ctx = None


def init(ckpt, model_file, frames):
    global _ctx
    import torch, pacman_play as pp
    import ghost_model as gm
    torch.set_num_threads(1)
    sys.argv = ["pacman_play.py", "-g", "v2", "-a", "a2c", "-f", str(frames)]
    args = pp.parse_args()
    env, agent, _, _ = pp.make_player(args, ckpt, quiet=True)
    _ctx = (env, agent, gm.GhostModel.load(model_file))


def true_distribution(ghost, env):
    '''The true distribution of the ghost's next cell (PacmanGhost.move written out).'''
    from ghost_agents import _cell_moves, EdibleGhostBehaviors
    moves, deltas, stays = _cell_moves(env, ghost.pos)
    cells = [(int(m[0]), int(m[1])) for m in moves]
    n = len(cells)
    keep = getattr(env, "ghost_keep_direction", False)
    pi, pj = env.current_pacman_pos
    dist = [math.sqrt((pi - c[0]) ** 2 + (pj - c[1]) ** 2) for c in cells]
    ahead = [keep and ghost.heading is not None and env.headings[deltas[k]] == ghost.heading
             for k in range(n)]
    a = (env.power_credit == 0) * ghost.aggressiveness
    chase = [0.] * n
    if a > 0:
        if ghost.id in (0, 1):
            path = ghost._find_path_to(env)
            target = tuple(int(c) for c in path[1]) if len(path) > 1 else tuple(ghost.pos)
            chase[cells.index(target)] = 1.
        else:
            w = [0. if stays[k] else float(env.map.max_dist) * (1.5 if ahead[k] else 1.)
                 / (dist[k] + 0.0001) ** 2 for k in range(n)]
            chase = [x / sum(w) for x in w]
    w = [1.] * n
    for k in range(n):
        if a == 0:
            if ghost.edible_ghost_behavior == EdibleGhostBehaviors.FLEE_FAST:
                w[k] = 0. if cells[k] == (pi, pj) else dist[k]
            elif ghost.edible_ghost_behavior == EdibleGhostBehaviors.FLEE_SLOW:
                w[k] = math.sqrt(dist[k])
            else:
                raise NotImplementedError(ghost.edible_ghost_behavior)
        elif ahead[k]:
            w[k] = 1.5
    rand = [x / sum(w) for x in w]
    return cells, [a * c + (1 - a) * r for c, r in zip(chase, rand)]


def play(task):
    game, base = task
    env, agent, model = _ctx
    import pacman_play as pp
    from ghost_model import situation
    state = pp.new_game(agent, base + game)
    dist = env.maze_distances()
    rec = []
    note = {}

    def wrap(ghost):
        move = ghost.move
        if getattr(move, "_wrapped", False):
            return

        def recorded(env_):
            cells, p = true_distribution(ghost, env_)
            pos = tuple(int(c) for c in ghost.pos)
            mcells, cum = model.distribution(env_, ghost.id, pos, ghost.heading, note["sit"])
            q = np.diff(np.concatenate([[0.], cum]))
            q = dict(zip([tuple(c) for c in mcells], q / q.sum()))
            u = 1. / len(cells)
            kl = gain = tv = 0.
            for c, pc in zip(cells, p):
                qc = q.get(c, 0.)
                tv += 0.5 * abs(pc - qc)
                if pc > 0:
                    kl += pc * math.log(pc / max(qc, 1e-12))
                    gain += pc * math.log(pc / u)
            pac = tuple(int(c) for c in env_.current_pacman_pos)
            closer = sum(dist[c][pac] < dist[pos][pac] for c in cells)
            tie = None
            if ghost.id in (0, 1) and closer >= 2 and env_.power_credit == 0:
                # the shortening moves, and the one the ghost's A* path takes
                path = ghost._find_path_to(env_)
                target = tuple(int(c) for c in path[1]) if len(path) > 1 else pos
                tie = [[list(c), math.hypot(c[0] - pac[0], c[1] - pac[1]), int(c == target),
                        float(q.get(c, 0.))] for c in cells if dist[c][pac] < dist[pos][pac]]
            rec.append({"game": base + game, "id": int(ghost.id), "power": int(env_.power_credit > 0),
                        "tie": tie,
                        "pos": list(pos), "pac": list(pac), "heading": ghost.heading,
                        "dist": int(dist[pos][pac]), "cells": len(cells), "closer": int(closer),
                        "kl": kl, "gain": gain, "tv": tv, "pmax": max(p),
                        "qmax_cell_agrees": int(max(q, key=q.get) == cells[int(np.argmax(p))])})
            move(env_)
            new = tuple(int(c) for c in ghost.pos)   # check: the real move had p > 0
            rec[-1]["p_obs"] = p[cells.index(new)] if new in cells else -1.
            rec[-1]["moved"] = list(new)
        recorded._wrapped = True
        ghost.move = recorded

    n = 0
    while not env.end and n < 1000:
        n += 1
        _, action = agent.select_action(state, stockastic=False)
        note["sit"] = situation(env, action)
        for g in env.ghosts + env.dead_ghosts + env.house_ghosts:
            wrap(g)
        env.step(action)
        state = agent.observe(0)
    return rec


def report(recs):
    tot_kl = sum(r["kl"] for r in recs)
    tot_gain = sum(r["gain"] for r in recs)
    bad = sum(r.get("p_obs", 1) <= 0 for r in recs)
    print(f"Check of the true distributions: {bad} real moves to a cell of probability 0")
    print(f"{len(recs)} ghost moves; the model captures {100 * (1 - tot_kl / tot_gain):.1f}% of the "
          f"predictable log-likelihood (mean KL {tot_kl / len(recs):.4f} nats per move)")

    def split(title, key, order=None):
        groups = defaultdict(list)
        for r in recs:
            k = key(r)
            if k is not None:
                groups[k].append(r)
        print(f"\nBy {title}:")
        print(f"  {'':>14s} {'moves':>7s} {'% moves':>8s} {'% of KL':>8s} {'KL/move':>8s} "
              f"{'captured':>9s} {'TV':>6s} {'best cell':>9s}")
        for k in (order or sorted(groups)):
            g = groups.get(k)
            if not g:
                continue
            kl, gain = sum(r["kl"] for r in g), sum(r["gain"] for r in g)
            print(f"  {str(k):>14s} {len(g):7d} {100 * len(g) / len(recs):7.1f}% "
                  f"{100 * kl / tot_kl:7.1f}% {kl / len(g):8.4f} "
                  f"{100 * (1 - kl / gain) if gain > 0 else float('nan'):8.1f}% "
                  f"{np.mean([r['tv'] for r in g]):6.3f} "
                  f"{100 * np.mean([r['qmax_cell_agrees'] for r in g]):8.1f}%")

    def dbin(d):
        return ("0-1" if d <= 1 else "2-3" if d <= 3 else "4-6" if d <= 6 else "7-10" if d <= 10
                else ">10")
    split("ghost", lambda r: f"ghost {r['id']}")
    split("power", lambda r: "power" if r["power"] else "no power")
    split("maze distance to Pacman (no power)", lambda r: dbin(r["dist"]) if not r["power"] else None,
          ["0-1", "2-3", "4-6", "7-10", ">10"])
    split("candidate cells (staying included), no power",
          lambda r: r["cells"] if not r["power"] else None, [2, 3, 4, 5])
    split("ghost and moves shortening the maze distance (no power)",
          lambda r: f"g{r['id']} {r['closer']} closer" if not r["power"] else None)
    split("ghost, distance (no power)",
          lambda r: f"g{r['id']} {dbin(r['dist'])}" if not r["power"] else None,
          [f"g{i} {b}" for i in range(3) for b in ("0-1", "2-3", "4-6", "7-10", ">10")])
    split("ghost, distance (power)",
          lambda r: f"g{r['id']} {dbin(r['dist'])}" if r["power"] else None,
          [f"g{i} {b}" for i in range(3) for b in ("0-1", "2-3", "4-6", "7-10", ">10")])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", nargs="?")
    p.add_argument("--games", type=int, default=200)
    p.add_argument("--seed", type=int, default=30001)
    p.add_argument("--model", default=os.path.join(REPO, "Trainings/ghost_model_v2.npz"))
    p.add_argument("--frames", type=int, default=2)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", default="ghost_errors.json")
    p.add_argument("--report", default=None)
    a = p.parse_args()
    if a.report:
        return report(json.load(open(a.report)))
    ctx = multiprocessing.get_context("spawn")
    recs = []
    with ctx.Pool(a.workers, initializer=init, initargs=(a.checkpoint, a.model, a.frames)) as pool:
        for i, r in enumerate(pool.imap_unordered(play, [(g, a.seed) for g in range(a.games)])):
            recs += r
            if (i + 1) % 20 == 0:
                print(f"{i + 1} games, {len(recs)} ghost moves", flush=True)
    json.dump(recs, open(a.out, "w"))
    report(recs)


if __name__ == "__main__":
    main()
