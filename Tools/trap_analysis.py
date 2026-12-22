'''
Is Pacman caught in pincers? The agent plays games alone; at every move, Pacman's position is
classified by the ghosts near him (maze distance <= --near):
    free     no ghost near;
    chased   ghosts near, but at least one of Pacman's moves leads away from all of them;
    pincer   every move of Pacman (staying excluded) brings him nearer to some near ghost, and at
             least two different ghosts block his moves: one in front, one behind (in a corridor),
             or one on each way out of a crossing;
    cornered every move brings him nearer to a near ghost, but one ghost blocks them all (which, in
             a maze without dead ends, happens only when a ghost is on Pacman's only exit).
Reported: how often each kind of position occurs, how often Pacman is caught within --within moves
of one, and, for the lost games, the kind of the position 1 to 10 moves before Pacman is caught.

Usage (from the repository's root):
    python3 Tools/trap_analysis.py CHECKPOINT [--games 500] [--seed 70001] [--near 6]
        [--within 5] [--workers 2] [--out traps.json]
    python3 Tools/trap_analysis.py --report traps.json [--within 5]
'''
import sys, os, json, argparse, multiprocessing
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from collections import Counter

_ctx = None


def init(ckpt, frames):
    global _ctx
    import torch, pacman_play as pp
    torch.set_num_threads(1)
    sys.argv = ["pacman_play.py", "-g", "v2", "-a", "a2c", "-f", str(frames)]
    env, agent, _, _ = pp.make_player(pp.parse_args(), ckpt, quiet=True)
    _ctx = (env, agent)


def kind(env, dist, near):
    '''The kind of Pacman's position (see the module's docstring).'''
    from pacman_search import neighbour_cells
    if env.power_credit > 0:
        return "power"
    pac = tuple(int(c) for c in env.current_pacman_pos)
    ghosts = [tuple(int(c) for c in g.pos) for g in env.ghosts]
    close = [g for g in ghosts if dist[pac][g] <= near]
    if not close:
        return "free"
    blockers = []
    for n in neighbour_cells(env, pac):
        if n == pac:
            continue
        b = {k for k, g in enumerate(close) if dist[n][g] < dist[pac][g]}
        if not b:
            return "chased"   # a way out that leads away from every near ghost
        blockers.append(b)
    # every way out is blocked: by two different ghosts (a pincer) or by one
    for i in range(len(blockers)):
        for j in range(i + 1, len(blockers)):
            if any(a != b for a in blockers[i] for b in blockers[j]):
                return "pincer"
    return "cornered"


def play(task):
    seed, near = task
    env, agent = _ctx
    import pacman_play as pp
    state = pp.new_game(agent, seed)
    dist = env.maze_distances()
    kinds = []
    n = 0
    while not env.end and n < 1000:
        n += 1
        kinds.append(kind(env, dist, near))
        _, action = agent.select_action(state, stockastic=False)
        env.step(action)
        state = agent.observe(0)
    return {"seed": seed, "lost": bool(env.dead), "kinds": kinds}


def report(games, within):
    lost = [g for g in games if g["lost"]]
    print(f"{len(games)} games, {len(lost)} lost ({100 * len(lost) / len(games):.1f}%)")
    occ, caught = Counter(), Counter()
    for g in games:
        T = len(g["kinds"])
        for t, k in enumerate(g["kinds"]):
            occ[k] += 1
            caught[k] += g["lost"] and T - t <= within
    total = sum(occ.values())
    print(f"\nPositions (before Pacman's move), and how often he is caught within {within} moves:")
    for k in ("free", "chased", "pincer", "cornered", "power"):
        if occ[k]:
            print(f"  {k:9s} {occ[k]:7d} ({100 * occ[k] / total:5.1f}% of the positions): caught "
                  f"within {within} moves after {100 * caught[k] / occ[k]:5.1f}% of them")
    print("\nLost games: the kind of the position k moves before Pacman is caught (k = 1 is the "
          "position from which his last move was played):")
    print("   k " + "".join(f"{k:>10s}" for k in ("free", "chased", "pincer", "cornered", "power")))
    for k in range(1, 11):
        c = Counter(g["kinds"][-k] for g in lost if len(g["kinds"]) >= k)
        n = sum(c.values())
        print(f"  {k:2d} " + "".join(f"{100 * c[x] / n:9.1f}%" for x in
                                     ("free", "chased", "pincer", "cornered", "power")))
    first = Counter()
    for g in lost:
        ks = g["kinds"]
        t = len(ks)
        while t > 0 and ks[t - 1] == "pincer":
            t -= 1
        first[len(ks) - t] += 1
    print("\nLost games: for how many moves Pacman had been in a pincer when he was caught "
          "(0: not in a pincer at his last move):")
    print("  " + ", ".join(f"{m}: {first[m]}" for m in sorted(first)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", nargs="?")
    p.add_argument("--games", type=int, default=500)
    p.add_argument("--seed", type=int, default=70001)
    p.add_argument("--near", type=int, default=6)
    p.add_argument("--within", type=int, default=5)
    p.add_argument("--frames", type=int, default=2)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", default="traps.json")
    p.add_argument("--report", default=None)
    a = p.parse_args()
    if a.report:
        return report(json.load(open(a.report)), a.within)
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(a.workers, initializer=init, initargs=(a.checkpoint, a.frames)) as pool:
        games = list(pool.imap(play, [(a.seed + i, a.near) for i in range(a.games)]))
    json.dump(games, open(a.out, "w"))
    report(games, a.within)


if __name__ == "__main__":
    main()
