'''
The fair search with different networks inside it, on the same games (the C++ engine).

For each network: the agent alone, and the agent with the search (MCTS, the ghost model learnt
from watched games) when a ghost is near; the search uses the network for its priors, its
rollouts and its values. The question: does a better network make a stronger search?

The games are the batches of 10 games of Tools/mcts_eval.py (seeds SEED + i, the start-position
weights reset at each batch). The agents alone are played first (fast); then the searches, group
by group (--group batches), the networks in turn, so that a run stopped early still gives paired
results. Each group is written to --out as soon as it ends; a run started again skips the groups
already played. --max-hours: no group is started that would end after it (estimated from the
last group).

Usage (from the repository's root; the C++ engine is built at the first run):
    python3 Tools/search_nets.py NET1.pth NET2.pth [--games 1000] [--seed 16001] [--sims 100]
        [--group 26] [--threads 2] [--device auto] [--max-hours 4.5] [--out search_nets.jsonl]
    python3 Tools/search_nets.py NET1.pth NET2.pth --summary [--out search_nets.jsonl]

--realtime: the search of pacman_play.py --realtime, on the CPU (25 simulations, rollouts of 10 moves, the
ghost model with routes, visits counted once, an untried move worth its parent, the fast network).
--clairvoyant: as --realtime (with --sims and --horizon as given, 25 and 10 by default), but the simulated
ghosts make the moves that the real ones are about to make. Not a fair player: what a search of this size
could gain at best by predicting the ghosts better.
--power-rewards: for each network, the reward of a power cookie in the game and in its search (default: the
game's, 1.3); a network trained with another reward (run 21: 0) has learnt its values with it.
'''
import sys, os, json, time, argparse, contextlib, io, dataclasses
from math import comb
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def sign_test(x, y):
    '''Two-sided exact sign test: x games won only by one player, y only by the other.'''
    n, k = x + y, min(x, y)
    return min(1., 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.


def load(path):
    if not os.path.isfile(path):
        return []
    return [json.loads(line) for line in open(path)]


def summary(nets, path):
    recs = load(path)
    res = {}
    for r in recs:
        res.setdefault((r["net"], r["config"]), {})[r["seed"]] = r["won"]
    keys = [(n, c) for n in nets for c in ("agent", "search") if (n, c) in res]
    if not keys:
        print("no games")
        return
    seeds = sorted(set.intersection(*(set(res[k]) for k in keys)))
    print(f"{len(seeds)} games played by all of: " + ", ".join(f"{n} {c}" for n, c in keys))
    for k in keys:
        w = sum(res[k][s] for s in seeds)
        se = 100 * (w / len(seeds) * (1 - w / len(seeds)) / len(seeds)) ** 0.5
        extra = ""
        if k[1] == "search":
            g = [r for r in recs if r["net"] == k[0] and r["config"] == "search" and r["seed"] in seeds]
            extra = (f"; {sum(r['searches'] for r in g)} searches, "
                     f"{sum(r['changed'] for r in g)} moves changed")
        print(f"  {k[0]:>12s} {k[1]:6s}: won {w}/{len(seeds)} = {100 * w / len(seeds):.1f}% (+/- {se:.1f}){extra}")
    pairs = [((n, "search"), (n, "agent")) for n in nets]
    pairs += [((nets[i], c), (nets[j], c)) for c in ("search", "agent")
              for i in range(len(nets)) for j in range(i + 1, len(nets))]
    for a, b in pairs:
        if a in res and b in res:
            x = sum(res[a][s] and not res[b][s] for s in seeds)
            y = sum(res[b][s] and not res[a][s] for s in seeds)
            n = len(seeds)
            d = (x - y) / n
            h = 1.96 * (((x + y) / n - d * d) / n) ** 0.5
            print(f"  {a[0]} {a[1]} against {b[0]} {b[1]}: {x} games won only by the first, "
                  f"{y} only by the second, p = {sign_test(x, y):.3g}; difference {100 * d:+.1f} points "
                  f"(95%: {100 * (d - h):+.1f} to {100 * (d + h):+.1f})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--games", type=int, default=1000)
    p.add_argument("--seed", type=int, default=16001)
    p.add_argument("--sims", type=int)
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--frames", type=int, default=2)
    p.add_argument("--ghost-model", default=os.path.join(ROOT, "Trainings/ghost_model_v2.npz"))
    p.add_argument("--group", type=int, default=26, help="batches of 10 games played at once")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", default="auto")
    p.add_argument("--realtime", action="store_true")
    p.add_argument("--clairvoyant", action="store_true")
    p.add_argument("--power-rewards", type=float, nargs="+")
    p.add_argument("--max-hours", type=float, default=0)
    p.add_argument("--out", default="search_nets.jsonl")
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    nets = [os.path.splitext(os.path.basename(c))[0] for c in a.checkpoints]
    if a.clairvoyant:
        a.realtime = True
    a.sims = a.sims or (25 if a.realtime else 100)
    if a.realtime:
        a.device = "cpu"
        a.ghost_model = os.path.join(ROOT, "Trainings/ghost_model_v3.npz")
    if a.power_rewards and len(a.power_rewards) != len(nets):
        p.error("--power-rewards: one value per network")
    if a.summary:
        summary(nets, a.out)
        return
    import torch
    torch.set_num_threads(1)
    from pacman_training import GAMES
    from pacman_env import PacmanEnvironment
    from pacman_agents import A2C_PacmanAgent
    from cpp.play import CppPlayer
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    done = {(r["net"], r["config"], r["batch"]) for r in load(a.out)}
    t0 = time.time()

    agents = {}
    for i, (name, ck) in enumerate(zip(nets, a.checkpoints)):
        conf = GAMES["v2"]
        if a.power_rewards:
            conf = dataclasses.replace(conf, eat_power_cookie_reward=a.power_rewards[i])
        env = PacmanEnvironment(conf)
        with contextlib.redirect_stdout(io.StringIO()):
            agent = A2C_PacmanAgent([env], n_frames=a.frames)
            agent.load(ck)
        agents[name] = agent

    def play(name, config, firsts):
        kind = ("exact" if a.clairvoyant else "learned") if config == "search" else None
        player = CppPlayer(agents[name], ghost_model=kind, ghost_model_file=a.ghost_model, sims=a.sims,
                           horizon=a.horizon, lanes=a.threads if a.realtime else 10 * len(firsts),
                           threads=a.threads, device=device, sparse=a.realtime, count_once=a.realtime,
                           untried="parent" if a.realtime else "zero", clairvoyant=bool(a.clairvoyant and kind))
        reward = agents[name].pacman_envs[0].eat_power_cookie_reward
        settings = {"model": ("clairvoyant" if a.clairvoyant else
                              os.path.splitext(os.path.basename(a.ghost_model))[0]) if kind else None,
                    "sims": a.sims if kind else 0, "horizon": a.horizon if kind else 0,
                    "count_once": a.realtime, "untried": "parent" if a.realtime else "zero",
                    "sparse": a.realtime, "power_reward": reward}
        t = time.time()
        recs = player.play([range(k, min(k + 10, a.games)) for k in firsts], a.seed)
        with open(a.out, "a") as f:
            for r in recs:
                f.write(json.dumps({"net": name, "config": config, "batch": (r["game"] - 1) // 10 * 10,
                                    "seed": r["seed"], "won": bool(not r["lost"] and not r["aborted"]),
                                    "searches": r["searches"], "changed": r["changed"], **settings}) + "\n")
        won = sum(not r["lost"] and not r["aborted"] for r in recs)
        print(f"[{(time.time() - t0) / 60:.0f} min] {name} {config}, games {firsts[0] + 1}-"
              f"{min(firsts[-1] + 10, a.games)}: won {won}/{len(recs)}, "
              f"{sum(r['searches'] for r in recs)} searches, {time.time() - t:.0f} s", flush=True)
        return time.time() - t

    batches = list(range(0, a.games, 10))
    for name in nets:   # the agents alone, all the games at once
        todo = [k for k in batches if (name, "agent", k) not in done]
        if todo:
            play(name, "agent", todo)
    groups = [batches[i:i + a.group] for i in range(0, len(batches), a.group)]
    last = 0.
    for g in groups:
        for name in nets:
            todo = [k for k in g if (name, "search", k) not in done]
            if not todo:
                continue
            if a.max_hours and time.time() - t0 + 1.2 * last > a.max_hours * 3600:
                print(f"Stopping: the next group would end after {a.max_hours} h", flush=True)
                summary(nets, a.out)
                return
            last = play(name, "search", todo)
    summary(nets, a.out)


if __name__ == "__main__":
    main()
