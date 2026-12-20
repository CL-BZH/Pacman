'''
Does the fair search get stronger with more simulations? One network, the same games, the search
with different numbers of simulations (the C++ engine).

If the answer is yes, the search is limited by its budget, and a bigger search is worth using, at
play time and as a teacher. If it is no, more simulations will not help: the limit is in the
search itself (its learnt ghost model, its open-loop tree).

The games are the batches of 10 games of Tools/mcts_eval.py (seeds SEED + i), played by groups of
--group batches, as Tools/search_nets.py plays them. Each group is written to --out as soon as it
ends; a run started again skips the groups already played. --max-hours: no group is started that
would end after it (estimated from the last group, scaled by the number of simulations).

Reusing an earlier run (--reference, a search_nets.jsonl of the same network, same seeds, same
group size, same device): the agent alone is replayed on all the games and the search with the
smallest number of simulations on the first group only. If every one of these games ends as in the
reference (same software, same device: the games are reproduced bit for bit), the reference's
games of the smallest search are used for all the other groups, and only the bigger searches are
played. Otherwise every search is played on every group, in turn.

Usage (from the repository's root; the C++ engine is built at the first run):
    python3 Tools/search_sims.py NET.pth [--sims 100 400] [--games 2000] [--seed 16001]
        [--reference search_nets_2000.jsonl] [--group 26] [--threads 2] [--device auto]
        [--max-hours 8.5] [--out search_sims.jsonl]
    python3 Tools/search_sims.py NET.pth --summary [--sims 100 400] [--reference ...] [--out ...]
'''
import sys, os, json, time, argparse, contextlib, io
from math import sqrt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "Tools"))
from search_nets import sign_test, load


def records(net, path, default_sims=None):
    '''{(config, sims): {seed: record}} for the network; records without "sims" get default_sims.'''
    out = {}
    for r in load(path) if path else []:
        if r["net"] != net:
            continue
        sims = 0 if r["config"] == "agent" else r.get("sims", default_sims)
        out.setdefault((r["config"], sims), {})[r["seed"]] = r
    return out


def check(new, ref, small):
    '''Games of the agent alone and of the smallest search replayed: (same, compared).'''
    same = n = 0
    for key in (("agent", 0), ("search", small)):
        for s, r in new.get(key, {}).items():
            if s in ref.get(key, {}):
                n += 1
                same += r["won"] == ref[key][s]["won"]
    return same, n


def paired(a, b, seeds):
    '''x: won only by a; y: won only by b; mean difference of a - b and its 95% interval (points).'''
    x = sum(a[s]["won"] and not b[s]["won"] for s in seeds)
    y = sum(b[s]["won"] and not a[s]["won"] for s in seeds)
    n = len(seeds)
    d = (x - y) / n
    se = sqrt(max((x + y) / n - d * d, 0) / n)
    return x, y, 100 * d, 100 * 1.96 * se


def merged(net, out, reference, sims):
    '''The games of each player, with the reference's smallest search if it was reproduced.'''
    new = records(net, out)
    ref = records(net, reference, default_sims=min(sims)) if reference else {}
    same, n = check(new, ref, min(sims))
    reproduced = n > 0 and same == n
    res = {k: dict(v) for k, v in new.items()}
    if reproduced:
        for key in (("agent", 0), ("search", min(sims))):
            for s, r in ref.get(key, {}).items():
                res.setdefault(key, {}).setdefault(s, r)
    return res, same, n, reproduced


def summary(net, out, reference, sims):
    res, same, n, reproduced = merged(net, out, reference, sims)
    if reference:
        print(f"Reproduction of {reference}: {same} of {n} replayed games end as there"
              + (" (reproduced: its games are used)" if reproduced else
                 " (NOT reproduced: only the games of this run are used)"))
    keys = [("agent", 0)] + [("search", m) for m in sims]
    keys = [k for k in keys if k in res]
    if len(keys) < 2:
        print("not enough games")
        return
    seeds = sorted(set.intersection(*(set(res[k]) for k in keys)))
    n = len(seeds)
    print(f"{n} games played by all of: " + ", ".join(
        "the agent alone" if c == "agent" else f"the search with {m} simulations" for c, m in keys))
    for c, m in keys:
        g = [res[(c, m)][s] for s in seeds]
        w = sum(r["won"] for r in g)
        se = 100 * sqrt(w / n * (1 - w / n) / n)
        name = "agent alone" if c == "agent" else f"search {m:4d} sims"
        extra = ""
        if c == "search":
            searches = sum(r["searches"] for r in g)
            extra = (f"; {searches / n:.0f} searches per game, "
                     f"{100 * sum(r['changed'] for r in g) / max(searches, 1):.1f}% of their moves "
                     f"changed")
        print(f"  {name}: won {w}/{n} = {100 * w / n:.1f}% (+/- {se:.1f}){extra}")
    pairs = [(keys[j], keys[i]) for i in range(len(keys)) for j in range(i + 1, len(keys))]
    for a, b in pairs:
        x, y, d, h = paired(res[a], res[b], seeds)
        na = "agent alone" if a[0] == "agent" else f"search {a[1]}"
        nb = "agent alone" if b[0] == "agent" else f"search {b[1]}"
        print(f"  {na} against {nb}: {x} games won only by the first, {y} only by the second, "
              f"p = {sign_test(x, y):.3g}; difference {d:+.1f} points (95%: {d - h:+.1f} to "
              f"{d + h:+.1f})")
        q = (x + y) / n
        print(f"      with {100 * q:.0f}% of the games ending differently, a true difference of "
              f"{100 * 1.96 * sqrt(q / n):.1f} points is found significant half the time, "
              f"{100 * 2.8 * sqrt(q / n):.1f} points four times in five")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--sims", type=int, nargs="+", default=[100, 400])
    p.add_argument("--games", type=int, default=2000)
    p.add_argument("--seed", type=int, default=16001)
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--frames", type=int, default=2)
    p.add_argument("--ghost-model", default=os.path.join(ROOT, "Trainings/ghost_model_v2.npz"))
    p.add_argument("--reference", default=None)
    p.add_argument("--group", type=int, default=26, help="batches of 10 games played at once")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", default="auto")
    p.add_argument("--max-hours", type=float, default=0)
    p.add_argument("--out", default="search_sims.jsonl")
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    sims = sorted(set(a.sims))
    net = os.path.splitext(os.path.basename(a.checkpoint))[0]
    if a.summary:
        summary(net, a.out, a.reference, sims)
        return
    import torch
    torch.set_num_threads(1)
    from pacman_training import GAMES
    from pacman_env import PacmanEnvironment
    from pacman_agents import A2C_PacmanAgent
    from cpp.play import CppPlayer
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    done = {(r["config"], r.get("sims", 0), r["batch"]) for r in load(a.out) if r["net"] == net}
    t0 = time.time()
    env = PacmanEnvironment(GAMES["v2"])
    with contextlib.redirect_stdout(io.StringIO()):
        agent = A2C_PacmanAgent([env], n_frames=a.frames)
        agent.load(a.checkpoint)

    def play(m, firsts):
        '''m = 0: the agent alone; m > 0: the search with m simulations.'''
        config = "search" if m else "agent"
        player = CppPlayer(agent, ghost_model="learned" if m else None, ghost_model_file=a.ghost_model,
                           sims=m or 100, horizon=a.horizon, lanes=10 * len(firsts), threads=a.threads,
                           device=device)
        t = time.time()
        recs = player.play([range(k, min(k + 10, a.games)) for k in firsts], a.seed)
        with open(a.out, "a") as f:
            for r in recs:
                f.write(json.dumps({"net": net, "config": config, "sims": m,
                                    "batch": (r["game"] - 1) // 10 * 10, "seed": r["seed"],
                                    "won": bool(not r["lost"] and not r["aborted"]),
                                    "searches": r["searches"], "changed": r["changed"]}) + "\n")
        done.update((config, m, k) for k in firsts)
        won = sum(not r["lost"] and not r["aborted"] for r in recs)
        name = f"search {m} sims" if m else "agent alone"
        print(f"[{(time.time() - t0) / 60:.0f} min] {name}, games {firsts[0] + 1}-"
              f"{min(firsts[-1] + 10, a.games)}: won {won}/{len(recs)}, "
              f"{sum(r['searches'] for r in recs)} searches, {time.time() - t:.0f} s", flush=True)
        return time.time() - t

    batches = list(range(0, a.games, 10))
    groups = [batches[i:i + a.group] for i in range(0, len(batches), a.group)]
    speed = {}   # seconds per simulation-game, from the last group of searches

    def run(m, g):
        todo = [k for k in g if ("search" if m else "agent", m, k) not in done]
        if not todo:
            return True
        if m and a.max_hours:
            per = speed.get("s") or 6. / 100     # 6 s per game at 100 simulations (T4)
            est = per * m * 10 * len(todo)
            if time.time() - t0 + 1.1 * est > a.max_hours * 3600:
                print(f"Stopping: the next group ({m} simulations) would end after {a.max_hours} h",
                      flush=True)
                return False
        dt = play(m, todo)
        if m:
            speed["s"] = dt / (m * 10 * len(todo))
        return True

    run(0, batches)                      # the agent alone, all the games at once
    small, big = sims[0], sims[1:]
    reproduced = False
    if a.reference:
        if not run(small, groups[0]):
            return summary(net, a.out, a.reference, sims)
        same, n = check(records(net, a.out), records(net, a.reference, default_sims=small), small)
        reproduced = n > 0 and same == n
        print(f"Reproduction of the reference: {same} of {n} games end as there; "
              + ("its games of the search with " f"{small} simulations are used" if reproduced else
                 "every search is played on every group"), flush=True)
    for g in groups:
        for m in ([] if reproduced else [small]) + big:
            if not run(m, g):
                return summary(net, a.out, a.reference, sims)
    summary(net, a.out, a.reference, sims)


if __name__ == "__main__":
    main()
