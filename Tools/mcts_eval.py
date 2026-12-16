'''
Paired evaluation of the MCTS on game v2: the agent alone, the MCTS with the exact ghost model,
the MCTS with the estimated (fair) ghost model and the MCTS with the learned (fair) ghost model
(ghost_model.py), on the same games.

The games are played in batches of 10 (as pacman_play.py), in parallel on the CPU cores. The
batches of the searches are interleaved, so that the results stay paired if the run is
stopped early. Each batch is appended to OUT (one JSON line per game) as soon as it ends, and
a batch already in OUT is not replayed: the run can be restarted where it stopped.

With --lanes N, each worker plays N batches at once and evaluates their positions together
(pacman_batch.py; on the GPU if there is one): the same games, much faster. The results are
written when the N batches of a worker end. --chunk K gives every network call exactly K
positions (the games then do not depend on how they are grouped; see pacman_batch.py).
With --engine cpp, the games are played by the C++ engine (cpp/, built at the first run: a C++20
compiler and ninja are needed): the same games as the Python code with the same --chunk, about
20 times faster with a GPU (the configurations agent, exact and learned).

Usage (from the repository's root):
    python3 Tools/mcts_eval.py CHECKPOINT [--games 100] [--seed 4001] [--sims 100]
                               [--horizon 10] [--batch 1] [--workers 4] [--frames 2]
                               [--lanes 32] [--chunk K] [--device cpu|cuda] [--engine cpp]
                               [--threads 4]
                               [--configs agent,exact,estimated] [--out mcts_eval.jsonl]
                               [--ghost-model MODEL.npz] (for the config learned)
Then:
    python3 Tools/mcts_eval.py CHECKPOINT --summary --out mcts_eval.jsonl
'''
import sys, os, json, time, argparse, multiprocessing
from math import comb
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np

_players = {}


def player(config, ckpt, sims, horizon, batch):
    '''The player of a configuration ("agent", "exact" or "estimated"), made once per process.'''
    if config not in _players:
        import torch, pacman_play as pp
        from pacman_mcts import MCTS
        torch.set_num_threads(1)
        sys.argv = ["pacman_play.py", "-g", "v2", "-a", "a2c", "-f", os.environ.get("MCTS_EVAL_FRAMES", "2")]
        args = pp.parse_args()
        env, agent, stockastic, _ = pp.make_player(args, ckpt, quiet=True)
        model_file = os.environ.get("MCTS_EVAL_GHOST_MODEL") if config == "learned" else None
        search = None if config == "agent" else MCTS(agent, n_simulations=sims, horizon=horizon,
                                                     batch=batch, ghost_model=config,
                                                     ghost_model_file=model_file)
        _players[config] = (pp, args, (env, agent, stockastic, search))
    return _players[config]


def play(task):
    config, first, n, base, ckpt, sims, horizon, batch = task
    pp, args, pl = player(config, ckpt, sims, horizon, batch)
    pl[1].weights = np.ones_like(pl[1].weights)   # as pacman_play: weights reset per batch
    search = pl[3]
    s0, c0 = (search.n_searches, search.n_changed) if search else (0, 0)
    t = time.time()
    records, *_ = pp.play_games(pl, range(first, min(first + 10, n)), base, args, progress=False)
    out = []
    for r in records:
        out.append({"config": config, "batch": first, "seed": int(r["seed"]),
                    "won": bool(not r["lost"] and not r["aborted"]),
                    "seconds": (time.time() - t) / len(records)})
    if search:
        out[0]["searches"], out[0]["changed"] = search.n_searches - s0, search.n_changed - c0
    return out


_lanes = {}


def play_lanes(task):
    '''Several batches of 10 games of one configuration at once (pacman_batch.py).'''
    config, firsts, n, base, ckpt, sims, horizon, batch, n_lanes, chunk, device, engine, threads = task
    if engine == "cpp":
        return play_cpp(task)
    import torch, pacman_batch as pb
    from pacman_mcts import MCTS
    from pacman_training import GAMES
    pp, args, pl = player("agent", ckpt, sims, horizon, batch)
    agent = pl[1]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if config not in _lanes:
        model_file = os.environ.get("MCTS_EVAL_GHOST_MODEL") if config == "learned" else None
        factory = None if config == "agent" else (
            lambda a: MCTS(a, n_simulations=sims, horizon=horizon, batch=batch, ghost_model=config,
                           ghost_model_file=model_file))
        net = agent.A2C.a2c_net.to(device).eval()
        _lanes[config] = ([pb.lane_player(GAMES["v2"], agent, factory) for _ in range(n_lanes)],
                          pb.Evaluator(net, device, chunk))
    players, evaluator = _lanes[config]
    jobs = [pb.games_job(range(k, min(k + 10, n)), base) for k in firsts]
    t = time.time()
    results = dict(pb.run_jobs(players[:len(jobs)], jobs, evaluator, agent.A2C.reward_scale))
    n_games = sum(len(results[j][0]) for j in results)
    out = []
    for j, k in enumerate(firsts):
        records, (searches, changed) = results[j]
        recs = [{"config": config, "batch": k, "seed": int(r["seed"]),
                 "won": bool(not r["lost"] and not r["aborted"]),
                 "seconds": (time.time() - t) / n_games} for r in records]
        if config != "agent":
            recs[0]["searches"], recs[0]["changed"] = searches, changed
        out.append(recs)
    return out


def play_cpp(task):
    '''Several batches of 10 games of one configuration at once, played by the C++ engine.'''
    config, firsts, n, base, ckpt, sims, horizon, batch, n_lanes, chunk, device, engine, threads = task
    import torch
    from cpp.play import CppPlayer
    pp, args, pl = player("agent", ckpt, sims, horizon, batch)
    agent = pl[1]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    key = ("cpp", config)
    if key not in _lanes:
        model_file = os.environ.get("MCTS_EVAL_GHOST_MODEL") if config == "learned" else None
        _lanes[key] = CppPlayer(agent, ghost_model=None if config == "agent" else config,
                                ghost_model_file=model_file, sims=sims, horizon=horizon, batch=batch,
                                lanes=n_lanes * 10, chunk=chunk, device=device, stochastic=pl[2],
                                threads=threads)
    jobs = [range(k, min(k + 10, n)) for k in firsts]
    t = time.time()
    recs = _lanes[key].play(jobs, base)
    seconds = (time.time() - t) / len(recs)
    out, i = [], 0
    for k, games in zip(firsts, jobs):
        part = recs[i:i + len(games)]
        i += len(games)
        rows = [{"config": config, "batch": k, "seed": int(r["seed"]),
                 "won": bool(not r["lost"] and not r["aborted"]), "seconds": seconds} for r in part]
        if config != "agent":
            rows[0]["searches"] = sum(r["searches"] for r in part)
            rows[0]["changed"] = sum(r["changed"] for r in part)
        out.append(rows)
    return out


def load(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def sign_test(x, y):
    '''Two-sided sign test on x against y disagreements.'''
    n = x + y
    return 1. if n == 0 else min(1., 2 * sum(comb(n, i) for i in range(min(x, y) + 1)) / 2**n)


def summary(path):
    recs = load(path)
    res = {}
    for r in recs:
        res.setdefault(r["config"], {})[r["seed"]] = r["won"]
    configs = [c for c in ("agent", "exact", "estimated", "learned") if c in res]
    seeds = sorted(set.intersection(*(set(res[c]) for c in configs))) if configs else []
    print(f"{len(seeds)} games played by all of {', '.join(configs)}")
    for c in configs:
        w = sum(res[c][s] for s in seeds)
        n = len(seeds)
        se = 100 * np.sqrt(w / n * (1 - w / n) / n) if n else 0.
        print(f"  {c:9s} won {w}/{n} = {100 * w / max(1, n):.1f}% (+/- {se:.1f})")
    for a, b in (("exact", "agent"), ("estimated", "agent"), ("learned", "agent"),
                 ("exact", "estimated"), ("exact", "learned"), ("learned", "estimated")):
        if a in res and b in res:
            x = sum(res[a][s] and not res[b][s] for s in seeds)
            y = sum(res[b][s] and not res[a][s] for s in seeds)
            print(f"  {a} wins {x} games that {b} loses, {b} wins {y} that {a} loses: "
                  f"sign test p = {sign_test(x, y):.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--seed", type=int, default=4001)
    p.add_argument("--sims", type=int, default=100)
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--batch", type=int, default=1, help="simulations per wave (1: one at a time)")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--frames", type=int, default=2, help="frames stacked by the agent's network")
    p.add_argument("--configs", default="agent,exact,estimated",
                   help="among agent, exact, estimated, learned (learned needs --ghost-model)")
    p.add_argument("--ghost-model", default=None,
                   help="the learned ghost model's file (Tools/ghost_model_train.py)")
    p.add_argument("--out", default="mcts_eval.jsonl")
    p.add_argument("--lanes", type=int, default=0,
                   help="batches of 10 games played at once by each worker, their network "
                        "evaluations made together (0: one game at a time)")
    p.add_argument("--chunk", type=int, default=None,
                   help="with --lanes: positions per network call (padded), so that the games do "
                        "not depend on how they are grouped")
    p.add_argument("--device", default="auto", help="with --lanes: cpu, cuda or auto")
    p.add_argument("--engine", default="python", choices=["python", "cpp"],
                   help="cpp: the games played by the C++ engine (with --lanes, default 4)")
    p.add_argument("--threads", type=int, default=1,
                   help="with --engine cpp: the engine's threads per worker (e.g. --workers 1 "
                        "--threads 4 on a Kaggle GPU session)")
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    if a.summary:
        summary(a.out)
        sys.exit()
    if a.engine == "cpp":
        if "estimated" in a.configs.split(","):
            sys.exit("The C++ engine has no estimated ghost model: use --configs agent,exact,learned")
        a.lanes = a.lanes or 4
    os.environ["MCTS_EVAL_FRAMES"] = str(a.frames)   # (read by the worker processes)
    if a.ghost_model:
        os.environ["MCTS_EVAL_GHOST_MODEL"] = os.path.abspath(a.ghost_model)
    done = {(r["config"], r["batch"]) for r in load(a.out)}
    configs = a.configs.split(",")
    # The agent alone first (fast), then the searches interleaved batch by batch
    tasks = [(c, k, a.games, a.seed, a.checkpoint, a.sims, a.horizon, a.batch)
             for c in ([x for x in configs if x == "agent"]) for k in range(0, a.games, 10)]
    tasks += [(c, k, a.games, a.seed, a.checkpoint, a.sims, a.horizon, a.batch)
              for k in range(0, a.games, 10) for c in configs if c != "agent"]
    tasks = [t for t in tasks if (t[0], t[1]) not in done]
    print(f"{len(tasks)} batches of 10 games to play on {a.workers} workers"
          + (f", {a.lanes} batches at once per worker" if a.lanes else ""), flush=True)
    if a.lanes:
        # Groups of a.lanes batches of the same configuration, the configurations interleaved
        groups = {}
        for t in tasks:
            groups.setdefault(t[0], []).append(t[1])
        chunks = []
        for c in configs:
            ks = groups.get(c, [])
            chunks += [(c, ks[i:i + a.lanes]) for i in range(0, len(ks), a.lanes)]
        order = [ch for ch in chunks if ch[0] == "agent"]
        rest = [ch for ch in chunks if ch[0] != "agent"]
        n_rounds = max([sum(1 for ch in rest if ch[0] == c) for c in configs] + [0])
        for i in range(n_rounds):
            order += [ch for c in configs if c != "agent"
                      for ch in [x for x in rest if x[0] == c][i:i + 1]]
        tasks = [(c, ks, a.games, a.seed, a.checkpoint, a.sims, a.horizon, a.batch, a.lanes,
                  a.chunk, a.device, a.engine, a.threads) for c, ks in order]
    t0 = time.time()
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(a.workers) as pool:
        for outs in pool.imap_unordered(play_lanes if a.lanes else play, tasks):
            for recs in (outs if a.lanes else [outs]):
                with open(a.out, "a") as f:
                    for r in recs:
                        f.write(json.dumps(r) + "\n")
                r = recs[0]
                print(f"[{(time.time() - t0) / 60:.0f} min] {r['config']} games {r['batch'] + 1}-"
                      f"{r['batch'] + len(recs)}: won {sum(x['won'] for x in recs)}/{len(recs)}, "
                      f"{r['seconds']:.1f} s per game", flush=True)
    summary(a.out)
