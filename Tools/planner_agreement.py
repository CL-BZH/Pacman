'''
Judge a ghost model by what the planner does with it: on dangerous positions of real games, does
the search with the model choose the same move as the search with the true rules?

The agent plays games alone (as in Tools/mcts_eval.py: greedy, the same seeds give the same games).
In each game, a few of the positions where the search would be used (a ghost within its radius,
more than one move) are drawn at random, and on each the MCTS is run
    - with the true rules (exact), with the random numbers of seed s,
    - where the exact search overrides the agent, with the true rules again, with seed s' (how
      often two exact searches agree: the ceiling, since a search with 100 simulations does not
      always choose the same move); --add-models --independent runs it on the other positions
      too, and each model with the random numbers of seed s' (key "<model>@2"),
    - with each learned model given (ghost_model.py), with seed s (common random numbers: the
      simulations differ only by the ghosts' model).
Moves are compared by the cell they lead to. Results: one JSON line per position (resumable by
game); --summary prints the agreements, overall and where the exact search overrides the agent
(the decisions that change games). --add-models runs only new models on the positions of an
existing file (the games are replayed: same seeds, same positions), so that variants of a model
can be compared on the same positions. --noise-sims S runs the exact search twice and the models
with S simulations, on the positions where the first exact search overrides the agent and on a
fraction of the others (keys "exact/S", "exact2/S", "<model>/S"): is a longer search less random?
--reference S runs a long exact search (S simulations) on the positions where the searches
recorded do not all choose the same cell, and keeps the mean return of each move (key "ref"):
--summary then gives the regret of each search's choice, the value lost against the best move of
the long search, which counts a close call as the small loss it is.

Usage (from the repository's root):
    python3 Tools/planner_agreement.py CHECKPOINT --games 100 --per-game 5 --models A.npz B.npz \
        --workers 2 --out agreement.jsonl
    python3 Tools/planner_agreement.py CHECKPOINT --add-models C.npz --out agreement.jsonl
    python3 Tools/planner_agreement.py --summary --out agreement.jsonl
'''
import sys, os, json, time, random, argparse, multiprocessing
from collections import deque
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import numpy as np

_ctx = None


def init(ckpt, frames, models, sims, horizon):
    global _ctx
    import torch
    import pacman_play as pp
    from pacman_mcts import MCTS
    torch.set_num_threads(1)
    sys.argv = ["pacman_play.py", "-g", "v2", "-a", "a2c", "-f", str(frames)]
    args = pp.parse_args()
    env, agent, _, _ = pp.make_player(args, ckpt, quiet=True)
    searches = {"exact": MCTS(agent, n_simulations=sims, horizon=horizon)}
    for m in models:
        searches[m] = MCTS(agent, n_simulations=sims, horizon=horizon, ghost_model="learned",
                           ghost_model_file=m)
    _ctx = (env, agent, searches)


def chosen(search, env, frames, seed):
    '''The cell the search's move leads to, and the visits of the moves, with random numbers 'seed'.'''
    np.random.seed(seed)
    stats = search.search(env, frames)
    best = max(stats, key=lambda m: (stats[m][0], stats[m][1]))
    return cell(search._target(env, best)), {cell(search._target(env, m)): int(v[0]) for m, v in stats.items()}


def cell(c):
    return f"{int(c[0])},{int(c[1])}"


def positions(game):
    '''The agent plays game 'game' alone; the positions where the search would be used.'''
    env, agent, searches = _ctx
    exact = searches["exact"]
    import pacman_play as pp
    state = pp.new_game(agent, game)
    candidates, n = [], 0
    while not env.end and n < 800:
        n += 1
        action_idx, action = agent.select_action(state, stockastic=env.n_ghosts_in_game == 0)
        if env.ghosts and exact.ghost_near(env) and len(exact._moves(env)) > 1:
            candidates.append((n, env.clone(), deque(agent.frame_stacks[0], maxlen=agent.frame_stacks[0].maxlen),
                               action_idx))
        env.step(action)
        state = agent.observe(0)
    return candidates


def add(task):
    '''
    Run the searches not yet in the records of one game: the models given, and with independent
    also the exact search where it is missing and each model with the random numbers of the
    second exact search (key "<model>@2").
    '''
    game, recs, independent = task
    env, agent, searches = _ctx
    cands = {n: (pos, frames) for n, pos, frames, _ in positions(game)}
    for r in recs:
        pos, frames = cands[r["move"]]
        seed = game * 1000 + r["move"]
        if independent and "exact2" not in r:
            r["exact2"] = chosen(searches["exact"], pos, frames, seed + 500)[0]
        for name, s in searches.items():
            key = os.path.basename(name)
            if name == "exact":
                continue
            if key not in r:
                r[key] = chosen(s, pos, frames, seed)[0]
            if independent and key + "@2" not in r:
                r[key + "@2"] = chosen(s, pos, frames, seed + 500)[0]
    return game, recs


def noise(task):
    '''
    With another number of simulations S: the exact search twice (keys "exact/S", "exact2/S") and
    each model with the random numbers of the second (key "<model>/S"), on the positions given.
    '''
    game, recs, sims = task
    env, agent, searches = _ctx
    cands = {n: (pos, frames) for n, pos, frames, _ in positions(game)}
    for r in recs:
        pos, frames = cands[r["move"]]
        seed = game * 1000 + r["move"]
        for name, s in searches.items():
            key = os.path.basename(name)
            if name == "exact":
                if f"exact/{sims}" not in r:
                    r[f"exact/{sims}"] = chosen(s, pos, frames, seed)[0]
                if f"exact2/{sims}" not in r:
                    r[f"exact2/{sims}"] = chosen(s, pos, frames, seed + 500)[0]
            elif f"{key}/{sims}" not in r:
                r[f"{key}/{sims}"] = chosen(s, pos, frames, seed + 500)[0]
    return game, recs


def reference(task):
    '''A long exact search on the positions given: mean return and visits of each cell (key "ref").'''
    game, recs, sims = task
    env, agent, searches = _ctx
    exact = searches["exact"]
    cands = {n: (pos, frames) for n, pos, frames, _ in positions(game)}
    for r in recs:
        if "ref" in r:
            continue
        pos, frames = cands[r["move"]]
        np.random.seed(game * 1000 + r["move"] + 900)
        stats = exact.search(pos, frames)
        ref = {}
        for m, (n, q, _) in stats.items():
            c = cell(exact._target(pos, m))
            if n > 0 and (c not in ref or q > ref[c][0]):
                ref[c] = (float(q), int(n))
        r["ref"], r["ref_sims"] = ref, sims
    return game, recs


def choice_keys(r):
    return [k for k in r if k in ("agent", "exact", "exact2") or k.endswith(".npz") or "@2" in k
            or (("/" in k) and not k.startswith("visits"))]


def play(task):
    game, per_game = task
    env, agent, searches = _ctx
    exact = searches["exact"]
    rng = random.Random(game)   # (not np.random: the game's own random numbers stay untouched)
    candidates = positions(game)
    records = []
    for n, pos, frames, action_idx in rng.sample(candidates, min(per_game, len(candidates))):
        seed = game * 1000 + n
        rec = {"game": game, "move": n, "agent": cell(exact._target(pos, action_idx))}
        rec["exact"], rec["visits_exact"] = chosen(exact, pos, frames, seed)
        if rec["exact"] != rec["agent"]:
            rec["exact2"] = chosen(exact, pos, frames, seed + 500)[0]
        for name, s in searches.items():
            if name != "exact":
                rec[os.path.basename(name)] = chosen(s, pos, frames, seed)[0]
        records.append(rec)
    return game, records


def regrets(recs):
    '''Regret of each search's choice against the long exact search (positions with "ref").'''
    from scipy.stats import wilcoxon
    sel = [r for r in recs if "ref" in r]
    if not sel:
        return
    keys = sorted({k for r in sel for k in choice_keys(r)})
    print(f"Regret against a long exact search ({sel[0]['ref_sims']} simulations), on the {len(sel)} "
          f"positions where the searches do not all agree (0 elsewhere for all of them), mean return "
          "lost by the choice (game reward units):")
    loss = {}
    for k in keys:
        v = []
        for r in sel:
            if k in r:
                best = max(q for q, _ in r["ref"].values())
                v.append(best - r["ref"][r[k]][0] if r[k] in r["ref"] else np.nan)
        loss[k] = v
        v = np.array(v, dtype=float)
        print(f"  {k:28s} positions {np.isfinite(v).sum():4d}   mean regret {np.nanmean(v):7.3f}   "
              f"same cell as the long search {np.mean(v[np.isfinite(v)] == 0) * 100:5.1f}%")
    pairs = (("exact2", "ghost_model_v2.npz@2"), ("exact", "agent"), ("exact", "exact/400"),
             ("exact2/400", "ghost_model_v2.npz/400"))
    for a, b in pairs:
        if a in loss and b in loss:
            both = [(r, r.get(a), r.get(b)) for r in sel if a in r and b in r and r[a] in r["ref"] and r[b] in r["ref"]]
            da = np.array([max(q for q, _ in r["ref"].values()) - r["ref"][x][0] for r, x, _ in both])
            db = np.array([max(q for q, _ in r["ref"].values()) - r["ref"][y][0] for r, _, y in both])
            diff = db - da
            nz = diff[diff != 0]
            p = wilcoxon(nz).pvalue if len(nz) > 5 else float("nan")
            print(f"  {b} minus {a}: mean {diff.mean():+.3f} over {len(both)} positions "
                  f"({len(nz)} with different values, Wilcoxon p = {p:.3f})")
    print()


def summary(out):
    from scipy.stats import binomtest
    recs = [json.loads(l) for l in open(out)]
    regrets(recs)
    for S in sorted({k.split("/")[1] for r in recs for k in r if k.startswith("exact/")}, key=int):
        sel = [r for r in recs if f"exact/{S}" in r]
        keys = sorted({k for r in sel for k in r if k.endswith(f"/{S}") and k != f"exact/{S}"})
        print(f"With {S} simulations, {len(sel)} positions (counts, not reweighted to all positions): "
              "same move as the exact search")
        for title, ss in (("all", sel),
                          ("it overrides the agent", [r for r in sel if r[f"exact/{S}"] != r["agent"]]),
                          ("it keeps the agent's move", [r for r in sel if r[f"exact/{S}"] == r["agent"]])):
            line = "  ".join(f"{k} {sum(r[k] == r[f'exact/{S}'] for r in ss)}/{len(ss)}" for k in keys)
            print(f"  {title:26s} {line}")
        print()
    models = sorted({k for r in recs for k in r if k.endswith(".npz") or k.endswith(".npz@2")})
    print(f"{len(recs)} positions from {len({r['game'] for r in recs})} games")

    def rate(sel, key):
        sel = [r for r in sel if key in r]
        k = sum(r[key] == r["exact"] for r in sel)
        ci = binomtest(k, len(sel)).proportion_ci(0.95) if sel else None
        return f"{k:4d}/{len(sel):<4d} {100 * k / max(1, len(sel)):5.1f}%" + \
            (f"  [{100 * ci.low:4.1f}, {100 * ci.high:4.1f}]" if ci else "")
    groups = (("all positions", recs),
              ("exact search overrides the agent", [r for r in recs if r["exact"] != r["agent"]]),
              ("exact search keeps the agent's move", [r for r in recs if r["exact"] == r["agent"]]))
    for title, sel in groups:
        print(f"\n{title} ({len(sel)}): same move as the exact search (@2: the random numbers of the second)")
        if any("exact2" in r for r in sel):
            print(f"  {'exact, other random numbers':32s} {rate(sel, 'exact2')}")
        print(f"  {'agent alone':32s} {rate(sel, 'agent')}")
        for m in models:
            print(f"  {m:32s} {rate(sel, m)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", nargs="?")
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--seed", type=int, default=60001, help="seed of the first game")
    p.add_argument("--per-game", type=int, default=5, help="positions drawn per game")
    p.add_argument("--models", nargs="*", default=["Trainings/ghost_model_v2.npz"])
    p.add_argument("--sims", type=int, default=100)
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--frames", type=int, default=2)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--out", default="agreement.jsonl")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--add-models", nargs="+", default=None,
                   help="run only these models on the positions already in --out")
    p.add_argument("--noise-sims", type=int, default=None,
                   help="with --add-models: run the exact search twice and the models with this number of "
                        "simulations, on the positions where the first exact search overrides the agent "
                        "and on a fraction --keep-fraction of the others")
    p.add_argument("--keep-fraction", type=float, default=0.25)
    p.add_argument("--reference", type=int, default=None,
                   help="run a long exact search with this number of simulations where the recorded "
                        "searches disagree (for the regrets)")
    p.add_argument("--independent", action="store_true",
                   help="with --add-models: also the second exact search everywhere, and the models "
                        "with its random numbers (an agreement not helped by common random numbers)")
    a = p.parse_args()
    if a.summary:
        summary(a.out)
        sys.exit()
    ctx = multiprocessing.get_context("spawn")
    if a.reference:
        by_game = {}
        for l in open(a.out):
            r = json.loads(l)
            by_game.setdefault(r["game"], []).append(r)
        pick = lambda r: "ref" not in r and len({r[k] for k in choice_keys(r)}) > 1
        todo = [(g, [r for r in rs if pick(r)], a.reference) for g, rs in by_game.items()]
        todo = [t for t in todo if t[1]]
        print(f"{sum(len(t[1]) for t in todo)} positions in {len(todo)} games", flush=True)
        t = time.time()
        with ctx.Pool(a.workers, initializer=init, initargs=(a.checkpoint, a.frames, [], a.reference, a.horizon)) as pool:
            for game, recs in pool.imap_unordered(reference, todo):
                done_recs = {r["move"]: r for r in recs}
                by_game[game] = [done_recs.get(r["move"], r) for r in by_game[game]]
                with open(a.out + ".tmp", "w") as f:
                    for rs in by_game.values():
                        for r in rs:
                            f.write(json.dumps(r) + "\n")
                os.replace(a.out + ".tmp", a.out)
                print(f"game {game} ({time.time() - t:.0f} s)", flush=True)
        sys.exit()
    if a.add_models:
        by_game = {}
        for l in open(a.out):
            r = json.loads(l)
            by_game.setdefault(r["game"], []).append(r)
        models = [os.path.abspath(m) for m in a.add_models]
        names = [os.path.basename(m) for m in models]
        if a.noise_sims:
            S = a.noise_sims
            keys = [f"exact/{S}", f"exact2/{S}"] + [f"{n}/{S}" for n in names]
            pick = lambda r: r["exact"] != r["agent"] or random.Random(r["game"] * 1000 + r["move"]).random() < a.keep_fraction
            todo = [(g, [r for r in rs if pick(r)], S) for g, rs in by_game.items()]
            todo = [t for t in todo if t[1] and any(k not in r for r in t[1] for k in keys)]
            worker = noise
        else:
            keys = names + ([n + "@2" for n in names] + ["exact2"] if a.independent else [])
            todo = [(g, rs, a.independent) for g, rs in by_game.items() if any(k not in r for r in rs for k in keys)]
            worker = add
        print(f"{len(todo)} games to replay", flush=True)
        t = time.time()
        sims = a.noise_sims or a.sims
        with ctx.Pool(a.workers, initializer=init, initargs=(a.checkpoint, a.frames, models, sims, a.horizon)) as pool:
            for k, (game, recs) in enumerate(pool.imap_unordered(worker, todo)):
                done_recs = {r["move"]: r for r in recs}
                by_game[game] = [done_recs.get(r["move"], r) for r in by_game[game]]
                with open(a.out + ".tmp", "w") as f:   # rewritten after each game (resumable)
                    for rs in by_game.values():
                        for r in rs:
                            f.write(json.dumps(r) + "\n")
                os.replace(a.out + ".tmp", a.out)
                print(f"game {game} ({time.time() - t:.0f} s)", flush=True)
        sys.exit()
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["game"] for l in open(a.out)}
    games = [g for g in range(a.seed, a.seed + a.games) if g not in done]
    models = [os.path.abspath(m) for m in a.models]
    print(f"{len(games)} games to play ({len(done)} done)", flush=True)
    t = time.time()
    with ctx.Pool(a.workers, initializer=init, initargs=(a.checkpoint, a.frames, models, a.sims, a.horizon)) as pool, \
            open(a.out, "a") as f:
        for k, (game, records) in enumerate(pool.imap_unordered(play, [(g, a.per_game) for g in games])):
            for r in records:
                f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"game {game}: {len(records)} positions ({time.time() - t:.0f} s)", flush=True)
