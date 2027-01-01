'''
Learn a model of the ghosts from watched games (see ghost_model.py).

    record CHECKPOINT OUT.npz [--games N --seed S --workers W --frames F]
        The agent plays N games (seeds S, S+1, ...); every observed ghost move is recorded.
    fit DATA.npz MODEL.npz [--components K --epochs E --valid 0.2]
        Fit the model on the first games, report on the last ones (held out): the mean
        log-likelihood of the observed moves per ghost, against a uniform choice.
    show MODEL.npz
        The mixture weights and the coefficients of each context.
    routes CHECKPOINT MODEL.npz OUT.npz [--games N --seed S --workers W --frames F --valid 0.2
            --data routes.pkl]
        Learn the routes of the chasing ghosts (see ghost_model.py): the agent plays N games, every
        ghost move is recorded (kept in --data, which a second run reuses); for each ghost, the
        table keyed by Pacman's cell before his move, or after it, or none, and its pseudo-count,
        are chosen by the log-likelihood of the held-out games; the tables are then counted on all
        the games and saved with the model of MODEL.npz in OUT.npz.

e.g. (from the repository's root):
    python3 Tools/ghost_model_train.py record Trainings/A2C/PPO_v2/pacman_a2c_100M.pth ghosts.npz --games 1000
    python3 Tools/ghost_model_train.py fit ghosts.npz Trainings/ghost_model_v2.npz
(--game v3: the games of v3, for Trainings/ghost_model_game_v3.npz.)
The model is then used by the search: pacman_play.py --mcts 100 --mcts-ghosts learned
--ghost-model Trainings/ghost_model_v2.npz, or Tools/mcts_eval.py --configs agent,learned
--ghost-model ....
'''
import sys, os, argparse, multiprocessing
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import numpy as np
import ghost_model as gm

_ctx = None
_game = "v2"                                                # (--game)


def init(ckpt, frames, game):
    global _ctx, _game
    _game = game
    import torch, contextlib, io
    import pacman_play as pp
    torch.set_num_threads(1)
    sys.argv = ["pacman_play.py", "-g", _game, "-a", "a2c", "-f", str(frames)]
    args = pp.parse_args()
    env, agent, _, _ = pp.make_player(args, ckpt, quiet=True)
    _ctx = (env, agent)


def play(game):
    env, agent = _ctx
    return game, gm.record_game(env, agent, game)


def record(a):
    ctx = multiprocessing.get_context("spawn")
    records, games = [], []
    with ctx.Pool(a.workers, initializer=init, initargs=(a.checkpoint, a.frames, _game)) as pool:
        for k, (game, recs) in enumerate(pool.imap(play, range(a.seed, a.seed + a.games))):
            records += recs
            games += [game] * len(recs)
            if (k + 1) % 50 == 0:
                print(f"{k + 1} games, {len(records)} ghost moves", flush=True)
    X, mask, y, ctx_ = gm.to_arrays(records)
    import pacman_training
    n_ghosts = pacman_training.GAMES[_game].n_ghosts
    np.savez_compressed(a.out, X=X, mask=mask, y=y, ctx=ctx_, game=np.array(games),
                        n_contexts=4 * n_ghosts, features=np.array(gm.FEATURES))
    print(f"{len(records)} ghost moves from {a.games} games saved to {a.out}")


def report(model, X, mask, y, ctx, n_ghosts):
    '''Mean log-likelihood of the observed moves, per ghost and with/without power.'''
    import torch
    ll = gm.log_likelihoods(torch.as_tensor(model.W, dtype=torch.float32),
                            torch.as_tensor(model.A, dtype=torch.float32),
                            *(torch.as_tensor(v) for v in (X, mask, y, ctx))).numpy()
    unif = -np.log(mask.sum(axis=1))
    print(f"{'':22s} {'moves':>8s} {'model':>8s} {'uniform':>8s}")
    for gid in range(n_ghosts):
        for power, name in ((False, "no power"), (True, "power")):
            sel = (ctx // 4 == gid) & (((ctx % 4) >= 2) == power)
            if sel.sum():
                print(f"ghost {gid}, {name:12s} {sel.sum():8d} {ll[sel].mean():8.3f} {unif[sel].mean():8.3f}")
    print(f"{'all':22s} {len(ll):8d} {ll.mean():8.3f} {unif.mean():8.3f}")


def fit(a):
    d = np.load(a.data)
    if tuple(d["features"]) != gm.FEATURES:
        sys.exit(f"{a.data} was recorded with other features: record it again")
    games = np.unique(d["game"])
    cut = games[int(len(games) * (1 - a.valid))] if a.valid > 0 else games[-1] + 1
    train, valid = d["game"] < cut, d["game"] >= cut
    arrays = [d[k] for k in ("X", "mask", "y", "ctx")]
    n_contexts = int(d["n_contexts"])
    print(f"{train.sum()} moves for fitting, {valid.sum()} held out")
    model = gm.fit(*(v[train] for v in arrays), n_contexts=n_contexts, K=a.components,
                   epochs=a.epochs, seed=a.seed)
    model.save(a.model)
    print(f"Model saved to {a.model}")
    if valid.sum():
        print("Held-out games:")
        report(model, *(v[valid] for v in arrays), n_contexts // 4)


def show(a):
    model = gm.GhostModel.load(a.model)
    np.set_printoptions(precision=2, suppress=True, linewidth=150)
    print("features:", ", ".join(gm.FEATURES))
    for c in range(model.W.shape[0]):
        pi = np.exp(model.A[c] - model.A[c].max())
        pi /= pi.sum()
        print(f"ghost {c // 4}, power before {bool(c & 2)}, after {bool(c & 1)}: mixture {pi}")
        for k in range(model.W.shape[1]):
            print(f"    {model.W[c, k]}")


def play_moves(game):
    env, agent = _ctx
    return game, gm.record_moves(env, agent, game)


def route_tables(records, mode, ghost_id, dist):
    '''{(cell, Pacman's cell): {next cell: count}} of the ghost's moves among the shortening ones.'''
    table = {}
    for g, pos, heading, sit, moved in records:
        if g != ghost_id or sit[2] or sit[3]:
            continue
        target = sit[0] if mode == 1 else sit[1]
        d0 = dist[pos][target]
        if dist[moved][target] >= d0 or moved == pos:
            continue
        counts = table.setdefault((pos, target), {})
        counts[moved] = counts.get(moved, 0) + 1
    return table


def routes(a):
    import pickle, math
    from pacman_training import GAMES
    from pacman_env import PacmanEnvironment
    if a.data and os.path.exists(a.data):
        games = pickle.load(open(a.data, "rb"))
        print(f"{sum(len(r) for r in games.values())} ghost moves of {len(games)} games read from {a.data}")
    else:
        ctx = multiprocessing.get_context("spawn")
        games = {}
        with ctx.Pool(a.workers, initializer=init, initargs=(a.checkpoint, a.frames, _game)) as pool:
            for k, (game, recs) in enumerate(pool.imap(play_moves, range(a.seed, a.seed + a.games))):
                games[game] = recs
                if (k + 1) % 100 == 0:
                    print(f"{k + 1} games, {sum(len(r) for r in games.values())} ghost moves", flush=True)
        if a.data:
            pickle.dump(games, open(a.data, "wb"))
    order = sorted(games)
    cut = int(len(order) * (1 - a.valid))
    train = [r for g in order[:cut] for r in games[g]]
    valid = [r for g in order[cut:] for r in games[g]]
    env = PacmanEnvironment(GAMES[_game])
    dist = gm.distances(env)
    base = gm.GhostModel.load(a.model)
    n_ghosts = GAMES[_game].n_ghosts
    print(f"{len(train)} moves for counting, {len(valid)} held out")

    def gain(model, ghost_id):
        '''Held-out log-likelihood of the ghost's moves, with the model's routes minus without.'''
        total, n = 0., 0
        for g, pos, heading, sit, moved in valid:
            if g != ghost_id:
                continue
            n += 1
            if sit[2] or sit[3]:
                continue
            cells, X = gm.features(env, pos, heading, sit)
            p0 = base.probs(X, gm.context(g, sit))
            p1 = model.adjust(env, g, pos, sit, cells, p0)
            k = cells.index(moved) if moved in cells else None
            if k is not None and p1[k] != p0[k]:
                total += math.log(p1[k]) - math.log(p0[k])
        return total, n

    chosen = {}
    for ghost_id in range(n_ghosts):
        best = (0., 0, 0.)
        for mode in (1, 2):
            table = route_tables(train, mode, ghost_id, dist)
            for beta in (0.25, 0.5, 1., 2., 4., 8.):
                model = gm.GhostModel(base.W, base.A, {ghost_id: (mode, beta, table)})
                g, n = gain(model, ghost_id)
                print(f"ghost {ghost_id}, Pacman's cell {'before' if mode == 1 else 'after'} his move, "
                      f"beta {beta:4}: {len(table)} keys, held-out log-likelihood {g:+.1f} "
                      f"({g / max(n, 1):+.4f} per move of the ghost)", flush=True)
                if g > best[0]:
                    best = (g, mode, beta)
        if best[1]:
            chosen[ghost_id] = best[1:]
            print(f"ghost {ghost_id}: routes keyed by Pacman's cell "
                  f"{'before' if best[1] == 1 else 'after'} his move, beta {best[2]}")
        else:
            print(f"ghost {ghost_id}: no routes (they do not help on the held-out games)")
    everything = train + valid
    model = gm.GhostModel(base.W, base.A,
                          {g: (mode, beta, route_tables(everything, mode, g, dist))
                           for g, (mode, beta) in chosen.items()})
    model.save(a.out)
    print(f"Model with routes for ghosts {sorted(chosen)} saved to {a.out} "
          f"({sum(len(t) for _, _, t in model.routes.values())} keys)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("checkpoint")
    r.add_argument("out")
    r.add_argument("--games", type=int, default=1000)
    r.add_argument("--seed", type=int, default=50001, help="seed of the first game")
    r.add_argument("--workers", type=int, default=os.cpu_count())
    r.add_argument("--frames", type=int, default=2)
    f = sub.add_parser("fit")
    f.add_argument("data")
    f.add_argument("model")
    f.add_argument("--components", type=int, default=3)
    f.add_argument("--epochs", type=int, default=60)
    f.add_argument("--valid", type=float, default=0.2, help="fraction of the games held out")
    f.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("show")
    s.add_argument("model")
    t = sub.add_parser("routes")
    t.add_argument("checkpoint")
    t.add_argument("model")
    t.add_argument("out")
    t.add_argument("--games", type=int, default=2000)
    t.add_argument("--seed", type=int, default=50001, help="seed of the first game")
    t.add_argument("--workers", type=int, default=os.cpu_count())
    t.add_argument("--frames", type=int, default=2)
    t.add_argument("--valid", type=float, default=0.2, help="fraction of the games held out")
    t.add_argument("--data", default=None, help="file of the recorded moves (pickle), reused if present")
    for x in (r, t):
        x.add_argument("--game", default="v2")
    a = p.parse_args()
    _game = getattr(a, "game", "v2")
    {"record": record, "fit": fit, "show": show, "routes": routes}[a.cmd](a)
