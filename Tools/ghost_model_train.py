'''
Learn a model of the ghosts from watched games (see ghost_model.py).

    record CHECKPOINT OUT.npz [--games N --seed S --workers W --frames F]
        The agent plays N games (seeds S, S+1, ...); every observed ghost move is recorded.
    fit DATA.npz MODEL.npz [--components K --epochs E --valid 0.2]
        Fit the model on the first games, report on the last ones (held out): the mean
        log-likelihood of the observed moves per ghost, against a uniform choice.
    show MODEL.npz
        The mixture weights and the coefficients of each context.

e.g. (from the repository's root):
    python3 Tools/ghost_model_train.py record Trainings/A2C/PPO_v2/pacman_a2c_100M.pth ghosts.npz --games 1000
    python3 Tools/ghost_model_train.py fit ghosts.npz Trainings/ghost_model_v2.npz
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


def init(ckpt, frames):
    global _ctx
    import torch, contextlib, io
    import pacman_play as pp
    torch.set_num_threads(1)
    sys.argv = ["pacman_play.py", "-g", "v2", "-a", "a2c", "-f", str(frames)]
    args = pp.parse_args()
    env, agent, _, _ = pp.make_player(args, ckpt, quiet=True)
    _ctx = (env, agent)


def play(game):
    env, agent = _ctx
    np.random.seed(game)
    return game, gm.record_game(env, agent)


def record(a):
    ctx = multiprocessing.get_context("spawn")
    records, games = [], []
    with ctx.Pool(a.workers, initializer=init, initargs=(a.checkpoint, a.frames)) as pool:
        for k, (game, recs) in enumerate(pool.imap(play, range(a.seed, a.seed + a.games))):
            records += recs
            games += [game] * len(recs)
            if (k + 1) % 50 == 0:
                print(f"{k + 1} games, {len(records)} ghost moves", flush=True)
    X, mask, y, ctx_ = gm.to_arrays(records)
    import pacman_training
    n_ghosts = pacman_training.GAMES["v2"].n_ghosts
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
    a = p.parse_args()
    {"record": record, "fit": fit, "show": show}[a.cmd](a)
