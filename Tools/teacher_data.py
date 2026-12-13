'''
Collect the targets of a search on positions of the agent's own games, to train the agent towards
the search's choices while it keeps learning by PPO (run_episodes(teacher_data=...)).

    collect CHECKPOINT OUTDIR [--games 400 --seed 70001 --fraction 0.25 --sims 100 --frames 2
                               --ghosts learned --ghost-model Trainings/ghost_model_v2.npz
                               --workers 4]
        The agent plays the games of seeds SEED, SEED+1, ... alone (greedy, its own moves are
        played: the positions are those it gets into, as in DAgger). At a fraction of the
        positions where the search would be used (a ghost near, more than one move), the MCTS is
        run and its visit distribution over the agent's actions is kept, with the observation the
        network sees and whether the search's move differs from the agent's. One file per game in
        OUTDIR (resumable: the games already there are not played again).
    merge OUTDIR OUT.npz
        All the games in one file: states (float16), targets, changed, game.

The default teacher is fair: the search with the ghost model learnt from watched games
(ghost_model.py), which chooses the exact search's move about as often as a second exact search.
'''
import sys, os, glob, json, time, random, argparse, multiprocessing
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import numpy as np

_ctx = None


def init(ckpt, frames, sims, horizon, ghosts, model_file):
    global _ctx
    import torch
    import pacman_play as pp
    from pacman_mcts import MCTS
    torch.set_num_threads(1)
    sys.argv = ["pacman_play.py", "-g", "v2", "-a", "a2c", "-f", str(frames)]
    env, agent, _, _ = pp.make_player(pp.parse_args(), ckpt, quiet=True)
    search = MCTS(agent, n_simulations=sims, horizon=horizon, ghost_model=ghosts,
                  ghost_model_file=model_file if ghosts == "learned" else None)
    _ctx = (env, agent, search)


def play(task):
    game, fraction, outdir = task
    import pacman_play as pp
    env, agent, search = _ctx
    rng = random.Random(game)   # (not np.random: the game's own random numbers stay untouched)
    state = pp.new_game(agent, game)
    search.new_game()
    states, targets, changed = [], [], []
    n = 0
    while not env.end and n < 800:
        n += 1
        action_idx, action = agent.select_action(state, stockastic=env.n_ghosts_in_game == 0)
        if (env.ghosts and search.ghost_near(env) and len(search._moves(env)) > 1
                and rng.random() < fraction):
            stats = search.search(env, agent.frame_stacks[0])
            target = np.zeros(len(agent.actions), dtype=np.float32)
            for m, (visits, _, _) in stats.items():
                target[m] = visits
            target /= target.sum()
            best = max(stats, key=lambda m: (stats[m][0], stats[m][1]))
            states.append(state[0].numpy().astype(np.float16))
            targets.append(target)
            changed.append(search._target(env, best) != search._target(env, action_idx))
        env.step(action)
        state = agent.observe(0)
    np.savez_compressed(os.path.join(outdir, f"game_{game}.npz"),
                        states=np.array(states, dtype=np.float16).reshape(len(states), *agent.input_shape),
                        targets=np.array(targets, dtype=np.float32).reshape(len(targets), len(agent.actions)),
                        changed=np.array(changed, dtype=bool), won=not env.dead and env.end)
    return game, len(states), int(np.sum(changed))


def collect(a):
    os.makedirs(a.outdir, exist_ok=True)
    done = {int(os.path.basename(f)[5:-4]) for f in glob.glob(os.path.join(a.outdir, "game_*.npz"))}
    games = [g for g in range(a.seed, a.seed + a.games) if g not in done]
    print(f"{len(games)} games to play ({len(done)} done)", flush=True)
    with open(os.path.join(a.outdir, "settings.json"), "w") as f:
        json.dump({k: v for k, v in vars(a).items() if k != "cmd"}, f)
    ctx = multiprocessing.get_context("spawn")
    t = time.time()
    with ctx.Pool(a.workers, initializer=init,
                  initargs=(a.checkpoint, a.frames, a.sims, a.horizon, a.ghosts, os.path.abspath(a.ghost_model))) as pool:
        for k, (game, n, c) in enumerate(pool.imap_unordered(play, [(g, a.fraction, a.outdir) for g in games])):
            print(f"game {game}: {n} positions, {c} where the search overrides the agent "
                  f"({k + 1}/{len(games)}, {time.time() - t:.0f} s)", flush=True)


def merge(a):
    files = sorted(glob.glob(os.path.join(a.outdir, "game_*.npz")))
    parts = [np.load(f) for f in files]
    parts = [(f, p) for f, p in zip(files, parts) if len(p["targets"])]
    out = {k: np.concatenate([p[k] for _, p in parts]) for k in ("states", "targets", "changed")}
    out["game"] = np.concatenate([np.full(len(p["targets"]), int(os.path.basename(f)[5:-4])) for f, p in parts])
    np.savez_compressed(a.out, **out)
    print(f"{len(out['targets'])} positions from {len(files)} games "
          f"({out['changed'].sum()} where the search overrides the agent) saved to {a.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("checkpoint")
    c.add_argument("outdir")
    c.add_argument("--games", type=int, default=400)
    c.add_argument("--seed", type=int, default=70001)
    c.add_argument("--fraction", type=float, default=0.25, help="share of the search positions labelled")
    c.add_argument("--sims", type=int, default=100)
    c.add_argument("--horizon", type=int, default=10)
    c.add_argument("--frames", type=int, default=2)
    c.add_argument("--ghosts", choices=["exact", "estimated", "learned"], default="learned")
    c.add_argument("--ghost-model", default=os.path.join(REPO, "Trainings/ghost_model_v2.npz"))
    c.add_argument("--workers", type=int, default=os.cpu_count())
    m = sub.add_parser("merge")
    m.add_argument("outdir")
    m.add_argument("out")
    a = p.parse_args()
    {"collect": collect, "merge": merge}[a.cmd](a)
