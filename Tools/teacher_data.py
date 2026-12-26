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
        With --engine cpp, the games are played by the C++ engine (cpp/), many at once (--lanes,
        --threads; the network on --device): the same positions and targets as the Python code
        when one game is played at a time (checked on 3 games, 484 positions, bit for bit), about
        40 times faster on a GPU. --max-hours stops cleanly: no game is started after it, and the
        games in progress are saved as far as they went ("finished": False in their file).
        Only --fraction 1 (every search position labelled). --flags fp: the search of
        pacman_play.py --realtime (f, the visits counted once; p, a move not yet tried worth its
        parent); --sparse: the fast evaluation of the network on the CPU (use --lanes = --threads).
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


def collect_cpp(a, games):
    '''The games played by the C++ engine (see the module description).'''
    import torch
    import pacman_play as pp
    from cpp.play import CppPlayer
    if a.fraction != 1:
        sys.exit("--engine cpp labels every search position: use --fraction 1")
    torch.set_num_threads(1)
    sys.argv = ["pacman_play.py", "-g", "v2", "-a", "a2c", "-f", str(a.frames)]
    env, agent, _, _ = pp.make_player(pp.parse_args(), a.checkpoint, quiet=True)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    player = CppPlayer(agent, ghost_model=a.ghosts,
                       ghost_model_file=os.path.abspath(a.ghost_model) if a.ghosts == "learned" else None,
                       sims=a.sims, horizon=a.horizon, lanes=a.lanes, threads=a.threads,
                       device=device, label=True, count_once="f" in a.flags,
                       untried="parent" if "p" in a.flags else "zero", sparse=a.sparse, max_seconds=a.max_hours * 3600,
                       progress_seconds=600)
    print(f"C++ engine: {a.lanes} games at once in {a.threads} threads, network on {device}, "
          f"stop after {a.max_hours} h", flush=True)
    t = time.time()
    recs = player.play([[g] for g in games], 0)
    n = c = 0
    for r in recs:
        np.savez_compressed(os.path.join(a.outdir, f"game_{r['seed']}.npz"),
                            states=r["states"].astype(np.float16).reshape(len(r["targets"]), *agent.input_shape),
                            targets=r["targets"].astype(np.float32), changed=r["label_changed"].astype(bool),
                            won=r["won"], finished=r["finished"])
        n += len(r["targets"])
        c += int(r["label_changed"].sum())
    print(f"{len(recs)} games ({sum(r['finished'] for r in recs)} finished), {n} positions, {c} where "
          f"the search overrides the agent, in {(time.time() - t) / 3600:.2f} h", flush=True)


def collect(a):
    os.makedirs(a.outdir, exist_ok=True)
    done = {int(os.path.basename(f)[5:-4]) for f in glob.glob(os.path.join(a.outdir, "game_*.npz"))}
    games = [g for g in range(a.seed, a.seed + a.games) if g not in done]
    print(f"{len(games)} games to play ({len(done)} done)", flush=True)
    with open(os.path.join(a.outdir, "settings.json"), "w") as f:
        json.dump({k: v for k, v in vars(a).items() if k != "cmd"}, f)
    if a.engine == "cpp":
        return collect_cpp(a, games)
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
    c.add_argument("--engine", choices=["python", "cpp"], default="python")
    c.add_argument("--lanes", type=int, default=128, help="cpp: games at once")
    c.add_argument("--threads", type=int, default=2, help="cpp: CPU threads")
    c.add_argument("--device", default="auto", help="cpp: the network's device")
    c.add_argument("--flags", default="", help="cpp: letters f and p (see above)")
    c.add_argument("--sparse", action="store_true", help="cpp: the fast network, on the CPU")
    c.add_argument("--max-hours", type=float, default=0, help="cpp: stop after this time (0: never)")
    m = sub.add_parser("merge")
    m.add_argument("outdir")
    m.add_argument("out")
    a = p.parse_args()
    {"collect": collect, "merge": merge}[a.cmd](a)
