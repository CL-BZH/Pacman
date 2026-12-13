'''
Were the agent's lost games already lost? From positions shortly before the agent was caught, play
on with players of increasing strength and count how often Pacman escapes.

    python3 Tools/ceiling.py CHECKPOINT --positions 30 --before 8 --survive 25 \
        --players agent search:100:10 search:400:30 --playouts 4 --workers 2 --out ceiling.jsonl
    python3 Tools/ceiling.py --summary --out ceiling.jsonl

Positions: the agent plays games alone (seeds from --seed, pacman_play.new_game); in each game it
loses, the position --before moves before it is caught is kept (games lost earlier than that are
skipped), until --positions positions. From each position, each player plays on --playouts times
(different random numbers for the ghosts) and Pacman is "saved" if he survives --survive more moves
(or wins). Players: "agent" (the network alone) and "search:SIMS:HORIZON" (the agent with the MCTS
using the ghosts' true rules, SIMS simulations, HORIZON moves of the agent after a new node, used
as in pacman_play.py when a ghost is near). If even the strongest player rarely saves the positions,
they were already lost; if a stronger search saves many more, a stronger search would win more
games. One JSON line per (position, player, playout); resumable.
'''
import sys, os, json, time, argparse, multiprocessing
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import numpy as np

_ctx = None


def init(ckpt, frames):
    global _ctx
    import torch
    import pacman_play as pp
    torch.set_num_threads(1)
    sys.argv = ["pacman_play.py", "-g", "v2", "-a", "a2c", "-f", str(frames)]
    env, agent, _, _ = pp.make_player(pp.parse_args(), ckpt, quiet=True)
    _ctx = (env, agent, {})


def agent_game(seed, max_moves=800):
    '''The agent alone plays game 'seed': (lost, number of moves).'''
    import pacman_play as pp
    env, agent, _ = _ctx
    state = pp.new_game(agent, seed)
    n = 0
    while not env.end and n < max_moves:
        n += 1
        _, action = agent.select_action(state, stockastic=env.n_ghosts_in_game == 0)
        env.step(action)
        state = agent.observe(0)
    return env.dead, n


def find(task):
    seed, before = task
    lost, n = agent_game(seed)
    return seed, (n - before if lost and n > before + 5 else None)


def searcher(player):
    env, agent, cache = _ctx
    if player not in cache:
        from pacman_mcts import MCTS
        _, sims, horizon = player.split(":")
        cache[player] = MCTS(agent, n_simulations=int(sims), horizon=int(horizon))
    return cache[player]


def playout(task):
    '''Replay game 'seed' with the agent up to move 'start', then let 'player' play on.'''
    seed, start, player, r, survive = task
    import pacman_play as pp
    env, agent, _ = _ctx
    state = pp.new_game(agent, seed)
    for _ in range(start):
        _, action = agent.select_action(state, stockastic=env.n_ghosts_in_game == 0)
        env.step(action)
        state = agent.observe(0)
    search = searcher(player) if player != "agent" else None
    if search is not None:
        search.new_game()
    np.random.seed(1_000_000 + 1000 * (seed % 1000) + r)   # the ghosts' random numbers of playout r
    t, n = time.time(), 0
    while not env.end and n < survive:
        n += 1
        if env.n_ghosts_in_game > 0:
            action_idx, action = agent.select_action(state, stockastic=False)
            if search is not None:
                action = agent.actions[search.select_action(env, agent.frame_stacks[0], action_idx)]
        else:
            _, action = agent.select_action(state, stockastic=True)
        env.step(action)
        state = agent.observe(0)
    return {"seed": seed, "start": start, "player": player, "playout": r,
            "saved": not env.dead, "moves": n, "seconds": time.time() - t}


def summary(out):
    recs = [json.loads(l) for l in open(out)]
    players = sorted({r["player"] for r in recs}, key=lambda p: (p != "agent", p))
    positions = sorted({(r["seed"], r["start"]) for r in recs})
    print(f"{len(positions)} positions")
    for p in players:
        rs = [r for r in recs if r["player"] == p]
        per = {}
        for r in rs:
            per.setdefault((r["seed"], r["start"]), []).append(r["saved"])
        rates = np.array([np.mean(v) for v in per.values()])
        print(f"  {p:16s} {len(rs):4d} playouts on {len(per):3d} positions: saved {100 * np.mean([r['saved'] for r in rs]):5.1f}%"
              f"  positions never saved {np.mean(rates == 0) * 100:5.1f}%, always saved {np.mean(rates == 1) * 100:5.1f}%"
              f"  ({np.mean([r['seconds'] for r in rs]):.0f} s per playout)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", nargs="?")
    p.add_argument("--positions", type=int, default=30)
    p.add_argument("--seed", type=int, default=90001)
    p.add_argument("--before", type=int, default=8)
    p.add_argument("--survive", type=int, default=25)
    p.add_argument("--players", nargs="+", default=["agent", "search:100:10", "search:400:30"])
    p.add_argument("--playouts", type=int, default=4)
    p.add_argument("--frames", type=int, default=2)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--out", default="ceiling.jsonl")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--only-failed-of", default=None,
                   help="play only the playouts (position, random numbers) that this player did not save")
    a = p.parse_args()
    if a.summary:
        summary(a.out)
        sys.exit()
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(a.workers, initializer=init, initargs=(a.checkpoint, a.frames)) as pool:
        # the positions: the first --positions lost games (cached next to the results)
        pos_file = a.out + ".positions.json"
        if os.path.exists(pos_file):
            positions = json.load(open(pos_file))
        else:
            positions, seed = [], a.seed
            while len(positions) < a.positions:
                for s, start in pool.map(find, [(s, a.before) for s in range(seed, seed + 20)]):
                    if start is not None and len(positions) < a.positions:
                        positions.append((s, start))
                seed += 20
            json.dump(positions, open(pos_file, "w"))
        done = set()
        if os.path.exists(a.out):
            done = {(r["seed"], r["player"], r["playout"]) for r in map(json.loads, open(a.out))}
        tasks = [(s, start, pl, r, a.survive) for pl in a.players for r in range(a.playouts)
                 for s, start in positions if (s, pl, r) not in done]
        if a.only_failed_of:
            failed = {(r["seed"], r["playout"]) for r in map(json.loads, open(a.out))
                      if r["player"] == a.only_failed_of and not r["saved"]}
            tasks = [t for t in tasks if (t[0], t[3]) in failed]
        print(f"{len(positions)} positions, {len(tasks)} playouts to play", flush=True)
        with open(a.out, "a") as f:
            for rec in pool.imap_unordered(playout, tasks):
                f.write(json.dumps(rec) + "\n")
                f.flush()
