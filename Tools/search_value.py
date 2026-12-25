'''
Where does the search earn its points? In games played with the search of pacman_play.py --realtime
(--sims simulations), each time it changes the network's move, both moves are played from this very
position, --repeats times each with the same random seeds, the network alone going on: how often is
Pacman caught within the next --horizon moves? The changes are then sorted by the number of ghosts
close to Pacman (at most 6 cells away, rows + columns: the condition of the search).
With --against N, the search is compared with a search of N simulations instead of the network: each
time the two choose different moves, both are played as above (the games go on with --sims).

Usage (from the repository's root; a game takes about 35 s on one core):
    python3 Tools/search_value.py CHECKPOINT --games 124 --part 0/2 --out A.jsonl
    python3 Tools/search_value.py --summary A.jsonl B.jsonl
'''
import sys, os, json, argparse, contextlib, io
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np


def play(a):
    import torch
    torch.set_num_threads(1)
    import pacman_play as pp
    from pacman_training import GAMES
    from pacman_env import PacmanEnvironment
    from pacman_agents import A2C_PacmanAgent
    from cpp.live import LiveSearch
    env = PacmanEnvironment(GAMES["v2"])
    with contextlib.redirect_stdout(io.StringIO()):
        agent = A2C_PacmanAgent([env], n_frames=a.frames)
        agent.load(a.checkpoint)
    search = LiveSearch(agent, a.model, 0.36, n_simulations=a.sims)
    stack = agent.frame_stacks[0]

    def restore(e, frames):
        agent.pacman_envs[0] = e
        stack.clear()
        stack.extend(f.copy() for f in frames)

    def caught(frames, move, seed):
        '''Play 'move', then the network alone: is Pacman caught within the horizon?'''
        e = env.clone()
        restore(e, frames)
        pp.set_seed(seed)
        e.step(agent.actions[move])
        k = 1
        while not e.end and k < a.horizon:
            e.step(agent.actions[agent.select_action(agent.observe(0))[0]])
            k += 1
        return bool(e.dead)

    part, parts = map(int, a.part.split("/"))
    with open(a.out, "w") as out:
        for g in range(part, a.games, parts):
            restore(env, list(stack))
            agent.weights = np.ones_like(agent.weights)
            state, n, searches = pp.new_game(agent, a.seed + g), 0, {}
            while not env.end and n < 800:
                move = agent.select_action(state)[0]
                r, c = map(int, env.current_pacman_pos)
                ghosts = sorted(abs(r - int(x.pos[0])) + abs(c - int(x.pos[1])) for x in env.ghosts)
                near = sum(d <= search.radius for d in ghosts)
                if near:
                    searches[near] = searches.get(near, 0) + 1
                    chosen = search.select_action(env, stack, move)
                    if a.against:               # 'move' becomes that of the other search
                        search.n_simulations = a.against
                        move = search.select_action(env, stack, move)
                        search.n_simulations = a.sims
                    if chosen != move:
                        rng, weights = np.random.get_state(), agent.weights.copy()
                        frames = [f.copy() for f in stack]
                        lost = [sum(caught(frames, m, 10 ** 6 + 1000 * g + 7919 * k + n)
                                    for k in range(a.repeats)) for m in (move, chosen)]
                        restore(env, frames)
                        agent.weights = weights
                        np.random.set_state(rng)
                        out.write(json.dumps({"g": g, "n": n, "D": ghosts, "near": near,
                                              "power": int(env.power_credit), "net": lost[0],
                                              "search": lost[1], "repeats": a.repeats}) + "\n")
                    move = chosen
                env.step(agent.actions[move])
                state = agent.observe(0)
                n += 1
            out.write(json.dumps({"g": g, "cnt": searches, "won": bool(env.end and not env.dead),
                                  "moves": n}) + "\n")
            out.flush()


def summary(files):
    R = [json.loads(line) for f in files for line in open(f)]
    games = [r for r in R if "cnt" in r]
    done = {r["g"] for r in games}
    changes = [r for r in R if "D" in r and r["g"] in done]
    n = len(games)
    print(f"{n} games (won {100 * np.mean([r['won'] for r in games]):.0f}%)")
    rng = np.random.default_rng(0)
    for title, test in (("all", lambda k: True), ("exactly one", lambda k: k == 1),
                        ("two or three", lambda k: k >= 2)):
        S = [r for r in changes if test(r["near"])]
        s = sum(v for r in games for k, v in r["cnt"].items() if test(int(k)))
        saved = {}                              # by game: the bootstrap draws whole games
        for r in S:
            saved.setdefault(r["g"], []).append((r["net"] - r["search"]) / r.get("repeats", 40))
        by = [np.array(v) for v in saved.values()]
        boot = [np.concatenate([by[j] for j in rng.integers(len(by), size=len(by))]).mean()
                for _ in range(2000)]
        rate = lambda who: 100 * np.mean([r[who] / r.get("repeats", 40) for r in S])
        mean = np.concatenate(by).mean()
        print(f"{title:>16}: {s / n:.0f} searches per game, {len(S) / n:.1f} moves changed; caught after the "
              f"network's move {rate('net'):.1f}%, after the search's {rate('search'):.1f}%: {100 * mean:.1f} "
              f"points saved per change (95%: {100 * np.percentile(boot, 2.5):.1f} to "
              f"{100 * np.percentile(boot, 97.5):.1f}), {100 * mean * len(S) / n:.1f} per 100 games")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", nargs="?")
    p.add_argument("--games", type=int, default=124)
    p.add_argument("--part", default="0/1", help="i/n: this process plays the games i, i + n, ...")
    p.add_argument("--sims", type=int, default=25)
    p.add_argument("--against", type=int, default=0, help="compare with a search of N simulations "
                                                          "(in the summary: the 'network' is this search)")
    p.add_argument("--repeats", type=int, default=40)
    p.add_argument("--horizon", type=int, default=30)
    p.add_argument("--model", default=os.path.join(ROOT, "Trainings/ghost_model_v3.npz"))
    p.add_argument("--frames", type=int, default=2)
    p.add_argument("--seed", type=int, default=25001)
    p.add_argument("--out", default="search_value.jsonl")
    p.add_argument("--summary", nargs="+", help="files to summarise")
    a = p.parse_args()
    summary(a.summary) if a.summary else play(a)


if __name__ == "__main__":
    main()
