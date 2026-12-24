'''
How do variants of the search behave on the same positions? The positions are those of games of
the agent alone (up to 8 per game, taken at random among those where the search would be used).
Each variant SIMS:BATCH[:FLAGS] (flags as in Tools/search_sims.py: f, each visit counted once;
p, a move not yet tried gets the mean value of its parent instead of 0) searches each position
twice, with different random numbers. For each variant, the report gives: how many moves of the
root it tries; how often it tries only one (it cannot change the network's move then); how often
the move played is not the network's; how often its two runs choose the same move; how often it
chooses the same move as the variant with the same number of simulations listed first (same
random numbers).

Usage (from the repository's root; about 25 minutes on one core with the default variants):
    python3 Tools/search_count_check.py CHECKPOINT [--games 40] [--variants 25:1 25:1:f 25:1:fp]
        [--out FILE]
'''
import sys, os, json, argparse, contextlib, io
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np


def best(stats):
    '''The move played: the most visited, then the highest mean value.'''
    return max(stats, key=lambda m: (stats[m][0], stats[m][1]))


def parse(variant):
    '''SIMS:BATCH[:FLAGS] -> (simulations, batch, flags).'''
    sims, batch, *flags = variant.split(":")
    flags = flags[0] if flags else ""
    assert set(flags) <= set("fp"), f"{variant}: the flags are the letters f and p"
    return int(sims), int(batch), flags


def collect(a):
    import torch
    torch.set_num_threads(1)
    import pacman_play as pp
    from pacman_training import GAMES
    from pacman_env import PacmanEnvironment
    from pacman_agents import A2C_PacmanAgent
    from pacman_mcts import MCTS
    from cpp import bridge
    from cpp.build import load
    pc = load()
    env = PacmanEnvironment(GAMES["v2"])
    with contextlib.redirect_stdout(io.StringIO()):
        agent = A2C_PacmanAgent([env], n_frames=a.frames)
        agent.load(a.checkpoint)
    net = pc.Network({k: v.detach() for k, v in agent.A2C.a2c_net.state_dict().items()}, "cpu")
    mcts = MCTS(agent, ghost_model="learned", ghost_model_file=a.model)
    model = bridge.make_ghost_model(pc, mcts.learned)
    rng, records = np.random.default_rng(0), []
    for g in range(a.games):
        state, k = pp.new_game(agent, a.seed + g), 0
        while not env.end:
            move = agent.select_action(state)[0]
            if (k < 8 and env.ghosts and mcts.ghost_near(env) and len(mcts._moves(env)) > 1
                    and rng.random() < 0.04):
                frames = [f.copy() for f in agent.frame_stacks[0]]
                real, rec = np.random.get_state(), {"game": g, "net": int(move)}
                for run in (0, 1):
                    for v in a.variants:
                        sims, batch, flags = parse(v)
                        c = pc.SearchConfig()
                        c.n_simulations, c.batch, c.gamma = sims, batch, agent.A2C.gamma
                        c.count_once, c.untried_parent = "f" in flags, "p" in flags
                        np.random.seed(1000 * run + k)
                        r = pc.search(net, bridge.game_from_env(pc, env), frames, c, model,
                                      agent.A2C.reward_scale, 0)
                        rec[f"{v} {run}"] = {str(m): x for m, x in r.items()}
                np.random.set_state(real)
                records.append(rec)
                k += 1
            env.step(agent.actions[move])
            state = agent.observe(0)
    return records


def report(R, variants):
    lines = [f"{len(R)} positions of {len({r['game'] for r in R})} games; moves possible: "
             f"{np.mean([len(r[f'{variants[0]} 0']) for r in R]):.2f} on average", "",
             "variant     moves tried  only one tried  not the network's  same move, other       "
             "same move as",
             "                                                      move     random numbers  "
             "the first variant"]
    first = {}
    for v in variants:
        ref = first.setdefault(parse(v)[0], v)
        runs = [r[f"{v} {s}"] for r in R for s in (0, 1)]
        net = [r["net"] for r in R for s in (0, 1)]
        tried = np.array([sum(x[0] > 0 for x in d.values()) for d in runs])
        other = np.mean([int(best(d)) != m for d, m in zip(runs, net)])
        same = np.mean([best(r[f"{v} 0"]) == best(r[f"{v} 1"]) for r in R])
        both = np.mean([best(r[f"{ref} {s}"]) == best(r[f"{v} {s}"]) for r in R for s in (0, 1)])
        lines.append(f"{v:<10}  {tried.mean():11.2f}  {100 * np.mean(tried == 1):13.0f}%  "
                     f"{100 * other:16.1f}%  {100 * same:16.1f}%  "
                     + (" " * 18 if v == ref else f"{100 * both:17.1f}%"))
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", nargs="?")
    p.add_argument("--games", type=int, default=40)
    p.add_argument("--variants", nargs="+", default=[f"{n}:1{f}" for n in (10, 25, 100)
                                                     for f in ("", ":f", ":fp")] + ["25:5:fp"])
    p.add_argument("--model", default=os.path.join(ROOT, "Trainings/ghost_model_v3.npz"))
    p.add_argument("--frames", type=int, default=2)
    p.add_argument("--seed", type=int, default=16001)
    p.add_argument("--out", help="write the report there too")
    p.add_argument("--records", help="save the searches' statistics (JSON lines)")
    a = p.parse_args()
    R = collect(a)
    if a.records:
        with open(a.records, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in R)
    text = report(R, a.variants)
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
