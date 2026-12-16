'''
Speed of the search (pacman_mcts.py) with many games at once (pacman_batch.py): seconds per
search, and the share of the network, for several numbers of games played together.

Each game is played for --moves moves (the searches are made at the positions where a ghost is
near, as in the evaluations). "1 game, play_game" is the reference: the code of pacman_play.py,
one position per network call.

Usage (from the repository's root):
    python3 Tools/batch_speed.py [--model learned] [--lanes 1,8,32,64] [--moves 40]
                                 [--device auto] [--sims 100] [--horizon 10]
'''
import sys, os, time, argparse, contextlib, io
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=os.path.join(ROOT, "Trainings/A2C/PPO_v2/pacman_a2c_teacher.pth"))
    p.add_argument("--model", default="learned", choices=["exact", "estimated", "learned"])
    p.add_argument("--lanes", default="1,8,32,64")
    p.add_argument("--moves", type=int, default=40)
    p.add_argument("--device", default="auto")
    p.add_argument("--sims", type=int, default=100)
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--threads", type=int, default=1, help="torch CPU threads")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    import pacman_play as pp
    import pacman_batch as pb
    from pacman_mcts import MCTS
    from pacman_training import GAMES
    sys.argv = ["pacman_play.py", "-g", "v2", "-f", "2", "--max-moves", str(a.moves)]
    args = pp.parse_args()
    env, agent, _, _ = pp.make_player(args, a.checkpoint, quiet=True)
    model_file = os.path.join(ROOT, "Trainings/ghost_model_v2.npz")
    factory = lambda ag: MCTS(ag, n_simulations=a.sims, horizon=a.horizon, ghost_model=a.model,
                              ghost_model_file=model_file)
    print(f"Search: {a.model} ghost model, {a.sims} simulations, horizon {a.horizon}; "
          f"games of {a.moves} moves; network on {device}", flush=True)

    # Reference: pacman_play.play_games (CPU, one position per call)
    search = factory(agent)
    with contextlib.redirect_stdout(io.StringIO()):
        t = time.time()
        pp.play_games((env, agent, True, search), [0], 16001, args, progress=False)
    T = time.time() - t
    print(f"  1 game, play_game (CPU):  {T / search.n_searches:.3f} s per search "
          f"({search.n_searches} searches)", flush=True)

    net = agent.A2C.a2c_net.to(device).eval()
    for n in [int(x) for x in a.lanes.split(",")]:
        players = [pb.lane_player(GAMES["v2"], agent, factory) for _ in range(n)]
        evaluator = pb.Evaluator(net, device)
        t_net = [0.]

        def evaluate(states):
            t0 = time.perf_counter()
            out = evaluator(states)
            t_net[0] += time.perf_counter() - t0
            return out
        jobs = [pb.games_job([k], 16001, max_moves=a.moves) for k in range(n)]
        with contextlib.redirect_stdout(io.StringIO()):
            t = time.time()
            out = dict(pb.run_jobs(players, jobs, evaluate, agent.A2C.reward_scale))
        T = time.time() - t
        S = sum(out[k][1][0] for k in out)
        print(f"  {n:3d} games at once:        {T / S:.3f} s per search ({S} searches; network "
              f"{t_net[0] / S:.3f} s, the rest {(T - t_net[0]) / S:.3f} s; "
              f"{evaluator.n_states / evaluator.n_calls:.1f} positions per call)", flush=True)


if __name__ == "__main__":
    main()
