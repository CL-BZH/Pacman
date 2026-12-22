'''
How long does one search take, for real-time play? One game played by the C++ engine on the CPU,
one game at a time (lanes 1): the mean time per search, for each SIMS/BATCH given (BATCH: the
simulations evaluated together in one call of the network, see Tools/search_sims.py), with the
network's operations on --threads CPU cores (torch.set_num_threads).

Usage (from the repository's root):
    python3 Tools/search_timing.py CHECKPOINT 25/1 25/5 25/25 10/10 [--threads 2] [--moves 120]
        [--model Trainings/ghost_model_v3.npz] [--seed 16001]
'''
import sys, os, time, argparse, contextlib, io
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("settings", nargs="+", help="SIMS/BATCH")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--moves", type=int, default=120, help="moves of the game (at most)")
    p.add_argument("--model", default=os.path.join(ROOT, "Trainings/ghost_model_v3.npz"))
    p.add_argument("--frames", type=int, default=2)
    p.add_argument("--seed", type=int, default=16001)
    a = p.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    from pacman_training import GAMES
    from pacman_env import PacmanEnvironment
    from pacman_agents import A2C_PacmanAgent
    from cpp.play import CppPlayer
    env = PacmanEnvironment(GAMES["v2"])
    with contextlib.redirect_stdout(io.StringIO()):
        agent = A2C_PacmanAgent([env], n_frames=a.frames)
        agent.load(a.checkpoint)
    for setting in a.settings:
        sims, batch = (int(x) for x in setting.split("/"))
        player = CppPlayer(agent, ghost_model="learned", ghost_model_file=a.model, sims=sims,
                           batch=batch, horizon=10, lanes=1, threads=1, device="cpu",
                           max_moves=a.moves)
        t = time.time()
        r = player.play([range(0, 1)], a.seed)[0]
        dt = time.time() - t
        print(f"{a.threads} core(s), {sims} simulations, batch {batch}: {r['searches']} searches in "
              f"{r['moves']} moves, {1000 * dt / max(r['searches'], 1):.0f} ms per search", flush=True)


if __name__ == "__main__":
    main()
