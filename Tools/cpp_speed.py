'''
Speed of the search played by the C++ engine (cpp/), many games at once: seconds per search,
and the share of the network, for several numbers of games played together. The same games as
Tools/batch_speed.py (the Python search), for a comparison.

Each game is played for --moves moves (the searches are made at the positions where a ghost is
near, as in the evaluations).

Usage (from the repository's root; the first run builds the module, about a minute):
    python3 Tools/cpp_speed.py [--model learned] [--lanes 1,8,32,64] [--moves 40]
                               [--device auto] [--sims 100] [--horizon 10] [--chunk K]
                               [--threads 1,4]
'''
import sys, os, time, argparse, contextlib, io
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=os.path.join(ROOT, "Trainings/A2C/PPO_v2/pacman_a2c_teacher.pth"))
    p.add_argument("--model", default="learned", choices=["exact", "learned"])
    p.add_argument("--lanes", default="1,8,32,64")
    p.add_argument("--moves", type=int, default=40)
    p.add_argument("--device", default="auto")
    p.add_argument("--sims", type=int, default=100)
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--chunk", type=int, default=None, help="positions per network call (padded)")
    p.add_argument("--threads", default="1",
                   help="the engine's CPU threads (a list: 1,4), the games shared between them")
    a = p.parse_args()
    torch.set_num_threads(1)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    import pacman_play as pp
    from cpp.play import CppPlayer
    sys.argv = ["pacman_play.py", "-g", "v2", "-f", "2", "--max-moves", str(a.moves)]
    args = pp.parse_args()
    with contextlib.redirect_stdout(io.StringIO()):
        env, agent, _, _ = pp.make_player(args, a.checkpoint, quiet=True)
    model_file = os.path.join(ROOT, "Trainings/ghost_model_v2.npz")
    print(f"C++ search: {a.model} ghost model, {a.sims} simulations, horizon {a.horizon}; "
          f"games of {a.moves} moves; network on {device}"
          + (f", calls of {a.chunk} positions" if a.chunk else ""), flush=True)
    for n, th in [(int(x), int(t)) for t in a.threads.split(",") for x in a.lanes.split(",")]:
        player = CppPlayer(agent, ghost_model=a.model, ghost_model_file=model_file, sims=a.sims,
                           horizon=a.horizon, lanes=n, chunk=a.chunk, device=device,
                           max_moves=a.moves, threads=th)
        t = time.time()
        recs = player.play([[k] for k in range(n)], 16001)
        T = time.time() - t
        st = player.stats
        S = sum(r["searches"] for r in recs)
        if th == 1:
            print(f"  {n:3d} games at once:        {T / S:.3f} s per search ({S} searches; network "
                  f"{st['net_seconds'] / S:.3f} s, the rest {(st['seconds'] - st['net_seconds']) / S:.3f} s; "
                  f"{st['positions'] / st['calls']:.1f} positions per call)", flush=True)
        else:
            print(f"  {n:3d} games at once, {th} threads: {T / S:.3f} s per search ({S} searches; "
                  f"{st['positions'] / st['calls']:.1f} positions per call)", flush=True)


if __name__ == "__main__":
    main()
