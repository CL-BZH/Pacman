'''
When does Pacman eat his power cookies, and how close is a ghost then? The agents alone (no search), on
the same games.

Usage (from the repository's root; about 3 minutes for 3000 games of a network on two CPU cores):
    python3 Tools/power_habit.py play NAME=NET.pth [NAME=NET.pth ...] [--games 3000] [--seed 13001]
        [--threads 2] [--out power_habit.npz]
    python3 Tools/power_habit.py summary [--out power_habit.npz]
The file holds, for each NAME: "NAME/won" (one value per game), "NAME/eaten" (for each game, the moves at
which the 1st to the 4th power cookies are eaten; 0: never) and "NAME/ghost" (one value per power cookie
eaten: the moves between Pacman and the closest ghost; 99: no ghost outside the ghost house).
'''
import sys, os, argparse
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "Tools"))
OUT = os.path.join(ROOT, "Trainings/A2C/PPO_v2/power_habit.npz")


def play(path, games, seed, threads):
    from teacher_offline import load_agent
    from lost_games import replay
    from cpp.play import CppPlayer
    player = CppPlayer(load_agent(path), lanes=threads, threads=threads, sparse=True)
    dist = player.agent.pacman_envs[0].maze_distances()
    jobs = [range(k, min(k + 10, games)) for k in range(0, games, 10)]
    recs, starts = player.play(jobs, seed), player.starts(jobs, seed)
    eaten, ghost = np.zeros((games, 4), np.int16), []
    for i, (r, start) in enumerate(zip(recs, starts)):
        pos, end = replay(player, start, [int(m) for m in r["actions"]])
        states = [p[0].get_state() for p in pos] + [end.get_state()]
        for k in range(len(pos)):
            before, after = states[k], states[k + 1]
            if after["n_eaten_power_cookies"] > before["n_eaten_power_cookies"]:
                eaten[i, after["n_eaten_power_cookies"] - 1] = k + 1
                ghost.append(min([dist[tuple(g["pos"])][tuple(after["pacman"])] for g in before["ghosts"]],
                                 default=99))
    return {"won": np.array([not r["lost"] and not r["aborted"] for r in recs]), "eaten": eaten,
            "ghost": np.array(ghost, np.int8)}


def summary(path):
    z = np.load(path)
    for name in dict.fromkeys(k.split("/")[0] for k in z.files):
        won, eaten, ghost = (z[f"{name}/{k}"] for k in ("won", "eaten", "ghost"))
        moves = [int(np.median(eaten[eaten[:, k] > 0, k])) for k in range(4)]
        print(f"{name:22s} won {100 * won.mean():.1f}% of {len(won)}; power cookies eaten at move (median, 1st to "
              f"4th) {moves}; all four eaten in {100 * (eaten[:, 3] > 0).mean():.0f}% of the games; a ghost within "
              f"6 moves for {100 * (ghost <= 6).mean():.0f}% of them")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["play", "summary"])
    p.add_argument("nets", nargs="*", help="NAME=NET.pth")
    p.add_argument("--games", type=int, default=3000)
    p.add_argument("--seed", type=int, default=13001)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", default=OUT)
    a = p.parse_args()
    if a.cmd == "play":
        data = dict(np.load(a.out)) if os.path.exists(a.out) else {}
        for x in a.nets:
            name, path = x.split("=", 1)
            data.update({f"{name}/{k}": v for k, v in play(path, a.games, a.seed, a.threads).items()})
            np.savez_compressed(a.out, **data)
    summary(a.out)


if __name__ == "__main__":
    main()
