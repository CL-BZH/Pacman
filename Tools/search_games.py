'''
Games of the real-time player (run 20 and its search of 25 simulations, pacman_play.py --realtime),
kept with their ends, to learn from them how dangerous a position is (a value for the search).

    python3 Tools/search_games.py play GAMES.jsonl [--games 6000 --seed 100001 --max-hours 11.5]
        [--threads 4]
    python3 Tools/search_games.py check GAMES.jsonl... [--groups 5]

Only the moves are written ("actions", one digit per move), group of 10 games by group of 10 games: the
positions are rebuilt by playing the moves again from the same start (positions(), below), on any
computer, without the network. ("skips_zero" keeps how numpy drew the ghosts' moves on the computer that
played: numpy 2.5 changed it, see cpp/src/random.hpp, and positions() follows it; the first file,
search_games_100001.jsonl, has no such field: played with numpy 2.4 or older.) A run started again skips the groups already played. check: rebuilds
the first groups of each file and compares their ends with those written.
'''
import sys, os, json, time, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "Tools"))
from lost_games import make_player, replay


def positions(player, group):
    '''For each game of a group (its 10 lines, in the order of the seeds): its line, its positions
    [(game, images before it)], one per move, and the game at its end.'''
    starts = player.starts([[r["seed"] for r in group]], 0)
    for r, start in zip(group, starts):
        here = player.pc.multinomial_skips_zero()
        player.pc.set_multinomial_skips_zero(r.get("skips_zero", True))
        pos, end = replay(player, start, [int(m) for m in r["actions"]])
        player.pc.set_multinomial_skips_zero(here)
        yield r, pos, end


def groups(path):
    '''The complete groups of 10 games of a file.'''
    out = {}
    for line in open(path):
        r = json.loads(line)
        out.setdefault(r["group"], []).append(r)
    return [sorted(g, key=lambda r: r["seed"]) for g in out.values() if len(g) == 10]


def play(a):
    t0, slowest = time.time(), 0
    done = {g[0]["group"] for g in groups(a.file)} if os.path.exists(a.file) else set()
    player = make_player(a)
    n = lost = 0
    todo = [s for s in range(a.seed, a.seed + a.games, 10) if s not in done]
    for i in range(0, len(todo), a.threads):          # (several groups at once: no idle core)
        t = time.time()
        if a.max_hours and t - t0 + 1.2 * slowest > a.max_hours * 3600:
            print(f"Stopping after {(t - t0) / 3600:.1f} h", flush=True)
            break
        jobs = [range(s, s + 10) for s in todo[i:i + a.threads]]
        seeds = [s for j in jobs for s in j]
        recs, _ = player.pc.play_games(player.net, player.starts(jobs, 0), player.config,
                                       player.search, player.model)
        with open(a.file, "a") as f:
            for s, r in zip(seeds, recs):
                f.write(json.dumps({"group": s - (s - a.seed) % 10, "seed": s, "lost": bool(r["dead"]),
                                    "aborted": bool(r["aborted"]), "sims": a.sims,
                                    "skips_zero": player.pc.multinomial_skips_zero(),
                                    "actions": "".join(map(str, r["actions"]))}) + "\n")
        n, lost = n + len(recs), lost + sum(r["dead"] for r in recs)
        slowest = max(slowest, time.time() - t)
        print(f"[{(time.time() - t0) / 60:.0f} min] {n} games, {lost} lost "
              f"({100 * lost / n:.1f}%), {time.time() - t:.0f} s", flush=True)


def check(a):
    player = make_player(a)
    for path in a.file:
        G = groups(path)
        same = n = moves = 0
        for g in G[:a.groups]:
            for r, pos, end in positions(player, g):
                n, moves = n + 1, moves + len(pos)
                s = end.get_state()
                same += s["dead"] == r["lost"] and (s["end"] or r["aborted"]) and s["n_steps"] == len(pos)
        print(f"{path}: {10 * len(G)} games, {sum(r['lost'] for g in G for r in g)} lost; {same} of "
              f"{n} rebuilt games end as written ({moves} positions)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("play")
    c.add_argument("file")
    c.add_argument("--games", type=int, default=6000)
    c.add_argument("--seed", type=int, default=100001)
    c.add_argument("--max-hours", type=float, default=0)
    k = sub.add_parser("check")
    k.add_argument("file", nargs="+")
    k.add_argument("--groups", type=int, default=5)
    for x in (c, k):
        x.add_argument("--checkpoint", default=os.path.join(ROOT, "Trainings/A2C/PPO_v2/pacman_a2c_teacher_r3.pth"))
        x.add_argument("--ghost-model", default=os.path.join(ROOT, "Trainings/ghost_model_v3.npz"))
        x.add_argument("--sims", type=int, default=25)
        x.add_argument("--threads", type=int, default=os.cpu_count())
    a = p.parse_args()
    {"play": play, "check": check}[a.cmd](a)
