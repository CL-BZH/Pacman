'''
When is a lost game lost, and could another move have saved it? The real-time player (run 20 and its
search of 25 simulations, pacman_play.py --realtime) plays games. In each game it loses, the
position is taken back 2, 4, 7, 11, 16, 22, 30 and 40 moves before the capture. From each of these
positions, every possible move is played --repeats times, the same player going on with other random
numbers and searches of --replay-sims simulations (10: more than twice as fast, and about as many
games won, 74.8% against 76.2%): how often is Pacman caught within the next --horizon moves?

    risk of the move played    when it rises, the game is being lost;
    risk saved by another move the best move is chosen on half of the repeats and measured on the
                               other half (and the converse), so that luck is not counted as a gain.

For comparison, the same is done at --controls positions of games that were won, each with as many
cookies left as one of the positions above (or as near as possible).

    python3 Tools/lost_games.py run [--lost 80 --repeats 30 --horizon 40 --max-hours 11]
        [--threads 4] [--out lost_games.jsonl]
    python3 Tools/lost_games.py summary lost_games.jsonl

The results are written game by game; a run started again skips the games already done.
'''
import sys, os, json, time, argparse, contextlib, io
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np

BACK = (2, 4, 7, 11, 16, 22, 30, 40)


def make_player(a):
    import torch
    torch.set_num_threads(1)
    from pacman_training import GAMES
    from pacman_env import PacmanEnvironment
    from pacman_agents import A2C_PacmanAgent
    from cpp.play import CppPlayer
    with contextlib.redirect_stdout(io.StringIO()):
        agent = A2C_PacmanAgent([PacmanEnvironment(GAMES["v2"])], n_frames=2, device="cpu")
        agent.load(a.checkpoint)
    return CppPlayer(agent, ghost_model="learned", ghost_model_file=a.ghost_model, sims=a.sims,
                     count_once=True, untried="parent", sparse=True, lanes=a.threads, threads=a.threads)


def replay(player, start, actions):
    '''The positions of a game played before: [(game, images before it)], one per move.'''
    game, out, images = start[0].copy(), [], []
    for m in actions:
        out.append((game.copy(), list(images)))
        images = [game.feature_image()]
        game.step(m)
    return out, game


def moves_of(game):
    '''The moves that lead to different cells, the first of each cell (Search::moves).'''
    cells = {}
    for m in range(5):
        cells.setdefault(game.target(m), m)
    return cells


def risks(player, positions, repeats, horizon, seed, sims):
    '''Play every move of the positions, 'repeats' times each. For each position, {move: [moves until
    the capture, 0 if not caught within the horizon]}.'''
    import torch
    starts, where = [], []
    for i, (game, images) in enumerate(positions):
        for m in moves_of(game).values():
            for k in range(repeats):
                s = (seed + 1000003 * i + 7919 * m + k) % 2 ** 32
                g = game.copy()
                g.set_rng_state(*player.pc.Random(s).get_state())
                starts.append((g, torch.Generator().manual_seed(s).get_state(), images, [m]))
                where.append((i, m, game.get_state()["n_steps"]))
    player.config.max_moves = horizon - 1      # (stops after 'horizon' moves)
    played_sims, player.search.n_simulations = player.search.n_simulations, sims
    recs, _ = player.pc.play_games(player.net, starts, player.config, player.search, player.model)
    player.config.max_moves, player.search.n_simulations = 800, played_sims
    out = [{} for _ in positions]
    for (i, m, n0), r in zip(where, recs):
        out[i].setdefault(m, []).append(r["moves"] - n0 if r["dead"] else 0)
    return out


def describe(game, played):
    s, cells = game.get_state(), moves_of(game)
    r, c = s["pacman"]
    return {"cookies": len(s["cookies"]) + len(s["power_cookies"]), "power": s["power_credit"],
            "ghosts": sorted(abs(g["pos"][0] - r) + abs(g["pos"][1] - c) for g in s["ghosts"]),
            "played": cells[game.target(played)]}


def run(a):
    t0 = time.time()
    done, n_lost = set(), 0
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            if "end" in r:
                done.add(r["end"])
                n_lost += r["lost"]
    player = make_player(a)
    rng = np.random.default_rng(a.seed + len(done))
    won, slowest, first = [], 0, a.seed
    while n_lost < a.lost:
        seeds = [s for s in range(first, first + 10)]       # (as Tools/search_sims.py: by 10 games)
        first += 10
        if all(s in done for s in seeds):
            continue
        starts = player.starts([seeds], 0)
        recs, _ = player.pc.play_games(player.net, starts, player.config, player.search, player.model)
        games = [(s, st, r) for s, st, r in zip(seeds, starts, recs) if s not in done]
        won = won[-20:] + [(s, st, r) for s, st, r in games if not r["dead"] and not r["aborted"]]
        for s, st, r in games:
            if r["dead"] and won and n_lost < a.lost:
                t = time.time()
                if a.max_hours and t - t0 + 1.2 * slowest > a.max_hours * 3600:
                    print(f"Stopping after {(t - t0) / 3600:.1f} h", flush=True)
                    return summary([a.out])
                pos, end = replay(player, st, r["actions"])
                assert end.get_state()["dead"] and end.get_state()["n_steps"] == r["moves"]
                N = len(pos)
                items = [("lost", s, b, N - b, *pos[N - b], r["actions"][N - b]) for b in BACK if b <= N]
                # The same number of cookies left, in games won
                for item in [items[i] for i in rng.choice(len(items), min(a.controls, len(items)), False)]:
                    left = describe(item[4], item[6])["cookies"]
                    s2, st2, r2 = won[rng.integers(len(won))]
                    p2, _ = replay(player, st2, r2["actions"])
                    j = min((j for j in range(len(p2)) if p2[j][1]), default=None,
                            key=lambda j: (abs(describe(p2[j][0], 0)["cookies"] - left), rng.random()))
                    if j is not None:
                        items.append(("won", s2, None, j, *p2[j], r2["actions"][j]))
                items = [x for x in items if x[5]]      # (not the first position of a game)
                res = risks(player, [x[4:6] for x in items], a.repeats, a.horizon,
                            104729 * (s % 40000), a.replay_sims)
                with open(a.out, "a") as f:
                    for (kind, seed, back, j, g, _, m), caught in zip(items, res):
                        f.write(json.dumps({"kind": kind, "of": s, "seed": seed, "back": back, "move": j,
                                            **describe(g, m), "horizon": a.horizon,
                                            "replay_sims": a.replay_sims,
                                            "caught": caught}) + "\n")
                slowest = max(slowest, time.time() - t)
                n_lost += 1
                print(f"[{(time.time() - t0) / 60:.0f} min] lost game {n_lost}/{a.lost} (seed {s}, "
                      f"{N} moves): {time.time() - t:.0f} s", flush=True)
            elif r["dead"] and n_lost < a.lost:
                continue                                  # (no game won yet to compare with)
            elif n_lost >= a.lost:
                break
            with open(a.out, "a") as f:
                f.write(json.dumps({"end": s, "lost": bool(r["dead"]), "moves": r["moves"]}) + "\n")
    summary([a.out])


def position_risk(r):
    '''The risk of the move played, and the risk saved by the best move: chosen on half of the
    repeats, both compared on the other half, the two halves in turn.'''
    x = {int(m): np.array(v) > 0 for m, v in r["caught"].items()}
    played, saved = r["played"], []
    h = len(x[played]) // 2
    for A, B in ((slice(0, h), slice(h, None)), (slice(h, None), slice(0, h))):
        best = min(x, key=lambda m: (x[m][A].mean(), m != played))
        saved.append(x[played][B].mean() - x[best][B].mean())
    return 100 * x[played].mean(), 100 * np.mean(saved)


def summary(files):
    R = [json.loads(line) for f in files for line in open(f)]
    games = [r for r in R if "end" in r]
    pos = [r for r in R if "kind" in r]
    if not pos:
        print("no lost game yet")
        return
    n = len({r["of"] for r in pos})
    print(f"{n} lost games (of {len(games)} played), {len(pos[0]['caught'][str(pos[0]['played'])])} repeats per "
          f"move, caught within {pos[0]['horizon']} moves:")
    rng = np.random.default_rng(0)

    def interval(v):
        v = np.array(v)
        b = v[rng.integers(len(v), size=(4000, len(v)))].mean(1)
        return f"{v.mean():5.1f} ({np.percentile(b, 2.5):5.1f} to {np.percentile(b, 97.5):5.1f})"

    print(f"{'moves before':>14} {'games':>6}  {'risk of the move played, %':>27}  {'saved by the best move':>24}"
          f"  {'risk > 50%':>10}")
    for b in BACK[::-1] + (None,):
        S = [r for r in pos if r["back"] == b]
        if not S:
            continue
        v = np.array([position_risk(r) for r in S])
        print(f"{'games won' if b is None else b:>14} {len(S):6d}  {interval(v[:, 0]):>27}  "
              f"{interval(v[:, 1]):>24}  {100 * np.mean(v[:, 0] > 50):9.0f}%")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("run")
    c.add_argument("--checkpoint", default=os.path.join(ROOT, "Trainings/A2C/PPO_v2/pacman_a2c_teacher_r3.pth"))
    c.add_argument("--ghost-model", default=os.path.join(ROOT, "Trainings/ghost_model_v3.npz"))
    c.add_argument("--sims", type=int, default=25)
    c.add_argument("--replay-sims", type=int, default=10, help="simulations per search in the replays")
    c.add_argument("--lost", type=int, default=80, help="lost games to examine")
    c.add_argument("--repeats", type=int, default=30)
    c.add_argument("--horizon", type=int, default=40)
    c.add_argument("--controls", type=int, default=2, help="positions of games won, per lost game")
    c.add_argument("--seed", type=int, default=31001)
    c.add_argument("--threads", type=int, default=os.cpu_count())
    c.add_argument("--max-hours", type=float, default=0)
    c.add_argument("--out", default="lost_games.jsonl")
    c = sub.add_parser("summary")
    c.add_argument("files", nargs="+")
    a = p.parse_args()
    run(a) if a.cmd == "run" else summary(a.files)
