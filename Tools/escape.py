'''
The network of run 20 with the escape table (cpp/escape.py), on game v2.

    python3 -m cpp.escape                                   # first: the table
    python3 Tools/escape.py play --players agent prices:0.001:0.002:4:500:0.003:3 [--games 1000] [--seed 1] [--out F.jsonl]
    python3 Tools/escape.py summary F.jsonl [G.jsonl ...]   # paired comparisons with the first player
    python3 Tools/escape.py risks [--games 600] [--checkpoint A.pth B.pth]  # where the losses come from
    python3 Tools/escape.py survive [--games 400]           # Pacman only escapes: is the table right?

Players: agent (the network alone), veto:TOLERANCE, prices:WALK:NETWORK[:POWER_MOVES[:PATIENCE[:HUNT[:PLAN[:SAVE]]]]] (EscapeRule in
cpp/src/escape.hpp).
Results by game: "player", "seed", "won", "aborted" (more than 800 moves), "moves", "changed" (moves changed by the
table), "cause" (of a loss).
'''
import argparse, contextlib, io, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "Tools")]
import numpy as np
CHECKPOINT = os.path.join(ROOT, "Trainings/A2C/PPO_v2/pacman_a2c_teacher_r3.pth")
TERMS = ("start", "accepted", "surprise", "horizon")
PRICES = "prices:0.001:0.002:4:500:0.003:3"    # the final player of v2 (without the last four: 0, 0, 1 and 0)


def make_player(name, checkpoint=CHECKPOINT, threads=2, game="v2"):
    import torch
    torch.set_num_threads(1)
    from pacman_training import GAMES
    from pacman_env import PacmanEnvironment
    from pacman_agents import A2C_PacmanAgent
    from cpp.play import CppPlayer
    from cpp.escape import FILES
    GHOST_MODEL, TABLE = FILES[game]
    with contextlib.redirect_stdout(io.StringIO()):
        agent = A2C_PacmanAgent([PacmanEnvironment(GAMES[game])], n_frames=2, device="cpu")
        agent.load(checkpoint)
    kind, *x = name.split(":")
    x = [float(v) for v in x]
    rule = {"agent": lambda: {}, "veto": lambda: dict(escape=TABLE, tolerance=x[0]),
            "prices": lambda: dict(escape=TABLE, walk=x[0], network=x[1],
                                   power_moves=int(x[2]) if len(x) > 2 else 1, patience=x[3] if len(x) > 3 else 0.,
                                   hunt=x[4] if len(x) > 4 else 0., plan=int(x[5]) if len(x) > 5 else 1, save=x[6] if len(x) > 6 else 0.)}[kind]()
    return CppPlayer(agent, ghost_model_file=GHOST_MODEL, sparse=True, lanes=threads, threads=threads, **rule)


def batches(games):
    return [range(i, min(i + 10, games)) for i in range(0, games, 10)]


def play(a):
    from collections import Counter
    for name in a.players:
        t, player = time.time(), make_player(name, a.checkpoint[0], a.threads, a.game)
        recs = player.play(batches(a.games), a.seed)
        rows = [{"player": name, "seed": r["seed"], "won": bool(not r["lost"] and not r["aborted"]),
                 "aborted": bool(r["aborted"]), "moves": r["moves"], "changed": r["exits"], "cause": r["cause"]}
                for r in recs]
        if a.out:
            with open(a.out, "a") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
        print(f"{name}: won {100 * np.mean([r['won'] for r in rows]):.1f}% of {len(rows)} games, "
              f"{sum(r['aborted'] for r in rows)} aborted, {np.mean([r['moves'] for r in rows]):.0f} moves, "
              f"{np.mean([r['changed'] for r in rows]):.1f} changed per game, losses "
              f"{dict(Counter(r['cause'] for r in rows if r['cause']))}, {time.time() - t:.0f} s", flush=True)
    if a.out:
        summary([a.out])


def summary(files):
    from exit_rule import gain
    won = {}
    for name in files:
        for line in open(name):
            r = json.loads(line)
            won.setdefault(r["player"], {})[r["seed"]] = r["won"]
    first = next(iter(won))
    for name in won:
        seeds = sorted(set(won[first]) & set(won[name]))
        x, y = (np.array([won[n][s] for s in seeds]) for n in (name, first))
        text = f"{name}: {100 * x.mean():.1f}% of {len(x)} games"
        if name != first:
            d, h, p = gain(x, y)
            text += (f"; against {first} ({100 * y.mean():.1f}%): {d:+.1f} points ({d - h:+.1f} to {d + h:+.1f}), "
                     f"{int((x & ~y).sum())} games won only by the first, {int((y & ~x).sum())} only by the second, p = {p:.2g}")
        print(text)


def account(player, games, seed):
    '''
    Where the losses come from. While Pacman has no power (or in its last moves, which the player computes), let V be
    the table's value of a position (the best probability of escaping), E that of the move played, and V' the value of
    the next position (0 if he is caught, 1 if he gets the power or wins). The table says E = mean of 0.01 + 0.99 V'
    (the escape game stops with probability 0.01). From one position to the next,
        V - V' = (V - E) + (E - 0.01 - 0.99 V') + 0.01 (1 - V'),
    so, added over the moves without power, the losses are exactly the sum of four terms:
        start      1 - V at the first position without power (start of the game, end of the power)
        accepted   V - E: the best move was not played
        surprise   E - 0.01 - 0.99 V': 0 on average if the ghosts move as in the table
        horizon    0.01 (1 - V'): the danger after the end of the escape game
    Returns the records of the games, with their four terms ("start", ...) and "ghosts_eaten".
    '''
    from cpp.escape import GAMMA
    power_moves = max(1, player.config.escape.power_moves)
    recs, starts = player.play(batches(games), seed), player.starts(batches(games), seed)
    for r, (game, _) in zip(recs, starts):
        game, x, before = game.copy(), np.zeros(4), None  # before: E of the last move, if it was made without power
        for m in r["actions"]:
            if game.get_state()["power_credit"] > power_moves:
                v, e = 1., None
            else:
                p = player.escape_table.escape(game, power_moves)
                v, e = max(p), p[m]
            if before is not None:
                x[2] += before - (1 - GAMMA) - GAMMA * v
                x[3] += (1 - GAMMA) * (1 - v)
            elif e is not None:
                x[0] += 1 - v
            if e is not None:
                x[1] += v - e
            before = e
            game.step(m)
        if before is not None and not r["aborted"]:
            v = 0. if r["lost"] else 1.
            x[2] += before - (1 - GAMMA) - GAMMA * v
            x[3] += (1 - GAMMA) * (1 - v)
        r.update(zip(TERMS, x.tolist()), ghosts_eaten=game.get_state()["n_ghosts_eaten"])
    return recs


def risks(a):
    '''
    The account of the losses of each player and checkpoint. The surprise is 0 on average, so the three other terms
    (and the games not finished) measure the strength of a player with much less noise than his losses.
    Not for a player that searches several moves ahead (plan > 1): the table does not know the power cookies, so a run
    to one of them counts as an accepted risk, and the surprise is then far below 0. Count his losses (play).
    '''
    first = None
    for checkpoint in a.checkpoint:
        for name in a.players:
            recs = account(make_player(name, checkpoint, a.threads, a.game), a.games, a.seed)
            n, lost = len(recs), sum(r["lost"] for r in recs)
            print(f"{os.path.basename(checkpoint)}, {name}, {n} games, {lost} lost:")
            for k in TERMS:
                x = np.array([r[k] for r in recs])
                print(f"  {k:9s} {x.sum():7.1f} losses (+/- {1.96 * x.std() * n ** 0.5:.1f}), {100 * x.mean():.2f}% of the games")
            aborted = np.array([r["aborted"] for r in recs], float)
            expected = np.array([r["start"] + r["accepted"] + r["horizon"] for r in recs])
            error = lambda x: 196 * x.std() / n ** 0.5
            print(f"  without the surprise: {100 * expected.mean():.2f}% lost (+/- {error(expected):.2f}), "
                  f"{100 * aborted.mean():.2f}% not finished, {np.mean([r['moves'] for r in recs]):.0f} moves and "
                  f"{np.mean([r['ghosts_eaten'] for r in recs]):.2f} ghosts eaten per game")
            bad = expected + aborted
            if first is None:
                first = bad
            else:
                d = first - bad
                print(f"  against the first: {100 * d.mean():+.2f} points (+/- {error(d):.2f})", flush=True)
            if a.out:
                with open(a.out, "a") as f:
                    f.writelines(json.dumps({"checkpoint": os.path.basename(checkpoint), "player": name,
                        **{k: r[k] for k in ("seed", "lost", "aborted", "moves", "ghosts_eaten")},
                        **{k: round(r[k], 6) for k in TERMS}}) + "\n" for r in recs)


def decision(seed=210020, move=201, first=210001, threads=2):
    '''A position of a game that the network plays alone (batches of 10 games from 'first'): what the network wants
    and what the table says. Returns (Pacman, {ghost: cell}, the network's probabilities, those of escaping, the
    move played, the moves left before the end of the game).'''
    import torch
    from cpp.escape import load_table
    player = make_player("agent", threads=threads, game=game)
    table = load_table(player.agent.pacman_envs[0])
    k = (seed - first) // 10 * 10
    batch = [range(k, k + 10)]
    record = player.play(batch, first)[seed - first - k]
    game = player.starts(batch, first)[seed - first - k][0].copy()
    images = []
    for m in record["actions"][:move]:
        images = [np.array(game.feature_image())]
        game.step(m)
    images.append(np.array(game.feature_image()))
    with torch.no_grad():
        logits = player.agent.A2C.a2c_net(torch.from_numpy(np.concatenate(images)[None]))[0]
    state = game.get_state()
    return (tuple(state["pacman"]), {g["id"]: tuple(g["pos"]) for g in state["ghosts"]},
            torch.softmax(logits, 1)[0].numpy(), np.array(table.escape(game)), record["actions"][move],
            len(record["actions"]) - move)


def survive(a, moves=400):
    '''Pacman only escapes, on a board without power cookies: what the table predicts and what happens.'''
    player = make_player(PRICES, a.checkpoint[0], 1, a.game)
    rng, predicted, happened, total, caught = np.random.RandomState(0), [], [], 0, 0
    for g in range(a.games):
        game = player.starts([[g]], a.seed)[0][0].copy()
        state = game.get_state()
        state["power_cookies"] = []
        game.set_state(state)
        last, alive = rng.geometric(0.01), True           # (the number of moves of the table's definition)
        predicted.append(max(player.escape_table.escape(game)))
        for n in range(1, moves + 1):
            game.step(int(np.argmax(player.escape_table.escape(game))))
            if game.get_state()["dead"]:
                alive = False
                break
        happened.append(alive or n > last)
        total, caught = total + n, caught + (not alive)
    print(f"{a.games} games of at most {moves} moves: caught {caught} times in {total} moves. Not caught during 100 "
          f"moves on average (geometric law): predicted {np.mean(predicted):.4f}, observed {np.mean(happened):.4f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["play", "summary", "risks", "survive"])
    p.add_argument("files", nargs="*")
    p.add_argument("--players", nargs="+", default=[PRICES])
    p.add_argument("--games", type=int, default=400)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--game", default="v2", help="v2 or v3")
    p.add_argument("--checkpoint", nargs="+", default=[CHECKPOINT])      # (several: risks only)
    p.add_argument("--out")
    a = p.parse_args()
    {"play": play, "summary": lambda a: summary(a.files), "risks": risks, "survive": survive}[a.what](a)
