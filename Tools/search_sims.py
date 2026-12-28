'''
What limits the fair search? One network, the same games, several variants of the search (the
C++ engine). A variant is MODEL:SIMS:HORIZON[:BATCH[:FLAGS[:PENALTY[:JUDGE[:EXITS]]]]]:
    MODEL    learned (the ghost model learnt from watched games, --ghost-model: the fair search),
             another learnt model's .npz file (named by its file name without .npz in the
             results), or exact (the ghosts' own rules: not a fair player, a measurement of what
             a perfect ghost model would bring);
    SIMS     the simulations per search;
    HORIZON  the moves of each rollout before the network's value ends it;
    BATCH    the simulations of a wave (default 1): they descend together, with virtual losses,
             and their positions are evaluated in one call of the network (faster, and a
             slightly different search);
    FLAGS    letters: q, the move played is the one of highest mean value, not the most visited
             (in one wave, the visits are chosen before any result is known); f, each
             simulation adds one visit to each node of its path (the corrected count; without
             f, the earlier count, which gives the nodes below the root about twice the visits
             of the simulations through them: see pacman_mcts.MCTS, count_once); p, a move not
             yet tried gets the mean value of its parent instead of 0 (MCTS, untried);
    PENALTY  the penalty of a capture in the simulations (default, or 0: the game's, 35);
    JUDGE    "return" or "win": the ends of the rollouts are judged by the network of --judge
             (Tools/judge.py, cpp/play.py) and not by the value of the agent's network;
    EXITS    letters n, r and t: where the exit rule is used (cpp/play.py, Tools/exit_rule.py):
             the moves played without a search, the rollouts, the start of a search.
Examples: learned:400:10 against learned:100:10 asks whether the search is limited by its budget;
exact:100:10 whether by its ghost model; learned:100:20 whether by its short rollouts;
learned:100:10:1:f whether by the visit count; learned:25:10:1:fp by the value of untried moves.

The games are the batches of 10 games of Tools/mcts_eval.py (seeds SEED + i), played by groups of
--group batches, as Tools/search_nets.py plays them; the variants take turns, group by group, so
that a run stopped early still gives paired results. Each group is written to --out as soon as it
ends; a run started again skips the groups already played. --max-hours: no group is started that
would end after it (estimated from the variant's last group, or scaled from another variant's).

Reusing earlier runs (--reference, files of Tools/search_nets.py or of this script, the same
network, seeds, group size and device): the agent alone is replayed on all the games and the first
variant on the first group. If every one of these games ends as in the references (same software,
same device: the games are reproduced bit for bit), the references' games are used, and only the
games they lack are played. Otherwise every variant is played on every group.

Usage (from the repository's root; the C++ engine is built at the first run):
    python3 Tools/search_sims.py NET.pth [--variants learned:100:10 learned:400:10]
        [--games 2000] [--search-games 1300] [--seed 16001] [--reference A.jsonl B.jsonl]
        [--group 26] [--threads 2]
        [--device auto] [--max-hours 8.5] [--out search_sims.jsonl]
    python3 Tools/search_sims.py NET.pth --summary [--variants ...] [--reference ...] [--out ...]
'''
import sys, os, json, time, argparse, contextlib, io
from math import sqrt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "Tools"))
from search_nets import sign_test, load

AGENT = ("agent", 0, 0, 0, "", 0, "", "")


MODEL_FILES = {}   # the model files of the variants other than "learned" and "exact", by name


def parse(v):
    batch, choose, penalty, judge, exits = 1, "", 0, "", ""
    parts = v.split(":")
    if len(parts) == 8:
        exits = parts.pop()
        assert set(exits) <= set("nrt"), f"{v}: the last field holds only the letters n, r and t"
        exits = "".join(c for c in "nrt" if c in exits)
    if len(parts) == 7:
        judge = parts.pop()
        assert judge in ("", "return", "win"), f"{v}: the judge is return or win"
    if len(parts) == 6:
        penalty = int(parts.pop())
    if len(parts) == 5:
        model, sims, horizon, batch, choose = parts
        assert set(choose) <= set("fpq"), f"{v}: the fifth field holds only the letters f, p and q"
        choose = "".join(c for c in "fpq" if c in choose)
    elif len(parts) == 4:
        model, sims, horizon, batch = parts
    else:
        model, sims, horizon = parts
    if model.endswith(".npz"):
        name_ = os.path.splitext(os.path.basename(model))[0]
        MODEL_FILES[name_] = model
        model = name_
    assert model in ("learned", "exact") or model in MODEL_FILES, f"unknown ghost model {model}"
    return (model, int(sims), int(horizon), int(batch), choose, penalty, judge, exits)


def name(key):
    if key == AGENT:
        return "agent alone"
    model, sims, horizon, batch, choose, penalty, judge, exits = key
    return (f"{model} {sims} sims h{horizon}" + (f" b{batch}" if batch > 1 else "")
            + (" counted once" if "f" in choose else "")
            + (" untried=parent" if "p" in choose else "") + (" by value" if "q" in choose else "")
            + (f" penalty {penalty}" if penalty else "")
            + (f" judge={judge}" if judge else "") + (f" exits={exits}" if exits else ""))


def key_of(r):
    '''The variant of a record; the older files had no model (learned) or horizon (10), and the
    files of Tools/search_nets.py no sims (100).'''
    if r["config"] == "agent":
        return AGENT
    return (r.get("model") or "learned", r.get("sims") or 100, r.get("horizon") or 10,
            r.get("batch_size") or 1,
            ("f" if r.get("count_once") else "") + ("p" if r.get("untried") == "parent" else "")
            + ("q" if r.get("choose") == "value" else ""), r.get("penalty") or 0, r.get("judge") or "",
            r.get("exits") or "")


def records(net, paths):
    '''{variant: {seed: record}} for the network, from one or several files.'''
    out = {}
    for path in paths:
        for r in load(path):
            if r["net"] == net:
                out.setdefault(key_of(r), {})[r["seed"]] = r
    return out


def check(new, ref, base):
    '''The games of the agent alone and of the first variant replayed: (same, compared).'''
    same = n = 0
    for key in (AGENT, base):
        for s, r in new.get(key, {}).items():
            if s in ref.get(key, {}):
                n += 1
                same += r["won"] == ref[key][s]["won"]
    return same, n


def paired(a, b, seeds):
    '''x: won only by a; y: won only by b; mean difference of a - b and its 95% interval (points).'''
    x = sum(a[s]["won"] and not b[s]["won"] for s in seeds)
    y = sum(b[s]["won"] and not a[s]["won"] for s in seeds)
    n = len(seeds)
    d = (x - y) / n
    se = sqrt(max((x + y) / n - d * d, 0) / n)
    return x, y, 100 * d, 100 * 1.96 * se


def merged(net, out, references, base):
    '''The games of each player, with the references' games if they were reproduced.'''
    new = records(net, [out])
    ref = records(net, references)
    same, n = check(new, ref, base)
    reproduced = n > 0 and same == n
    res = {k: dict(v) for k, v in new.items()}
    if reproduced:
        for key, games in ref.items():
            for s, r in games.items():
                res.setdefault(key, {}).setdefault(s, r)
    return res, same, n, reproduced


def summary(net, out, references, variants):
    res, same, n, reproduced = merged(net, out, references, variants[0])
    if references:
        print(f"Reproduction of {', '.join(references)}: {same} of {n} replayed games end as there"
              + (" (reproduced: their games are used)" if reproduced else
                 " (NOT reproduced: only the games of this run are used)"))
    keys = [k for k in [AGENT] + variants if k in res]
    if len(keys) < 2:
        print("not enough games")
        return
    seeds = sorted(set.intersection(*(set(res[k]) for k in keys)))
    n = len(seeds)
    if not n:
        print("no game played by all of: " + ", ".join(name(k) for k in keys))
        return
    print(f"{n} games played by all of: " + ", ".join(name(k) for k in keys))
    for k in keys:
        g = [res[k][s] for s in seeds]
        w = sum(r["won"] for r in g)
        se = 100 * sqrt(w / n * (1 - w / n) / n)
        extra = ""
        if k != AGENT:
            searches = sum(r["searches"] for r in g)
            extra = (f"; {searches / n:.0f} searches per game, "
                     f"{100 * sum(r['changed'] for r in g) / max(searches, 1):.1f}% of their moves "
                     f"changed")
        print(f"  {name(k):>24s}: won {w}/{n} = {100 * w / n:.1f}% (+/- {se:.1f}){extra}")
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[j], keys[i]
            x, y, d, h = paired(res[a], res[b], seeds)
            print(f"  {name(a)} against {name(b)}: {x} games won only by the first, {y} only by "
                  f"the second, p = {sign_test(x, y):.3g}; difference {d:+.1f} points (95%: "
                  f"{d - h:+.1f} to {d + h:+.1f})")
            q = (x + y) / n
            print(f"      with {100 * q:.0f}% of the games ending differently, a true difference "
                  f"of {100 * 1.96 * sqrt(q / n):.1f} points is found significant half the time, "
                  f"{100 * 2.8 * sqrt(q / n):.1f} points four times in five")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--variants", nargs="+", default=["learned:100:10", "learned:400:10"])
    p.add_argument("--games", type=int, default=2000)
    p.add_argument("--search-games", type=int, default=0,
                   help="> 0: the searches play only the first games (the agent alone plays all, "
                        "as in the references: the number of games played at once can change the "
                        "network's last bits on a GPU)")
    p.add_argument("--seed", type=int, default=16001)
    p.add_argument("--frames", type=int, default=2)
    p.add_argument("--ghost-model", default=os.path.join(ROOT, "Trainings/ghost_model_v2.npz"))
    p.add_argument("--reference", nargs="*", default=[])
    p.add_argument("--check", choices=["search", "agent"], default="search",
                   help="what is replayed to check the references: the agent alone and the first "
                        "variant on the first group (search), or the agent alone only (agent: "
                        "cheaper, the network's outputs on the device, not the search's code)")
    p.add_argument("--group", type=int, default=26, help="batches of 10 games played at once")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", default="auto")
    p.add_argument("--judge", default=os.path.join(ROOT, "Trainings/A2C/PPO_v2/judge_run20.pth"),
                   help="the network of the variants with a JUDGE")
    p.add_argument("--sparse", action="store_true",
                   help="on the CPU, the fast evaluation of the network (cpp/src/sparse_net.cpp), the "
                        "one of pacman_play.py --realtime, for all the players. The games differ from "
                        "those played with LibTorch: use it without --reference")
    p.add_argument("--max-hours", type=float, default=0)
    p.add_argument("--out", default="search_sims.jsonl")
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    variants = [parse(v) for v in a.variants]
    net = os.path.splitext(os.path.basename(a.checkpoint))[0]
    if a.summary:
        summary(net, a.out, a.reference, variants)
        return
    import torch
    torch.set_num_threads(1)
    from pacman_training import GAMES
    from pacman_env import PacmanEnvironment
    from pacman_agents import A2C_PacmanAgent
    from cpp.play import CppPlayer
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    t0 = time.time()
    env = PacmanEnvironment(GAMES["v2"])
    with contextlib.redirect_stdout(io.StringIO()):
        agent = A2C_PacmanAgent([env], n_frames=a.frames)
        agent.load(a.checkpoint)
    if a.sparse and (device != "cpu" or a.reference):
        sys.exit("--sparse is for the CPU (--device cpu), without --reference")
    have = {k: set(v) for k, v in records(net, [a.out]).items()}   # a run started again skips them

    def play(key, firsts):
        model, sims, horizon, batch, choose, penalty, judge, exits = key
        player = CppPlayer(agent, ghost_model=None if key == AGENT else
                           ("exact" if model == "exact" else "learned"),
                           ghost_model_file=MODEL_FILES.get(model, a.ghost_model),
                           sims=sims or 100, horizon=horizon or 10, batch=batch or 1,
                           choose="value" if "q" in choose else "visits",
                           count_once="f" in choose,
                           untried="parent" if "p" in choose else "zero", penalty=penalty or None,
                           judge=a.judge if judge else None, judge_weights=judge or None, exits=exits,
                           lanes=a.threads if a.sparse else 10 * len(firsts), threads=a.threads,
                           device=device, sparse=a.sparse)
        t = time.time()
        recs = player.play([range(k, min(k + 10, a.games)) for k in firsts], a.seed)
        with open(a.out, "a") as f:
            for r in recs:
                f.write(json.dumps({"net": net, "config": "agent" if key == AGENT else "search",
                                    "model": None if key == AGENT else model, "sims": sims,
                                    "horizon": horizon, "batch_size": batch,
                                    "choose": "value" if "q" in choose else "visits",
                                    "count_once": "f" in choose,
                                    "untried": "parent" if "p" in choose else "zero",
                                    "sparse": a.sparse, "penalty": penalty, "judge": judge, "exits": exits,
                                    "batch": (r["game"] - 1) // 10 * 10,
                                    "seed": r["seed"], "won": bool(not r["lost"] and not r["aborted"]),
                                    "searches": r["searches"], "changed": r["changed"]}) + "\n")
                have.setdefault(key, set()).add(r["seed"])
        won = sum(not r["lost"] and not r["aborted"] for r in recs)
        print(f"[{(time.time() - t0) / 60:.0f} min] {name(key)}, games {firsts[0] + 1}-"
              f"{min(firsts[-1] + 10, a.games)}: won {won}/{len(recs)}, "
              f"{sum(r['searches'] for r in recs)} searches, {time.time() - t:.0f} s", flush=True)
        return time.time() - t

    def missing(key, g):
        return [k for k in g
                if not all(a.seed + i in have.get(key, ()) for i in range(k, min(k + 10, a.games)))]

    speed = {}   # seconds per game and simulation of each variant, from its last group

    def run(key, g):
        todo = missing(key, g)
        if not todo:
            return True
        if key != AGENT and a.max_hours:
            if key in speed:
                per = speed[key]
            elif speed:   # scaled from another variant, the rollouts' length counted in full
                k0, s0 = next(iter(speed.items()))
                per = s0 * key[2] / k0[2]
            else:
                per = 6. / 100 * key[2] / 10   # 6 s per game at 100 simulations, horizon 10 (T4)
            est = per * key[1] * 10 * len(todo)
            if time.time() - t0 + 1.1 * est > a.max_hours * 3600:
                print(f"Stopping: the next group ({name(key)}) would end after {a.max_hours} h",
                      flush=True)
                return False
        dt = play(key, todo)
        if key != AGENT:
            speed[key] = dt / (key[1] * 10 * len(todo))
        return True

    batches = list(range(0, a.games, 10))
    sb = [k for k in batches if not a.search_games or k < a.search_games]
    groups = [sb[i:i + a.group] for i in range(0, len(sb), a.group)]
    run(AGENT, batches)                  # the agent alone, all the games at once
    if a.reference:
        if a.check == "search" and not run(variants[0], groups[0]):
            return summary(net, a.out, a.reference, variants)
        ref = records(net, a.reference)
        same, n = check(records(net, [a.out]), ref, variants[0])
        reproduced = n > 0 and same == n
        print(f"Reproduction of the references: {same} of {n} games end as there; "
              + ("their games are used" if reproduced else "every variant is played on every group"),
              flush=True)
        if reproduced:
            for key, games in ref.items():
                have.setdefault(key, set()).update(games)
    for g in groups:
        for key in variants:
            if not run(key, g):
                return summary(net, a.out, a.reference, variants)
    summary(net, a.out, a.reference, variants)


if __name__ == "__main__":
    main()
