'''
What would another round of teaching bring? A cheap look on the CPU, before the GPU training: a
copy of the network (the student) learns the search's targets (Tools/teacher_data.py) without
playing. Near the ghosts it follows the targets (weight 5 where the search overrides the network);
elsewhere it is held to the network's own policy. Part of the games is held out: how many of the
search's corrections does the student make in games it has not seen?

    far NET.pth OUT.npy [--games 400 --seed 60001]
        Positions without a ghost near, from the network's own games.
    train NET.pth FAR.npy OUT.pth DATA.npz... [--epochs 6 --lr 1e-4 --held 0.2 --max-positions N]
        Train the student and print, after each epoch, what it does on the held-out games.
    games N NET.pth NET.pth... [--seed 910001 --out FILE.npz]
        The networks alone on the same N games (C++ engine), each compared with those before it.

The share of corrections found in new games is close to the one of the full training (54% against
53% for the data of round 3), but the games won are not: that student won no more than run 6,
where run 20, trained by PPO on the same data, won 5.8 points more. Use the first, not the second,
to compare two rounds.
'''
import sys, os, time, random, argparse, contextlib, io
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "Tools"))
import numpy as np
import torch
import torch.nn.functional as F


def load_agent(path):
    from pacman_training import GAMES
    from pacman_env import PacmanEnvironment
    from pacman_agents import A2C_PacmanAgent
    with contextlib.redirect_stdout(io.StringIO()):
        agent = A2C_PacmanAgent([PacmanEnvironment(GAMES["v2"])], n_frames=2, device="cpu")
        agent.load(path)
    return agent


def far(a):
    import pacman_play as pp
    from pacman_mcts import MCTS
    agent = load_agent(a.net)
    env = agent.pacman_envs[0]
    near = MCTS(agent, n_simulations=1, horizon=10, ghost_model="exact").ghost_near
    kept = []
    for g in range(a.games):
        agent.weights = np.ones_like(agent.weights)
        state, n = pp.new_game(agent, a.seed + g), 0
        while not env.end and n < 800:
            n += 1
            _, action = agent.select_action(state, stockastic=env.n_ghosts_in_game == 0)
            if not (env.ghosts and near(env)) and random.random() < 0.7:
                kept.append(state[0].numpy().astype(np.float16))
            env.step(action)
            state = agent.observe(0)
    np.save(a.out, np.array(kept))
    print(f"{len(kept)} positions from {a.games} games saved to {a.out}")


def train(a):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    agent = load_agent(a.net)
    net = agent.A2C.a2c_net
    files = [np.load(f) for f in a.data]
    states, targets, changed, game = (np.concatenate([z[k] for z in files])
                                      for k in ("states", "targets", "changed", "game"))
    ids = np.unique(game)
    if a.max_positions:   # whole games, up to this many positions
        ids = rng.permutation(ids)
        ids = ids[np.cumsum([(game == i).sum() for i in ids]) <= a.max_positions]
        keep = np.isin(game, ids)
        states, targets, changed, game = states[keep], targets[keep], changed[keep], game[keep]
    held = np.isin(game, rng.choice(ids, int(len(ids) * a.held), replace=False))
    far_states = np.load(a.far)

    def logits(x):
        with torch.no_grad():
            return torch.cat([net(torch.as_tensor(x[i:i + 1024]).float())[0]
                              for i in range(0, len(x), 1024)])

    far_policy = F.softmax(logits(far_states), dim=1)
    before = logits(states[held]).argmax(1).numpy()
    t0 = time.time()

    def report(tag):
        moves, best, c = logits(states[held]).argmax(1).numpy(), targets[held].argmax(1), changed[held]
        j = rng.choice(np.flatnonzero(~held), 20000)
        seen = (logits(states[j]).argmax(1).numpy() == targets[j].argmax(1))[changed[j]].mean()
        new = moves != before
        right = (moves == best)[new].mean() if new.any() else 0
        print(f"{tag}: corrections made in new games {100 * (moves == best)[c].mean():.1f}% (in the "
              f"games trained on {100 * seen:.1f}%); moves changed near the ghosts "
              f"{100 * new.mean():.2f}%, {100 * right:.0f}% of them to the search's move "
              f"[{time.time() - t0:.0f} s]", flush=True)

    rows = np.flatnonzero(~held)
    weights = np.where(changed, 5., 1.).astype(np.float32)
    print(f"{len(rows)} positions, {changed[rows].sum()} corrections; held out: {held.sum()}, "
          f"{changed[held].sum()}; {len(far_states)} positions without a ghost near", flush=True)
    report("before")
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    steps, k = len(rows) // 256, 0
    for epoch in range(a.epochs):
        rng.shuffle(rows)
        for i in range(steps):
            for g in opt.param_groups:
                g["lr"] = a.lr * (1 - k / (a.epochs * steps))
            j = np.sort(rows[i * 256:(i + 1) * 256])
            f = rng.integers(0, len(far_states), 128)
            out, _ = net(torch.as_tensor(np.concatenate([states[j], far_states[f]])).float())
            log_p, w = F.log_softmax(out, dim=1), torch.as_tensor(weights[j])
            loss = -((torch.as_tensor(targets[j]) * log_p[:256]).sum(1) * w).sum() / w.sum()
            loss = loss - (far_policy[f] * log_p[256:]).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            k += 1
        report(f"epoch {epoch + 1}")
    agent.save(a.out)


def games(a):
    from cpp.play import CppPlayer
    from search_sims import paired
    from search_nets import sign_test
    won = {}
    for path in a.nets:
        recs = CppPlayer(load_agent(path), lanes=a.threads, threads=a.threads, sparse=True).play(
            [range(k, min(k + 10, a.n)) for k in range(0, a.n, 10)], a.seed)
        name = os.path.splitext(os.path.basename(path))[0]
        new = [{"won": bool(not r["lost"] and not r["aborted"])} for r in recs]
        print(f"{name}: {100 * np.mean([r['won'] for r in new]):.1f}% of {a.n} games", flush=True)
        for other, old in won.items():
            x, y, d, h = paired(new, old, range(a.n))
            print(f"    against {other}: {d:+.1f} points ({d - h:+.1f} to {d + h:+.1f}), "
                  f"p = {sign_test(x, y):.2g}", flush=True)
        won[name] = new
    if a.out:
        np.savez_compressed(a.out, seed=a.seed, **{k: np.array([r["won"] for r in v]) for k, v in won.items()})


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("far")
    c.add_argument("net")
    c.add_argument("out")
    c.add_argument("--games", type=int, default=400)
    c.add_argument("--seed", type=int, default=60001)
    c = sub.add_parser("train")
    c.add_argument("net")
    c.add_argument("far")
    c.add_argument("out")
    c.add_argument("data", nargs="+")
    c.add_argument("--epochs", type=int, default=6)
    c.add_argument("--lr", type=float, default=1e-4)
    c.add_argument("--held", type=float, default=0.2, help="share of the games held out")
    c.add_argument("--max-positions", type=int, default=0)
    c = sub.add_parser("games")
    c.add_argument("n", type=int)
    c.add_argument("nets", nargs="+")
    c.add_argument("--seed", type=int, default=910001)
    c.add_argument("--threads", type=int, default=2)
    c.add_argument("--out", default="")
    a = p.parse_args()
    {"far": far, "train": train, "games": games}[a.cmd](a)
