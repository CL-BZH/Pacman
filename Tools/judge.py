'''
A judge of positions, learnt from the ends of the real-time player's games (Tools/search_games.py), to be
used at the end of the search's rollouts in place of the network's value (cpp/play.py, judge=).

    python3 Tools/judge.py learn GAMES.jsonl... --out JUDGE.pth [--epochs 3 --held 480]

The judge starts from the network (same layers); its last layer has 5 outputs: the logits of the
probabilities that Pacman is caught within 10, 20 and 40 moves and that he loses the game, and the
discounted return (the rewards of the rest of the game, gamma = 0.99, times 0.1 as the network's
value). It is saved as a network whose 5 'actions' are these outputs. --held games are kept out of the
training; on them, for the value of the network and for the judge:

    AUC   the probability that, of two positions, one followed by a capture (within 10, 20, 40 moves,
          or before the end of the game) and one not, the first is judged the more dangerous (0.5:
          chance, 1: always); among all the positions, and among those with a ghost within 6 cells
    R2    the share of the variance of the return that is explained
'''
import sys, os, time, copy, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "Tools"))
import numpy as np
import torch
import torch.nn.functional as F

HORIZONS = (10, 20, 40)
PLANES, ROWS, COLUMNS = 8, 15, 17            # of one image; the last plane is the power left


def positions(a):
    '''Every position of the games: the image (7 planes of bits, and the power), the reward of the
    move played, the distance of the closest ghost, the number of the game; and the games lost.'''
    from lost_games import make_player
    from search_games import groups
    player = make_player(argparse.Namespace(checkpoint=a.checkpoint, ghost_model=a.ghost_model, sims=25, threads=1))
    here = player.pc.multinomial_skips_zero()
    bits, power, rewards, near, game, lost = [], [], [], [], [], []
    for path in a.games:
        for group in groups(path):
            for r, start in zip(group, player.starts([[r["seed"] for r in group]], 0)):
                player.pc.set_multinomial_skips_zero(r.get("skips_zero", True))
                g = start[0].copy()
                for m in r["actions"]:
                    image = np.asarray(g.feature_image()).reshape(PLANES, -1)
                    s = g.get_state()
                    row, column = s["pacman"]
                    bits.append(np.packbits(image[:-1] > 0))
                    power.append(image[-1, 0])
                    near.append(min((abs(h["pos"][0] - row) + abs(h["pos"][1] - column) for h in s["ghosts"]),
                                    default=99))
                    game.append(len(lost))
                    rewards.append(g.step(int(m)))
                assert g.get_state()["dead"] == r["lost"], f"game {r['seed']} is not rebuilt as it was"
                lost.append(r["lost"])
    player.pc.set_multinomial_skips_zero(here)
    return (np.array(bits), np.array(power, np.float32), np.array(rewards, np.float32),
            np.array(near), np.array(game), np.array(lost))


def auc(score, y):
    rank = np.argsort(np.argsort(score, kind="stable"))
    p = y.sum()
    return (rank[y].sum() - p * (p - 1) / 2) / (p * (len(y) - p))


def learn(a):
    from teacher_offline import load_agent
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    bits, power, rewards, near, game, lost = positions(a)
    n = len(game)
    first = np.r_[True, game[1:] != game[:-1]]
    end = np.r_[np.flatnonzero(first)[1:], n]
    to_go = end[game] - np.arange(n)                          # moves before the end of the game
    returns, g = np.zeros(n, np.float32), 0.
    for t in range(n - 1, -1, -1):
        g = 0.1 * rewards[t] + (0.99 * g if to_go[t] > 1 else 0.)
        returns[t] = g
    y = np.stack([lost[game] & (to_go <= h) for h in HORIZONS] + [lost[game]], axis=1)
    held = np.isin(game, rng.choice(len(lost), a.held, replace=False))
    print(f"{n} positions of {len(lost)} games, {lost.sum()} lost; {a.held} games held out", flush=True)
    previous = np.arange(n) - ~first

    def states(i):
        x = torch.empty(len(i), 2 * PLANES, ROWS, COLUMNS)
        size = (PLANES - 1) * ROWS * COLUMNS
        for c, j in ((0, previous[i]), (PLANES, i)):
            x[:, c:c + PLANES - 1] = torch.from_numpy(np.unpackbits(bits[j], axis=1)[:, :size].reshape(
                -1, PLANES - 1, ROWS, COLUMNS))
            x[:, c + PLANES - 1] = torch.from_numpy(power[j])[:, None, None]
        return x

    net = load_agent(a.checkpoint).A2C.a2c_net
    test = np.sort(rng.choice(np.flatnonzero(held), min(60000, held.sum()), replace=False))
    close = near[test] <= 6

    def on_test(f):
        with torch.no_grad():
            return torch.cat([f(states(test[i:i + 1000])) for i in range(0, len(test), 1000)]).numpy()

    def report(tag, danger, value):
        names = [f"{h} moves" for h in HORIZONS] + ["game lost"]
        s = ", ".join(f"{k} {auc(danger[:, i], y[test, i]):.3f} ({auc(danger[close, i], y[test[close], i]):.3f})"
                      for i, k in enumerate(names))
        r2 = 1 - ((value - returns[test]) ** 2).mean() / returns[test].var()
        print(f"{tag}: AUC (with a ghost near) {s}; R2 {r2:.3f}", flush=True)

    v = on_test(lambda x: net(x)[1])
    report("the network's value", np.repeat(-v[:, None], 4, axis=1), v)
    judge = copy.deepcopy(net)
    judge.policy = torch.nn.Linear(judge.policy.in_features, 5)
    judge.action_mirror = torch.arange(5)                     # (no output is mirrored)
    with torch.no_grad():
        judge.policy.bias[:4] = torch.logit(torch.tensor(y.mean(0), dtype=torch.float32))
        judge.policy.bias[4] = float(returns.mean())
    one_side = lambda x: judge.policy(judge.fc(judge.features(x)))
    parameters = [*judge.features.parameters(), *judge.fc.parameters(), *judge.policy.parameters()]
    opt = torch.optim.Adam(parameters, lr=a.lr, weight_decay=1e-5)
    rows = np.flatnonzero(~held)
    order = np.concatenate([rng.permutation(rows) for _ in range(int(np.ceil(a.epochs)))])
    steps, t0 = int(a.epochs * len(rows) / a.batch), time.time()
    Y, R = torch.from_numpy(y.astype(np.float32)), torch.from_numpy(returns)
    for k in range(steps):
        for q in opt.param_groups:
            q["lr"] = a.lr * min(1, (k + 1) / 200) * (0.5 + 0.5 * np.cos(np.pi * k / steps))
        j = order[k * a.batch:(k + 1) * a.batch]
        x = states(j)
        out = one_side(x.flip(-1) if k % 2 else x)            # (every other batch mirrored)
        loss = 4 * F.binary_cross_entropy_with_logits(out[:, :4], Y[j]) + 0.5 * F.mse_loss(out[:, 4], R[j])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.)
        opt.step()
        if (k + 1) % 1000 == 0 or k + 1 == steps:
            out = on_test(lambda x: judge(x)[0])
            report(f"judge, step {k + 1}/{steps} [{time.time() - t0:.0f} s]", out[:, :4], out[:, 4])
            torch.save(judge.state_dict(), a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("learn")
    c.add_argument("games", nargs="+")
    c.add_argument("--out", required=True)
    c.add_argument("--checkpoint", default=os.path.join(ROOT, "Trainings/A2C/PPO_v2/pacman_a2c_teacher_r3.pth"))
    c.add_argument("--ghost-model", default=os.path.join(ROOT, "Trainings/ghost_model_v3.npz"))
    c.add_argument("--epochs", type=float, default=3)
    c.add_argument("--held", type=int, default=480)
    c.add_argument("--batch", type=int, default=512)
    c.add_argument("--lr", type=float, default=3e-4)
    c.add_argument("--threads", type=int, default=os.cpu_count())
    learn(p.parse_args())
