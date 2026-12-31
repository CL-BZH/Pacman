'''
Checks of the escape table (cpp/escape.py, cpp/escape_solve.cpp, cpp/src/escape.cpp):
    python3 -m pytest tests/test_escape.py -q
'''
import os, subprocess, sys
import numpy as np
import pytest
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


@pytest.fixture(scope="module")
def env():
    from pacman_env import PacmanEnvironment
    from pacman_training import GAMES
    return PacmanEnvironment(GAMES["v2"])


def test_solver(tmp_path):
    '''The program gives the values of plain value iteration, written term by term, on a small random game.'''
    rng, N, K, gamma, sweeps = np.random.RandomState(0), 5, 6, 0.9, 200
    S, door = N + 1, 2
    moves = np.full((N, 5), -1, np.int32)
    for p in range(N):
        q = rng.permutation(N)[:3]
        moves[p, :3] = q
    nxt, prob = np.zeros((3, N, S, K), np.int32), np.zeros((3, N, S, K), np.float32)
    for g in range(3):
        for p in range(N):
            for s in range(S):
                k = rng.randint(1, 4)
                nxt[g, p, s, :k] = rng.permutation(S)[:k]
                prob[g, p, s, :k] = rng.dirichlet(np.ones(k))
    with open(tmp_path / "t.bin", "wb") as f:
        np.array([N, K, door], np.int32).tofile(f)
        for x in (moves, nxt, prob):
            x.tofile(f)
    program = str(tmp_path / "solve")
    subprocess.run([os.environ.get("CXX", "c++"), "-O2", "-std=c++17", "-pthread",
                    os.path.join(REPO, "cpp", "escape_solve.cpp"), "-o", program], check=True)
    subprocess.run([program, str(tmp_path / "t.bin"), str(tmp_path / "v.bin"), str(gamma), str(sweeps), "2"], check=True)
    got = np.fromfile(tmp_path / "v.bin", np.uint16).reshape(N, S, S, S) / 65535.      # [p][g1][g2][g0]

    P = np.zeros((3, N, S, S))
    for g in range(3):
        for p in range(N):
            for s in range(S):
                for k in range(K):
                    P[g, p, s, nxt[g, p, s, k]] += prob[g, p, s, k]
    from_door = P.copy()                  # Pacman on the door: a ghost of the house (place N) catches him if it leaves,
    from_door[:, :, N] = 0.               # so that only its first move, to stay, is left
    for g in range(3):
        for p in range(N):
            from_door[g, p, N, nxt[g, p, N, 0]] = prob[g, p, N, 0]
    V = np.ones((N, S, S, S))                                                          # [p][g0][g1][g2]
    for _ in range(sweeps):
        new = np.zeros_like(V)
        for p in range(N):
            for q in moves[p, :3]:
                ok = np.arange(S) != q
                free = V[q] * ok[:, None, None] * ok[None, :, None] * ok[None, None, :]
                free = free * (np.arange(S) != p)[:, None, None]                       # (ghost 0 moves before Pacman)
                P12 = from_door if p == door else P
                E = np.einsum("ax,by,cz,xyz->abc", P[0, p], P12[1, q], P12[2, q], free)
                E = E * ok[None, :, None] * ok[None, None, :]                          # (Pacman walks onto 1 or 2)
                new[p] = np.maximum(new[p], E)
        V = (1 - gamma) + gamma * new
    assert np.abs(got.transpose(0, 3, 1, 2) - V).max() < 1e-4


def test_transitions(env):
    '''The ghosts' moves are probabilities, and a move leads to a neighbouring cell (or the same).'''
    from cpp.escape import transitions, cells_of, GHOST_MODEL
    from ghost_model import GhostModel
    moves, nxt, prob = transitions(env, GhostModel.load(GHOST_MODEL))
    cells = cells_of(env)
    N = len(cells)
    assert N == 163 and np.allclose(prob.sum(-1), 1., atol=1e-5) and (prob >= 0).all()
    assert (moves[:, 0] >= 0).all()
    distance = env.maze_distances()
    for s in range(0, N, 7):
        for k in range(6):
            if prob[1, 3, s, k] > 0:
                assert distance[cells[s]][cells[nxt[1, 3, s, k]]] <= 1


def test_escape(env):
    '''EscapeTable.escape, term by term in Python, on positions of a game (if the table has been computed).'''
    from cpp import bridge, escape
    if not os.path.isfile(escape.TABLE):
        pytest.skip("no escape table (python3 -m cpp.escape)")
    from cpp.build import load
    from ghost_model import GhostModel, situation
    pc, model, cells = load(), GhostModel.load(escape.GHOST_MODEL), escape.cells_of(env)
    N, index = len(cells), {c: i for i, c in enumerate(cells)}
    V = np.memmap(escape.TABLE, np.uint16, "r", shape=(N, N + 1, N + 1, N + 1))
    table, checked = escape.load_table(env), 0
    door = tuple(int(c) for c in env.map.house_door)
    np.random.seed(3)
    env.reset()
    actions = list(env.actions)
    for _ in range(300):
        if env.end:
            env.reset()
        if env.power_credit == 0 and env.ghosts:
            got = table.escape(bridge.game_from_env(pc, env))
            for a, action in enumerate(actions):
                sit = situation(env, action)
                p, q = sit[0], sit[1]
                if q in [tuple(c) for c in env.power_cookies]:
                    continue
                places = {g.id: (tuple(int(c) for c in g.pos), g.heading) for g in env.ghosts}
                laws = []
                for g in range(3):
                    if g in places:
                        to, cum = model.distribution(env, g, *places[g], sit)
                        laws.append([(index[c], w) for c, w in zip(to, np.diff(cum, prepend=0.))])
                    else:
                        out = env.ghost_house_exit_prob
                        laws.append([(N, 1 - out)])
                        if p != door and (g == 0 or q != door):      # (otherwise, Pacman is caught if it leaves)
                            to, cum = model.distribution(env, g, door, None, sit)
                            laws[-1] += [(index[c], out * w) for c, w in zip(to, np.diff(cum, prepend=0.))]
                e = 0.
                if not any(g in places and places[g][0] == q for g in (1, 2)):
                    e = sum(w0 * w1 * w2 * V[index[q], g1, g2, g0] / 65535.
                            for g0, w0 in laws[0] if g0 not in (index[p], index[q])
                            for g1, w1 in laws[1] if g1 != index[q] for g2, w2 in laws[2] if g2 != index[q])
                assert got[a] == pytest.approx(e, abs=1e-5)
                checked += 1
        env.step(actions[np.random.randint(5)])
    assert checked > 300


def test_escape_power(env):
    '''The last moves of Pacman's power (EscapeTable.escape with power_moves = 2), term by term in Python.'''
    from cpp import bridge, escape
    if not os.path.isfile(escape.TABLE):
        pytest.skip("no escape table (python3 -m cpp.escape)")
    from cpp.build import load
    from ghost_model import GhostModel, situation
    from pacman_search import neighbour_cells
    pc, model, cells = load(), GhostModel.load(escape.GHOST_MODEL), escape.cells_of(env)
    N, index = len(cells), {c: i for i, c in enumerate(cells)}
    V = np.memmap(escape.TABLE, np.uint16, "r", shape=(N, N + 1, N + 1, N + 1))
    table, HOUSE = escape.load_table(env), "house"
    cell = lambda c: tuple(int(v) for v in c)
    number = lambda c: N if c == HOUSE else index[c]

    def law(g, place, heading, sit):
        '''{cell: probability} for the move of ghost g; heading "any": the average over its possible directions.'''
        if place == HOUSE:
            return {HOUSE: 1.}
        headings = [heading] if heading != "any" else \
            [env.headings[(place[0] - c[0], place[1] - c[1])] for c in neighbour_cells(env, place) if c != place]
        out = {}
        for h in headings:
            to, cum = model.distribution(env, g, place, h, sit)
            for c, w in zip(to, np.diff(cum, prepend=0.)):
                out[cell(c)] = out.get(cell(c), 0.) + w / len(headings)
        return out

    def after(p, q, places, headings, credit, first):
        '''The probability of escaping if Pacman goes from p to q with 'credit' moves of power left.'''
        cookie = q in [cell(c) for c in env.power_cookies]
        power, laws = credit > 1 or cookie, []
        for g in range(3):
            if g > 0 and places[g] == q:                       # Pacman arrives on it
                laws.append({HOUSE: 1.} if credit > 1 else {})
                continue
            sit = (p, q, True, power) if first else ((p, p) if g == 0 else (q, q)) + (True, power)
            out = {}
            for c, w in law(g, places[g], headings[g], sit).items():
                if (g == 0 and (c == p or (c == q and credit > 1))) or (g > 0 and c == q and power):
                    c = HOUSE                                  # eaten
                elif c == q:
                    continue                                   # Pacman is caught
                out[c] = out.get(c, 0.) + w
            laws.append(out)
        total = 0.
        for c0, w0 in laws[0].items():
            for c1, w1 in laws[1].items():
                for c2, w2 in laws[2].items():
                    if cookie:
                        v = 1.
                    elif credit == 1:
                        v = V[index[q], number(c1), number(c2), number(c0)] / 65535.
                    else:
                        v = max(after(q, t, (c0, c1, c2), ("any",) * 3, credit - 1, False)
                                for t in {cell(c) for c in neighbour_cells(env, q)} | {q})
                    total += w0 * w1 * w2 * v
        return total

    np.random.seed(5)
    env.reset()
    actions, checked = list(env.actions), {1: 0, 2: 0}
    while min(checked.values()) < 12:
        if env.end:
            env.reset()
        near = [g for g in env.ghosts if env.maze_distances()[cell(g.pos)][cell(env.current_pacman_pos)] < 6]
        if env.power_credit in checked and near and checked[env.power_credit] < 12:
            got = table.escape(bridge.game_from_env(pc, env), 2)
            ghosts = {g.id: (cell(g.pos), g.heading) for g in env.ghosts}
            places = tuple(ghosts[g][0] if g in ghosts else HOUSE for g in range(3))
            headings = tuple(ghosts[g][1] if g in ghosts else None for g in range(3))
            for a, action in enumerate(actions):
                p, q = situation(env, action)[:2]
                assert got[a] == pytest.approx(after(cell(p), cell(q), places, headings, env.power_credit, True), abs=1e-5)
            checked[env.power_credit] += 1
        env.step(actions[np.random.randint(5)])


def test_guide(env):
    '''The guide is the rule: the same move, and the terms of its definition (cpp/src/escape.hpp).'''
    from cpp import bridge, escape
    if not os.path.isfile(escape.TABLE):
        pytest.skip("no escape table (python3 -m cpp.escape)")
    from cpp.escape import Guide
    guide, rng = Guide(env), np.random.RandomState(0)
    pc, rule = guide.pc, guide.rule
    np.random.seed(4)
    env.reset()
    actions, distance, hunted = list(env.actions), env.maze_distances(), 0
    for _ in range(400):
        if env.end:
            env.reset()
        got, game, probs = np.array(guide(env)), bridge.game_from_env(pc, env), rng.dirichlet(np.ones(5))
        assert got.max() == 0. and pc.escape_rule(game, 0, list(probs), rule) == np.argmax(got + np.log(probs))
        hurry, score = min(4., max(0.25, env.n_steps / rule.patience)), []
        for a, e in enumerate(rule.table.escape(game, rule.power_moves)):
            there = bridge.game_from_env(pc, env)
            state = there.get_state()
            q = tuple(int(c) for c in game.target(a))
            state["pacman"] = q
            there.set_state(state)
            s = np.log(max(e, 1e-9)) - hurry * rule.walk * pc.walk_left(there)
            if env.power_credit > rule.power_moves:
                p = tuple(int(c) for c in env.current_pacman_pos)
                for g in env.ghosts:
                    x = tuple(int(c) for c in g.pos)
                    if distance[p][x] <= env.power_credit and distance[q][x] < distance[p][x]:
                        s, hunted = s + rule.hunt, hunted + 1
            score.append(s / (hurry * rule.network))
        assert got == pytest.approx(np.array(score) - max(score), abs=2e-2)
        env.step(actions[int(np.argmax(got))])
    assert hunted > 20


def test_training_with_guide(env):
    '''The policy that plays and the policy that is updated are the same one: softmax(logits + guide).'''
    import torch
    from algorithms import A2C
    torch.manual_seed(0)
    a2c = A2C((4, 13, 13), 5, ppo_epochs=1, n_minibatches=1, device="cpu")
    states = np.random.RandomState(0).rand(64, 4, 13, 13).astype(np.float32)
    guide = -np.random.RandomState(1).exponential(3., (64, 5)).astype(np.float32)
    actions, log_probs, values = a2c.act(states, guide=guide)
    logits = a2c.a2c_net(torch.from_numpy(states))[0].detach().numpy() + guide
    expected = logits - np.log(np.exp(logits).sum(1, keepdims=True))
    assert log_probs == pytest.approx(expected[np.arange(64), actions], abs=1e-5)
    assert (a2c.act(states, stochastic=False, guide=guide)[0] == logits.argmax(1)).all()
    stats = a2c.update(states, actions, log_probs, np.random.RandomState(2).randn(64).astype(np.float32),
                       values, guide=guide)
    assert abs(stats["approx_kl"]) < 1e-6 and stats["clip_frac"] == 0.


def test_door(env):
    '''A ghost that leaves the house while Pacman stands on its door catches him: in the game (Python and C++) and in
    the table. With pacman_blocks_door, nobody can leave.'''
    from cpp import bridge, escape
    from cpp.build import load
    pc = load()
    door, stay = tuple(int(c) for c in env.map.house_door), list(env.actions)[4]
    caught = {False: 0, True: 0}
    np.random.seed(0)
    for blocks in caught:
        for _ in range(600):
            env.reset()                                     # (the ghosts start in the house)
            env.pacman_blocks_door = blocks
            env.current_pacman_pos = door
            game = bridge.game_from_env(pc, env)
            env.step(stay)
            game.step(4)
            after = game.get_state()
            assert after["end"] == env.end and len(after["house_ghosts"]) == len(env.house_ghosts)
            assert tuple(after["pacman"]) == door
            caught[blocks] += env.end
            assert env.dead == env.end
    env.pacman_blocks_door = False
    assert caught[True] == 0 and abs(caught[False] / 600 - (1 - 0.9 ** 3)) < 0.06
    if not os.path.isfile(escape.TABLE):
        pytest.skip("no escape table (python3 -m cpp.escape)")
    env.reset()
    env.current_pacman_pos = door
    escaping = np.array(escape.load_table(env).escape(bridge.game_from_env(pc, env)))
    assert (escaping < 0.9 ** 3 + 1e-6).all()
