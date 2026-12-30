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
    S = N + 1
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
        np.array([N, K], np.int32).tofile(f)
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
    V = np.ones((N, S, S, S))                                                          # [p][g0][g1][g2]
    for _ in range(sweeps):
        new = np.zeros_like(V)
        for p in range(N):
            for q in moves[p, :3]:
                ok = np.arange(S) != q
                free = V[q] * ok[:, None, None] * ok[None, :, None] * ok[None, None, :]
                free = free * (np.arange(S) != p)[:, None, None]                       # (ghost 0 moves before Pacman)
                E = np.einsum("ax,by,cz,xyz->abc", P[0, p], P[1, q], P[2, q], free)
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
                        out = 0. if p == door else env.ghost_house_exit_prob
                        to, cum = model.distribution(env, g, door, None, sit)
                        laws.append([(N, 1 - out)] + [(index[c], out * w) for c, w in zip(to, np.diff(cum, prepend=0.))])
                e = 0.
                if not any(g in places and places[g][0] == q for g in (1, 2)):
                    e = sum(w0 * w1 * w2 * V[index[q], g1, g2, g0] / 65535.
                            for g0, w0 in laws[0] if g0 not in (index[p], index[q])
                            for g1, w1 in laws[1] if g1 != index[q] for g2, w2 in laws[2] if g2 != index[q])
                assert got[a] == pytest.approx(e, abs=1e-5)
                checked += 1
        env.step(actions[np.random.randint(5)])
    assert checked > 300
