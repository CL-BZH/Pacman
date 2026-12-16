'''
Checks of the C++ engine (cpp/) against the Python code: each part must give exactly what the
Python code gives. Skipped if the module cannot be built (no C++20 compiler or no ninja).
    python3 -m pytest tests/test_cpp.py -q
'''
import os, sys
import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


@pytest.fixture(scope="module")
def pc():
    try:
        from cpp.build import load
        return load()
    except Exception as e:                      # no compiler, no ninja...
        pytest.skip(f"the C++ module cannot be built: {e}")


@pytest.fixture(scope="module")
def env():
    from pacman_training import GAMES
    from pacman_env import PacmanEnvironment
    return PacmanEnvironment(GAMES["v2"])


def board_of(pc, env):
    m = env.map
    return pc.Board(m.rows, m.columns, [int(x) for x in m.map.reshape(-1)])


def test_board_distances(pc, env):
    '''The maze distances of every pair of free cells.'''
    b = board_of(pc, env)
    d = env.maze_distances()
    cells = sorted(env.map.rooms)
    assert all(b.dist(a, z) == d[a][z] for a in cells for z in cells)


def test_board_astar(pc, env):
    '''The ghosts' shortest paths (A*, with its tie-breaking) and their first steps, every pair.'''
    import ghost_agents
    b = board_of(pc, env)
    g = ghost_agents.PacmanGhost(env.map, (1, 1))
    for a in sorted(env.map.rooms):
        for z in sorted(env.map.rooms) + list(env.map.house):
            g.pos, env.current_pacman_pos = a, z
            ghost_agents._PATH_CACHE.clear()
            path = [tuple(int(c) for c in x) for x in g._find_path_to(env)]
            assert [tuple(x) for x in b.astar_path(a, z)] == path
            assert tuple(b.chase_step(a, z)) == (path[1] if len(path) > 1 else a)


def test_random_numbers(pc):
    '''numpy's legacy generator: the same draws, in any order, and the same state after them.'''
    for seed in (0, 12345, 2**32 - 1):
        np.random.seed(seed)
        r = pc.Random(seed)
        rs = np.random.RandomState(seed % 1000 + 1)
        for _ in range(5000):
            kind = rs.randint(5)
            if kind == 0:
                assert np.random.random() == r.random()
            elif kind == 1:
                n = int(rs.randint(1, 400))
                assert np.random.randint(n) == r.randint(0, n)
            elif kind == 2:
                assert list(np.random.randint(0, 2**31 - 1, size=3)) == [r.randint(0, 2**31 - 1) for _ in range(3)]
            elif kind == 3:
                p = float(rs.choice([0., 1., 0.5, rs.rand(), 0.74]))      # (p = 0 and 1 draw too)
                assert np.random.binomial(1, p) == r.binomial(1, p)
            else:
                w = rs.rand(int(rs.randint(1, 6)))
                w[rs.rand(len(w)) < 0.3] = 0.                              # categories of probability 0
                w[0] += w.sum() == 0
                p = w / np.sum(w)
                assert list(np.random.multinomial(1, p)) == r.multinomial(1, list(p))
        state = np.random.get_state()
        assert r.get_state() == (list(state[1]), state[2])
