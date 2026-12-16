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


def lockstep(pc, game_name, checkpoint, n_games, seed0=0):
    '''
    Python games and C++ games from the same starts, moved together (the agent's move, or a random
    one); after every move: the same reward, state, random state and image. Every 20 moves, copies
    of both are moved 10 random moves (as in the searches) and compared too. Returns the number of
    moves compared.
    '''
    import contextlib, io
    import pacman_play as pp
    from pacman_training import GAMES
    from pacman_env import PacmanEnvironment
    from pacman_agents import A2C_PacmanAgent
    from cpp import bridge
    env = PacmanEnvironment(GAMES[game_name])
    with contextlib.redirect_stdout(io.StringIO()):
        agent = A2C_PacmanAgent([env], n_frames=2)
        agent.load(os.path.join(REPO, checkpoint))
    A = agent.actions

    def check(e, g):
        assert bridge.env_state(e) == g.get_state()
        st = np.random.get_state()
        assert g.get_rng_state() == (list(st[1]), st[2])
        img = np.ascontiguousarray(np.transpose(e.feature_image, (2, 0, 1)))
        assert img.tobytes() == g.feature_image().tobytes()

    moves = 0
    for seed in range(seed0, seed0 + n_games):
        pick = np.random.RandomState(10_000 + seed)
        state = pp.new_game(agent, seed)
        game = bridge.game_from_env(pc, env)
        check(env, game)
        while not env.end and env.n_steps < 600:
            a = agent.select_action(state)[0] if pick.rand() < 0.85 else int(pick.randint(5))
            if env.n_steps % 20 == 0:
                saved = np.random.get_state()
                c, cg = env.clone(), game.copy()
                for _ in range(10):
                    if c.end:
                        break
                    b = int(pick.randint(5))
                    assert c.step(A[b]) == cg.step(b)
                    check(c, cg)
                np.random.set_state(saved)
            assert env.step(A[a]) == game.step(int(a))
            state = agent.observe(0)
            check(env, game)
            moves += 1
    return moves


def test_game_rules_v2(pc):
    '''The rules of game v2 (ghost house, three ghosts) and its images.'''
    assert lockstep(pc, "v2", "Trainings/A2C/PPO_v2/pacman_a2c_teacher.pth", 40) > 2000


def test_game_rules_v1(pc):
    '''The rules of game v1 (other rewards, ghosts placed at random, no ghost house).'''
    assert lockstep(pc, "v1", "Trainings/A2C/PPO_1/pacman_a2c_final.pth", 30) > 1000


def test_ghost_model(pc):
    '''The learnt ghost model: the features and the probabilities of random situations.'''
    import ghost_model as gm
    from pacman_training import GAMES
    from pacman_env import PacmanEnvironment
    from cpp import bridge
    env = PacmanEnvironment(GAMES["v2"])
    model = gm.GhostModel.load(os.path.join(REPO, "Trainings/ghost_model_v2.npz"))
    cmodel = bridge.make_ghost_model(pc, model)
    board = bridge.make_board(pc, env)
    rs = np.random.RandomState(0)
    cells = sorted(env.map.rooms)
    for _ in range(3000):
        pos = cells[rs.randint(len(cells))]
        heading = [None, "E", "N", "W", "S"][rs.randint(5)]
        before = cells[rs.randint(len(cells))]
        near = gm.neighbour_cells(env, before)
        sit = (before, near[rs.randint(len(near))], bool(rs.randint(2)), bool(rs.randint(2)))
        c1, X1 = gm.features(env, pos, heading, sit)
        c2, X2 = cmodel.features(board, pos, bridge.HEADINGS[heading], sit)
        assert [tuple(x) for x in c1] == [tuple(x) for x in c2]
        assert X1.tobytes() == np.asarray(X2).tobytes()
        ctx = gm.context(rs.randint(3), sit)
        assert model.probs(X1, ctx).tobytes() == np.array(cmodel.probs(X1, ctx)).tobytes()


def test_simulations_with_ghost_model(pc):
    '''Copies of real games whose ghosts move by the learnt model (the fair search's simulations).'''
    import contextlib, io
    import pacman_play as pp, ghost_model as gm
    from pacman_training import GAMES
    from pacman_env import PacmanEnvironment
    from pacman_agents import A2C_PacmanAgent
    from cpp import bridge
    env = PacmanEnvironment(GAMES["v2"])
    with contextlib.redirect_stdout(io.StringIO()):
        agent = A2C_PacmanAgent([env], n_frames=2)
        agent.load(os.path.join(REPO, "Trainings/A2C/PPO_v2/pacman_a2c_teacher.pth"))
    model = gm.GhostModel.load(os.path.join(REPO, "Trainings/ghost_model_v2.npz"))
    cmodel = bridge.make_ghost_model(pc, model)
    moves = 0
    for seed in range(10):
        pick = np.random.RandomState(20_000 + seed)
        state = pp.new_game(agent, seed)
        while not env.end and env.n_steps < 400:
            if env.n_steps % 5 == 0:
                saved = np.random.get_state()
                np.random.seed(int(pick.randint(2**31 - 1)))
                sim = model.attach(env.clone())
                game = bridge.game_from_env(pc, sim)
                game.set_ghost_model(cmodel)
                for _ in range(15):
                    if sim.end:
                        break
                    b = int(pick.randint(5))
                    assert sim.step(agent.actions[b]) == game.step(b)
                    st = np.random.get_state()
                    assert bridge.env_state(sim) == game.get_state()
                    assert game.get_rng_state() == (list(st[1]), st[2])
                    moves += 1
                np.random.set_state(saved)
            env.step(agent.actions[agent.select_action(state)[0]])
            state = agent.observe(0)
    assert moves > 2000


def test_network(pc):
    '''The network in C++ (LibTorch) gives PyTorch's outputs, bit for bit, on real positions.'''
    import contextlib, io, torch
    import pacman_play as pp
    from pacman_training import GAMES
    from pacman_env import PacmanEnvironment
    from pacman_agents import A2C_PacmanAgent
    ckpt = os.path.join(REPO, "Trainings/A2C/PPO_v2/pacman_a2c_teacher.pth")
    env = PacmanEnvironment(GAMES["v2"])
    with contextlib.redirect_stdout(io.StringIO()):
        agent = A2C_PacmanAgent([env], n_frames=2)
        agent.load(ckpt)
    cnet = pc.Network(dict(torch.load(ckpt, map_location="cpu")), "cpu")
    states = []
    for seed in range(3):
        state = pp.new_game(agent, seed)
        while not env.end and env.n_steps < 100:
            states.append(state[0].numpy().copy())
            env.step(agent.actions[agent.select_action(state)[0]])
            state = agent.observe(0)
    S = torch.from_numpy(np.stack(states))
    net = agent.A2C.a2c_net.eval()
    with torch.no_grad():
        for B in (1, 5, 32, 64):
            for k in range(0, min(len(S), 128), B):
                l1, v1 = net(S[k:k + B])
                l2, v2 = cnet.forward(S[k:k + B])
                assert torch.equal(l1, l2) and torch.equal(v1, v2)
