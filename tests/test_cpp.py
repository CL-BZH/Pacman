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


def on_cpu(agent):
    '''The agent's network on the CPU (on a machine with a GPU, agent.load puts it there): the
    checks compare it with the engine's network on the CPU, bit for bit.'''
    import torch
    agent.A2C.device = torch.device("cpu")
    agent.A2C.a2c_net.to("cpu")
    return agent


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
    on_cpu(agent)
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


def test_ghost_model_routes(pc):
    '''The routes of a model that has some (ghost_model_v3.npz): the adjusted probabilities.'''
    import ghost_model as gm
    from pacman_training import GAMES
    from pacman_env import PacmanEnvironment
    from cpp import bridge
    path = os.path.join(REPO, "Trainings/ghost_model_v3.npz")
    if not os.path.exists(path):
        pytest.skip("no model with routes")
    env = PacmanEnvironment(GAMES["v2"])
    model = gm.GhostModel.load(path)
    assert model.routes
    cmodel = bridge.make_ghost_model(pc, model)
    board = bridge.make_board(pc, env)
    rs = np.random.RandomState(1)
    changed = 0
    for g, (mode, beta, table) in model.routes.items():
        keys = sorted(table)
        for i in rs.choice(len(keys), size=min(500, len(keys)), replace=False):
            pos, target = keys[i]
            near = gm.neighbour_cells(env, target)
            other = near[rs.randint(len(near))]
            sit = (target, other, False, False) if mode == 1 else (other, target, False, False)
            heading = [None, "E", "N", "W", "S"][rs.randint(5)]
            cells, X = gm.features(env, pos, heading, sit)
            p0 = model.probs(X, gm.context(g, sit))
            p1 = model.adjust(env, g, pos, sit, cells, p0)
            p2 = cmodel.adjust(board, g, pos, sit, cells, list(p0))
            assert np.asarray(p1, dtype=np.float64).tobytes() == np.array(p2).tobytes()
            changed += not np.array_equal(p0, p1)
            # with power, the routes are not used
            sp = (sit[0], sit[1], True, False)
            assert cmodel.adjust(board, g, pos, sp, cells, list(p0)) == list(p0)
    assert changed > 50


@pytest.mark.parametrize("model_file", ["ghost_model_v2.npz", "ghost_model_v3.npz"])
def test_simulations_with_ghost_model(pc, model_file):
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
    on_cpu(agent)
    path = os.path.join(REPO, "Trainings", model_file)
    if not os.path.exists(path):
        pytest.skip(f"no {model_file}")
    model = gm.GhostModel.load(path)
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
    on_cpu(agent)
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


def _agent(game, ckpt):
    import contextlib, io
    from pacman_training import GAMES
    from pacman_env import PacmanEnvironment
    from pacman_agents import A2C_PacmanAgent
    env = PacmanEnvironment(GAMES[game])
    with contextlib.redirect_stdout(io.StringIO()):
        agent = A2C_PacmanAgent([env], n_frames=2)
        agent.load(os.path.join(REPO, ckpt))
    on_cpu(agent)
    agent.A2C.a2c_net.eval()
    return env, agent


@pytest.mark.parametrize("kind,model_file,count_once,untried,batch",
                         [("exact", None, False, "zero", 1),
                          ("learned", "ghost_model_v2.npz", False, "zero", 1),
                          ("learned", "ghost_model_v3.npz", False, "zero", 1),
                          ("learned", "ghost_model_v3.npz", True, "zero", 1),
                          ("learned", "ghost_model_v3.npz", True, "parent", 1),
                          ("learned", "ghost_model_v3.npz", True, "parent", 5)])
def test_search(pc, kind, model_file, count_once, untried, batch):
    '''The search in C++ gives the statistics of MCTS.search (visits, Q, priors), bit for bit;
    with count_once, the root's moves get exactly the search's simulations.'''
    import torch
    import pacman_play as pp
    from pacman_mcts import MCTS
    from cpp import bridge
    env, agent = _agent("v2", "Trainings/A2C/PPO_v2/pacman_a2c_teacher.pth")
    cnet = pc.Network({k: v.detach() for k, v in agent.A2C.a2c_net.state_dict().items()}, "cpu")
    mf = os.path.join(REPO, "Trainings", model_file) if model_file else None
    if mf and not os.path.exists(mf):
        pytest.skip(f"no {model_file}")
    mcts = MCTS(agent, n_simulations=30, ghost_model=kind,
                ghost_model_file=mf if kind == "learned" else None, count_once=count_once,
                untried=untried, batch=batch)
    cmodel = bridge.make_ghost_model(pc, mcts.learned) if kind == "learned" else None
    cfg = pc.SearchConfig()
    cfg.n_simulations, cfg.gamma, cfg.count_once = 30, agent.A2C.gamma, count_once
    cfg.untried_parent, cfg.batch = untried == "parent", batch
    n = 0
    state = pp.new_game(agent, 7)
    while not env.end and n < 6:
        if env.ghosts and mcts.ghost_near(env) and len(mcts._moves(env)) > 1:
            game = bridge.game_from_env(pc, env)
            frames = [f.copy() for f in agent.frame_stacks[0]]
            a = mcts.search(env, agent.frame_stacks[0])
            b = pc.search(cnet, game, frames, cfg, cmodel, agent.A2C.reward_scale, 0)
            assert {m: (v[0], float(v[1]), float(v[2])) for m, v in a.items()} == b
            if count_once:
                assert sum(v[0] for v in a.values()) == 30
            n += 1
        env.step(agent.actions[agent.select_action(state)[0]])
        state = agent.observe(0)
    assert n == 6


def _games(game, ckpt, kind, n_games, sims, lanes, chunk, threads=1):
    '''The games of the C++ engine and of pacman_batch.run_jobs (same chunk), side by side.'''
    import pacman_batch as pb
    from pacman_training import GAMES
    from pacman_mcts import MCTS
    from cpp.play import CppPlayer
    env, agent = _agent(game, ckpt)
    jobs = [range(k, min(k + 2, n_games)) for k in range(0, n_games, 2)]
    c = CppPlayer(agent, ghost_model=kind, sims=sims, lanes=lanes, chunk=chunk,
                  threads=threads).play(jobs, 16001)
    factory = None if kind is None else (lambda a: MCTS(a, n_simulations=sims, ghost_model=kind))
    players = [pb.lane_player(GAMES[game], agent, factory) for _ in range(lanes)]
    res = dict(pb.run_jobs(players[:len(jobs)], [pb.games_job(j, 16001) for j in jobs],
                           pb.Evaluator(agent.A2C.a2c_net, "cpu", chunk), agent.A2C.reward_scale))
    p = [r for j in range(len(jobs)) for r in res[j][0]]
    keys = ("lost", "aborted", "ghosts", "power_cookies", "cause", "moves")
    assert [{k: r[k] for k in keys} for r in c] == [{k: r[k] for k in keys} for r in p]
    counters = [tuple(res[j][1]) for j in range(len(jobs))]
    assert [(c[2 * j]["searches"] + (c[2 * j + 1]["searches"] if 2 * j + 1 < len(c) else 0),
             c[2 * j]["changed"] + (c[2 * j + 1]["changed"] if 2 * j + 1 < len(c) else 0))
            for j in range(len(jobs))] == counters
    return c


def test_games_v1_sampled(pc):
    '''Whole games of the agent alone on v1, where all the ghosts are often eaten (sampled moves).'''
    c = _games("v1", "Trainings/A2C/PPO_1/pacman_a2c_final.pth", None, 8, 0, 4, 4)
    assert sum(r["moves"] for r in c) > 500


def test_games_with_search(pc):
    '''Whole games with the search (exact ghosts, 4 simulations), in two threads.'''
    c = _games("v2", "Trainings/A2C/PPO_v2/pacman_a2c_teacher.pth", "exact", 2, 4, 2, 4, threads=2)
    assert sum(r["searches"] for r in c) > 50


def test_sparse_network(pc):
    '''The network evaluated by SparseNet gives LibTorch's outputs up to rounding, whatever the boards
    evaluated before, on 1 or 2 threads.'''
    import torch
    import pacman_play as pp
    env, agent = _agent("v2", "Trainings/A2C/PPO_v2/pacman_a2c_teacher_r3.pth")
    state = {k: v.detach() for k, v in agent.A2C.a2c_net.state_dict().items()}
    slow, fast = pc.Network(state, "cpu"), pc.Network(state, "cpu", sparse=True)
    x, s = [], pp.new_game(agent, 7)
    while not env.end and len(x) < 60:
        x.append(torch.as_tensor(np.asarray(s)).float().reshape(1, 16, 15, 17))
        env.step(agent.actions[agent.select_action(s)[0]])
        s = agent.observe(0)
    order = list(range(len(x))) + list(np.random.RandomState(0).permutation(len(x)))
    first, threads = {}, torch.get_num_threads()
    try:
        for t in (1, 2):
            torch.set_num_threads(t)
            for k in order:
                a, b = slow.forward(x[k]), fast.forward(x[k])
                assert (a[0] - b[0]).abs().max() < 1e-4 and (a[1] - b[1]).abs().max() < 1e-4
                f = first.setdefault(k, b)          # the same bits each time
                assert torch.equal(f[0], b[0]) and torch.equal(f[1], b[1])
        batch = fast.forward(torch.cat(x))
        assert all(torch.equal(batch[0][k], first[k][0][0]) for k in range(len(x)))
    finally:
        torch.set_num_threads(threads)


def test_live_search(pc):
    '''The search of pacman_play.py --realtime plays the moves of MCTS, and its calibration leaves
    the game's random numbers and the agent's start weights as they were.'''
    import torch
    import pacman_play as pp
    from pacman_mcts import MCTS
    from cpp.live import LiveSearch
    env, agent = _agent("v2", "Trainings/A2C/PPO_v2/pacman_a2c_teacher_r3.pth")
    model = os.path.join(REPO, "Trainings/ghost_model_v3.npz")
    live = LiveSearch(agent, model, budget=0.12)
    weights, rng, threads = agent.weights.copy(), np.random.get_state(), torch.get_num_threads()
    cores, ms, n = live.calibrate(positions=2)
    torch.set_num_threads(threads)
    assert cores >= 1 and ms > 0 and 0 <= n <= live.MAX_SIMULATIONS
    assert (agent.weights == weights).all() and (np.random.get_state()[1] == rng[1]).all()
    live.n_simulations = 10
    live.net = live.torch_net               # (the outputs of MCTS, bit for bit)
    mcts = MCTS(agent, n_simulations=10, ghost_model="learned", ghost_model_file=model,
                count_once=True, untried="parent")
    state = pp.new_game(agent, 5)
    searches = 0
    while not env.end and searches < 8:
        a = agent.select_action(state)[0]
        n0 = mcts.n_searches
        b = mcts.select_action(env, agent.frame_stacks[0], a)
        if searches % 2:                    # (the same move when the search runs in another thread)
            live.prepare(env, agent.frame_stacks[0])
        assert live.select_action(env, agent.frame_stacks[0], a) == b
        if mcts.n_searches > n0:
            assert {m: (v[0], float(v[1]), float(v[2])) for m, v in mcts.last.items()} == live.last
            searches += 1
        env.step(agent.actions[b])
        state = agent.observe(0)
    assert searches == 8
    live.n_simulations = 0                  # too slow a computer: the agent alone
    assert live.select_action(env, agent.frame_stacks[0], a) == a


def test_restart_in_the_middle(pc):
    '''Tools/lost_games.py: a game started again from its middle, with its random state, the agent's
    images before it and its next moves, goes on as before (the agent alone and with the search).'''
    import argparse
    sys.path.insert(0, os.path.join(REPO, "Tools"))
    import lost_games
    a = argparse.Namespace(checkpoint=os.path.join(REPO, "Trainings/A2C/PPO_v2/pacman_a2c_teacher_r3.pth"),
                           ghost_model=os.path.join(REPO, "Trainings/ghost_model_v3.npz"), sims=5, threads=2)
    p = lost_games.make_player(a)
    for search in (None, p.search):
        start = p.starts([[31001]], 0)
        r = pc.play_games(p.net, start, p.config, search, p.model)[0][0]
        positions, end = lost_games.replay(p, start[0], r["actions"])
        assert end.get_state()["end"] and len(positions) == r["moves"]
        cuts = [len(positions) // 2, len(positions) - 20]
        starts = [(positions[j][0], None, positions[j][1], r["actions"][j:j + n]) for j in cuts for n in (0, 3)]
        again = pc.play_games(p.net, starts, p.config, search, p.model)[0]
        for x, j in zip(again, [j for j in cuts for _ in range(2)]):
            assert x["actions"] == r["actions"][j:] and x["dead"] == r["dead"]


def test_judge(pc):
    '''A judge replaces the value at the ends of the rollouts: with the network's own value as the
    judge's return, the games are the same; with another judge, they are not.'''
    import torch
    sys.path.insert(0, os.path.join(REPO, "Tools"))
    import argparse, tempfile
    import lost_games
    a = argparse.Namespace(checkpoint=os.path.join(REPO, "Trainings/A2C/PPO_v2/pacman_a2c_teacher_r3.pth"),
                           ghost_model=os.path.join(REPO, "Trainings/ghost_model_v3.npz"), sims=5, threads=1)
    sd = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    judge = dict(sd)
    judge["policy.weight"] = torch.zeros_like(sd["policy.weight"])
    judge["policy.bias"] = torch.zeros_like(sd["policy.bias"])
    judge["policy.weight"][4], judge["policy.bias"][4] = sd["value.weight"][0], sd["value.bias"][0]
    judge["action_mirror"] = torch.arange(5)
    games = []
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "judge.pth")
        torch.save(judge, path)
        for weights in (None, "return", (0, 0, 0, 0, -10, 0, 0)):
            p = lost_games.make_player(a)
            if weights:
                p.set_judge(path, weights, sparse=True)
            r = pc.play_games(p.net, p.starts([[31001, 31002]], 0), p.config, p.search, p.model)[0]
            games.append([x["actions"] for x in r])
    assert games[0] == games[1] and games[0] != games[2]


def test_exit_rule(pc, env):
    '''The exit rule (src/mcts.hpp) at every crossing of the maze, for one ghost in many places, against
    its definition in Python: a way is safe if the ghost needs more moves than Pacman to be at the crossing
    at its end; no rule for a crossing next to Pacman. Never a rule with the power.'''
    from cpp import bridge
    d = env.maze_distances()
    near = lambda x: [y for y in ((x[0], x[1] + 1), (x[0] - 1, x[1]), (x[0], x[1] - 1), (x[0] + 1, x[1]))
                      if y in d]

    def end(x, y):
        moves = 1
        while len(near(y)) == 2:
            x, y, moves = y, next(z for z in near(y) if z != x), moves + 1
        return y, moves

    np.random.seed(0)
    env.reset()
    game = bridge.game_from_env(pc, env)
    ghost = dict(id=0, heading=0, age=5, aggressiveness=0.5, edible=0, eaten_at=0, eaten_pos=(1, 1))
    rule = pc.ExitRule()
    rule.where, rule.ratio = 1, 0.3
    probs = [0.4, 0.1, 0.25, 0.2, 0.05]                    # E, N, W, S and stay
    changed = 0
    for x in sorted(d):
        for g in sorted(d)[::5]:
            state = game.get_state()
            state.update(pacman=x, ghosts=[dict(ghost, pos=g)], power_credit=0, end=False, dead=False)
            game.set_state(state)
            safe, corridor = {}, {}
            for a in range(4):
                if game.target(a) != x:
                    crossing, moves = end(x, game.target(a))
                    safe[a], corridor[a] = d[g][crossing] > moves, moves > 1
            for a in range(5):
                expected = a
                if len(near(x)) > 2 and not safe.get(a, True) and corridor[a]:
                    others = [m for m in safe if safe[m] and probs[m] >= 0.3 * probs[a] - 1e-6]
                    expected = max(others, key=lambda m: probs[m]) if others else a
                assert pc.exit_rule(game, a, probs, rule) == expected
                changed += expected != a
            state["power_credit"] = 5
            game.set_state(state)
            assert all(pc.exit_rule(game, a, probs, rule) == a for a in range(5))
    assert changed > 100


def test_clairvoyant(pc):
    '''
    The clairvoyant search knows the ghosts' real coming moves: with one simulation and no rollout, the value
    of the move tried is the reward of the real move plus the discounted value of the real next position.
    '''
    import torch
    import pacman_play as pp
    from cpp import bridge
    from cpp.play import CppPlayer
    env, agent = _agent("v2", "Trainings/A2C/PPO_v2/pacman_a2c_teacher_r3.pth")
    net = agent.A2C.a2c_net
    cnet = pc.Network({k: v.detach() for k, v in net.state_dict().items()}, "cpu")
    cfg = pc.SearchConfig()
    cfg.n_simulations, cfg.horizon, cfg.gamma, cfg.count_once, cfg.clairvoyant = 1, 0, agent.A2C.gamma, True, True
    blind = pc.SearchConfig()
    blind.n_simulations, blind.horizon, blind.gamma, blind.count_once = 1, 0, agent.A2C.gamma, True
    n = differ = 0
    pp.new_game(agent, 7)
    while not env.end and n < 60:
        game, frames = bridge.game_from_env(pc, env), [f.copy() for f in agent.frame_stacks[0]]
        stats, other = (pc.search(cnet, game, frames, c, None, agent.A2C.reward_scale, 0) for c in (cfg, blind))
        move, (_, q, _) = next((m, v) for m, v in stats.items() if v[0] == 1)
        reward = env.step(agent.actions[move])
        agent.observe(0)
        state, value = np.concatenate(agent.frame_stacks[0], axis=0), 0.
        if not env.end:
            with torch.no_grad():
                value = net(torch.from_numpy(state[None]).float())[1].item() / agent.A2C.reward_scale
        assert q == pytest.approx(reward + agent.A2C.gamma * value, abs=1e-3)
        differ += abs(other[move][1] - q) > 1e-3
        n += 1
    assert n > 20 and differ > n / 4        # (without it, the ghosts of the simulation move otherwise)
    with pytest.raises(ValueError):
        CppPlayer(agent, ghost_model="learned", ghost_model_file=os.path.join(REPO, "Trainings/ghost_model_v3.npz"),
                  clairvoyant=True)
