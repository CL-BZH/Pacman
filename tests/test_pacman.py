'''
Quick checks of the game, the agents and the tools (about a minute on a CPU):
    python3 -m pytest tests -q          (from the repository's root)
'''
import os, random, sys
import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import pacman_play as pp

V1 = os.path.join(REPO, "Trainings/A2C/PPO_1/pacman_a2c_final.pth")
V2 = os.path.join(REPO, "Trainings/A2C/PPO_v2/pacman_a2c_100M.pth")
DQN = os.path.join(REPO, "Trainings/DQN/pacman_dqn_final.pth")
GHOST_MODEL = os.path.join(REPO, "Trainings/ghost_model_v2.npz")


def player(game, agent, frames, checkpoint):
    sys.argv = ["pacman_play.py", "-g", game, "-a", agent, "-f", str(frames)]
    args = pp.parse_args()
    env, ag, stockastic, _ = pp.make_player(args, checkpoint, quiet=True)
    return env, ag, stockastic


def play(env, agent, seed, max_moves=1000):
    '''The moves of the game of seed 'seed' and whether it was won.'''
    state = pp.new_game(agent, seed)
    moves = []
    while not env.end and len(moves) < max_moves:
        _, action = agent.select_action(state, stockastic=env.n_ghosts_in_game == 0)
        moves.append(action)
        env.step(action)
        state = agent.observe(0)
    return moves, not env.dead


@pytest.fixture(scope="module")
def v2():
    torch.set_num_threads(1)
    return player("v2", "a2c", 2, V2)


def test_checkpoints_load():
    '''The saved agents load and play (v1 A2C, v2 A2C with 2 frames, DQN).'''
    for game, agent, frames, ckpt in (("v1", "a2c", 2, V1), ("v2", "a2c", 2, V2), ("v1", "dqn", 2, DQN)):
        if not os.path.exists(ckpt):
            pytest.skip(f"{ckpt} not in the repository")
        env, ag, _ = player(game, agent, frames, ckpt)
        moves, _ = play(env, ag, 1, max_moves=50)
        assert len(moves) > 0


def test_same_seed_same_game(v2):
    '''A game depends only on its seed, not on the games played before.'''
    env, agent, _ = v2
    first = play(env, agent, 4001)
    play(env, agent, 4002)
    play(env, agent, 4003)
    assert play(env, agent, 4001) == first


def test_distance_planes_detected(tmp_path):
    '''A network trained with the distance planes is recognised when loaded.'''
    from pacman_agents import A2C_PacmanAgent
    from pacman_training import GAMES
    from pacman_env import PacmanEnvironment
    env = PacmanEnvironment(GAMES["v2"])
    agent = A2C_PacmanAgent([env], n_frames=1, distance_planes=True)
    ckpt = tmp_path / "planes.pth"
    agent.save(str(ckpt))
    env2, ag2, _ = player("v2", "a2c", 1, str(ckpt))
    assert ag2.distance_planes
    assert ag2.input_shape[0] == env.feature_image_shape[2] + 2 + env.n_ghosts


def test_distance_image(v2):
    from pacman_agents import distance_image, DISTANCE_SCALE
    env, agent, _ = v2
    pp.new_game(agent, 7)
    d = distance_image(env)
    assert d.shape == (env.map.rows - 2, env.map.columns - 2, 2 + env.n_ghosts)
    i, j = env.current_pacman_pos
    assert d[i - 1, j - 1, 0] == 0                       # Pacman is at distance 0 from his cell
    assert ((d >= 0) & (d <= 1)).all()


def test_ghost_model(v2):
    '''The learned ghost model gives distributions, and moves the ghosts of a simulation.'''
    import ghost_model as gm
    env, agent, _ = v2
    model = gm.GhostModel.load(GHOST_MODEL)
    state = pp.new_game(agent, 11)
    for _ in range(25):                                   # the agent plays a few moves
        _, action = agent.select_action(state)
        env.step(action)
        state = agent.observe(0)
    assert not env.end and env.ghosts
    sit = gm.situation(env, "W")
    for g in env.ghosts:
        cells, cum = model.distribution(env, g.id, tuple(int(c) for c in g.pos), g.heading, sit)
        assert abs(cum[-1] - 1) < 1e-9 and len(cells) == len(cum)
    sim = model.attach(env.clone())
    sim.step("W")


def test_mcts_short_search(v2):
    '''A short search with each ghost model returns one of Pacman's moves.'''
    from pacman_mcts import MCTS
    env, agent, _ = v2
    pp.new_game(agent, 13)
    for model in ("exact", "estimated", "learned"):
        search = MCTS(agent, n_simulations=5, ghost_model=model, ghost_model_file=GHOST_MODEL)
        stats = search.search(env, agent.frame_stacks[0])
        assert set(stats) <= set(range(len(agent.actions)))


def test_ppo_options(tmp_path, capsys):
    '''A few PPO updates with the KL-adaptive learning rate and the teacher term (with held-out games).'''
    from pacman_agents import A2C_PacmanAgent
    from pacman_training import GAMES
    from pacman_env import PacmanEnvironment
    import json
    envs = [PacmanEnvironment(GAMES["v2"]) for _ in range(2)]
    agent = A2C_PacmanAgent(envs, n_frames=1)
    n = 40
    data = tmp_path / "teacher.npz"
    targets = np.random.dirichlet(np.ones(agent.n_actions), n).astype(np.float32)
    changed = np.arange(n) % 5 == 0
    np.savez(data, states=np.random.rand(n, *agent.input_shape).astype(np.float16),
             targets=targets, changed=changed, game=np.arange(n) // 4)   # 10 games
    agent.run_episodes(total_steps=1024, n_steps=128, kl_target=0.005, teacher_data=str(data),
                       teacher_holdout=0.2, log_interval=10**6, save_interval=512,
                       save_dir=str(tmp_path))
    out = capsys.readouterr().out
    assert "held out: 8 positions of 2 games" in out
    progress = json.load(open(tmp_path / "pacman_a2c_progress.json"))
    assert progress["kl_target"] == 0.005 and 2.5e-5 <= progress["lr"] <= 1e-3
    assert progress["teacher_data"] == str(data) and progress["teacher_holdout"] == 0.2
    # The held-out statistics of a log line
    import torch
    from pacman_agents import held_out_stats
    held = (torch.as_tensor(np.random.rand(n, *agent.input_shape).astype(np.float16)),
            torch.as_tensor(targets), torch.ones(n), torch.as_tensor(changed))
    line = held_out_stats(agent.A2C.a2c_net.cpu(), held)
    assert line.startswith(" | held-out kl ") and "agree" in line and "overrides" in line


def test_many_games_at_once(v2):
    '''
    pacman_batch.py: with one game at a time it plays the games of play_games exactly; with
    fixed-size network calls (chunk) the games do not depend on how many are played at once.
    '''
    import pacman_batch as pb
    from pacman_mcts import MCTS
    from pacman_training import GAMES
    env, agent, _ = v2
    factory = lambda a: MCTS(a, n_simulations=4, horizon=2, ghost_model="learned",
                             ghost_model_file=GHOST_MODEL)
    games, base, moves = range(3), 16001, 40
    # The reference: pacman_play.play_games, one position per network call
    sys.argv = ["pacman_play.py", "-g", "v2", "-f", "2", "--max-moves", str(moves)]
    args = pp.parse_args()
    agent.weights = np.ones_like(agent.weights)
    ref, _ = pp.play_games((env, agent, True, factory(agent)), games, base, args, progress=False)

    def run(n_lanes, chunk, jobs):
        players = [pb.lane_player(GAMES["v2"], agent, factory) for _ in range(n_lanes)]
        evaluator = pb.Evaluator(agent.A2C.a2c_net, "cpu", chunk)
        out = dict(pb.run_jobs(players, jobs, evaluator, agent.A2C.reward_scale))
        return [[(r["seed"], r["lost"], r["aborted"], r["moves"]) for r in out[k][0]] for k in sorted(out)]

    key = lambda recs: [(r["seed"], r["lost"], r["aborted"], r["moves"]) for r in recs]
    assert run(1, None, [pb.games_job(games, base, max_moves=moves)]) == [key(ref)]
    jobs = [pb.games_job([k], base, max_moves=moves) for k in range(4)]
    assert run(1, 4, jobs) == run(3, 4, jobs)


def test_display_draws_only_what_moves():
    '''Each image of a displayed game, made by drawing only what moves over the maze kept in memory, is
    the same as a complete drawing, and the axes are not shown.'''
    import matplotlib
    backend = matplotlib.get_backend()
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    import pacman_play as pp
    from pacman_display import BoardView
    from pacman_env import PacmanEnvironment
    from pacman_training import GAMES
    pp.set_seed(1)
    env = PacmanEnvironment(GAMES["v2"])
    env.reset()
    width, height, fig, ax = pp.open_board(env)
    view = BoardView.of(fig, ax)
    show, images = view.show, []

    def checked(seconds):
        show(0)
        image = np.asarray(fig.canvas.buffer_rgba()).copy()
        kept, view.own_drawing = view.own_drawing, True         # (keep the pictures in memory)
        FigureCanvasAgg.draw(fig.canvas)
        view.own_drawing = kept
        assert (image == np.asarray(fig.canvas.buffer_rgba())).all()
        images.append(image)
    view.show = checked
    for k in range(12):
        env.colormap(width, height, fig, ax, 0)
        assert BoardView.of(fig, ax) is view and not ax.axison
        if env.end:
            break
        env.step(random.choice(list(env.actions)))
    assert len(images) >= 6 and any((a != images[0]).any() for a in images)
    plt.close(fig)
    matplotlib.use(backend)
