'''
The bridge between the Python game (pacman_env.py) and the C++ engine: the board, the
configuration and the state of a game, in both directions.

    from cpp.build import load
    from cpp import bridge
    pc = load()
    game = bridge.game_from_env(pc, env)    # the state of env and numpy's random state
    reward = game.step(action_index)        # 0 to 4: E, N, W, S, stay
    state = bridge.env_state(env)           # comparable with game.get_state()
'''
import numpy as np

HEADINGS = {None: -1, "E": 0, "N": 1, "W": 2, "S": 3}   # the order of PacmanEnvironment.dir
_BOARDS = {}


def make_board(pc, env):
    '''The C++ board of env's map (one per map, kept): the grid, the house and the ghosts' moves.'''
    import ghost_agents
    key = id(env.map)
    if key not in _BOARDS:
        m = env.map
        b = pc.Board(m.rows, m.columns, [int(x) for x in m.map.reshape(-1)])
        if m.house:
            b.set_house([tuple(int(c) for c in x) for x in m.house], tuple(int(c) for c in m.house_door))
        for cell in sorted(m.rooms):
            moves = ghost_agents._cell_moves(env, cell)[0]      # (in the order of a Python set)
            b.set_ghost_moves(cell, [tuple(int(c) for c in x) for x in moves])
        _BOARDS[key] = (env.map, b)          # (the map is kept alive, so that its id stays unique)
    return _BOARDS[key][1]


def make_ghost_model(pc, model):
    '''The C++ copy of a learnt ghost model (ghost_model.GhostModel).'''
    m = pc.GhostModel(model.W.shape[0], model.W.shape[1], [float(x) for x in model.W.reshape(-1)],
                      [float(x) for x in model.A.reshape(-1)])
    if model.routes:
        G = max(model.routes) + 1
        modes, betas, rows = [0] * G, [0.] * G, []
        for g, (mode, beta, table) in model.routes.items():
            modes[g], betas[g] = mode, beta
            for (pos, target), counts in table.items():
                for c, n in counts.items():
                    rows.append([g, *pos, *target, *c, n])
        m.set_routes(modes, betas, rows)
    return m


def make_config(pc, env):
    c = pc.GameConfig()
    for name in ("max_power_credit", "eat_cookie_reward", "eat_power_cookie_reward",
                 "cookie_reward_with_power", "power_cookie_ghost_bonus", "eat_ghost_reward",
                 "living_cost", "lose_reward", "win_reward", "penalty_per_ghost",
                 "ghost_respawn_delay", "ghost_respawn_min_distance", "ghost_keep_direction",
                 "ghost_house_exit_prob", "pacman_blocks_door"):
        setattr(c, name, getattr(env, name))
    c.respawn_in_house = env.ghost_respawn == "house"
    return c


def _cell(x):
    return tuple(int(c) for c in x)


def _ghost(g):
    return {"id": int(g.id), "pos": _cell(g.pos), "heading": HEADINGS[g.heading], "age": int(g.age),
            "aggressiveness": float(g.aggressiveness), "edible": int(g.edible_ghost_behavior.value),
            "eaten_at": int(getattr(g, "eaten_at", 0)), "eaten_pos": _cell(getattr(g, "eaten_pos", (0, 0)))}


def env_state(env):
    '''The state of a Python game, in the form of Game.get_state() (cookies sorted).'''
    return {"n_ghosts": int(env.n_ghosts), "pacman": _cell(env.current_pacman_pos),
            "pacman_heading": HEADINGS[env.pacman_heading],
            "cookies": sorted(_cell(x) for x in env.cookies),
            "power_cookies": [_cell(x) for x in env.power_cookies],
            "power_credit": int(env.power_credit), "n_steps": int(env.n_steps),
            "n_eaten_power_cookies": int(env.n_eaten_power_cookies),
            "n_ghosts_eaten": int(getattr(env, "n_ghosts_eaten", 0)), "end": bool(env.end),
            "dead": bool(env.dead), "died_on_pacman_move": bool(env.died_on_pacman_move),
            "cumulated_reward": float(env.cumulated_reward),
            "ghosts": [_ghost(g) for g in env.ghosts], "dead_ghosts": [_ghost(g) for g in env.dead_ghosts],
            "house_ghosts": [_ghost(g) for g in env.house_ghosts]}


def game_from_env(pc, env, rng_state=None):
    '''
    A C++ game in the state of env, with numpy's global random state (or rng_state, a state of
    np.random.get_state()): it then plays as env would.
    '''
    game = pc.Game(make_board(pc, env), make_config(pc, env))
    game.set_state(env_state(env))
    st = np.random.get_state() if rng_state is None else rng_state
    game.set_rng_state([int(x) for x in st[1]], int(st[2]))
    return game
