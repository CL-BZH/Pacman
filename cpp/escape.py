'''
The escape table of a game (v2 or v3): from each position of Pacman and of the three ghosts, the probability of escaping if
Pacman plays his best and thinks of nothing else (no cookies, no power). It is computed exactly, by dynamic
programming, over the 163 x 164^3 = 719 million positions (escape_solve.cpp).

It is fair: the ghosts move by the model learnt from watched games (ghost_model.py). Two things come from the game's
settings, as in the search: the probability that a ghost leaves its house, and that an eaten ghost goes back there.

Only the direction of the ghosts' last move is missing: the table uses the average of the model's predictions over
the directions a ghost can come from. (The first move of each ghost, in EscapeTable.escape, uses its real one.)

    python3 -m cpp.escape            # compute the table: about 6 minutes on two cores, 4 GB of memory, 1.4 GB on the disk
    python3 -m cpp.escape v3         # that of game v3

    from cpp.escape import EscapePlayer         # pacman_play.py -g v2 --escape
    player = EscapePlayer(agent)
    move = player.select_action(env, agent.frame_stacks[0], agent_move)
'''
import os
import subprocess
import sys
import tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
# For each game: the model of its ghosts, learnt by watching games, and its table (too large for the repository)
FILES = {"v2": (os.path.join(REPO, "Trainings", "ghost_model_v3.npz"), os.path.join(HERE, "build", "escape_v2_door.bin")),
         "v3": (os.path.join(REPO, "Trainings", "ghost_model_game_v3.npz"), os.path.join(HERE, "build", "escape_v3.bin"))}
GHOST_MODEL, TABLE = FILES["v2"]
GAMMA = 0.99        # the game goes on with this probability after each move: 100 moves on average
SWEEPS = 60


def cells_of(env):
    return sorted(tuple(int(v) for v in c) for c in env.map.rooms)


def transitions(env, model):
    '''
    The moves of the escape game: (moves, next, probability).
    moves[p]: the cells that Pacman can reach from cell p (-1: fewer than 5).
    next[g, p, s], probability[g, p, s]: where ghost g can go from its place s when Pacman is on cell p. The
    place N (the number of cells) is the house.
    Ghosts 1 and 2 move after Pacman, but they leave the house before his move: if he was on the door, they catch
    him wherever he goes. The solver knows it (escape_solve.cpp, 'door').
    '''
    import ghost_model as gm
    from pacman_search import neighbour_cells
    cells = cells_of(env)
    index = {c: i for i, c in enumerate(cells)}
    N, K = len(cells), 6
    nxt, prob = np.zeros((3, N, N + 1, K), np.int32), np.zeros((3, N, N + 1, K), np.float32)
    door = tuple(int(v) for v in env.map.house_door)

    def distribution(g, place, p):
        '''The model's prediction without Pacman's power, averaged over the directions of the ghost's last move.'''
        headings = [env.headings[(place[0] - c[0], place[1] - c[1])] for c in neighbour_cells(env, place) if c != place]
        out, situation = {}, (p, p, False, False)
        for h in headings:
            to, X = gm.features(env, place, h, situation)
            q = model.adjust(env, g, place, situation, to, model.probs(X, gm.context(g, situation)))
            for c, v in zip(to, q):
                out[c] = out.get(c, 0.) + float(v) / len(headings)
        return out

    for g in range(3):
        for p in cells:
            for place in cells:
                for k, (c, v) in enumerate(distribution(g, place, p).items()):
                    nxt[g, index[p], index[place], k], prob[g, index[p], index[place], k] = index[c], v
            leaves = env.ghost_house_exit_prob
            nxt[g, index[p], N, 0], prob[g, index[p], N, 0] = N, 1. - leaves
            if p == door:                                  # it comes out onto Pacman: he is caught
                nxt[g, index[p], N, 1], prob[g, index[p], N, 1] = index[door], leaves
                continue
            for k, (c, v) in enumerate(distribution(g, door, p).items()):      # it comes out, then moves
                nxt[g, index[p], N, k + 1], prob[g, index[p], N, k + 1] = index[c], leaves * v
    moves = np.full((N, 5), -1, np.int32)
    for i, c in enumerate(cells):
        to = []
        for a in env.actions:
            t = index[tuple(int(v) for v in env.map_actions[c[0], c[1], env.actions[a][0]])]
            if t not in to:
                to.append(t)
        moves[i, :len(to)] = to
    return moves, nxt, prob


def build_table(game="v2", path=None, ghost_model_file=None, sweeps=SWEEPS, threads=None):
    '''Compute the escape table of a game and write it to 'path' (None: its file in FILES).'''
    from pacman_training import GAMES
    from pacman_env import PacmanEnvironment
    from ghost_model import GhostModel
    path, ghost_model_file = path or FILES[game][1], ghost_model_file or FILES[game][0]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    print("The ghosts' moves, from the model...", flush=True)
    env = PacmanEnvironment(GAMES[game])
    assert not env.pacman_blocks_door, "the table is for the game in which a ghost can come out onto Pacman"
    moves, nxt, prob = transitions(env, GhostModel.load(ghost_model_file))
    door = cells_of(env).index(tuple(int(v) for v in env.map.house_door))
    with tempfile.TemporaryDirectory() as tmp:
        program, data = os.path.join(tmp, "escape_solve"), os.path.join(tmp, "transitions.bin")
        with open(data, "wb") as f:
            np.array([len(moves), nxt.shape[-1], door], np.int32).tofile(f)
            for x in (moves, nxt, prob):
                x.tofile(f)
        subprocess.run([os.environ.get("CXX", "c++"), "-O3", "-march=native", "-ffast-math", "-std=c++17", "-pthread",
                        os.path.join(HERE, "escape_solve.cpp"), "-o", program], check=True)
        subprocess.run([program, data, path + ".part", str(GAMMA), str(sweeps), str(threads or os.cpu_count() or 1)],
                       check=True)
    os.replace(path + ".part", path)
    print("saved", path)


def load_table(env, path=None, ghost_model_file=None):
    '''The escape table of the game of 'env' (EscapeTable in src/escape.hpp).'''
    from cpp import bridge
    from cpp.build import load
    from ghost_model import GhostModel
    pc, (model, table) = load(), FILES[env.game]
    return pc.EscapeTable(path or table, cells_of(env), bridge.make_ghost_model(pc, GhostModel.load(ghost_model_file or model)))


class Guide:
    '''
    The escape table as a term added to the network's logits (escape_guide in src/escape.hpp): guide(env) gives one
    number per action, 0 for the best one. With it, a network is trained to play with the table:
        agent.run_episodes(..., guide=Guide(env))
    '''
    def __init__(self, env, path=None, **settings):
        from cpp import bridge
        from cpp.build import load
        self.pc, self.env_state = load(), bridge.env_state
        self.rule = self.pc.EscapeRule()              # (the settings of the final player)
        self.rule.table = load_table(env, path)
        self.game = bridge.game_from_env(self.pc, env)
        for name, value in settings.items():
            setattr(self.rule, name, value)

    def __call__(self, env):
        self.game.set_state(self.env_state(env))
        return self.pc.escape_guide(self.game, self.rule)


class EscapePlayer:
    '''
    The network and the escape table, with the interface of the searches of pacman_play.py. At each move, Pacman
    weighs the risk, the walk that eats the cookies left and the network's opinion (EscapeRule in src/escape.hpp).
    '''
    def __init__(self, agent, path=None, **settings):
        self.agent, self.guide = agent, Guide(agent.pacman_envs[0], path, **settings)
        self.pc, self.rule = self.guide.pc, self.guide.rule
        self.n_searches = self.n_changed = 0

    def new_game(self):
        pass

    def observe(self, env, before):
        pass

    def prepare(self, env, frames):
        pass

    def select_action(self, env, frames, agent_action):
        import torch
        from cpp import bridge
        a2c = self.agent.A2C
        with torch.no_grad():
            state = torch.from_numpy(np.concatenate(frames, axis=0)[None]).float().to(a2c.device)
            probs = torch.softmax(a2c.a2c_net(state)[0], dim=1)[0].cpu().tolist()
        game = bridge.game_from_env(self.pc, env)
        move = self.pc.escape_rule(game, int(agent_action), probs, self.rule)
        self.n_searches += 1
        self.n_changed += game.target(move) != game.target(int(agent_action))
        return move


if __name__ == "__main__":
    build_table(*sys.argv[1:2])
