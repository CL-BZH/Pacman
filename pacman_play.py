#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue May 21 11:24:25 2024

@author: chris
"""

"""
Let a trained agent play Pacman.

Examples:
    python pacman_play.py                       # display one game of the default A2C agent
    python pacman_play.py -n 1000               # statistics over 1000 games
    python pacman_play.py -a dqn -c my_dqn.pth  # DQN agent with another checkpoint
    python pacman_play.py -n 200 --show-losses  # replay (with display) up to 5 lost games out of 200
    python pacman_play.py -n 200 --search 20    # with look-ahead search when a ghost is close
    python pacman_play.py -n 1000 --search 20 -w 8  # same, 8 games in parallel
    python pacman_play.py -g v2 -n 100 --mcts 100 -w 4  # with Monte Carlo tree search near the ghosts
    python pacman_play.py --help                # all the options
"""

from pacman_training import GAMES  # same game configurations as for the training
from pacman_env import PacmanEnvironment
from pacman_display import BoardView
from pacman_agents import DQN_PacmanAgent
from pacman_agents import A2C_PacmanAgent
from matplotlib import pyplot as plt
import numpy as np
import torch
import random
import subprocess
import argparse
import contextlib
import io
import multiprocessing
import os
import sys
import time
from collections import defaultdict
from pacman_search import LookaheadSearch, snapshot
from pacman_mcts import MCTS


# Default trained agents (relative to the repository folder)
REPO_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CHECKPOINTS = {
    ("v1", "a2c"): os.path.join("Trainings", "A2C", "PPO_1", "pacman_a2c_final.pth"),
    ("v1", "dqn"): os.path.join("Trainings", "DQN", "pacman_dqn_final.pth"),
    ("v2", "a2c"): os.path.join("Trainings", "A2C", "PPO_v2", "pacman_a2c_final.pth"),
    ("v2", "dqn"): os.path.join("Trainings", "DQN", "v2", "pacman_dqn_final.pth"),
    ("v3", "a2c"): os.path.join("Trainings", "A2C", "PPO_v2", "pacman_a2c_teacher_r3.pth"),     # (trained on v2)
}
# The strongest network on the game v2 (run 20), for --realtime and --escape
REALTIME_CHECKPOINT = os.path.join("Trainings", "A2C", "PPO_v2", "pacman_a2c_teacher_r3.pth")
# --escape, for each game: the network, and the settings of the rule that differ from the defaults (EscapeRule in
# cpp/src/escape.hpp; plan: the number of moves searched). For v3, this network lures the ghosts to the power cookies;
# pacman_a2c_ghost_0.5.pth, in the same folder, wins 1.4 points more and does not.
ESCAPE_PLAYERS = {"v2": (REALTIME_CHECKPOINT, dict(plan=3)),
                  "v3": (os.path.join("Trainings", "A2C", "PPO_v3", "pacman_a2c_ghost_5.pth"),
                         dict(walk=0.0005, network=0.001, plan=3))}


# Causes of the lost games (see loss_cause())
POWER_ENDED_MOVES = 3 # "power-ended": death at most this number of moves after the last move with power
BAD_START_MOVES = 5   # "bad-start": death in the first moves of the game
LOSS_CAUSES = {
    "off-by-one": "Pacman moved onto a ghost on the move where his power ran out",
    "power-ended": f"caught at most {POWER_ENDED_MOVES} moves after the power ran out (other cases)",
    "bad-start": f"caught in the first {BAD_START_MOVES} moves, without having had any power",
    "other": "all the other lost games",
}


def loss_cause(power_before, died_on_pacman_move):
    '''
    Cause of a lost game.
        power_before: Pacman's power credit before each move of the game (the last one is the fatal move).
        died_on_pacman_move: True if Pacman died by moving onto a ghost
                             (False if a ghost moved onto Pacman).
    The power credit is decreased at the beginning of Pacman's move, before the collision
    test: with 1 move of power left, moving onto a ghost kills Pacman ("off-by-one").
    '''
    n_moves = len(power_before)
    if power_before[-1] == 1 and died_on_pacman_move:
        return "off-by-one"
    moves_with_power = [t for t, p in enumerate(power_before) if p > 0]
    if moves_with_power and (n_moves - 1) - moves_with_power[-1] <= POWER_ENDED_MOVES:
        return "power-ended"
    if n_moves <= BAD_START_MOVES and not moves_with_power:
        return "bad-start"
    return "other"


# Images drawn for each move of a displayed game (PacmanEnvironment.colormap)
DRAWINGS = 3


def play_game(env, agent, stockastic=False, display=False, wait=15, speed=0.12, max_moves=800, search=None,
              live=False):
    '''
    Play one game.
        stockastic: if True, the action is sampled from the policy once all ghosts are eaten
                    (the greedy action is always used while ghosts are present).
        display: show the game in a window. The game is computed first, then shown at a
                 constant speed (moves that use the search take longer to compute).
        wait: seconds to wait before the game starts (display only).
        speed: pause after each of the 3 images of a move, in seconds (display only).
        max_moves: the game is aborted after this number of moves.
        search: optional LookaheadSearch (see pacman_search.py) used when a ghost is close.
        live: with display, show each move as soon as it is played instead of computing the game first.
    Returns (lost, aborted, number of ghosts left, number of power cookies eaten,
             cause of the loss (see loss_cause(), None if the game was not lost)).
    '''

    # Copies of the game after each move, to show it once it is over
    frames = [] if display else None
    show = None
    if display and live:
        show = LiveDisplay(env, agent, search, wait, speed)
    elif display:
        show = lambda: frames.append(env.clone())
        if search is not None:
            print("Computing the game...", flush=True)
    steps = play_game_steps(env, agent, stockastic, max_moves, search,
                            on_move=show)
    try:
        request = next(steps)
        while True:
            if request[0] == "policy":
                answer = agent.select_action(request[1], stockastic=request[2])[0]
            else:
                answer = search._evaluate(request[1])
            request = steps.send(answer)
    except StopIteration as end:
        result = end.value
    if display and live:
        if show.times:
            print(f"A move on the screen: {np.mean(show.times):.2f} s, of which {DRAWINGS * speed:.2f} s of "
                  "pauses, the rest to draw the images")
        plt.ioff()
        plt.show()
    elif display:
        animate_game(frames, wait, speed)
    return result


def play_game_steps(env, agent, stockastic=False, max_moves=800, search=None, on_move=None):
    '''
    play_game() as a generator, for pacman_batch.py (many games at once, their network
    evaluations made together). It yields its requests for the network:
        ("policy", state, stochastic): the agent's move in 'state' (1, C, H, W); answer: the
            index of the move (greedy, or sampled from the policy if stochastic);
        ("eval", frame stacks): the search's evaluations (see MCTS.search_steps); answer:
            (probabilities, values).
    on_move: called after the start and after each move (play_game uses it to keep copies of
    the game for the display). Returns what play_game returns.
    '''
    agent.reset_episode()
    if search is not None:
        search.new_game()
    if on_move is not None:
        on_move()

    rewards = []
    aborted = False

    # To find the cause of a loss: Pacman's power before each move
    power_before = []
    
    state = agent.current_state[0]
    while env.end == False:
        if env.n_ghosts_in_game > 0: # (ghosts on the board or waiting in the ghost house)
            action_idx = yield ("policy", state, False)
            action = agent.actions[action_idx]
            if search is not None:
                if hasattr(search, "select_action_steps"):
                    action_idx = yield from search.select_action_steps(env, agent.frame_stacks[0],
                                                                       action_idx)
                else:
                    action_idx = search.select_action(env, agent.frame_stacks[0], action_idx)
                action = agent.actions[action_idx]
        else:
            action = agent.actions[(yield ("policy", state, stockastic))]

        power_before.append(env.power_credit)
        before = snapshot(env) if search is not None else None
        reward = env.step(action)
        if search is not None:
            search.observe(env, before)
        state = agent.observe(0)
        agent.episode_rewards.append(reward)
        rewards.append(reward)
        
        if on_move is not None:
            on_move()

        if len(rewards) == 600:
            print("\nNot finished after 600 moves"
                  + ("." if env.ghosts_come_back else f". Number of ghosts: {env.n_ghosts_in_game}."))
        if len(rewards) > max_moves:
            print("\nAborted" + ("." if env.ghosts_come_back else f". Number of ghosts: {env.n_ghosts_in_game}."))
            aborted = True
            break

    cause = loss_cause(power_before, env.died_on_pacman_move) if env.dead else None
    return env.dead == True, aborted, env.n_ghosts_in_game, env.n_eaten_power_cookies, cause


class LiveDisplay:
    '''
    Shows a game while it is played: called after each move, it draws the move (an animation of
    DRAWINGS images, each followed by a pause of 'speed' seconds) while the search of the next move
    runs in another thread (LiveSearch.prepare).
    '''
    def __init__(self, env, agent, search, wait, speed):
        self.env, self.agent, self.search, self.wait, self.speed = env, agent, search, wait, speed
        self.fig, self.times = None, []         # (seconds of each move on the screen)

    def __call__(self):
        self.search.prepare(self.env, self.agent.frame_stacks[0])
        start = time.perf_counter()
        if self.fig is None:                    # the start of the game
            self.width, self.height, self.fig, self.ax = open_board(self.env)
            self.env.colormap(self.width, self.height, self.fig, self.ax, max(self.wait, 0.01))
        else:
            self.env.colormap(self.width, self.height, self.fig, self.ax, self.speed)
            self.times.append(time.perf_counter() - start)


def open_board(env):
    '''A window for the board of 'env'. Returns (width, height, figure, axes).'''
    rows, columns = env.state[0].shape[:2]
    m = max(rows, columns)
    width, height = 5 * float(columns)/m, 5 * float(rows)/m
    plt.ion()
    fig, ax = plt.subplots(1,1)
    fig.set_size_inches(width, height)
    ax.set_axis_off()
    return width, height, fig, ax


def animate_game(frames, wait, speed):
    '''
    Show a game from the copies of the environment taken after each move.
        wait: seconds to wait before the first move.
        speed: pause after each of the 3 images of a move, in seconds.
    '''
    env = frames[0]
    width, height, fig, ax = open_board(env)
    env.colormap(width, height, fig, ax, speed)
    plt.pause(max(wait, 0.01))
    for env in frames[1:]:
        env.colormap(width, height, fig, ax, speed)
    plt.ioff()
    plt.show()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Let a trained agent play Pacman. With one game the game is displayed; "
                    "with several games, statistics are printed at the end.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("-a", "--agent", choices=["a2c", "dqn"], default="a2c",
                        help="type of agent")
    parser.add_argument("-c", "--checkpoint", default=None,
                        help="network parameters (.pth); default: "
                             + ", ".join(f"{g} {a}: {v}" for (g, a), v in DEFAULT_CHECKPOINTS.items()))
    parser.add_argument("-g", "--game", choices=list(GAMES), default="v1",
                        help="game version (see pacman_training.py); must be the one the agent was trained on")
    parser.add_argument("-n", "--games", type=int, default=1,
                        help="number of games to play")
    parser.add_argument("-f", "--frames", type=int, default=2,
                        help="number of stacked frames (must match the training)")
    parser.add_argument("--greedy", action="store_true",
                        help="always play the best action (by default, once all ghosts are eaten, "
                             "the A2C agent samples its action from the policy and the DQN agent "
                             "plays a random move with probability 0.05)")
    parser.add_argument("--display", action="store_true",
                        help="display the games even when several games are played")
    parser.add_argument("--wait", type=float, default=3.,
                        help="seconds to wait before a displayed game starts")
    parser.add_argument("--speed", type=float, default=0.12,
                        help="pause after each image of a displayed game (seconds); a move is an animation "
                             "of 3 images")
    parser.add_argument("--max-moves", type=int, default=800,
                        help="games longer than this are aborted")
    parser.add_argument("--search", type=int, default=0, metavar="N",
                        help="look-ahead search with N simulations per move when a ghost is close "
                             "(see pacman_search.py); 0 = no search")
    parser.add_argument("--horizon", type=int, default=15,
                        help="with --search, number of moves simulated after each candidate move")
    parser.add_argument("--search-mode", choices=["safety", "value"], default="safety",
                        help="with --search: 'safety' changes the agent's move only when it clearly leads "
                             "to more deaths; 'value' plays the move with the best simulated score")
    parser.add_argument("--ghost-model", choices=["exact", "chase", "estimated"], default="chase",
                        help="with --search, how the ghosts move in the simulations: 'exact' = the game's "
                             "code, 'chase' = always towards Pacman (worst case), 'estimated' = towards "
                             "Pacman with a probability estimated from the ghosts' observed moves")
    parser.add_argument("--radius", type=int, default=5,
                        help="with --search, search only when a ghost is at most this distance from Pacman")
    parser.add_argument("--mcts", type=int, default=0, metavar="N",
                        help="Monte Carlo tree search with N simulations per move when a ghost is close "
                             "(A2C agent, see pacman_mcts.py); 0 = no MCTS")
    parser.add_argument("--mcts-horizon", type=int, default=10,
                        help="with --mcts, moves played by the agent after a new node before its value")
    parser.add_argument("--mcts-radius", type=int, default=6,
                        help="with --mcts, search only when a ghost is at most this distance from Pacman")
    parser.add_argument("--mcts-ghosts", choices=["exact", "estimated", "learned"], default="exact",
                        help="with --mcts, how the ghosts move in the simulations: the game's code "
                             "(exact), a generic model estimated from their moves during the game, or a "
                             "model learnt from watched games (learned, with --mcts-model)")
    parser.add_argument("--mcts-model", default=None,
                        help="with --mcts-ghosts learned: the model's file (Tools/ghost_model_train.py)")
    parser.add_argument("--realtime", action="store_true",
                        help="search while playing (game v2, A2C agent): the time per simulation is "
                             "measured at the start, the search gets as many simulations as fit in the "
                             "pauses of a move (3 x --speed), at most 25 (or --mcts N), and a displayed game is shown while it is "
                             "played. Needs a C++ compiler (see cpp/README.md)")
    parser.add_argument("--escape", action="store_true",
                        help="the strongest player of the games v2 and v3 (A2C agent): each move weighs the network's opinion "
                             "against the exact probability of escaping from the ghosts, read in a table that is "
                             "computed at the first use (a few minutes, 4 GB of memory, 1.4 GB on the disk). Needs a "
                             "C++ compiler (see cpp/README.md)")
    parser.add_argument("--redraw", action="store_true",
                        help="draw the whole window at each image of a displayed game, not only what moves "
                             "(slower; if the window does not show the game correctly)")
    parser.add_argument("-w", "--workers", type=int, default=1,
                        help="number of games played in parallel (CPU processes); useful with --search")
    parser.add_argument("--seed", type=int, default=None,
                        help="random seed (to replay the same games); game i uses seed + i")
    parser.add_argument("--show-losses", type=int, nargs="?", const=5, default=0, metavar="N",
                        help="after playing the games without display, replay up to N of the "
                             "lost games with display (N = 5 if not given)")
    parser.add_argument("--cause", choices=list(LOSS_CAUSES), default=None,
                        help="with --show-losses, replay only the games lost for this cause")
    return parser.parse_args()


def print_loss_causes(n_games, cause_count):
    n_lost = sum(cause_count.values())
    if n_lost == 0:
        return
    print(f"Causes of the {n_lost} lost games:")
    for cause, description in LOSS_CAUSES.items():
        v = cause_count[cause]
        print(f"\t{cause:<12} {v:5d} games: {100*v/n_games:5.2f}% of the games, "
              f"{100*v/n_lost:5.1f}% of the lost games  ({description})")


def print_statistics(n_games, lost, abort_count, ghost_count, eaten_power_cookies_count, ghosts_eaten=None):
    '''ghosts_eaten: ghosts eaten in all the games, if they come back (game v2: the number of ghosts left
    is then always the same, and is not printed); None if they do not.'''
    if lost:
        winnings = (1. - np.sum(lost)/len(lost))*100.0
        print(f"Pacman won {winnings:.2f}% of the games")
    else:
        print("All the games were aborted")
    total_ghosts = 0.
    total_eaten_cookies = 0.
    if ghosts_eaten is not None:
        print(f"Number of games aborted: {sum(abort_count.values())}")
        print(f"Average number of ghosts eaten per game: {ghosts_eaten/float(n_games):.2f}")
    else:
        print("Number of games aborted:")
        for k, v in dict(sorted(abort_count.items())).items():
            print(f"\twith {k} ghost: {v}")
        print("Percentage of games with")
        for k, v in dict(sorted(ghost_count.items())).items():
            print(f"\t{k} ghost: {(v *100) / n_games}")
            total_ghosts += k * v
        print(f"Average number of ghost per game: {total_ghosts/float(n_games)}")
    print("Percentage of power cookies eaten per game:")
    for k, v in dict(sorted(eaten_power_cookies_count.items())).items():
        print(f"\t{k} power cookies: {(v *100) / float(n_games)}")
        total_eaten_cookies += k * v
    print(f"Average number of power cookies eaten per game: {total_eaten_cookies/float(n_games)}")


def make_player(args, checkpoint, quiet=False):
    '''
    Environment, agent (loaded from 'checkpoint'), policy mode and optional search.
    '''
    if quiet:
        # Do not print the agent's description in every worker process
        with contextlib.redirect_stdout(io.StringIO()):
            return make_player(args, checkpoint)
    # Same game configuration as for the training
    env = PacmanEnvironment(GAMES[args.game])
    if args.agent == "a2c":
        # A network trained with the distance planes has 2 + n_ghosts more input channels per frame
        try:
            weight = torch.load(checkpoint, map_location="cpu").get("features.0.weight")
        except Exception:
            weight = None
        planes = (weight is not None and weight.shape[1] ==
                  args.frames * (env.feature_image_shape[2] + 2 + env.n_ghosts))
        agent = A2C_PacmanAgent([env], n_frames=args.frames, distance_planes=planes)
        stockastic = not args.greedy
    else:
        agent = DQN_PacmanAgent([env], n_frames=args.frames)
        # Once all ghosts are eaten, a few random moves (epsilon) keep the greedy policy from
        # going round in circles (the moves are always greedy while ghosts are present)
        agent.epsilon = 0.05
        stockastic = not args.greedy
    try:
        agent.load(checkpoint)
    except RuntimeError:
        other = [g for g in GAMES if g != args.game]
        sys.exit(f"{checkpoint} does not fit the game {args.game} (it was trained on another game"
                 f" or with another number of frames): try --game {' or --game '.join(other)}")
    search = None
    if args.escape:
        if args.agent != "a2c" or args.game not in ("v2", "v3"):
            sys.exit("--escape is for the A2C agent on the games v2 and v3 (add -g v2)")
        try:
            from cpp import escape
            if not os.path.isfile(escape.FILES[args.game][1]):
                print("The escape table is computed once: a few minutes, 4 GB of memory, 1.4 GB on the disk", flush=True)
                escape.build_table(args.game)
            search = escape.EscapePlayer(agent, **ESCAPE_PLAYERS[args.game][1])
        except (ImportError, OSError, RuntimeError, subprocess.CalledProcessError) as e:
            sys.exit(f"--escape needs a C++ compiler and the C++ engine (see cpp/README.md): {e}")
    elif args.realtime:
        if args.agent != "a2c" or args.game != "v2":
            sys.exit("--realtime is for the A2C agent on the game v2 (add -g v2)")
        try:
            from cpp.live import LiveSearch
            search = LiveSearch(agent, args.mcts_model or os.path.join(REPO_DIR, "Trainings/ghost_model_v3.npz"),
                                DRAWINGS * args.speed, horizon=args.mcts_horizon, radius=args.mcts_radius,
                                max_simulations=args.mcts)
        except (ImportError, OSError, RuntimeError, subprocess.CalledProcessError) as e:
            sys.exit(f"--realtime needs the C++ engine, which could not be built (see cpp/README.md): {e}")
        cores, ms, n = search.calibrate()
        print(f"This computer: {ms:.1f} ms per simulation, network on {cores} core(s). "
              + (f"Search of {n} simulations within the {1000 * search.budget:.0f} ms of a move" if n else
                 f"Too slow to search within the {1000 * search.budget:.0f} ms of a move: the agent plays "
                 "alone (a larger --speed leaves more time)"))
    elif args.mcts > 0:
        if args.agent != "a2c":
            raise ValueError("--mcts needs the A2C agent (policy and value)")
        search = MCTS(agent, n_simulations=args.mcts, horizon=args.mcts_horizon, radius=args.mcts_radius,
                      ghost_model=args.mcts_ghosts, ghost_model_file=args.mcts_model)
    elif args.search > 0:
        search = LookaheadSearch(agent, n_simulations=args.search, horizon=args.horizon, radius=args.radius,
                                 mode=args.search_mode, ghost_model=args.ghost_model)
    return env, agent, stockastic, search


def play_games(player, games, base_seed, args, display=False, progress=True):
    '''
    Play the games whose numbers are in 'games' (game i uses the seed base_seed + i).
    Returns one record (dict) per game, and the search counters.
    '''
    env, agent, stockastic, search = player
    # Search counters at the start, to return only those of these games
    start_counters = (search.n_searches, search.n_changed) if search is not None else (0, 0)
    records = []
    for i in games:
        if progress:
            print(f'\r{i+1}', end='\r', flush=True)
        # The agent's start-position weights change at every game: keep them to replay the game
        weights = agent.weights.copy()
        set_seed(base_seed + i)
        has_lost_game, aborted, n_ghost, n_eaten_power_cookies, cause = play_game(
            env, agent, stockastic, display, wait=args.wait, speed=args.speed, max_moves=args.max_moves,
            search=search, live=args.realtime or args.escape)
        records.append({"game": i + 1, "seed": base_seed + i, "lost": has_lost_game, "aborted": aborted,
                        "ghosts": n_ghost, "power_cookies": n_eaten_power_cookies, "cause": cause,
                        "ghosts_eaten": env.n_ghosts_eaten, "moves": env.n_steps, "weights": weights if has_lost_game else None})
    counters = ((search.n_searches - start_counters[0], search.n_changed - start_counters[1])
                if search is not None else (0, 0))
    return records, counters


# Multiprocessing (--workers): each worker process loads its own agent once
_worker_player = None
_worker_args = None

def _init_worker(args, checkpoint):
    global _worker_player, _worker_args
    torch.set_num_threads(1)
    _worker_args = args
    _worker_player = make_player(args, checkpoint, quiet=True)

def _worker_play(task):
    games, base_seed = task
    # Batches are given to the workers in any order: reset the start-position weights
    # so that the games of a batch do not depend on the batches played before
    agent = _worker_player[1]
    agent.weights = np.ones_like(agent.weights)
    return play_games(_worker_player, games, base_seed, _worker_args, progress=False)


def main():
    args = parse_args()
    BoardView.redraw = args.redraw
    # Each game gets its own seed so that any game can be replayed identically
    base_seed = args.seed if args.seed is not None else random.SystemRandom().randrange(10**6)

    default = DEFAULT_CHECKPOINTS.get((args.game, args.agent), "")
    if args.realtime:
        default = REALTIME_CHECKPOINT
    elif args.escape and args.game in ESCAPE_PLAYERS:
        default = ESCAPE_PLAYERS[args.game][0]
    checkpoint = args.checkpoint or os.path.join(REPO_DIR, default)
    if not os.path.isfile(checkpoint):
        sys.exit(f"Checkpoint not found: {checkpoint}\n"
                 f"Use -c to give the checkpoint to load (a training saves its checkpoints "
                 f"in ./Tmp, e.g. -c Tmp/pacman_{args.agent}_final.pth).")

    player = make_player(args, checkpoint)
    env, agent, stockastic, search = player
    print(f"Loaded {checkpoint}")
    if args.escape:
        print("The network's opinion is weighed against the probability of escaping (escape table)")
    elif args.realtime:
        pass                                    # (make_player printed the settings)
    elif isinstance(search, MCTS):
        print(f"Monte Carlo tree search: {args.mcts} simulations per move, horizon {args.mcts_horizon}, "
              f"radius {args.mcts_radius}, {args.mcts_ghosts} ghosts")
    elif search is not None:
        print(f"Look-ahead search ({args.search_mode}, {args.ghost_model} ghosts): {args.search} "
              f"simulations per move, horizon {args.horizon}, radius {args.radius}")

    display = (args.display or args.games == 1) and not args.show_losses
    workers = 1 if display or args.realtime or args.escape else max(1, min(args.workers, args.games))

    if workers == 1:
        records, (n_searches, n_changed) = play_games(player, range(args.games), base_seed, args, display)
    else:
        # Games are distributed in small batches; results do not depend on the order of completion
        batch = 10
        tasks = [(range(k, min(k + batch, args.games)), base_seed) for k in range(0, args.games, batch)]
        records, n_searches, n_changed = [], 0, 0
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(workers, initializer=_init_worker, initargs=(args, checkpoint)) as pool:
            for recs, (s, c) in pool.imap_unordered(_worker_play, tasks):
                records += recs
                n_searches += s
                n_changed += c
                print(f'\r{len(records)}/{args.games}', end='\r', flush=True)
        records.sort(key=lambda r: r["game"])

    lost_games = [] # (game number, seed, start-position weights, moves, cause) of the lost games
    cause_count = defaultdict(int)
    lost = []
    abort_count = defaultdict(int)
    ghost_count = defaultdict(int)
    eaten_power_cookies_count = defaultdict(int)
    for r in records:
        if r["lost"]:
            cause_count[r["cause"]] += 1
            if args.cause is None or r["cause"] == args.cause:
                lost_games.append((r["game"], r["seed"], r["weights"], r["moves"], r["cause"]))
        if r["aborted"] == False:
            lost.append(r["lost"])
        ghost_count[r["ghosts"]] += 1.
        abort_count[r["ghosts"]] += int(r["aborted"])
        eaten_power_cookies_count[r["power_cookies"]] += 1.

    print("",end='\n')

    if args.games > 1:
        print_statistics(args.games, lost, abort_count, ghost_count, eaten_power_cookies_count,
                         sum(r["ghosts_eaten"] for r in records) if env.ghosts_come_back else None)
        print_loss_causes(args.games, cause_count)
    else:
        r = records[0]
        result = "aborted" if r["aborted"] else (f"lost ({r['cause']})" if r["lost"] else "won")
        ghosts = (f"Ghosts eaten: {r['ghosts_eaten']}" if env.ghosts_come_back else
                  f"Ghosts left: {r['ghosts']}")
        print(f"Game {result}. {ghosts}. Power cookies eaten: {r['power_cookies']}.")
    if n_searches:
        print(f"{'Escape table' if args.escape else 'Search'} used for {n_searches} moves ({n_searches/args.games:.1f} per game); "
              f"it changed the agent's move {n_changed} times ({100*n_changed/n_searches:.1f}%)")
    if args.realtime:
        print(search.report())
    workers_str = f" --workers {workers}" if workers > 1 else ""
    same = " with the same number of simulations" if args.realtime else ""
    print(f"Seed: {base_seed} (use --seed {base_seed}{workers_str} to play the same games again{same})")

    if args.show_losses:
        replay_lost_games(env, agent, stockastic, lost_games[:args.show_losses], len(lost_games), args, search)
    elif args.cause:
        print("--cause is only used with --show-losses")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def new_game(agent, seed):
    '''
    Start the game of seed 'seed' on its own: the same seed gives the same game whatever was
    played before (the start-position weights, which change at every game, are reset, and every
    random generator is seeded). Returns the first state. (play_games resets the weights once per
    call instead, as pacman_play.py -n N always did: game i of a set depends on the games before.)
    '''
    agent.weights = np.ones_like(agent.weights)
    set_seed(seed)
    agent.reset_episode()
    return agent.current_state[0]


def replay_lost_games(env, agent, stockastic, lost_games, n_lost, args, search=None):
    '''
    Replay lost games with display. A game is replayed identically by restoring
    its random seed and the agent's start-position weights.
    '''
    if not lost_games:
        print("No game lost: nothing to replay.")
        return
    selection = f" with cause '{args.cause}'" if args.cause else ""
    print(f"{n_lost} game(s) lost{selection}. Replaying {len(lost_games)} of them "
          "(close the window at the end of a game to see the next one).")
    for game, seed, weights, n_steps, cause in lost_games:
        print(f"Game {game} (seed {seed}): lost after {n_steps} moves ({cause}: {LOSS_CAUSES[cause]})")
        agent.weights = weights.copy()
        set_seed(seed)
        has_lost_game, _, _, _, _ = play_game(env, agent, stockastic, display=True, wait=args.wait,
                                              speed=args.speed, max_moves=args.max_moves, search=search)
        if not has_lost_game or env.n_steps != n_steps:
            print("\tWarning: the replayed game differs from the original one.")


if __name__ == "__main__":
    main()
