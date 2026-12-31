#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Apr 27 20:38:31 2024

@author: chris
"""

from pacman_env import PacmanEnvironment
from pacman_maps import board_cache, board_key
from algorithms import DQN, A2C
import random
import numpy as np
from scipy.spatial.distance import cdist
import os
import time
import json
from datetime import timedelta
from abc import ABC, abstractmethod

# Distance planes (see distance_planes): maze distances from every free cell, per board
_DISTANCES = board_cache()
DISTANCE_SCALE = 30.  # distances are divided by this and clipped to 1


def maze_distances(board):
    '''
    {cell: array of the shortest-path distances (in moves, through the free cells) from 'cell' to
    every cell of the board}, by breadth-first search; walls and unreachable cells get infinity.
    Cached per board.
    '''
    key = board_key(board)
    if key not in _DISTANCES:
        free = set(board.rooms)
        table = {}
        for start in free:
            d = np.full(board.map.shape, np.inf, dtype=np.float32)
            d[start] = 0
            frontier = [start]
            while frontier:
                nxt = []
                for i, j in frontier:
                    for n in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                        if n in free and d[n] == np.inf:
                            d[n] = d[i, j] + 1
                            nxt.append(n)
                frontier = nxt
            table[start] = d
        _DISTANCES[key] = (table, free)
    return _DISTANCES[key]


def distance_image(env):
    '''
    Distance planes, (rows, columns, 2 + n_ghosts) with the borders removed as in feature_image:
        0: Pacman's maze distance to every cell,
        1 ... n_ghosts: the maze distance from each ghost to every cell, a lower bound of when
           it can be there (a ghost waiting in the house: 1 + the distance from the house door;
           a ghost out of the game: far everywhere),
        last: 1 on the cells Pacman reaches strictly before every ghost could (his safe cells).
    Distances are divided by DISTANCE_SCALE and clipped to 1; walls are 1 (0 on the last plane).
    Computed from the walls and the current positions only, not from the ghosts' rules.
    '''
    table, free = maze_distances(env.map)
    far = np.full(env.map.map.shape, np.inf, dtype=np.float32)
    pac = table[tuple(env.current_pacman_pos)]
    ghost_d = [far] * env.n_ghosts
    for g in env.ghosts:
        ghost_d[g.id] = table.get(tuple(g.pos), far)
    if env.map.house_door is not None:
        for g in env.house_ghosts:
            ghost_d[g.id] = table[tuple(env.map.house_door)] + 1
    nearest = np.minimum.reduce(ghost_d) if ghost_d else far
    planes = [np.minimum(pac / DISTANCE_SCALE, 1.)]
    planes += [np.minimum(d / DISTANCE_SCALE, 1.) for d in ghost_d]
    planes.append(((pac < nearest) & np.isfinite(pac)).astype(np.float32))
    return np.stack(planes, axis=-1)[1:-1, 1:-1].astype(np.float32)
import torch
import torch.nn.functional as F
from typing import List
import pandas as pd
import pathlib
from collections import deque



def ghost_stats(games, env) -> str:
    '''
    The ghost part of the training log line. Game v1: the ghosts left at the end (eaten ghosts
    are gone for good). Game v2 (the eaten ghosts come back, so 3 are always left): the ghosts
    eaten per game, and the cookies left when a game is lost (where in the game Pacman is caught).
    '''
    if not env.ghosts_come_back:
        return f"ghosts left {np.mean([g['ghosts_left'] for g in games]):.2f}"
    lost = [g["cookies_left"] for g in games if g["lost"]]
    return (f"ghosts eaten {np.mean([g['ghosts_eaten'] for g in games]):.2f}, "
            f"cookies left when lost {np.mean(lost) if lost else 0:5.1f}")

def held_out_stats(net, held, batch=2048) -> str:
    '''
    The teacher's held-out positions (run_episodes(teacher_holdout=...)): the weighted KL from the
    search's distribution to the policy, and how often the policy's most likely move is the
    search's most visited one (on all the positions, and on those where the search overrides
    the agent).
    '''
    states, targets, weights, changed = held
    with torch.no_grad():
        logits = torch.cat([net(states[i:i + batch].float())[0] for i in range(0, len(states), batch)])
    log_p = F.log_softmax(logits, dim=1)
    kl = (targets * (torch.log(targets.clamp_min(1e-12)) - log_p)).sum(dim=1)
    agree = (logits.argmax(dim=1) == targets.argmax(dim=1)).float()
    over = f"{100 * agree[changed].mean().item():.1f}%" if changed.any() else "-"
    return (f" | held-out kl {(kl * weights).sum().item() / weights.sum().item():.3f}, "
            f"agree {100 * agree.mean().item():.1f}% (overrides {over})")


class PacmanAgent(ABC):
    '''
    Base class of the agents.

    The state given to the networks is made of the last 'n_frames' images of
    an environment stacked along the channel axis (one stack per environment).
    The image is either the environment's RGB(+power) image, optionally in
    grayscale, or its feature planes (features=True, see
    PacmanEnvironment.feature_image), with optionally the distance planes of distance_image
    (distance_planes=True, feature planes only).
    '''
    def __init__(self, pacman_envs: List[PacmanEnvironment], n_frames=1, grayscale=False, features=False,
                 distance_planes=False):
        self.pacman_envs = pacman_envs
        self.n_envs = len(pacman_envs)
        self.weights = np.ones(len(self.pacman_envs[0].valid_pos))
        self.actions = self.pacman_envs[0].get_all_actions()
        self.n_actions = len(self.actions)
        self.features = features
        self.grayscale = grayscale and not features
        self.n_frames = n_frames

        env = self.pacman_envs[0]
        rows, columns, channels = env.feature_image_shape if features else env.rgb_image_shape
        self.distance_planes = distance_planes and features
        if self.distance_planes:
            channels += 2 + env.n_ghosts
        self.img_n_channels = 1 if self.grayscale else channels
        self.input_shape = (self.img_n_channels * self.n_frames, rows, columns)

        self.frame_stacks = [deque(maxlen=self.n_frames) for _ in range(self.n_envs)]
        self.current_state = [None] * self.n_envs
        self.episode_rewards = []

    def reset(self):
        for i in range(self.n_envs):
            self.pacman_envs[i].reset()
        self.current_state = [None] * self.n_envs
        self.episode_rewards = []

    def reset_episode(self):
        '''
        Start a new game in every environment.
        '''
        for env_idx in range(self.n_envs):
            self.reset_env(env_idx)
            self.current_state[env_idx] = self.observe(env_idx, reset=True)
        self.episode_rewards = []

    def reset_env(self, env_idx):
        '''
        Reset one environment with a start position chosen so that
        rarely used start positions are favoured.
        '''
        start_pos = None
        while start_pos == None:
            pos_selection_distribution = np.reciprocal(self.weights)
            pos_selection_distribution = pos_selection_distribution / np.sum(pos_selection_distribution)
            idx  = np.random.choice(list(range(len(self.pacman_envs[env_idx].valid_pos))), p=pos_selection_distribution)
            
            start_pos = self.pacman_envs[env_idx].valid_pos[idx]
            self.weights[idx] += 1
            
            if (self.pacman_envs[env_idx].start_ghosts_pos != None and
                np.min(cdist([start_pos], self.pacman_envs[env_idx].start_ghosts_pos)) < 2):
                start_pos = None
        
        self.pacman_envs[env_idx].reset(start_pos)

    def observation(self, env_idx):
        '''
        Current image of an environment as a (channels, height, width) float32 array.
        '''
        return self.observation_of(self.pacman_envs[env_idx])

    def observation_of(self, env):
        '''
        Same as observation() for any environment (e.g. a copy used for a simulation).
        '''
        img = env.feature_image if self.features else env.rgb_image
        if self.distance_planes:
            img = np.concatenate([img, distance_image(env)], axis=-1)
        if self.grayscale:
            scale = np.array([0.2989, 0.5870, 0.1140], dtype='float32')
            img = np.dot(img[..., :3], scale)[..., np.newaxis]
        return np.ascontiguousarray(np.transpose(img, (2, 0, 1)), dtype=np.float32)

    def stacked_observation(self, env_idx, reset=False):
        '''
        State of environment 'env_idx': its last n_frames images stacked along
        the channel axis (oldest first). On reset, the first image is repeated.
        Must be called once after each move (it pushes the new image).
        '''
        obs = self.observation(env_idx)
        stack = self.frame_stacks[env_idx]
        if reset:
            stack.clear()
            stack.extend([obs] * self.n_frames)
        else:
            stack.append(obs)
        return np.concatenate(stack, axis=0)

    def observe(self, env_idx=0, reset=False):
        '''
        Same as stacked_observation() but as a (1, channels, height, width)
        tensor; also updates current_state. Used to play games.
        '''
        state = torch.from_numpy(self.stacked_observation(env_idx, reset)).unsqueeze(0)
        self.current_state[env_idx] = state
        return state

    @abstractmethod
    def select_action(self, state, stockastic=False, env_idx=0):
        '''
        Returns (action index, action) for a state of shape (1, C, H, W).
        '''
        pass

    @abstractmethod
    def run_episodes(self, **kwargs):
        '''
        Training.
        '''
        pass

    @abstractmethod
    def save(self, filename):
        pass

    @abstractmethod
    def load(self, filename):
        pass



class DQN_PacmanAgent(PacmanAgent):
    '''
    DQN agent.

    Training (run_episodes) steps all the environments in lockstep: at each
    step the Q-network evaluates the states of all environments in a single
    batched forward pass (efficient on GPU), every environment performs one
    move, finished games are restarted immediately, and the network is updated
    every 'train_freq' steps. Schedules (epsilon, learning rate) are expressed
    in environment steps rather than in episodes.
    '''
    def __init__(self, pacman_envs: List[PacmanEnvironment], gamma=0.99, initial_lr=2.5e-4, initial_tau=0.005,
                 grayscale=False, n_frames=1, batch_size=128, buffer_capacity=200_000, n_step=3,
                 double=True, network="dueling", reward_scale=0.1, device=None):
        super().__init__(pacman_envs, n_frames, grayscale)
        self.epsilon = 1
        self.lr = initial_lr
        self.DQN = DQN(self.input_shape, self.n_actions, gamma, initial_lr, initial_tau,
                       batch_size=batch_size, buffer_capacity=buffer_capacity,
                       n_envs=self.n_envs, n_step=n_step, double=double,
                       network=network, reward_scale=reward_scale, device=device)
        print(f"DQN agent on device: {self.DQN.device}. Input shape: {self.input_shape}")
        
    def epsilon_greedy(self, state, stockastic):
        def rand_argmax(tens):
            condition = (tens == tens.max()).flatten()
            max_inds = torch.argwhere(condition)
            return int(np.random.choice(max_inds.flatten()))

        p = np.random.random()
        if stockastic == False or p < (1 - self.epsilon):
            qvalues = self.DQN.qvalues(state).cpu()
            return rand_argmax(qvalues)
        return random.randint(0, self.n_actions - 1)
    
    def select_action(self, state, stockastic=False, env_idx=0):
        # Get the index of the action to perform according to current policy
        action_idx = self.epsilon_greedy(state, stockastic)
        return action_idx, self.actions[action_idx]

    # Run steps for training
    def run_episodes(self, total_steps=3_000_000, episode_max_length=1000,
                     epsilon_start=1.0, epsilon_end=0.02, epsilon_fraction=0.25,
                     learning_starts=20_000, train_freq=1, gradient_steps=1,
                     min_lr=None, log_interval=200, save_interval=250_000,
                     save_dir="./Tmp", start_step=0, max_seconds=None, history=None):
        '''
        Train the agent.
        parameters:
            total_steps: total number of environment steps (transitions), all environments together.
            episode_max_length: games longer than this are aborted (truncated, not terminal).
            epsilon_start, epsilon_end, epsilon_fraction: epsilon decays linearly from
                epsilon_start to epsilon_end over the first epsilon_fraction * total_steps steps.
            learning_starts: number of transitions collected before learning starts.
            train_freq, gradient_steps: 'gradient_steps' updates every 'train_freq'
                vector steps (one vector step = one move in every environment).
            min_lr: if set, the learning rate decays linearly from initial_lr to min_lr.
            log_interval: print statistics every 'log_interval' finished games.
            save_interval: save the network every 'save_interval' steps.
            start_step, max_seconds, history: to split a long training over several sessions.
                The training stops after 'max_seconds' (saving a checkpoint and the progress in
                pacman_dqn_progress.json); the next session continues it with 'start_step' (the
                step reached) and 'history' (the games already played), and the epsilon and
                learning rate schedules continue where they stopped (the replay memory is not
                saved: it is filled again during the first 'learning_starts' steps).
        '''
        n_envs = self.n_envs
        save_dir = pathlib.Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        self.reset()
        states = []
        for env_idx in range(n_envs):
            self.reset_env(env_idx)
            states.append(self.stacked_observation(env_idx, reset=True))
        states = np.stack(states)

        ep_rewards = np.zeros(n_envs)
        ep_lengths = np.zeros(n_envs, dtype=np.int64)
        history = list(history) if history is not None else []
        loss_sum, q_sum, n_updates = 0., 0., 0
        lr = self.lr
        step, vec_step, logged = start_step, 0, len(history)
        next_save = (start_step // save_interval + 1) * save_interval
        start = time.time()
        last_log_time, last_log_step = start, start_step

        def save_progress():
            with open(save_dir / "pacman_dqn_progress.json", "w") as f:
                json.dump({"step": int(step), "total_steps": int(total_steps)}, f)

        while step < total_steps:
            if max_seconds is not None and time.time() - start > max_seconds:
                break
            # Linear epsilon schedule
            frac = min(1., step / max(1., epsilon_fraction * total_steps))
            self.epsilon = epsilon_start + frac * (epsilon_end - epsilon_start)

            # Batched epsilon-greedy action selection for all environments
            greedy = self.DQN.qvalues(states).argmax(dim=1).cpu().numpy()
            explore = np.random.random(n_envs) < self.epsilon
            actions = np.where(explore, np.random.randint(0, self.n_actions, n_envs), greedy)

            next_states = np.empty_like(states)
            for env_idx, env in enumerate(self.pacman_envs):
                reward = env.step(self.actions[actions[env_idx]])
                ep_rewards[env_idx] += reward
                ep_lengths[env_idx] += 1
                obs = self.stacked_observation(env_idx)
                done = env.end
                truncated = (not done) and ep_lengths[env_idx] >= episode_max_length
                self.DQN.memory.push(env_idx, states[env_idx], actions[env_idx], reward, obs, done, truncated)

                if done or truncated:
                    history.append({"step": step, "reward": ep_rewards[env_idx],
                                    "length": ep_lengths[env_idx],
                                    "won": bool(done and not env.dead), "lost": bool(env.dead),
                                    "aborted": bool(truncated), "ghosts_left": env.n_ghosts_in_game,
                                    "ghosts_eaten": env.n_ghosts_eaten,
                                    "cookies_left": len(env.cookies) + len(env.power_cookies),
                                    "power_cookies_eaten": env.n_eaten_power_cookies})
                    self.reset_env(env_idx)
                    obs = self.stacked_observation(env_idx, reset=True)
                    ep_rewards[env_idx] = 0.
                    ep_lengths[env_idx] = 0
                next_states[env_idx] = obs

            states = next_states
            step += n_envs
            vec_step += 1

            # Learning
            if step - start_step >= learning_starts and vec_step % train_freq == 0:
                for _ in range(gradient_steps):
                    loss, q = self.DQN.learn()
                    loss_sum += loss
                    q_sum += q
                    n_updates += 1
                if min_lr is not None:
                    progress = (step - learning_starts) / max(1, total_steps - learning_starts)
                    lr = self.lr + min(1., progress) * (min_lr - self.lr)
                    self.DQN.set_lr(lr)

            # Logging
            if len(history) - logged >= log_interval:
                logged = len(history)
                recent = history[-log_interval:]
                now = time.time()
                sps = (step - last_log_step) / (now - last_log_time)
                last_log_time, last_log_step = now, step
                avg = lambda k: np.mean([h[k] for h in recent])
                loss_str = (f"loss {float(loss_sum)/n_updates:.4f}, Q {float(q_sum)/n_updates:.2f}, "
                            if n_updates else "")
                print(f"{timedelta(seconds=int(now - start))} | step {step:>9} | games {len(history):>7} | "
                      f"eps {self.epsilon:.3f} | reward {avg('reward'):7.2f} | "
                      f"won {100*avg('won'):5.1f}% lost {100*avg('lost'):5.1f}% aborted {100*avg('aborted'):4.1f}% | "
                      f"{ghost_stats(recent, self.pacman_envs[0])} | len {avg('length'):5.1f} | "
                      f"{loss_str}lr {lr:.2e} | {sps:.0f} steps/s", flush=True)
                loss_sum, q_sum, n_updates = 0., 0., 0

            # Checkpoints
            if step >= next_save:
                next_save += save_interval
                self.save(str(save_dir / f"pacman_dqn_{step}.pth"))
                pd.DataFrame(history).to_csv(save_dir / "pacman_dqn_training_log.csv", index=False)
                save_progress()

        pd.DataFrame(history).to_csv(save_dir / "pacman_dqn_training_log.csv", index=False)
        save_progress()
        if step < total_steps:
            # Time limit of the session: continue in another session
            self.save(str(save_dir / f"pacman_dqn_{step}.pth"))
            print(f"Session time limit reached at step {step} of {total_steps} "
                  f"({timedelta(seconds=int(time.time() - start))}): continue in a new session")
        else:
            self.save(str(save_dir / "pacman_dqn_final.pth"))
            print(f"Training done: {step} steps, {len(history)} games, {timedelta(seconds=int(time.time() - start))}")
        return history

    def save(self, filename):
        self.DQN.save(filename)
        
    def load(self, filename):
        self.DQN.load(filename)



class A2C_PacmanAgent(PacmanAgent):
    '''
    Actor-critic agent (A2C, or PPO with ppo_epochs > 1).

    - Input: the environment's feature planes (walls, cookies, power cookies,
      Pacman, one plane per ghost, power level), 2 stacked frames by default
      so that the direction in which the ghosts move is visible.
    - Network: full-resolution actor-critic CNN, made exactly equivariant to the
      left-right mirror symmetry of the board when the board is symmetric
      (symmetric=True).
    - Training (run_episodes): all environments step in lockstep for n_steps,
      then advantages are computed with GAE and the network is updated with
      PPO (or A2C when ppo_epochs=1 and n_minibatches=1).
    - Optional curriculum: the ghosts' aggressiveness starts at
      'curriculum_start' times its configured value and increases linearly to
      the full value over the first 'curriculum_fraction' of the training.
    - Optional late starts (exploring starts): copies of the agent's own games are
      taken when they reach a number of cookies left drawn in 'late_start_cookies',
      and a new game starts from one of these copies with probability
      'late_start_prob' instead of from the beginning, so that the end of the game,
      where most games are lost, is practised more often.
    - Optional death starts: when Pacman is caught, a copy of his game taken a few
      moves before (drawn in 'death_start_moves') is kept, and a new game starts from
      one of these copies with probability 'death_start_prob': Pacman practises the
      situations in which he lost, the ghosts drawing new random moves each time
      (a form of prioritised replay of the starting states, as in Prioritized Level
      Replay). Each copy is used at most 'death_start_reuse' times.
    - Optional heat-map shaping: Pacman builds from his own games a map of the cells whose
      cookies, when still on the board late in the game, go with lost games (the "danger" of
      a cell), and the rewards receive the potential-based shaping gamma Phi(s') - Phi(s), with
      Phi(s) = -heat_shaping * (sum of the dangers of the cells that still hold a cookie) and
      Phi = 0 at the end of a game: eating a dangerous cookie is rewarded at once, without
      changing which policies are optimal (Ng, Harada and Russell, 1999).
    '''
    def __init__(self, pacman_envs: List[PacmanEnvironment], gamma=0.99, initial_lr=2.5e-4, n_frames=2,
                 gae_lambda=0.95, entropy_coef=0.03, value_loss_coef=0.5, ppo_epochs=4, n_minibatches=4,
                 clip_eps=0.2, reward_scale=0.1, symmetric=True, channels=(32, 64, 32), hidden=256,
                 distance_planes=False, device=None):
        super().__init__(pacman_envs, n_frames, grayscale=False, features=True,
                         distance_planes=distance_planes)
        self.lr = initial_lr

        action_mirror = None
        board = self.pacman_envs[0].map.map
        if symmetric:
            if np.array_equal(board, board[:, ::-1]):
                mirror_name = {'E': 'W', 'W': 'E', 'N': 'N', 'S': 'S', 'I': 'I'}
                action_mirror = [self.actions.index(mirror_name[a]) for a in self.actions]
            else:
                print("The board is not left-right symmetric: symmetric network disabled.")

        self.A2C = A2C(self.input_shape, self.n_actions, gamma=gamma, initial_lr=initial_lr,
                       gae_lambda=gae_lambda, entropy_coef=entropy_coef, value_loss_coef=value_loss_coef,
                       ppo_epochs=ppo_epochs, n_minibatches=n_minibatches, clip_eps=clip_eps,
                       reward_scale=reward_scale, action_mirror=action_mirror, channels=channels,
                       hidden=hidden, device=device)
        n_params = sum(p.numel() for p in self.A2C.a2c_net.parameters())
        print(f"A2C agent on device: {self.A2C.device}. Input shape: {self.input_shape}. "
              f"Symmetric network: {action_mirror is not None}. Network: channels {tuple(channels)}, "
              f"hidden {hidden}, {n_params:,} parameters. Distance planes: {self.distance_planes}")

    def select_action(self, state, stockastic=False, env_idx=0):
        actions, _, _ = self.A2C.act(state, stochastic=stockastic)
        action_idx = int(actions[0])
        return action_idx, self.actions[action_idx]

    def run_episodes(self, total_steps=20_000_000, n_steps=128, episode_max_length=1000,
                     min_lr=None, curriculum_fraction=0., curriculum_start=0.3,
                     late_start_prob=0., late_start_cookies=(10, 40), late_start_buffer=2000,
                     death_start_prob=0., death_start_moves=(5, 20), death_start_buffer=2000,
                     death_start_reuse=4, heat_shaping=0., heat_stage=20, heat_games=5000,
                     heat_warmup=2000, heat_state_file=None,
                     kl_target=None, kl_lr_bounds=(2.5e-5, 1e-3), kl_smoothing=1., start_lr=None,
                     teacher_data=None, teacher_coef=1., teacher_batch=256, teacher_changed_weight=5.,
                     teacher_holdout=0., teacher_holdout_files=None, guide=None, log_interval=500,
                     save_interval=1_000_000, save_dir="./Tmp",
                     start_step=0, max_seconds=None, history=None):
        '''
        Train the agent.
        parameters:
            total_steps: total number of environment steps (transitions), all environments together.
            n_steps: rollout length per environment between two updates
                (an update uses n_steps * n_envs transitions).
            episode_max_length: games longer than this are aborted (truncated, not terminal).
            min_lr: if set, the learning rate decays linearly from initial_lr to min_lr.
            curriculum_fraction, curriculum_start: see the class description (0 = no curriculum).
            late_start_prob: probability that a new game starts from a copy of an earlier game
                (0 = always from the beginning). The copies are taken from the games started
                from the beginning, when they reach a number of cookies left drawn uniformly
                in late_start_cookies (min, max); late_start_buffer copies are kept (a new copy
                replaces a random one when the buffer is full). The log tells the two kinds of
                games apart ("late_start"); the printed rates are those of the games started
                from the beginning.
            death_start_prob: probability that a new game starts from a copy of a game taken
                a number of moves before Pacman was caught, drawn uniformly in death_start_moves
                (min, max). The copies come from the games started from the beginning or late
                (not from the death starts themselves); death_start_buffer copies are kept, each
                used at most death_start_reuse times. The log marks these games
                ("death_start"); death_start_prob + late_start_prob must be at most 1.
            heat_shaping: weight k of the heat-map shaping (0: none). The danger of a cell c is
                d(c) = max(0, P(lost | c holds a cookie when heat_stage cookies are left) - P(lost)),
                estimated from the games that reach heat_stage cookies left (not the death
                starts), with exponentially decaying counts (memory of about heat_games games)
                and a prior of 20 games at the average loss rate; the shaping starts after
                heat_warmup such games. Each reward receives gamma Phi(s') - Phi(s) (in game
                units, before reward_scale), Phi(s) = -k sum_c d(c) over the cells holding a
                cookie, Phi = 0 at the end of a game (an aborted game keeps its Phi(s')). The
                statistics are saved in pacman_a2c_heat.npz and reloaded from heat_state_file.
            kl_target: if set, a KL-adaptive learning rate replaces the schedule of min_lr (course,
                chapter 9, "KL-adaptive learning rate"): after each update, with d the KL between
                the policies before and after it (the logged approx_kl; with kl_smoothing < 1,
                an exponential average of weight kl_smoothing over the last updates), the
                learning rate is divided by 1.5 if d > 2 kl_target, multiplied by 1.5
                if d < kl_target / 2, and kept within kl_lr_bounds. It starts at initial_lr, or
                at start_lr when a training is continued (the rate saved in the progress file).
            teacher_data: if set, a file of Tools/teacher_data.py (or a list of files, or a pattern
                such as "/kaggle/input/**/teacher_*.npz", ** matching any number of folders) (a search's targets on positions
                of the agent's games, with the same input planes as this agent): at each PPO
                minibatch, teacher_coef times the cross-entropy between teacher_batch of these
                targets and the policy is added to the loss (weight teacher_changed_weight where
                the search overrides the agent's move): PPO with a KL penalty towards the search.
            teacher_holdout: share of the teacher's games (all their positions) kept out of the
                training (chosen at random with a fixed seed, so the same when a training is
                continued). At each log line, the weighted KL from the search's distribution to
                the policy on these positions ("held-out kl"), and how often the policy's most
                likely move is the search's most visited one, on all of them and on those where
                the search overrides the agent ("agree", "overrides"): how much of the teaching
                carries over to positions the network was not trained on.
            teacher_holdout_files: if set (a file, a list or a pattern, as teacher_data), the
                held-out games are drawn only from these files: when the network was already
                trained on the other files (an earlier round of teaching), only the new games
                are unseen positions.
            guide: if set, a function that gives, for an environment, the term added to the network's
                logits, one number per action (cpp.escape.Guide: the escape table): the policy that
                plays and that is trained is softmax(logits + guide(env)) (course, chapter 19).
                The network must be played with the same guide afterwards.
            log_interval: print statistics every 'log_interval' finished games.
            save_interval: save the network every 'save_interval' steps (and, for a continuation,
                Adam's state in pacman_a2c_optimizer.pth and the progress in
                pacman_a2c_progress.json).
            start_step, max_seconds, history: to split a training over several sessions.
                The training stops after 'max_seconds' (saving a checkpoint); a training
                interrupted after a checkpoint (time limit, or session lost) is continued
                with 'start_step' (the step of the checkpoint) and 'history' (the games already
                played): the learning rate and the curriculum continue where they stopped
                (load the network, and Adam's state with A2C.load_optimizer, before). initial_lr
                must be the one of the first session. The copies of the late starts are not
                saved: they are taken again.
        '''
        n_envs = self.n_envs
        T = n_steps
        gamma = self.A2C.gamma
        reward_scale = self.A2C.reward_scale
        save_dir = pathlib.Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        base_levels = [list(env.ghost_aggressiveness_levels) for env in self.pacman_envs]

        def curriculum_scale(step):
            if curriculum_fraction <= 0:
                return 1.
            return curriculum_start + (1. - curriculum_start) * min(1., step / (curriculum_fraction * total_steps))

        def cookies_left(env):
            return len(env.cookies) + len(env.power_cookies)

        # Heat-map shaping: decaying counts, per cell, of the games that reached heat_stage cookies
        # left with a cookie on the cell (heat_n) and of those that were lost (heat_l), and the
        # same for all such games (heat_N, heat_L)
        rows, cols = self.pacman_envs[0].map.rows, self.pacman_envs[0].map.columns
        heat_n, heat_l = np.zeros((rows, cols)), np.zeros((rows, cols))
        heat_N = heat_L = 0.
        heat_seen = 0
        if heat_state_file is not None and os.path.isfile(heat_state_file):
            h = np.load(heat_state_file)
            heat_n, heat_l = h["n"], h["l"]
            heat_N, heat_L, heat_seen = float(h["N"]), float(h["L"]), int(h["seen"])
            print(f"Heat-map statistics restored ({heat_seen} games)")
        danger = np.zeros((rows, cols))
        heat_mask = [None] * n_envs

        def update_danger():
            p = heat_L / max(heat_N, 1e-9)
            danger[:] = np.maximum(0., (heat_l + 20 * p) / (heat_n + 20) - p)

        def potential(env):
            if heat_shaping <= 0 or heat_seen < heat_warmup:
                return 0.
            cells = env.cookies + env.power_cookies
            if not cells:
                return 0.
            i, j = zip(*cells)
            return -heat_shaping * float(danger[list(i), list(j)].sum())
        if heat_seen > 0:
            update_danger()

        # Late starts: copies of games (env.clone()) and, for each environment, whether its game
        # started late and the number of cookies left at which to copy it (None: no copy)
        snapshots = []
        late_game = [False] * n_envs
        copy_at = [None] * n_envs
        # Death starts: the last moves of each game (copies), and the copies kept from the
        # games lost, with the number of times each was used
        if death_start_prob + late_start_prob > 1:
            raise ValueError("death_start_prob + late_start_prob must be at most 1")
        recent_states = [deque(maxlen=death_start_moves[1] + 1) for _ in range(n_envs)]
        death_snapshots, death_uses = [], []
        death_game = [False] * n_envs

        def restore(env, snapshot, levels):
            # Continue a copy of an earlier game (copied again: the snapshot stays unchanged)
            env.__dict__.update(snapshot.clone().__dict__)
            env.ghost_aggressiveness_levels = levels
            for ghost in env.ghosts + env.house_ghosts + env.dead_ghosts:
                ghost.aggressiveness = levels[ghost.id]

        def new_game(env_idx, scale):
            env = self.pacman_envs[env_idx]
            # Each environment gets its own list (the config's list is shared)
            levels = [a * scale for a in base_levels[env_idx]]
            env.ghost_aggressiveness_levels = levels
            u = np.random.random() if (late_start_prob > 0 or death_start_prob > 0) else 1.
            death_game[env_idx] = late_game[env_idx] = False
            if u < death_start_prob and len(death_snapshots) >= 50:
                k = np.random.randint(len(death_snapshots))
                restore(env, death_snapshots[k], levels)
                death_uses[k] += 1
                if death_uses[k] >= death_start_reuse:
                    death_snapshots[k], death_uses[k] = death_snapshots[-1], death_uses[-1]
                    death_snapshots.pop()
                    death_uses.pop()
                death_game[env_idx], copy_at[env_idx] = True, None
            elif u < death_start_prob + late_start_prob and len(snapshots) >= 100:
                restore(env, snapshots[np.random.randint(len(snapshots))], levels)
                late_game[env_idx], copy_at[env_idx] = True, None
            else:
                self.reset_env(env_idx)
                copy_at[env_idx] = (np.random.randint(late_start_cookies[0], late_start_cookies[1] + 1)
                                    if late_start_prob > 0 else None)
            recent_states[env_idx].clear()
            if death_start_prob > 0:
                recent_states[env_idx].append(env.clone())
            return self.stacked_observation(env_idx, reset=True)

        scale = curriculum_scale(0)
        states = np.stack([new_game(i, scale) for i in range(n_envs)])

        buf_states = np.zeros((T, n_envs, *self.input_shape), dtype=np.float32)
        buf_actions = np.zeros((T, n_envs), dtype=np.int64)
        buf_guide = np.zeros((T, n_envs, self.n_actions), dtype=np.float32) if guide is not None else None
        buf_log_probs = np.zeros((T, n_envs), dtype=np.float32)
        buf_values = np.zeros((T, n_envs), dtype=np.float32)
        buf_rewards = np.zeros((T, n_envs), dtype=np.float32)
        buf_dones = np.zeros((T, n_envs), dtype=np.float32)

        ep_rewards = np.zeros(n_envs)
        ep_lengths = np.zeros(n_envs, dtype=np.int64)
        history = list(history) if history is not None else []
        update_stats = []
        step, logged = start_step, len(history)
        next_save = (start_step // save_interval + 1) * save_interval
        teacher = teacher_held = None
        if teacher_data is not None:
            import glob as _glob
            names = teacher_data if isinstance(teacher_data, (list, tuple)) else [teacher_data]
            files = sorted({f for n in names for f in _glob.glob(n, recursive=True)})
            if not files:
                found = _glob.glob("/kaggle/input/**/*.npz", recursive=True) + _glob.glob("**/teacher*.npz", recursive=True)
                raise FileNotFoundError(f"no file matches {teacher_data}; .npz files found: {found[:20]}")
            parts = [np.load(f) for f in files]
            t = {k: np.concatenate([q[k] for q in parts]) for k in ("states", "targets", "changed")}
            if tuple(t["states"].shape[1:]) != tuple(self.input_shape):
                raise ValueError(f"{teacher_data}: states of shape {t['states'].shape[1:]}, "
                                 f"the network takes {self.input_shape}")
            # The game of each position (files of Tools/teacher_data.py merge; otherwise one per file)
            games = np.concatenate([q["game"] if "game" in q.files else np.full(len(q["targets"]), -1 - i)
                                    for i, q in enumerate(parts)])
            ids = np.unique(games)
            pool = ids
            if teacher_holdout_files is not None:
                hn = teacher_holdout_files if isinstance(teacher_holdout_files, (list, tuple)) \
                    else [teacher_holdout_files]
                hfiles = {f for n in hn for f in _glob.glob(n, recursive=True)}
                if not hfiles & set(files):
                    raise FileNotFoundError(f"no teacher file matches {teacher_holdout_files}")
                pool = np.unique(np.concatenate([g for f, g in zip(files, np.split(games, np.cumsum(
                    [len(q["targets"]) for q in parts])[:-1])) if f in hfiles]))
            n_out = int(round(teacher_holdout * len(pool)))
            out_ids = np.random.default_rng(0).choice(pool, n_out, replace=False) if n_out else []
            held = np.isin(games, out_ids)
            dev = self.A2C.device
            weights = np.where(t["changed"], teacher_changed_weight, 1.)
            teacher = (torch.as_tensor(t["states"][~held], device=dev),
                       torch.as_tensor(t["targets"][~held], device=dev, dtype=torch.float32),
                       torch.as_tensor(weights[~held], device=dev, dtype=torch.float32),
                       teacher_coef, teacher_batch)
            if held.any():
                teacher_held = (torch.as_tensor(t["states"][held], device=dev),
                                torch.as_tensor(t["targets"][held], device=dev, dtype=torch.float32),
                                torch.as_tensor(weights[held], device=dev, dtype=torch.float32),
                                torch.as_tensor(t["changed"][held], device=dev))
            print(f"Teacher: {int((~held).sum())} positions from {len(ids) - n_out} games in "
                  f"{len(files)} file(s) ({int(t['changed'][~held].sum())} where the search "
                  f"overrides the agent), coefficient {teacher_coef}"
                  + (f"; held out: {int(held.sum())} positions of {n_out} games "
                     f"({int(t['changed'][held].sum())} overrides)" if held.any() else ""), flush=True)
        lr = self.lr
        kl_avg = None
        if kl_target is not None:
            lr = start_lr if start_lr is not None else self.lr
            self.A2C.set_lr(lr)
        elif min_lr is not None:
            lr = self.lr + min(1., step / total_steps) * (min_lr - self.lr)
            self.A2C.set_lr(lr)
        start = time.time()
        last_log_time, last_log_step = start, start_step

        def save_checkpoint(name):
            self.save(str(save_dir / name))
            self.A2C.save_optimizer(str(save_dir / "pacman_a2c_optimizer.pth"), step)
            pd.DataFrame(history).to_csv(save_dir / "pacman_a2c_training_log.csv", index=False)
            with open(save_dir / "pacman_a2c_progress.json", "w") as f:
                json.dump({"step": int(step), "total_steps": int(total_steps), "initial_lr": self.lr,
                           "gamma": gamma, "heat_shaping": heat_shaping,
                           "distance_planes": self.distance_planes,
                           "kl_target": kl_target, "lr": lr, "teacher_data": teacher_data,
                           "teacher_coef": teacher_coef, "teacher_holdout": teacher_holdout,
                           "teacher_holdout_files": teacher_holdout_files,
                           "min_lr": min_lr, "curriculum_fraction": curriculum_fraction,
                           "curriculum_start": curriculum_start}, f)
            if heat_shaping > 0:
                np.savez(save_dir / "pacman_a2c_heat.npz", n=heat_n, l=heat_l, N=heat_N, L=heat_L,
                         seen=heat_seen)

        while step < total_steps:
            if max_seconds is not None and time.time() - start > max_seconds:
                break
            scale = curriculum_scale(step)

            # Collect a rollout of T steps in every environment
            for t in range(T):
                if guide is not None:
                    buf_guide[t] = [guide(env) for env in self.pacman_envs]
                actions, log_probs, values = self.A2C.act(states, guide=None if guide is None else buf_guide[t])
                buf_states[t] = states
                buf_actions[t] = actions
                buf_log_probs[t] = log_probs
                buf_values[t] = values

                next_states = np.empty_like(states)
                for env_idx, env in enumerate(self.pacman_envs):
                    phi = potential(env)
                    reward = env.step(self.actions[actions[env_idx]])
                    ep_rewards[env_idx] += reward
                    ep_lengths[env_idx] += 1
                    obs = self.stacked_observation(env_idx)
                    done = env.end
                    truncated = (not done) and ep_lengths[env_idx] >= episode_max_length
                    if copy_at[env_idx] is not None and not (done or truncated) \
                            and cookies_left(env) <= copy_at[env_idx]:
                        copy_at[env_idx] = None
                        if len(snapshots) < late_start_buffer:
                            snapshots.append(env.clone())
                        else:
                            snapshots[np.random.randint(late_start_buffer)] = env.clone()

                    if heat_shaping > 0:
                        if heat_mask[env_idx] is None and not death_game[env_idx] \
                                and cookies_left(env) <= heat_stage:
                            heat_mask[env_idx] = env.cookies + env.power_cookies
                        # Shaping (Phi = 0 at the end of a game; an aborted game goes on)
                        reward_shaped = reward + gamma * (0. if done else potential(env)) - phi
                    else:
                        reward_shaped = reward
                    r = reward_shaped * reward_scale
                    if truncated:
                        # Aborted game: not a real end, bootstrap from the value of the reached state
                        r += gamma * self.A2C.values(obs[np.newaxis])[0]
                    buf_rewards[t, env_idx] = r
                    buf_dones[t, env_idx] = float(done or truncated)

                    if death_start_prob > 0:
                        if env.dead and not death_game[env_idx]:
                            # Keep a copy of the game taken some moves before Pacman was caught
                            # (recent_states[-1 - m]: m moves before the move that lost)
                            past = recent_states[env_idx]
                            lo, hi = death_start_moves[0], min(death_start_moves[1], len(past) - 1)
                            if hi >= lo:
                                snap = past[-1 - np.random.randint(lo, hi + 1)]
                                if len(death_snapshots) < death_start_buffer:
                                    death_snapshots.append(snap)
                                    death_uses.append(0)
                                else:
                                    k = np.random.randint(death_start_buffer)
                                    death_snapshots[k], death_uses[k] = snap, 0
                        elif not (done or truncated):
                            recent_states[env_idx].append(env.clone())

                    if done or truncated:
                        if heat_shaping > 0 and heat_mask[env_idx] is not None:
                            decay = 1. - 1. / heat_games
                            heat_n *= decay
                            heat_l *= decay
                            heat_N, heat_L = decay * heat_N + 1., decay * heat_L + float(env.dead)
                            if heat_mask[env_idx]:
                                i, j = zip(*heat_mask[env_idx])
                                heat_n[list(i), list(j)] += 1.
                                if env.dead:
                                    heat_l[list(i), list(j)] += 1.
                            heat_seen += 1
                            if heat_seen % 100 == 0:
                                update_danger()
                        heat_mask[env_idx] = None
                        history.append({"step": step, "reward": ep_rewards[env_idx],
                                        "length": ep_lengths[env_idx],
                                        "won": bool(done and not env.dead), "lost": bool(env.dead),
                                        "aborted": bool(truncated), "ghosts_left": env.n_ghosts_in_game,
                                        "ghosts_eaten": env.n_ghosts_eaten,
                                        "cookies_left": len(env.cookies) + len(env.power_cookies),
                                        "power_cookies_eaten": env.n_eaten_power_cookies,
                                        "aggressiveness_scale": scale, "late_start": late_game[env_idx],
                                        "death_start": death_game[env_idx]})
                        obs = new_game(env_idx, scale)
                        ep_rewards[env_idx] = 0.
                        ep_lengths[env_idx] = 0
                    next_states[env_idx] = obs
                states = next_states
                step += n_envs

            # Advantages and update
            advantages, returns = self.A2C.compute_gae(buf_rewards, buf_values, buf_dones,
                                                       self.A2C.values(states))
            update_stats.append(self.A2C.update(buf_states.reshape(T * n_envs, *self.input_shape),
                                                buf_actions.reshape(-1), buf_log_probs.reshape(-1),
                                                advantages.reshape(-1), returns.reshape(-1),
                                                teacher=teacher,
                                                guide=None if guide is None else
                                                buf_guide.reshape(T * n_envs, self.n_actions)))
            if kl_target is not None:
                d = update_stats[-1]["approx_kl"]
                kl_avg = d if kl_avg is None else (1 - kl_smoothing) * kl_avg + kl_smoothing * d
                if kl_avg > 2 * kl_target:
                    lr = max(lr / 1.5, kl_lr_bounds[0])
                elif kl_avg < kl_target / 2:
                    lr = min(lr * 1.5, kl_lr_bounds[1])
                self.A2C.set_lr(lr)
            elif min_lr is not None:
                lr = self.lr + min(1., step / total_steps) * (min_lr - self.lr)
                self.A2C.set_lr(lr)

            # Logging
            if len(history) - logged >= log_interval:
                logged = len(history)
                # Rates of the games started from the beginning (comparable with a training
                # without late starts)
                recent = [h for h in history[-log_interval:]
                          if not h["late_start"] and not h.get("death_start", False)] or history[-log_interval:]
                late = [h for h in history[-log_interval:] if h["late_start"]]
                death = [h for h in history[-log_interval:] if h.get("death_start", False)]
                now = time.time()
                sps = (step - last_log_step) / (now - last_log_time)
                last_log_time, last_log_step = now, step
                avg = lambda k: np.mean([h[k] for h in recent])
                u = {k: np.mean([s[k] for s in update_stats]) for k in update_stats[0]}
                update_stats = []
                curriculum_str = f"aggr x{scale:.2f} | " if curriculum_fraction > 0 else ""
                if late_start_prob > 0:
                    curriculum_str += (f"late starts {100*len(late)/log_interval:4.1f}% won "
                                       f"{100*np.mean([h['won'] for h in late]) if late else 0:5.1f}% | ")
                if death_start_prob > 0:
                    curriculum_str += (f"death starts {100*len(death)/log_interval:4.1f}% won "
                                       f"{100*np.mean([h['won'] for h in death]) if death else 0:5.1f}% | ")
                print(f"{timedelta(seconds=int(now - start))} | step {step:>9} | games {len(history):>7} | "
                      f"{curriculum_str}reward {avg('reward'):7.2f} | "
                      f"won {100*avg('won'):5.1f}% lost {100*avg('lost'):5.1f}% aborted {100*avg('aborted'):4.1f}% | "
                      f"{ghost_stats(recent, self.pacman_envs[0])} | len {avg('length'):5.1f} | "
                      f"entropy {u['entropy']:.3f}, v_loss {u['value_loss']:.3f}, kl {u['approx_kl']:.4f}, "
                      + (f"teacher kl {u['teacher_kl']:.3f}, " if "teacher_kl" in u else "") +
                      f"clip {u['clip_frac']:.2f} | lr {lr:.2e} | {sps:.0f} steps/s"
                      + (held_out_stats(self.A2C.a2c_net, teacher_held) if teacher_held else ""),
                      flush=True)

            # Checkpoints
            if step >= next_save:
                next_save += save_interval
                save_checkpoint(f"pacman_a2c_{step}.pth")

        # Restore the configured aggressiveness
        for env, levels in zip(self.pacman_envs, base_levels):
            env.ghost_aggressiveness_levels = levels
        if step < total_steps:
            # Time limit of the session: continue in another session
            save_checkpoint(f"pacman_a2c_{step}.pth")
            print(f"Session time limit reached at step {step} of {total_steps} "
                  f"({timedelta(seconds=int(time.time() - start))}): continue in a new session")
        else:
            save_checkpoint("pacman_a2c_final.pth")
            print(f"Training done: {step} steps, {len(history)} games, {timedelta(seconds=int(time.time() - start))}")
        return history

    def save(self, filename):
        self.A2C.save(filename)
        
    def load(self, filename):
        self.A2C.load(filename)
