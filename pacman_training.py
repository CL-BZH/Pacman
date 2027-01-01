#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed May 22 09:32:36 2024

@author: chris
"""

from pacman_maps import pacman_map1
from pacman_maps import pacman_map2
from pacman_maps import pacman_map3
from pacman_maps import pacman_map4
from pacman_conf import PacmanConf
from pacman_env import PacmanEnvironment
from ghost_agents import EdibleGhostBehaviors
from pacman_agents import DQN_PacmanAgent
from pacman_agents import A2C_PacmanAgent
import dataclasses
import time
from datetime import timedelta
import pathlib
from pathlib import Path


# Game "v1": the original game (all the results of "Game v1" in LOGBOOK.md were
# obtained on it, and the agents in Trainings/ were trained on it).
pacman_conf_v1 = PacmanConf(playground = pacman_map3,
                            ghost_aggressiveness_levels = [0.74, 0.64], #, 0.52, 0.42],
                            edible_ghosts_behavior = [EdibleGhostBehaviors.FLEE_FAST, EdibleGhostBehaviors.FLEE_FAST],
                            n_ghosts = 2,
                            n_power_cookies = 2,
                            max_power_credit = 12,
                            eat_cookie_reward = 0.8,
                            eat_power_cookie_reward = 1.3,
                            eat_ghost_reward = 20,
                            living_cost = -0.15,
                            lose_reward = -35,
                            win_reward = 30,
                            penalty_per_ghost = -5,
                            name = "v1")

# Game "v2": bigger maze, eaten ghosts come back, shorter power, small reward for eating a ghost.
# Since the ghosts always come back, the cookies eaten with power keep their reward and the reward
# for a power cookie does not depend on the distance of the ghosts (runs 1 to 3 of the A2C agent
# were trained without these two changes, which made Pacman hunt the ghosts with power).
# The ghosts start in the ghost house and go back to it when eaten; they leave it (when Pacman has
# no power) with probability 0.1 at each move.
pacman_conf_v2 = PacmanConf(playground = pacman_map4,
                            ghost_aggressiveness_levels = [0.74, 0.64, 0.52],
                            edible_ghosts_behavior = [EdibleGhostBehaviors.FLEE_FAST] * 3,
                            n_ghosts = 3,
                            n_power_cookies = 4,
                            max_power_credit = 10,
                            eat_cookie_reward = 0.8,
                            eat_power_cookie_reward = 1.3,
                            eat_ghost_reward = 5,
                            living_cost = -0.15,
                            lose_reward = -35,
                            win_reward = 30,
                            penalty_per_ghost = 0, # ghosts come back: no penalty for ghosts left at the end
                            ghost_respawn_delay = 15,       # (used with ghost_respawn = "random")
                            ghost_respawn_min_distance = 6, # (used with ghost_respawn = "random")
                            ghost_keep_direction = True,
                            ghost_start = "house",
                            ghost_respawn = "house",
                            ghost_house_exit_prob = 0.1,
                            cookie_reward_with_power = True,
                            power_cookie_ghost_bonus = False,
                            name = "v2")

# Game "v3": the game v2 with ghosts that chase Pacman more often (20% more), and rewards that ask for care rather than
# speed: with the discount 0.997, a move is worth a risk of being caught of about 0.1% (Tools/reward_price.py), against
# 0.6% in v2 (with 0.99). A power cookie is worth no more than another cookie (1.3 in the trial of January 2027), and a
# ghost is worth a risk of 0.4% (with a reward of 5, in the trial, it was worth 3.7%: see LOGBOOK.md).
pacman_conf_v3 = dataclasses.replace(pacman_conf_v2, ghost_aggressiveness_levels = [0.89, 0.77, 0.62],
                                     living_cost = -0.03, lose_reward = -100, eat_power_cookie_reward = 0.8,
                                     eat_ghost_reward = 0.5, name = "v3")

GAMES = {"v1": pacman_conf_v1, "v2": pacman_conf_v2, "v3": pacman_conf_v3}
pacman_conf = pacman_conf_v1 # default game (the one of the trained agents in Trainings/)

def a2c_training(state_dict=None, total_steps=20_000_000, game="v1"):
    pacman_conf = GAMES[game]
    n_envs = 16
    n_steps = 128             # rollout length per environment (update on n_envs * n_steps transitions)
    n_frames = 2              # 2 stacked frames: the direction in which the ghosts move is visible
    
    initial_lr = 2.5e-4
    min_lr = 2.5e-5           # linear decay of the learning rate down to min_lr
    ppo_epochs = 4            # PPO: 4 passes over each rollout (1 pass + 1 mini-batch = plain A2C)
    n_minibatches = 4
    entropy_coef = 0.03       # entropy bonus (0.01 made the policy deterministic too early)
    curriculum_fraction = 0.2 # ghosts' aggressiveness ramps from 30% to 100% over the first 20% of the training
    curriculum_start = 0.3
    
    a2c_pacman_envs = [PacmanEnvironment(pacman_conf) for _ in range(n_envs)]
    
    a2c_pacman_agent = A2C_PacmanAgent(a2c_pacman_envs, gamma=0.99, initial_lr=initial_lr, n_frames=n_frames,
                                       gae_lambda=0.95, entropy_coef=entropy_coef, ppo_epochs=ppo_epochs,
                                       n_minibatches=n_minibatches, clip_eps=0.2, reward_scale=0.1,
                                       symmetric=True)
    if state_dict is not None:
        a2c_pacman_agent.load(state_dict)
        curriculum_fraction = 0.  # already trained: no curriculum
    
    start = time.time()
    a2c_pacman_agent.run_episodes(total_steps=total_steps, n_steps=n_steps, episode_max_length=1000,
                                  min_lr=min_lr, curriculum_fraction=curriculum_fraction,
                                  curriculum_start=curriculum_start, log_interval=500,
                                  save_interval=1_000_000, save_dir="./Tmp")
    end = time.time()
    print(f"Elapsed time: {timedelta(seconds=end-start)}")

    new_dir = pathlib.Path('./Trainings/A2C/', f"{end}")
    new_dir.mkdir(parents=True)
    a2c_pacman_agent.save(str(new_dir / "state_dict.pth"))
    (new_dir / 'config.txt').write_text("\n".join([
        f"game = {game}", f"pacman_conf = {pacman_conf}", f"n_envs = {n_envs}", f"n_steps = {n_steps}",
        f"n_frames = {n_frames}", f"initial_lr = {initial_lr}", f"min_lr = {min_lr}",
        f"ppo_epochs = {ppo_epochs}", f"n_minibatches = {n_minibatches}",
        f"entropy_coef = {entropy_coef}", f"curriculum_fraction = {curriculum_fraction}",
        f"curriculum_start = {curriculum_start}", f"total_steps = {total_steps}"]))
    
    
def dqn_training(state_dict=None, total_steps=5_000_000, game="v1"):
    pacman_conf = GAMES[game]
    n_envs = 16           # environments stepped in lockstep (batched forward pass)
    n_frames = 2          # 2 stacked frames: lets the network see in which direction the ghosts move
    
    initial_lr = 1e-4     # (2.5e-4 made the training collapse when exploration ended)
    min_lr = 2.5e-5       # linear decay of the learning rate down to min_lr
    tau = 0.005           # Polyak averaging for the target network
    n_step = 3            # n-step returns
    batch_size = 128
    buffer_capacity = 300_000
    
    dqn_pacman_envs = [PacmanEnvironment(pacman_conf) for _ in range(n_envs)]

    dqn_pacman_agent = DQN_PacmanAgent(dqn_pacman_envs, gamma=0.99, initial_lr=initial_lr, initial_tau=tau,
                                       grayscale=False, n_frames=n_frames, batch_size=batch_size,
                                       buffer_capacity=buffer_capacity, n_step=n_step,
                                       double=True, network="dueling", reward_scale=0.1)
    if state_dict is not None:
        dqn_pacman_agent.load(state_dict)

    start = time.time()
    dqn_pacman_agent.run_episodes(total_steps=total_steps, episode_max_length=1000,
                                  epsilon_start=1.0, epsilon_end=0.02, epsilon_fraction=0.25,
                                  learning_starts=20_000, train_freq=1, gradient_steps=1,
                                  min_lr=min_lr, log_interval=200, save_interval=250_000,
                                  save_dir="./Tmp")
    end = time.time()
    print(f"Elapsed time: {timedelta(seconds=end-start)}")

    new_dir = pathlib.Path('./Trainings/DQN/', f"{end}")
    new_dir.mkdir(parents=True)
    dqn_pacman_agent.save(str(new_dir / "state_dict.pth"))
    (new_dir / 'config.txt').write_text("\n".join([
        f"game = {game}", f"pacman_conf = {pacman_conf}", f"n_envs = {n_envs}", f"n_frames = {n_frames}",
        f"initial_lr = {initial_lr}", f"min_lr = {min_lr}", f"tau = {tau}", f"n_step = {n_step}",
        f"batch_size = {batch_size}", f"buffer_capacity = {buffer_capacity}",
        f"total_steps = {total_steps}"]))
    
    
if __name__ == "__main__":
    
    Path("./Tmp").mkdir(parents=True, exist_ok=True)
    
    a2c_training()
    #dqn_training()
    