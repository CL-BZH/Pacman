# My own Pacman for Reinforcement Learning

A Pacman game written from scratch to study reinforcement learning, with:

* **agents** that learn to play it: DQN, A2C/PPO, a Monte Carlo tree search, and a network taught by this search;
* **a course** on reinforcement learning, from bandits to deep RL, planning, offline RL, multi-agent RL and
  RLHF, with this game as running example: [`Course/rl_with_pacman.pdf`](Course/rl_with_pacman.pdf);
* **a C++ engine** that plays the same games as the Python code, bit for bit, and the course that follows its
  writing: [`CourseCpp/pacman_cpp.pdf`](CourseCpp/pacman_cpp.pdf);
* **a logbook** of the experiments, with all the details: [`LOGBOOK.md`](LOGBOOK.md).

![video](./Media/pacman_v2.gif)

## Results

Two games are played. In `v1`, there are 2 ghosts, and a ghost that is eaten never comes back. In `v2`, the maze is
larger, and 3 ghosts come back after they are eaten.

| Game `v1` | Games won |
|---|---|
| DQN | 67% |
| A2C trained with PPO | 96% to 97% |
| the same, with a short look-ahead search | about 98% |

| Game `v2` | Games won |
|---|---|
| **the final player**: the network below with the escape table | **95.0%** (10,000 games) |
| the same network with a search of 25 simulations, in real time | 75.2% (14,040 games) |
| the same network with a search of 100 simulations, too slow for real time | 78.6% (2000 games) |
| the best network alone, taught by a search (run 20) | 69% (the same games) |
| the best training without the search as teacher | 64% to 65% |
| the first agent | 50% |

![plateau](./Media/v2_plateau.png)

What came out of it:

* **Training alone stops at a plateau.** Finding out how the agent loses, reading its rewards again and training
  longer took it from 50% to 65%. After that, no change of the training helped (left of the figure).
* **A search goes beyond the plateau, and it can be fair.** The ghosts of its simulations follow a model learnt by
  watching games, not the game's code.
* **The search can teach the network**, if the network goes on playing while it learns (right of the figure).
  Copying the search without playing brings nothing.
* **Solve exactly the part that can be solved.** Without the cookies, the game has only four pieces: Pacman and three
  ghosts, 719 million positions. Dynamic programming gives, for each of them, the probability of escaping. Pacman weighs
  this risk against the opinion of his network: from 69% to 94% of the games won. The table is fair too: it is
  computed with the model of the ghosts learnt by watching.
* **Measuring is most of the work.** Two identical trainings gave networks 4.4 points apart. Every comparison here
  has an interval, and several ideas that looked good did not survive more games.

The course tells this story in chapters 16 to 19: how the agents were measured, what worked, what did not, and
eleven methods to remember.

## Install

Python 3.10 or later, with PyTorch, NumPy, SciPy, Matplotlib and pandas:
```bash
pip install torch numpy scipy matplotlib pandas
```
The final player, the search in real time and the scripts that play thousands of games use the C++ engine. It is built
at its first use, and needs a C++20 compiler and `ninja` (see [`cpp/README.md`](cpp/README.md)).

## Watch Pacman play

```bash
python pacman_play.py -g v2 --escape       # the final player of game v2 (see below)
python pacman_play.py -g v2 --realtime     # game v2, the network with a search in real time
python pacman_play.py                      # game v1, the A2C agent
python pacman_play.py -a dqn               # game v1, the DQN agent
```

At its first use, `--escape` computes the escape table: about 6 minutes on two cores, 4 GB of memory, and 1.4 GB on the
disk (in `cpp/build/`).

Some useful options (all of them: `python pacman_play.py --help`):
```bash
python pacman_play.py -n 1000                          # statistics over 1000 games, without display
python pacman_play.py -n 200 --show-losses             # then replay up to 5 of the lost games
python pacman_play.py -g v2 -c CHECKPOINT.pth          # another network
python pacman_play.py --seed 3                         # the same game again
python pacman_play.py --speed 0.3 --wait 10            # a slower display
python pacman_play.py -n 100 --search 20 --workers 8   # with the look-ahead search, 8 games at once
```

An agent trained on one game cannot play the other: the boards and the numbers of ghosts differ.

## Train

```bash
python pacman_training.py      # choose the agent and the settings in this file
```
Without a GPU at home, `Tools/train_kaggle.ipynb` and `Tools/train_colab.ipynb` train on a free GPU, save checkpoints,
and continue a training over several sessions. The networks of the project are in `Trainings/`:

| File | Network |
|---|---|
| `DQN/pacman_dqn_final.pth` | DQN, `v1` |
| `A2C/PPO_1/pacman_a2c_final.pth` | A2C/PPO, `v1` |
| `A2C/PPO_v2/pacman_a2c_100M.pth` | `v2`, run 6: the best training from scratch |
| `A2C/PPO_v2/pacman_a2c_teacher_r3.pth` | `v2`, run 20: the network of the final player |
| `A2C/PPO_v3/pacman_a2c_trial.pth` | `v3`: run 20 after 12 million more steps, with the escape table |
| `A2C/PPO_v3/pacman_a2c_ghost_5.pth`, `pacman_a2c_ghost_0.5.pth` | `v3`: the same after 48 million more steps, with 5 or 0.5 for a ghost |

## The two games

| | `v1` | `v2` |
|---|---|---|
| Maze | `pacman_map3` (11 x 15, 77 open cells) | `pacman_map4` (17 x 19, 163 open cells, ghost house) |
| Ghosts | 2 (aggressiveness 0.74, 0.64) | 3 (0.74, 0.64, 0.52) |
| Ghosts start | at random cells | in the ghost house (see below) |
| Eaten ghosts | never come back | go back to the ghost house (see below) |
| Power cookies | 2 | 4 |
| Power duration | 12 moves | 10 moves |
| Reward for eating a ghost | 20 | 5 |
| Penalty per ghost left at the end | -5 | 0 |
| Reward for a cookie eaten with power | 0 while a ghost is left | 0.8 (\*\*) |
| Reward for a power cookie | 1.3, up to 10 times more when a ghost is close | 1.3 (\*\*) |
| Random moves of the ghosts prefer their current direction | no (\*) | yes (weight 1.5) |

(\*) In `v1`, a line of code that should favour the direction of the ghost has no effect. The behaviour was kept, so
that the games of `v1` do not change.

(\*\*) With the rewards of `v1`, Pacman hunted the ghosts instead of clearing the maze: these ghosts come back.

`v3` is `v2` with ghosts that chase Pacman 20% more often, and rewards that ask for care rather than speed.
`python pacman_play.py -g v3 --escape` plays it with the escape table of its ghosts and a network trained with this table.
Two networks, trained in the same way except for the reward for eating a ghost, each on the same 10,000 games:

| Reward for a ghost | Games won | Ghosts eaten per game | |
|---|---|---|---|
| 5 | 92.7% (± 0.5) | 5.1 | lures the ghosts to the power cookies; the default |
| 0.5 | **94.2%** (± 0.5) | 1.9 | add `-c Trainings/A2C/PPO_v3/pacman_a2c_ghost_0.5.pth` |

In `v2`, the ghosts start in a house in the middle of the maze, and an eaten ghost goes back to it. When Pacman has no
power, each ghost in the house leaves it with probability 0.1 at each move, and catches him if he stands on the door (a
rule of January 2027: before, no ghost could leave meanwhile, and Pacman sometimes waited there for ever). The settings of both games are in
`pacman_training.py`, and the list of all the possible settings is in `pacman_conf.py`.

## Check the results

The results of the games are in `Trainings/A2C/PPO_v2/*.jsonl`, one line per game, with its seed. For example, the
escape table against its network alone, then the search of 3 moves (the final player) against a look at 1 move:
```bash
python Tools/escape.py summary Trainings/A2C/PPO_v2/escape_201001.jsonl
python Tools/escape.py summary Trainings/A2C/PPO_v2/escape_800001.jsonl
```
`python Tools/escape.py play` plays such games. The tests run with `python -m pytest tests -q`.

## Where things are

| | |
|---|---|
| `pacman_play.py`, `pacman_training.py`, `pacman_expert.py` | play, train, train with a search as teacher |
| `pacman_env.py`, `ghost_agents.py`, `pacman_maps.py`, `pacman_conf.py` | the game, the ghosts, the mazes, the settings |
| `pacman_display.py`, `pacman_show_map.py` | the display; `pacman_show_map.py` shows a maze |
| `algorithms.py`, `neural_net.py`, `memories.py`, `pacman_agents.py` | DQN and A2C/PPO, the networks, the replay memory, the agents |
| `pacman_search.py`, `pacman_mcts.py`, `ghost_model.py` | the look-ahead search, the tree search, the learnt model of the ghosts |
| `pacman_batch.py`, `cpp/` | many games at once in Python; the C++ engine, the escape table (`cpp/escape.py`) |
| `Tools/` | the experiments, the figures and the notebooks; each script begins with what it measures |
| `Trainings/` | the networks, the training logs, the results of the games |
| `Course/`, `CourseCpp/` | the two courses, with their LaTeX sources |
| `tests/` | the tests of the game, the agents and the C++ engine |

## About the code

### Agents (`pacman_agents.py`)

`PacmanAgent` is the parent of all derived agents, `DQN_PacmanAgent` and `A2C_PacmanAgent`.
It builds the states (stacks of the last `n_frames` images of each environment, see
`stacked_observation()`), chooses the start positions of new games (`reset_env()`), and
provides `reset_episode()` and `observe()` to play games (see `pacman_play.py`).

The function `run_episodes()` is used for the training. Both agents step all the environments
in lockstep: the network chooses the actions for all the environments in a single batched forward
pass, every environment performs one move, and finished games are restarted immediately.
- `DQN_PacmanAgent` stores each transition in the replay memory and updates the network after each move.
- `A2C_PacmanAgent` collects `n_steps` moves in every environment, computes the advantages, then updates the network.

### Algorithms (`algorithms.py`)

#### About the A2C / PPO implementation

`A2C.compute_gae()` computes the advantages with GAE:
```math
\delta_t = r_t + \gamma\,(1-d_t)\,V(s_{t+1}) - V(s_t), \qquad
\hat{A}_t = \delta_t + \gamma\lambda\,(1-d_t)\,\hat{A}_{t+1}
```
where $`d_t = 1`$ if the game ended after the action $`a_t`$. The value targets are $`\hat{A}_t + V(s_t)`$.
For aborted (too long) games, the value of the reached state is added to the last reward, since the game did not really end.

`A2C.update()` minimises, on each mini-batch,
```math
\mathcal{L} = -\frac{1}{B}\sum_t \min\big(\rho_t \hat{A}_t,\ \mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\,\hat{A}_t\big)
+ c_v \frac{1}{2B}\sum_t \big(\hat{A}_t + V_{old}(s_t) - V(s_t)\big)^2 - c_e\, \mathcal{H}(\pi)
```
with $`\rho_t = \pi(a_t|s_t) / \pi_{old}(a_t|s_t)`$ and the advantages normalised over the mini-batch.

#### About the DQN implementation

`DQN.learn()` uses Double DQN n-step targets
```math
y = \sum_{k=0}^{m-1}\gamma^k r_{t+k} + \gamma^m (1-d)\, Q_{target}\big(s_{t+m}, \arg\max_a Q(s_{t+m}, a)\big)
```
with the Huber loss, and updates the target network with $`\theta' \leftarrow \tau\theta + (1-\tau)\theta'`$.

## What is open

* A network trained with the escape table and a reward that asks for care. The first two (`Tools/train_escape.py`) won
  90% to 91% of the games, less than run 20 with the same table: their reward made a move worth a risk of 0.6%, against
  0.05% on average in the player's rule (`Tools/reward_price.py`).
* A search of several moves with the escape table as the judge of the danger (`cpp/src/escape_plan.cpp`): the first
  results are good (see the end of the logbook's chapter on the escape table). How deep, and at what prices:
  `Tools/escape_plan_kaggle.ipynb`.
* A closed-loop search (a tree whose nodes also depend on where the ghosts went).
* A round of teaching on run 20's own games with a strong teacher (the search with the ghosts' routes, 100
  simulations or more).
* A KL-adaptive learning rate with a ceiling of 2.5e-4: with a ceiling of 1e-3, it did much worse than the linear
  decay (run 16).
* Repeated runs with and without the reward shaping, five to nine on each side.
* A network trained for the end of the game: about half of the losses of run 20 come in the last 25 cookies.
* Ghosts that learn.
