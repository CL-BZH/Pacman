# My own Pacman for Reinforcement Learning
This depository contains the code of a Pacman game I wrote from scratch for testing reinforcement learning algorithms.

Currently, 2 algorithms are implemented, DQN and A2C (trained with PPO updates by default).

A comprehensive course on reinforcement learning, from bandits and Markov decision processes to
deep RL, planning, offline RL, multi-agent RL and RLHF, with this game as running example, is in
the folder `Course` ([PDF](Course/rl_with_pacman.pdf)).

## Where things stand

Two games are played. On the original game (`v1`, 2 ghosts), the A2C agent trained with PPO wins
about 96% of the games, and a short look-ahead search on top of it about 97.5% to 98%. Game `v2`
(3 ghosts that come back, a larger maze; see "Game v2") is much harder. The win rates below are on
thousands of games for the agents alone, on 100 to 2000 games for the searches (see the sections
for the exact numbers and the tests):

| Game `v2` | Won |
|---|---|
| first PPO agent (curriculum, 30M steps) | 50% |
| better diagnosis and rewards, late starts, longer training (runs 3 to 6) | 54% to 66% |
| every other change of the training (runs 7 to 15 and 21: frames, death starts, γ, reward shaping, a larger network, distance inputs, no reward for a power cookie) | 53% to 64% |
| the agent taught by the search: expert iteration, or PPO pulled towards the fair search's choices (runs 17 and 20) | 67% to 70% |
| the agent with a search that knows the ghosts' rules (MCTS) | 78% to 82% |
| the agent with a fair search: a ghost model learned from watched games (100 or 400 simulations) | 73% to 76% |
| the agent with a fair search, the ghost model with the routes learned from watched games | 78.6% |

![plateau](./Media/v2_plateau.png)

What came out of it:
* **Training stops at a plateau.** From 50% to 65%, the progress came from understanding the losses
  and from training longer; after that, every way of training without the search stopped at the
  same level (the figure above, left; and "Do all the agents play alike?": they all learned the
  same strategy).
* **A search goes beyond it.** Simulating the ghosts before a dangerous move adds 10 points or more.
  Taught to the network, it lifts the agent alone by 1 to 4 points: pure imitation (expert
  iteration) gained a little, and keeping the PPO training with a term that pulls the policy
  towards the fair search's choices gained 4 points over the same training without it (run 17,
  the figure above, right); a second round of it gained nothing more (run 19), and a stronger
  teacher (400 simulations, eight times more positions) reached 70.3%, not shown better than
  run 17 (run 20).
* **A fair search needs a good model, judged by the planner.** A ghost model estimated within one
  game gave no gain; a model learned from 1000 watched games predicts the ghosts almost as well as
  their code, and the search's decisions with it match those made with the rules within the
  search's own noise. In won games, the difference between the two searches (5.5 points) is not
  significant, and on 2000 games the fair search adds 9 points to the agent alone.
* **A better network did not make a measurably better search.** The taught network (run 20) wins
  4.6 points more than run 6 alone, but inside the fair search only 1.5 points more, within the
  noise: the search overrides it less often, and the student, still 5 points below its teacher,
  has come closer to it mostly by rising ("The taught network inside the search").
* **Nor did a bigger search.** With 400 simulations instead of 100, the fair search won 1.0 point
  more on the same 1300 games (at most about 4, p = 0.57), for 3.7 times the computing time: the
  search is limited by what it models, not by its budget ("Four times more simulations"). Longer
  rollouts did not help either; the ghosts' real rules added about 4 points: the limit is the learnt
  ghost model ("What limits the search").
* **The ghost model was wrong where it mattered.** 83% of its error was at crossings where a chasing
  ghost has two equally short ways round a block; the real ghost always takes the same one. Learning
  these routes by watching raised the fair search from 75.0% to 78.6% on 2000 games (p = 0.007),
  within about 1 point of the real rules. Nearly every loss ends in a pincer, two ghosts closing a corridor from both ends
  ("Where the ghost model goes wrong", "Pincers").
* **Measuring is most of the work.** Thousands of games per agent, paired comparisons with exact
  sign tests, several checkpoints per run (two identical runs differ by up to 4 points), and no
  explanation of a difference that the test does not establish. The lessons are listed in
  "What game v2 taught" below, and developed in the course (chapters 11 and 16); its appendix A
  explains the sign test, its p-values, the number of games it needs and its pitfalls, on the
  project's own comparisons.

## To run games

To let Pacman play games run the command below in a terminal.
```bash
python pacman_play.py
```

By default, the trained A2C agent saved in `./Trainings/A2C/PPO_1/pacman_a2c_final.pth` plays one game
of the original game `v1` (the small maze with 2 ghosts; `-g v2` for game `v2`).
The options are listed with `python pacman_play.py --help`. For example:
```bash
python pacman_play.py -n 1000                         # statistics over 1000 games
python pacman_play.py -c Tmp/pacman_a2c_final.pth     # another checkpoint (e.g. a new training)
python pacman_play.py -a dqn                          # the DQN agent (./Trainings/DQN/pacman_dqn_final.pth)
python pacman_play.py --speed 0.3 --wait 10           # slower display
python pacman_play.py -n 200 --show-losses            # replay up to 5 of the lost games with display
```

The game configuration (board, ghosts, rewards) is the one defined in `pacman_training.py`,
so that the agent plays the game it was trained on.

With one game (`-n 1`, the default), the game is displayed as in the example below: a game of
`v2` won by the agent of run 6 (`python pacman_play.py -g v2 -c Trainings/A2C/PPO_v2/pacman_a2c_100M.pth
--seed 4001`; the GIF was made with `Tools/make_demo.py`, which records a game as the display draws
it). The ghosts' house is in purple; the ghosts come out of it, and go back to it when eaten.

![video](./Media/pacman_v2.gif)

(A game of the original game `v1` is in `Media/pacman-resize.gif`, and with music in
`Media/pacman.gif`.)

With more games, they are played without display and statistics are provided at the end.

This is the output obtained with `-n 1000` with the current A2C agent on game `v1` (trained with PPO,
see below; on `v2`, the agents win 60% to 66% of the games, see "Where things stand").
```bash
Pacman won 96.60% of the games
Number of game aborted:
	with 0 ghost: 0
	with 1 ghost: 0
	with 2 ghost: 0
Percentage of games with
	0 ghost: 93.6
	1 ghost: 3.3
	2 ghost: 3.1
Average number of ghost per game: 0.095
Percentage of power cookies eaten per game:
	0 power cookies: 2.9
	1 power cookies: 0.3
	2 power cookies: 96.8
Average number of power cookies eaten per game: 1.939
```

For comparison, on `v1` too, the original A2C agent (stride-2 network, RGB input with 1 frame, n-step returns,
no PPO) obtained:

| | Original A2C | Current A2C (PPO) |
|---|---|---|
| Games won | 79.4% | 96.6% |
| Games ending with 0 ghost left | 51.4% | 93.6% |
| Games with both power cookies eaten | 83.4% | 96.8% |
| Average number of ghosts left | 0.69 | 0.095 |

Each game is played with its own random seed (printed at the end), so a set of games can be played
again identically with `--seed`. With `--show-losses N`, the games are first played without display,
then up to `N` of the lost games are replayed with display, to see how Pacman loses.

With several games, the lost games are also classified by cause:
- `off-by-one`: Pacman moved onto a ghost on the move where his power ran out. The power credit is
  decreased at the beginning of Pacman's move, before the collision test, so with 1 move of power
  left, moving onto a ghost kills Pacman.
- `power-ended`: Pacman was caught at most 3 moves after his power ran out (other cases).
- `bad-start`: Pacman was caught in the first 5 moves of the game, without having had any power.
- `other`: all the other lost games.

`--cause` selects the games to replay, e.g. `python pacman_play.py -n 1000 --show-losses --cause off-by-one`.

### Look-ahead search

With `--search N`, a look-ahead search (`pacman_search.py`) checks the agent's moves when a ghost is
close (at most `--radius` cells, 5 by default). Each possible move is simulated `N` times on copies of
the game: the move is played, then the trained agent plays alone for at most `--horizon` moves (15 by
default). In the default `safety` mode, the agent's move is kept unless Pacman dies in clearly more
simulations with it (15% more) than with another move; the search then plays the move with the
fewest deaths. It corrects the agent when it walks into a trap, which the network alone does not
always see.

> **The search does not know how the ghosts really behave.** By default (`--ghost-model chase`), the
> simulated ghosts do not use the game's code for the ghosts: they always move towards Pacman when he
> has no power (worst case), and randomly when he has power. The search only uses what the agent can
> observe (the positions of the ghosts, of Pacman and of the cookies, Pacman's power) and the rules of
> the game for Pacman (moves, cookies, power, collisions). The ghosts' real behaviour (`exact`) is used
> only if it is explicitly chosen, and it was only used as a reference for comparison (see below).

```bash
python pacman_play.py -n 1000 --search 20 --workers 8    # 8 games played in parallel
```

The search is slow (about 100 simulated games per searched move), so `--workers` plays several games
in parallel.

`--ghost-model` sets how the ghosts move in the simulations:
- `chase` (default): worst case, the ghosts always move towards Pacman (along a shortest path) when he
  has no power, and randomly when he has power.
- `estimated`: when Pacman has no power, a ghost moves towards him with probability `p_chase`, and
  randomly otherwise; when he has power, it moves away from him with probability `p_flee`, and
  randomly otherwise. Both probabilities are estimated for each ghost from its observed moves since
  the beginning of the game.
- `exact`: the game's own code for the ghosts, i.e. a perfect knowledge of their behaviour.

`chase` and `estimated` do not use the game's code for the ghosts: the search only uses what an agent
can observe, while `exact` would give it knowledge that the agent does not have. (Over many games, the
estimates are about 0.73 and 0.64 for `p_chase`, close to the configured aggressiveness levels 0.74 and
0.64, and about 0.08 for `p_flee`: edible ghosts move almost randomly.)

With 20 simulations per move, the search was evaluated on 1000 games (all the lost games, and a sample
of about 200 of the won games, replayed with search):

| Ghost model | Estimated win rate |
|---|---|
| no search | 96.1% |
| `exact` | 97.1% (± 0.5) |
| `chase` | 97.5% (± 0.5) |
| `estimated` | 97.7% (± 0.3) |

The gain (about 1 to 1.5 points) does not come from knowing the ghosts' code. Most of the lost games
that are not saved are bad starts. The `value` mode (`--search-mode value`, play the move with the
best simulated score) did not improve the win rate: with 20 simulations, the averages are too noisy
and it changes many good moves by chance.

## To train the model

To train the model run the command below in a terminal.
```bash
python pacman_training.py
```

In the main function in file `pacman_training.py` you can select the agent you want to train.

```Python
if __name__ == "__main__":
    
    #dqn_training()
    a2c_training()
```

You can also configure the game, the hyperparameters (e.g `initial_learning_rate`), etc.

Example:
```Python
pacman_conf = PacmanConf(playground = pacman_map3,
                         ghost_aggressiveness_levels = [0.74, 0.64],
                         edible_ghosts_behavior = [EdibleGhostBehaviors.FLEE_FAST,EdibleGhostBehaviors.FLEE_FAST],
                         n_ghosts = 2,
                         n_power_cookies = 2,
                         max_power_credit = 12,
                         eat_cookie_reward = 0.8,
                         eat_power_cookie_reward = 1.3,
                         eat_ghost_reward = 20,
                         living_cost = -0.15,
                         lose_reward = -35,
                         win_reward = 30,
                         penalty_per_ghost = -5)
```

### GPU

Both agents automatically run on a CUDA GPU (or Apple Silicon `mps`) when one is available,
and fall back to the CPU otherwise. A device can be forced with the `device` argument
(e.g. `DQN_PacmanAgent(envs, device="cpu")`).

### A2C / PPO

The actor-critic agent has the following features:
- **Input**: instead of an RGB image, the state is made of feature planes
  (`PacmanEnvironment.feature_image`): walls, cookies, power cookies, Pacman, one plane per ghost
  (the ghosts have different aggressiveness, so the agent can tell them apart) and Pacman's remaining power.
  Walls can no longer be confused with empty cells.
- **2 stacked frames** (one stack per environment), so that the direction in which the ghosts move is visible.
- **Network**: full-resolution convolutions shared by a policy head and a value head. Since the board
  is left-right symmetric, the network is made exactly equivariant to this symmetry: the outputs for a
  state and for its mirror image (with East and West swapped) are averaged. The agent cannot learn a
  different behaviour on the two halves of the board, which is equivalent to doubling the training data.
- **Advantages**: GAE($\lambda = 0.95$), normalised per mini-batch.
- **Updates**: PPO clipped objective, 4 epochs of 4 mini-batches on each rollout of
  16 environments × 128 steps. With `ppo_epochs=1` and `n_minibatches=1` the update is exactly A2C (with GAE).
- **Curriculum**: the ghosts' aggressiveness starts at 30% of its configured value and reaches 100%
  after 20% of the training.

Statistics for every game are saved in `./Tmp/pacman_a2c_training_log.csv`.

Training curves of the agent saved in `./Trainings/A2C/PPO_1` (40 million steps on a Kaggle GPU;
averages over the last 2000 games):

![A2C/PPO training](./Media/a2c_ppo_training.png)

### DQN

The DQN agent combines the improvements that matter most in practice:
- **Double DQN** targets (the online network picks the next action, the target network evaluates it),
- a **dueling** network $Q(s,a) = V(s) + A(s,a) - \overline{A}(s,\cdot)$ whose convolutions keep the full board resolution,
- **3-step returns**, which propagate the sparse rewards (eating a ghost, winning) much faster,
- a slowly moving (Polyak, $\tau = 0.005$) **target network**,
- **reward scaling** (×0.1) so that the TD errors stay in the range where the Huber loss works well,
- 2 stacked frames, so that the network can see in which direction the ghosts move.

Training is driven by environment steps: all the environments move in lockstep, the actions for
all of them come from a single batched forward pass, finished games restart immediately, and
the network is updated after every move (`train_freq=1`, i.e. each transition is replayed about
8 times with 16 environments and batches of 128). On a CPU, `train_freq=2` halves the cost.
Statistics (rewards, win/loss rates, ghosts left, ...) for every game are saved in
`./Tmp/pacman_dqn_training_log.csv`.

To train it, uncomment `dqn_training()` in `pacman_training.py`.

Without a local GPU, the notebooks `./Tools/train_kaggle.ipynb` and `./Tools/train_colab.ipynb`
train the A2C/PPO or the DQN agent on a free Kaggle or Google Colab GPU, save checkpoints
regularly, and can resume a previous training. A training longer than one session (Kaggle
stops sessions after 12 hours) is split automatically: the session stops after `MAX_HOURS`, and
the next one (`RESUME_FROM = "auto"`) continues it with the same schedules (exploration and
learning rate for DQN; learning rate and curriculum for A2C, with Adam's state). A session that
was lost continues the same way from its last checkpoint.

**Results (game v1).** The agent `Trainings/DQN/pacman_dqn_final.pth` was trained on a Kaggle GPU.
Three runs show how much the learning rate matters. All of them decrease epsilon from 1 to 0.02
over the first 15M steps.

Run 1 (60M steps, learning rate decreasing from 2.5e-4 to 5e-5): the reward collapsed when
exploration ended, and the agent won no game for 55M steps; it only took off at the very end,
once the learning rate had become small.

![dqn_training_run1](./Media/dqn_training_run1.png)

Run 2 resumed run 1 for 50M steps at a learning rate of 5e-5 and reached about 50% of games won.

![dqn_training_run2](./Media/dqn_training_run2.png)

Run 3 started again from scratch with the same settings as run 1 except the learning rate
(decreasing from 1e-4 to 2.5e-5). At the moment where run 1 collapsed, run 3 took off: from 1% to
40% of games won between 12M and 15M steps, then about 65% after 60M steps. This is the current
checkpoint.

![dqn_training_run3](./Media/dqn_training_run3.png)

On 1000 games (`python pacman_play.py -a dqn -n 1000`) it wins **67.2%** of the games. Once both
ghosts are eaten, `pacman_play.py` lets the DQN agent play a random move with probability 0.05
(`--greedy` to disable): played fully greedily, it sometimes goes round in circles in an area
already cleared and wins 66.1%. The A2C/PPO agent wins 96.6% of the games after 40M steps.

Run 4 fine-tuned run 3 for 35M more steps (learning rate 2.5e-5, epsilon fixed at 0.02) and did
not improve it. A checkpoint holds only the network: the replay memory starts empty and Adam's
statistics start from zero. The games won fell from about 60% to under 50% as soon as the updates
started, and came back only to about 58%. On the same 1000 games, the fine-tuned agent wins 63.1%,
so run 3 remains the current checkpoint.

![dqn_training_run4](./Media/dqn_training_run4.png)

### Expert iteration: the search as teacher

`pacman_expert.py` trains the A2C agent with the look-ahead search as teacher (expert iteration,
in its DAgger form). Each iteration:
1. The current agent plays games alone (in parallel processes). At each move where a ghost is
   close, the search (safety mode) gives the move it would play: as the games are played by the
   agent, the search labels exactly the situations the agent gets into, including its mistakes.
2. The policy learns to play the search's move where a ghost is close (with a larger weight where
   the search disagrees with the agent), and its own move elsewhere, so that the rest of its play
   does not change. The value head learns the discounted returns observed in the games.

The games of each iteration are played without search, so their results measure the agent alone.
**As for `pacman_play.py --search`, the search uses the `chase` ghost model by default: the labels that
the network learns do not come from any knowledge of the ghosts' real behaviour.**
It starts from the agent in `Trainings/A2C/PPO_1`:
```bash
python pacman_expert.py --iterations 10 --games 2000 --workers 4    # see --help for the options
python pacman_play.py -c Tmp/expert/pacman_expert_final.pth -n 1000
```
In the notebooks, set `AGENT = "expert"`.

Result of a training on Kaggle (10 iterations of 2000 games, search with 10 simulations and a horizon of
10, `chase` ghosts), starting from the agent in `Trainings/A2C/PPO_1`. The agent obtained is saved in
`Trainings/A2C/Expert_1`. On the same 1000 evaluation games, without search:

| Agent, no search | Games won |
|---|---|
| `PPO_1` (start) | 95.8% |
| `Expert_1` (after 10 iterations) | 96.7% |

![Expert iteration](./Media/expert_iteration.png)

Each point of the left plot is measured on a different set of 2000 games (± 0.4 points), so its ups and
downs are mostly noise. The right plot shows the clearer effect: the search disagrees with the agent half
as often after training (0.27 then 0.12 times per game), and the network reproduces 76% of the search's
corrections. The gain (about +0.7 to +0.9 points, ± 0.6 on 1000 games) is about half of what the search
gives when it is used during the games (97.5% to 97.7%, see above).

One iteration took about one hour: almost all of it is the collection of the games with search, which
runs on the CPU (4 processes), so the GPU is hardly used.

Both agents, with and without search, on the same 1000 games
(`python pacman_play.py -c <agent> -n 1000 --seed 1 -w 8 [--search 20]`):

| Same 1000 games | Without search | With search (20 simulations) |
|---|---|---|
| `PPO_1` | 97.1% (29 lost) | 98.1% (19 lost) |
| `Expert_1` | 97.7% (23 lost) | 97.9% (21 lost) |

Expert iteration and the search correct the same mistakes: without search, the expert agent is better
(it recovers about 60% of the search's gain, and no longer loses games by the off-by-one), but with the
search both agents reach about 98% (the difference of 2 games is within the noise). The same 3 bad starts
are lost in all four cases. The 15 to 18 other lost games resist both methods: they are probably traps
from which the agent's own policy, which plays the simulations, cannot escape either. So `Expert_1` is
the best choice without search (no extra cost), and either agent with `--search 20` gives the best results.

(On these 1000 games `PPO_1` alone wins 97.1%, more than its usual 96%: the absolute levels vary from
one set of games to another, but the differences inside the table are reliable, since all four
configurations play the same games.)

## Game v2

On the original game (now called `v1`), the trained agents win more than 96% of the games, and they
usually eat both ghosts early: the rest of the game is then only about collecting cookies. Game `v2`
makes the whole game matter:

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

(\*) The code intends a weight 1.5 for the move that keeps a ghost's direction, but in `v1` it
compares a position with a direction letter, which is never true: the random moves are uniform.
The fix is enabled by `PacmanConf.ghost_keep_direction`, so that the games of `v1` are unchanged.

(\*\*) Since the eaten ghosts come back, there is always a ghost left: with the rewards of `v1`, the
cookies eaten with power were worth nothing and the power cookies were worth more with a ghost close,
which made Pacman hunt the ghosts with his power instead of clearing the maze. These two rewards were
changed (`PacmanConf.cookie_reward_with_power`, `PacmanConf.power_cookie_ghost_bonus`) after runs 1 to
3 of the A2C agent (see [Results on v2](#results-on-v2)), which were trained with the rewards of `v1`.

The other rewards are the same. `pacman_map4` is left-right symmetric (as required by the symmetric
network), has no dead ends and no open areas.

The ghosts start in the ghost house, 3 cells in the middle of the maze (value `2` in the map, blocked
for Pacman), and an eaten ghost goes straight back to it. When Pacman has no power, each ghost in the
house leaves it with probability `ghost_house_exit_prob` (0.1) at each move, through the door above the
house, if the door is free. So a ghost that comes out is always dangerous, and the ghosts come out one
by one. The ghosts in the house are visible on the board (and in the input of the network), and the
exit time is memoryless (geometric): how long a ghost has already waited tells nothing about when it
will leave. The board therefore shows everything the agent needs to know about the ghosts in the house.

The placement of the ghosts is chosen in `PacmanConf`:
- `ghost_start`: `"random"` (default, as in `v1`) or `"house"`;
- `ghost_respawn`: `"random"` (default) or `"house"`. With `"random"`, an eaten ghost comes back
  `ghost_respawn_delay` moves after being eaten, and not before Pacman's power has ended, at a random
  cell at least `ghost_respawn_min_distance` moves away from Pacman; with `ghost_respawn_delay = 0`
  (the default) eaten ghosts never come back, as in `v1`. The waiting time is then hidden from the
  agent (the game is partially observable).

`"house"` needs a map with a ghost house (cells `2`); `v1` keeps random starts and no respawn.

Both games are defined in `pacman_training.py` (`GAMES = {"v1": ..., "v2": ...}`). `v1` stays the
default, since the agents in `Trainings/` were trained on it: its games are exactly the same as before.
To use `v2`:
```bash
python pacman_play.py --game v2 -c Tmp/pacman_a2c_final.pth     # also with --search
python pacman_expert.py --game v2 -c <A2C agent trained on v2>
```
In the notebooks, set `GAME = "v2"` (the default in the notebooks). An agent trained on one game cannot
play the other one (the size of the board and the number of ghosts differ): `pacman_play.py` says so
if the game does not match the agent.

With ghosts that come back, the statistic "ghosts left at the end" of the training logs is less
meaningful than in `v1`. On a CPU, the training is about 1.5 times slower than on `v1` (bigger board).

### Results on v2

The first A2C/PPO agent on `v2` (run 1) was trained for 30 million steps on a Kaggle GPU (about 1000
steps per second), with the learning rate decreasing from 2.5e-4 to 2.5e-5 and the curriculum of the
notebooks: the ghosts' aggressiveness grows from 30% to 100% of its value over the first 20% of the
training. The agent wins no game during the first 8 million steps, and 34% of its training games at
the end.

A second session (run 2) resumed it for 35 million more steps at the final learning rate
2.5e-5. (Resuming at 1e-4 made the agent lose ground, from 33% of the games won
to about 23%.) The games won during the training went from 37% to 42%:

![A2C/PPO training on v2](./Media/a2c_ppo_training_v2.png)

A third session (run 3, see [Late starts](#late-starts) below) resumed run 1 for 20 million steps
with games that start late. Run 3 was the `v2` agent until the rewards of `v2` were changed (see
[New rewards](#new-rewards-runs-4-and-5) below).

The rates during the training are for actions sampled from the policy. `pacman_play.py` plays the
best action while ghosts are present, which in `v2` means always, since eaten ghosts come back.
On the same 3000 games (`python pacman_play.py --game v2 -n 3000 --seed 1001 -w 4`):

| Agent | Won |
|---|---|
| run 1 (30M steps) | 50.1% |
| run 2 (run 1 + 35M steps) | 50.9% |
| run 3 (run 1 + 20M steps with late starts, `PPO_v2`) | **53.9%** |

Run 2 wins more of its training games but not more of the evaluation games: the extra training
made the sampled policy better without improving its best action.

On 3000 games, the standard error of a win rate is about 0.9 points, and that of the difference
between two agents about 1.3 points. A first comparison on 1000 games (`--seed 1`) gave 56.3% to
run 1 and 52.8% to run 2, and run 1 was chosen on these same games. Part of run 1's drop to 50.1%
is selection (the best of several agents on a set of games is likely to have been lucky on it),
but 6.2 points is more than three standard errors of the difference, more than luck and selection
explain: the two evaluations must also have differed in some way that was not identified. Agents that are a few points apart must be compared on several thousand
games, and on games that were not used to choose between them.

#### Where the games are lost

95% or more of the lost games are lost to the "other" causes of `--show-losses`: Pacman is caught
in the middle of the game, not when his power runs out or at the start. The ghosts of `v2` chase
him all the time: each ghost chases on a move with the probability of its aggressiveness and moves
at random otherwise, so there is no lasting pause in the chase, unlike the "scatter" periods of the
arcade game, in which all the ghosts leave for their corners.

The end of the game is where run 1 is weakest. Half of its lost games are lost with 22 cookies left
or fewer (out of 162). Per move, Pacman is caught 5 to 6 times more often at the end of the game
than at the start, and the last cookies are slow to eat: 9.1 moves per cookie for the last 10,
against 1.7 for the first 40. This is caution, not wandering: in the end game a ghost is within 3
moves of Pacman on 71% of the moves, and he runs away from it. When the ghosts are far, he heads
for a cookie about as often as at the start of the game.

Early in the game, Pacman lets the two most aggressive ghosts come close and then escapes to a part
of the maze where there are none, eating cookies on the way. In the end game the empty part of the
maze has usually been cleared already. Where the last 10 cookies are, and where Pacman is caught
(1000 games of run 1):

![Where the v2 games are lost](./Media/v2_endgame_heatmap.png)

The ghosts leave the house by the door above it, into the corridor just above the house. Pacman
clears the bottom of the maze first and leaves the top corners for the end, and to reach them he
has to cross the junctions of that corridor, where most of the games are lost.

The look-ahead search does not help: on 60 games, `--search 20` and the agent alone win about 53%
of them (53.3% and 54.2% as logged; the second figure is not a count out of 60, so a game was
probably not counted), and the search changes 2.9% of the moves. Expert iteration, which needs the search to find
better moves than the agent, is therefore not a way forward on `v2` as it was on `v1` with this
short search; a Monte Carlo tree search does find better moves (see
[Monte Carlo tree search](#monte-carlo-tree-search) below).

#### Late starts

To practise the end of the game more often, `run_episodes` of the A2C agent can start some games
late (`late_start_prob`, `LATE_START_PROB` in the notebooks). The games started from the beginning
are copied (`env.clone()`) when they reach a number of cookies left drawn between 10 and 40, and a
new game starts from one of the last 2000 copies with probability `late_start_prob` instead of from
the beginning. The copies come from the agent's own games, so the cookies left are where his own
play leaves them, and they follow the agent as it learns. Nothing in the rewards or in the rules
changes: this is the "exploring starts" idea of Monte Carlo control.

Run 3 resumed run 1 for 20 million steps with `LATE_START_PROB = 0.25` at the learning rate 2.5e-5.
The games that start late are won more and more often (from 58% to 64%), and the agent wins 53.9%
of the 3000 evaluation games, 3.8 points more than run 1 and 3.0 more than run 2, which trained
longer without late starts:

![A2C/PPO training on v2 with late starts](./Media/a2c_ppo_training_v2_late_starts.png)

#### New rewards (runs 4 and 5)

Watching run 3 play showed Pacman hunting the ghosts whenever he had power. The rewards of `v1`
asked for it: a cookie eaten with power was worth nothing while a ghost was left (in `v2` there is
always one), and a power cookie was worth more with a ghost close. Since then, in `v2`, the cookies
eaten with power keep their reward and a power cookie is worth a fixed 1.3 (see the table of
[Game v2](#game-v2)).

Run 4 was trained from scratch with these rewards and the late starts (`LATE_START_PROB = 0.25`),
for 60 million steps on a Colab T4 (about 870 steps per second, 19 hours), the learning rate
decreasing from 2.5e-4 to 2.5e-5 and the curriculum over the first 20% of the training. It wins its
first games after 2 million steps (run 1: 8 million), and half of its training games at the end:

![A2C/PPO training on v2 with the new rewards](./Media/a2c_ppo_training_v2_rewards.png)

Run 5 resumed run 4 at 2.5e-5 with the late starts. Its training games were won no more often
(from 52% to about 54%), but the agent kept improving: on the same 3000 games
(`--seed 4001`), run 3 wins 54.5%, run 4 56.8% at 50 million steps and 60.0% at 60 million, and
run 5 60.5%, 63.2% and 64.5% after 5, 10 and 15 million more steps. As with run 2, the rates of
the training games, played with sampled actions, are not a guide to the agent's best action.

The checkpoint of run 5 at 15 million steps was chosen on these games, so it was evaluated again on
3000 others (`--seed 7001`): it wins 64.8% of them, run 4 59.9%. It was the `v2` agent until the
expert iteration below.

#### Monte Carlo tree search

Is 64% good? A strong player says what the game allows. `pacman_mcts.py` is a Monte Carlo tree
search (MCTS) used by `pacman_play.py --mcts N` when a ghost is close:

    python pacman_play.py --game v2 -n 100 --mcts 100 -w 4

Unlike Hex (see the MCTS of [hex-ai](https://github.com/CL-BZH/hex-ai)), Pacman is the only player: the ghosts do not choose their moves to beat him, they
follow the random rules of the game. They are chance, as the dice of backgammon, so the value of a
move is an average over their behaviours, not a minimum. The search is "open-loop": its tree holds
only Pacman's move sequences, and each simulation replays them on a copy of the game
(`env.clone()`) where the ghosts move by the game's own code with random numbers of their own. Each
simulation descends the tree with the PUCT rule of AlphaZero (the agent's policy as prior); at a
new node the agent plays greedily for 10 moves and its value estimates the rest of the game. The
most visited move is played. The search saves and restores the random state of the real game, so
the games played with and without search are the same games.

The value of a node must include the reward of the move that leads to it: a move onto a ghost ends
the game, and without its -35 the search preferred walking into a ghost in tight spots (it won 3 of
20 games that the agent alone won 14 times).

The simulations can run in waves (`batch` in `pacman_mcts.py`): a "virtual loss" makes the
simulations of a wave take different branches, and their network evaluations are made in one batch.
Waves of 16 are about twice as fast, but a simulation of a wave does not see the results of the
others, and the virtual loss pushes it away from the best move, which near a ghost is often the only
good one. On 70 paired games, waves of 16 won 52 and one simulation at a time 57 (not significant,
16 against 11 disagreements), and the waves overrode the agent half as often: the default is one
simulation at a time. A cache of the ghosts' shortest paths (`ghost_agents.py`, which changes no
game) makes every search faster.

On the same 100 games (`--seed 4001`), with 100 simulations per searched move:

| Same 100 games | Won |
|---|---|
| run 5 (15M) alone | 68% |
| run 5 (15M) with MCTS | **82%** |

The search wins 26 games that the agent loses and loses 12 that the agent wins: if the two players
were equally strong, a split at least this lopsided would have a probability of about 0.034 (sign
test). The search moves the ghosts with the game's own code: it knows their rules exactly (each
ghost's aggressiveness, the shortest-path chase), though not the random draws of the real game. A
fair player would have to estimate these rules by watching the ghosts, as the `estimated` model of
the look-ahead search does (on `v1`, that model did as well as the exact one; on `v2` it does not,
see "A fair search" below). 82% is therefore what a modest search achieves knowing the ghosts'
rules, not what a fair player can reach.

#### Expert iteration with the MCTS

The search is too slow to play (about 8 minutes per game on one core), but it can teach.
`pacman_expert.py --teacher mcts` runs expert iteration as in AlphaZero: the agent plays its own
games, and at each move where a ghost is close the target of its policy is the search's visit
distribution over the moves (a one-hot target for the look-ahead search of `v1`):

    python pacman_expert.py --game v2 -c Trainings/A2C/PPO_v2/pacman_a2c_final.pth --teacher mcts \
        --mcts-sims 100 --iterations 5 --games 200 --keep 2 --epochs 3 --workers 4

In the notebooks: `AGENT = "expert"`, `RESUME_FROM` = the `v2` agent, and the `EXPERT_OPTIONS`
given in the comment of the configuration cell.

Four iterations of 200 games from run 5 (15M), with 100 simulations per search, took 7.5 hours on a
Colab T4 with 8 CPU cores (`High-RAM`; almost all the time is spent in the search). The search
overrode the agent 9.6 times per game at the first iteration, then 4.9, 4.7 and 4.3: the network
learnt about half of the search's corrections at once, then little more. The games won by the
agent alone, measured on the 200 games of each iteration, look like a steady rise:

![Expert iteration on v2](./Media/expert_iteration_v2.png)

but each point has a standard error of about 3.4 points. On the same 3000 new games
(`--seed 10001`, compared game by game):

| Same 3000 games | Won |
|---|---|
| run 5 (15M), the start of the expert iteration | 65.9% |
| after 4 iterations of expert iteration (`PPO_v2`) | 67.3% |

The expert agent wins 664 games that the start agent loses, and loses 624 that it wins: if the two
were equally strong, a split at least as uneven would happen about 28% of the time (sign test). The
gain, if any, is small. The expert agent is the one saved in `Trainings/A2C/PPO_v2` (the default of
`pacman_play.py --game v2`), since it is at least as good.

On `v1`, expert iteration recovered about 60% of the search's gain (97.1% to 97.7%, the search
reaching 98.1%); on `v2` it recovers about a tenth of it (65.9% to 67.3%, the search reaching about
82%). The network reproduces only about 65% of the search's corrections on its own training data
(76% on `v1`): what the search adds on `v2` is computation, not only knowledge. Before a dangerous
move it simulates the ghosts' random behaviour dozens of times and finds an escape for this
particular configuration; a network has to turn that into a reflex, from targets that are
themselves noisy (with 100 simulations, the search does not always choose the same move in the
same position). A stronger and more consistent teacher, more data, or a larger network could
transfer more; so could keeping the PPO training with a penalty for straying from the search's
choices, which later lifted run 6 by 4 points ("The search as teacher inside PPO", run 17).

A test separates noisy targets from a network too small. On 300 dangerous positions, the search was
run twice (different random numbers) with 100 and with 400 simulations. Two searches chose the same
move on 97% and 93% of the positions, but mostly because both followed the network (the network's
move on 92% to 96% of them). Where the search overrode the network, a second search made the same
override only about half the time (6 of 12 with 100 simulations, 9 of 24 with 400): the corrections
that matter are close calls decided by the random simulations, and a network cannot learn a coin
flip, however large it is.

#### Training longer (run 6)

Run 6 repeats run 4 (new rewards, late starts, from scratch) over 100 million steps instead of 60,
the learning rate and the curriculum stretched accordingly. It took 20 hours on a Colab T4 (1400
steps per second instead of 870, thanks to the cache of the ghosts' shortest paths). Its training
curve rose steadily to the end:

![A2C/PPO training on v2 over 100 million steps](./Media/a2c_ppo_training_v2_100M.png)

but its checkpoints, on the same 3000 new games (`--seed 13001`), level off:

| Steps | Evaluation (best action) | Training (sampled actions) | Gap |
|---|---|---|---|
| 60M | 52.6% | 35.2% | 17.4 |
| 80M | 60.7% | 43.8% | 16.9 |
| 90M | 63.4% | 49.9% | 13.5 |
| 100M | 64.1% | 55.0% | 9.1 |

(Training: games started from the beginning, around the checkpoint; the plot also includes the late
starts, which are won more often.) The expert agent wins 66.4% of these games: run 6 is not better
(p = 0.06), and the expert agent stays in `Trainings/A2C/PPO_v2`.

The ghosts are random in the training games and in the evaluation; Pacman is random only in the
training, where PPO samples its action to explore. A fatal non-best action with probability 2% at
each of 20 dangerous moments of a game loses a third of the games. As the policy becomes more
confident (its entropy fell from 0.50 to 0.40), these mistakes become rarer and the training rate
rises towards the evaluation, even when the best action no longer improves: over the last 10
million steps, the evaluation gained less than 1 point and the training rate 5.

Three routes now end at the same level: fine-tuning (run 5, 65.9%), expert iteration (66-67%) and a
longer schedule (run 6, 64.1%). When more training, more data and a teacher's knowledge all stop at
the same place, the limit is likely the agent itself: a reflex that maps the last two images to a
move, where escaping three randomly moving ghosts sometimes needs looking a few moves ahead (the same
network wins 82% when it can). The next directions were planning at play time, fairly (a search
that estimates the ghosts' behaviour from their moves, measured below), or a network with more to
work with (memory, more images, a larger field of view).

#### A fair search

`pacman_mcts.py` has a second ghost model, `--mcts-ghosts estimated`: the simulated ghosts follow the
generic model of the look-ahead search (towards Pacman along a shortest path with probability
`p_chase`, away from him with probability `p_flee` when he has power, at random otherwise), the two
probabilities being estimated for each ghost from its moves since the start of the game. Every game
starts from no information: nothing is carried from one game to the next. The model has a generic
form, simpler than the real ghosts' (see below), with two parameters per ghost.

`Tools/mcts_eval.py` plays the three players on the same games (in the notebook
`Tools/mcts_eval_kaggle.ipynb`, on Kaggle's CPU, which does not use the GPU quota). With run 6
(100M steps, trained by PPO only: the expert agent learnt from the search with the exact model), 100
simulations one at a time, on the same 60 games (`--seed 4001`; the 12 hours of a Kaggle session at
about 18 minutes per game):

| Same 60 games | Won |
|---|---|
| run 6 alone (64.1% on 3000 games: these 60 are easier) | 71.7% |
| run 6 with MCTS, estimated ghosts | 66.7% |
| run 6 with MCTS, exact ghosts | 80.0% |

The fair search wins 9 games that the agent loses and loses 12 that the agent wins (p = 0.66): it
does not help. An earlier run (run 5, waves of 16, 100 games) pointed the same way, 17 against 14
(71% against 68%). The exact search wins 16 games that the fair search loses and loses 8
(p = 0.15), and against the agent alone 16 against 11 (p = 0.44). Sixty games are too few to
separate these players (the standard error of a paired difference is about 8 points; telling 70%
from 80% needs about 160 games).

So the results are consistent with the search's gain coming from knowing the ghosts' rules rather
than from looking ahead (the exact search's gain over the agent was significant on the 100 games
above), but they do not establish it.
Within one game, the estimates rest on few observed moves, and the generic model's chase differs from
the real ghosts' in the close encounters that decide a game; a search that trusts a wrong model
overrides good moves of the network.

How wrong is the model? `Tools/ghost_fidelity.py` lets the agent play 100 games and, at each move,
simulates the move 100 times with the game's code and 100 times with the estimated model, giving two
distributions of each ghost's next cell; the real move is then compared with both. For the ghosts
within 6 cells of Pacman, the mean log-likelihood of the real move is -0.750 with the true rules,
-0.776 with the estimated model and -1.211 for a uniform choice: per move, the estimated model
captures about 94% of what can be predicted. Ghosts 0 and 1, which chase along shortest paths as the
model assumes, are well predicted (total-variation distance 0.07 and 0.09 between the two
distributions); ghost 2, which chases by straight-line distance and can be blocked by walls, is not
(distance 0.17, and the model is barely better than a uniform choice for it). Small errors per move
may have been enough to cancel the search's gain (the games cannot tell): they compound over the
simulated moves of three ghosts, and the search relies on them exactly where the network's reflex
was right.

So the fair search does not show that a fair planner cannot do better. A model of the ghosts learned
from many games (a "world model": a network predicting each ghost's next cell, trained by supervised
learning on recorded games) would not be limited to a fixed form; it would still be fair, Pacman
learning from experience. But it would have to be very accurate to help.

#### A ghost model learned from watched games

`ghost_model.py` is that world model, kept small and interpretable. For each ghost, it gives the
probability of each cell the ghost can reach next (staying included), from the board before and
after Pacman's move (a player sees the board once per step, and knows his own move). The form is a
mixture of three log-linear choices,

    P(c) = sum_k pi_k softmax_c(w_k . x_c),

over generic features of each candidate cell c: staying, keeping or reversing the last direction,
getting nearer to or farther from Pacman (maze distance, before and after his move), the log of the
straight-line distance to him, landing on his cell. The weights depend on the ghost (they are told
apart by their colour) and on Pacman's power before and after the move. A mixture can say "chase
with some probability, otherwise wander", and a log-linear choice can weigh distances and
directions in any way: the model is told neither the weights nor which feature matters for which
ghost. It is fitted by maximum likelihood on 722,414 ghost moves of 1000 games played by run 6
(`Tools/ghost_model_train.py`, seeds 50001 to 51000, a few minutes on a CPU); the result is
`Trainings/ghost_model_v2.npz`. When a ghost leaves the house and where an eaten ghost comes back
are left to the game's code in the simulations, as for the estimated model. (The probabilities are
computed with plain floats in a fixed order, not with numpy's vectorised exp and matrix products,
whose last bits depend on the processor: the same bits everywhere, and in the C++ engine; the games
played before this change were replayed unchanged.) On one move of ghost 2
(true rules from 3000 simulations of the game's code, on top; the learned model below):

![ghost model](./Media/v2_ghost_model.png)

Fidelity (`Tools/ghost_fidelity.py`, 10 games, 5838 ghost moves made while Pacman has no power):
the share of the predictable log-likelihood (from a uniform choice, 0%, to the true rules, 100%)
that each model captures (on another sample than the 94% above):

| Ghosts | Estimated model | Learned model |
|---|---|---|
| all | 90% | 97% |
| within 6 cells of Pacman (Manhattan distance) | 95% | 98% |
| ghost 2, within 6 cells | 39% | 97% |

The total-variation distance between each model's distribution of the next cell and the true one,
near Pacman, falls from 0.094 to 0.069, about the noise of the measure (two samples of 100 draws
from the same distribution differ by 0.04 to 0.10, by 0.08 for a uniform choice among three cells).
Per move, the learned model is almost as good a predictor as the game's code.

On the same 310 games (seeds 4001 to 4310, 100 simulations one at a time,
`Tools/ghost_model_kaggle.ipynb` on Kaggle's CPU, about 20 minutes per game and core):

| Same 310 games | Won |
|---|---|
| run 6 alone | 68.1% |
| run 6 with MCTS, learned ghosts (fair) | 72.9% |
| run 6 with MCTS, exact ghosts | 78.4% |

| Paired comparison | Wins of each | Sign test |
|---|---|---|
| exact search against the agent | 77 / 45 | p = 0.005 |
| learned search against the agent | 75 / 60 | p = 0.23 |
| exact search against the learned search | 66 / 49 | p = 0.14 |

The search with the true rules is clearly better than the agent (+10.3 points). The fair search
with the learned model gains less (+4.8 points), but is significantly different from neither: the
games cannot tell whether the model costs half of the gain or nothing.

A sharper test judges the model by what the planner does with it. `Tools/planner_agreement.py`
lets the agent play 200 games alone (seeds 60001 to 60200) and draws 5 of the positions where the
search would be used in each of the 198 games that have such positions (990 positions). On each, the exact search is run twice, with
two sets of random numbers, and the search with the learned model with the second set; the moves
are compared with the first exact search's:

| Same move as the exact search | 990 positions | 89 where the first exact search overrides the agent | 901 where it keeps the agent's move |
|---|---|---|---|
| exact search, other random numbers | 94.1% | 64.0% | 97.1% |
| search with the learned model | 93.3% | 67.4% | 95.9% |
| agent alone | 91.0% | 0% | 100% |

![planner agreement](./Media/v2_planner_agreement.png)

The search with the learned model agrees with the exact search about as often as a second exact
search does: 24 positions where only it agrees, 32 where only the second exact search does
(p = 0.35). At the level of decisions, no cost of the learned model can be detected: its agreement
is within about 2 points of a second exact search's (95% interval −2.3 to +0.7 points). What
separates two searches is mostly their own randomness: with 100 simulations, two exact searches
disagree on a third of the positions where the first one overrides the agent. The 5.5 points
between the two searches in won games (p = 0.14) are consistent with chance, and the decisions
point the same way; the fair search's gain over the agent probably lies between the two measured
gains.

The log-likelihood gap of the model estimates a Kullback-Leibler divergence, about 0.010 nat per
ghost move near Pacman (0.022 for the estimated model), averaged over the boards of real games, and
the divergences of the moves add up along a simulation (about 10 moves of three ghosts, so about
30 ghost moves and 0.3 nat, if the simulated boards resemble the real ones). That is not small
(Pinsker's inequality only bounds the total variation between the simulated futures by about 0.39),
but at 100 simulations it changes the search's decisions less than the search's own random numbers
do.

Would more simulations make the search less random? On 302 of these positions (the 89 where the
search with 100 simulations overrides the agent, and 213 of the 901 others; the rates below are
reweighted to all positions, so the 100-simulation column differs slightly from the table above),
the exact search was run twice with 400 simulations, and the search with the learned model once:

| | 100 simulations | 400 simulations |
|---|---|---|
| positions where the exact search overrides the agent | 9.0% | 12.2% |
| two exact searches choose the same move | 95.1% | 92.9% |
| the search with the learned model chooses the exact search's move | 94.5% | 92.1% |

On the 89 positions where the search with 100 simulations overrides the agent, two searches with
400 simulations choose the same move in 77.5% of them, against 64.0% with 100 (17 positions gain
agreement, 5 lose it, p = 0.02): four times more simulations make the overrides more
reproducible, and more frequent. But the decisions do not become more consistent overall (92.9%
against 95.1%, a difference within the noise of the measure): many positions are close calls
(where two exact searches disagree, the second move received a median 75% of the visits of the
first, against 3% where they agree), decided by the random simulations however many there are;
they probably matter little. With 400 simulations the learned model agrees a little less often
than a second exact search (10 positions where only it agrees, 21 where only the second exact
search does, p = 0.07, less after reweighting): a hint that its errors may show once the search is
less noisy, not an established difference. A game evaluation with 400 simulations would take
about four times longer (more than 30 hours of Kaggle CPU for 100 games), for a gain that these
numbers do not promise.

Agreement counts a close call as a full disagreement. The value lost is a sharper measure
(`Tools/planner_agreement.py --reference 1000`): on the 158 positions where the recorded searches do
not all choose the same cell, a long exact search (1000 simulations) estimates the mean return of
each move, and the *regret* of a choice is the return lost against the best of them (in game reward
units: a lost game costs −35 and misses the +30 of a win). Elsewhere every search has the same
regret. Differences of regret on the same positions, with 95% intervals (bootstrap):

| | Regret difference per position | |
|---|---|---|
| agent alone minus exact search | +1.21 (+0.67 to +1.94) | the search's gain, clear (Wilcoxon p < 0.001) |
| learned model minus exact search (100 simulations, the same random numbers) | +0.14 (−0.14 to +0.43) | not significant (p = 0.51) |
| exact search, 400 minus 100 simulations | −0.09 (−0.27 to +0.09) | not significant (p = 0.20) |
| learned model minus exact search, 400 simulations | −0.34 (−0.84 to +0.10) | not significant (p = 0.29) |

The search's choices are worth clearly more than the agent's. The learned model's cost is not
detectable: at most about a third of the search's gain over the agent (0.43 against 1.21), as far as
these positions can tell. Four times more simulations do not choose measurably better moves, and
with 400 simulations the learned model's choices are no worse than the exact search's: the hint of
the agreement counts was close calls.

The evaluation is deterministic: the new run of the exact search replayed the 60 games of the
earlier one with the same result in every game. The search restores the game's random generator
after simulating, so that the agent and the searches see the same random ghosts as long as their
moves agree.

#### Were the agent's losses already lost?

`Tools/ceiling.py` asks where the search's gain comes from, and how much a stronger search could
add. The agent played games alone (seeds from 90001) until it had lost 30 of them; in each, the
position 8 moves before Pacman was caught was kept. From each position, each player played on 4
times, with other random numbers for the ghosts (the same numbers for every player), and Pacman
counted as saved if he survived 25 more moves or won:

| From 8 moves before the agent was caught | Saved |
|---|---|
| agent alone | 91 of 120 playouts (76%) |
| agent with the MCTS (exact ghosts, 100 simulations, horizon 10) | 93 of 120 (78%) |
| agent with a much stronger MCTS (400 simulations, horizon 30), on the 27 playouts the first search lost | 5 of 27 |

![ceiling](./Media/v2_ceiling.png)

* The positions were not lost yet: with other draws of the ghosts' random moves, Pacman survives
  three times out of four, and only 1 of the 30 positions was lost in all of its playouts.
* Eight moves from such a death, searching hardly helps: the search changes the outcome in 6 of the
  120 playouts (4 saved, 2 lost, p = 0.69), and even the much stronger search loses 22 of the 27
  playouts it was given, most of them at the same move (Pacman is caught a median 7 moves after
  the position).
* So the search's 10 points over whole games come from earlier decisions, which keep Pacman out of
  these risky situations, not from escaping them at the last moment. That is the foresight the
  network does not learn by itself.
* A stronger search would add little there: on these positions, about 4 points of playouts saved
  (5 of the 22.5% that the first search loses). This is an indication, not a measurement of the
  ceiling: 30 positions, one game each, and the stronger search was run only where the first one
  lost (whether it would lose some of the playouts the first one saves is not known).

#### Four frames (run 7)

With two frames, the network sees only the last move of each ghost. Run 7 repeats run 4 (60 million
steps, the same schedule, late starts) with four frames (`N_FRAMES = 4`, 12 hours on a Kaggle T4),
so that it can see a ghost's last three moves. Its training curve stayed 2 to 3 points below run 4's
all along (50.5% against 53.2% over the last 6 million steps), but on the same 3000 new games
(`--seed 16001`, `Tools/mcts_eval.py --configs agent`):

| Same 3000 games | Won |
|---|---|
| run 4 (2 frames, 60M steps) | 60.0% |
| run 7 (4 frames, 60M steps) | 61.3% |
| run 6 (2 frames, 100M steps) | 64.9% |

Run 7 wins 723 games that run 4 loses and loses 686 that it wins (p = 0.34): no significant gain.
Run 6 beats both (p = 0.003 against run 7). Seeing more of the ghosts' past did not help; training
longer did. Once more, the training curve was not the evaluation: it was lower for the agent that
plays as well or slightly better.

Does Pacman need two frames at all? With one frame, he sees where each ghost is but not where it is
going. Run 9 repeats run 4 with `N_FRAMES = 1` (11 hours on Kaggle, a little faster). Its training
curve was the same as run 4's, and on the same 3000 games its final network won **65.8%**, against
60.0% for run 4 (797 against 624 disagreements, p < 0.001). But that does not show that one frame is
better than two: each setting was trained once, and the last checkpoints of run 9 won 60.4% (57M
steps), 60.8% (58M) and 62.9% (59M). The win rate rose by 5 points over the last 3 million steps,
while the learning rate reached its minimum; run 4 ended that phase lower. The paired test is
exact for the two networks, not for the settings that produced them. What run 9 does show is that a
second frame is not needed.

Was the end of the schedule too short? Run 9 was continued for 20 million steps at its final
learning rate (2.5e-5, 2 hours on Colab): 66.1% after 10 million steps, 64.2% after 20 million
(p = 0.85 and 0.19 against its 60M network). The rise at the end of run 9 brought it to the plateau,
where it stays; stopping too early is not what limits Pacman.

#### Repeating a run, and a longer horizon (runs 10 and 11)

Every setting so far had been credited on a single run. Run 11 repeats run 9 exactly (the notebook
sets no random seed, so the initial weights and the games differ); run 10 is run 9 with a longer
horizon, `GAMMA = 0.995` (about 200 moves instead of 100, against games of about 280 moves). The last
four checkpoints of each run, on the same 3000 new games (`--seed 16001`):

| Same 3000 games | 57M | 58M | 59M | 60M (final) | Mean |
|---|---|---|---|---|---|
| run 9 (1 frame, γ = 0.99) | 60.4% | 60.8% | 62.9% | 65.8% | 62.5% |
| run 11 (the same settings) | 58.4% | 62.6% | 60.5% | 61.4% | 60.7% |
| run 10 (γ = 0.995) | 57.4% | 61.7% | 60.8% | 59.2% | 59.8% |

* **Two identical runs.** Their final networks differ by 4.4 points, and significantly so for these
  two networks (617 against 748 disagreements, p < 0.001); over the last four checkpoints, the means
  differ by 1.8 points, and within each run consecutive checkpoints differ by up to 4 points. So a
  difference of a few points between the final networks of two runs says nothing about their
  settings: run 9's 5.8 points over run 4 (2 frames) came mostly from where run 9's final network
  happened to land (run 11 is 1.4 points above run 4).
* **A longer horizon.** Run 10 is 1.8 points below the average of runs 9 and 11, about the
  difference between the two identical runs: γ = 0.995 does not help at this length, and may cost
  a little. Its training curve was 2 to 3 points lower all along, and its games longer (about 300
  moves against 280 at the end). A possible reason, not tested: the critic's targets, sums of
rewards over 200 moves, are noisier.

#### Pacman's own heat map (run 12)

All the agents leave the same cookies for the end, where the end game is most dangerous (see "Do all
the agents play alike?"), and the cost of leaving them, a loss 200 moves later, is almost beyond the
horizon of the discount. With `HEAT_SHAPING = 5`, Pacman builds that map himself during training: the
*danger* of a cell is how much more often a game is lost when its cookie is still on the board with
20 cookies left (counts over his own recent games, about the last 5000, with a prior; the shaping
starts after 2000 games), and each reward receives the potential-based shaping `γ Φ(s') − Φ(s)`,
with `Φ(s)` equal to minus 5 times the sum of the dangers of the cells that still hold a cookie, and `Φ = 0` at the end of a
game. Eating a dangerous cookie is rewarded at once; by the theorem of Ng, Harada and Russell (1999),
the optimal policies are unchanged (exactly so for a fixed map; here the map is learnt slowly). The
logged rewards are the game's own.

The map, from 153,579 games: the most dangerous cookies are on the border of the maze, next to the
corridors that all the agents leave for last, with dangers of at most 0.05 (a loss rate 5 points
above the average of 27.5%), so the shaping was gentle: a potential of at most about −6 (in reward
units), a third of a cookie for the most dangerous one.

![danger map](./Media/v2_danger_map.png)

Run 12 is run 9 with the shaping; on the same 3000 games:

| Same 3000 games | 57M | 58M | 59M | 60M (final) | Mean |
|---|---|---|---|---|---|
| run 9 | 60.4% | 60.8% | 62.9% | 65.8% | 62.5% |
| run 11 (the same settings) | 58.4% | 62.6% | 60.5% | 61.4% | 60.7% |
| run 12 (heat-map shaping, weight 5) | 64.9% | 61.6% | 61.8% | 63.8% | 63.0% |
| run 13 (heat-map shaping, weight 15) | 62.7% | 61.8% | 66.0% | 63.7% | 63.5% |

Run 13 repeats run 12 with a three times larger weight (`HEAT_SHAPING = 15`: the most dangerous
cookie is then worth about one more cookie); its training curve, too, stayed about 1 point above
those of runs 9 and 11. With two runs on each side, the shaping runs average 63.3% and the runs
without 61.6%: +1.7 points, and both shaping runs are above both runs without. But two runs per side
are few: a (Welch) t-test on the four run means gives p ≈ 0.3. The tripled weight gave the same result as
run 12 (no sign of a dose effect). The shaping probably helps a little, by one or two points;
showing it would take three or four more runs on each side.

#### A deeper network (run 14)

Every way of training ended with last-checkpoint means between 60% and 64%: is the network the
limit? Run 14 is run 12 with a
deeper and wider network (`NET_CHANNELS = (64, 64, 64, 64, 64)`, `NET_HIDDEN = 512`): five
convolutions instead of three, so that each cell sees 11×11 cells before the dense layer instead
of 7×7, and 8.5 million parameters instead of 2.1 million. It trained at about 760 steps per second
instead of 1400 (22 hours on Kaggle for 60 million steps). On the same 3000 games, its 57M
checkpoint won 52.8% and its final network 55.1%, against about 63% for runs 12 and 13 at the same
points: 9 to 12 points below, far more than the spread between runs.

Its training curve was behind from the start (0.9% of the games won over the first 10 million steps,
against 6.9% for run 12) and stayed 4 to 7 points below; and it played differently, eating 2.4
ghosts per game against 1.4. With the same number of steps and the same learning rate, the larger
network learnt more slowly and settled on a riskier strategy. That does not show that more capacity
cannot help (a larger network often needs more data, or a smaller learning rate), but at this
budget capacity is not what limits Pacman.

#### Distances given to the network (run 15)

Three 3×3 convolutions see 7×7 cells, while the maze distance between Pacman and a ghost, which
decides whether a corridor is safe, often runs over 20 moves around the walls. Could the network
not work it out? Run 15 is run 12 with five more input planes (`DISTANCE_PLANES = True`), computed
from the walls and the positions only, so that the agent stays fair: the maze distance (a
breadth-first search) from Pacman to every cell; from each ghost to every cell, the earliest it can
be there (a lower bound, since the ghosts do not always take the shortest path, and the right
quantity for safety); and the cells that Pacman reaches strictly before any ghost:

![distance planes](./Media/v2_distance_planes.png)

On the same 3000 games:

| Same 3000 games | 57M | 58M | 59M | 60M (final) | Mean |
|---|---|---|---|---|---|
| run 12 (heat-map shaping) | 64.9% | 61.6% | 61.8% | 63.8% | 63.0% |
| run 13 (heat-map shaping, weight 15) | 62.7% | 61.8% | 66.0% | 63.7% | 63.5% |
| run 15 (run 12 with the distance planes) | 61.1% | 62.3% | 62.6% | 61.0% | 61.7% |

No gain: run 15 is 1.3 points below run 12, within the spread between identical runs. Its training
curve was the same as theirs (49% of the games started from the beginning won over the last 5
million steps, against 51% and 52%). Yet the network relies on the planes: with the ghosts'
distances computed from random cells (the other planes unchanged), the final network won none of
600 games, against 60% with the true planes on the same games. It reads the distances, and they do not make it
better: computing them was not what held the network back. The limit lies elsewhere, perhaps in
foreseeing where the ghosts will go, which the search with the ghosts' rules knows (78 to 82%).

#### A KL-adaptive learning rate (run 16)

Run 16 is run 12 with the learning rate set by the KL divergence between successive policies instead
of the linear decay (`KL_TARGET = 0.005`, the course, chapter 9): after each update the rate is
divided by 1.5 if the update's KL is above 0.01, multiplied by 1.5 below 0.0025, within 2.5e-5 and
1e-3. The KL logged during the curriculum of the earlier runs was about 0.002 to 0.006, so the rule
soon raises the rate towards its ceiling, four times the usual starting rate (in a short test here,
it reached 1e-3 within a few hundred thousand steps). On the same 3000 games:

| Same 3000 games | 57M | 60M (final) |
|---|---|---|
| run 12 (linear decay) | 64.9% | 63.8% |
| run 16 (KL-adaptive, target 0.005) | 36.3% | 43.7% |

A large loss (against run 12's final network: 473 games won only by run 16, 1076 only by run 12).
The training curve shows how: the games started from the beginning were won 17% of the time after
4 million steps, then only 4% after 8 million, and recovered slowly (25% over the last 5 million
steps, against 51% for run 12). The larger steps disrupted the policy early, and it never caught
up. A likely reason, not tested: the logged KL is an average over the minibatches of an update,
smaller than the change of the policy over a whole update, so a target set from the logged values
lets the rate grow too much. A
target well below the logged values, or a ceiling at the usual 2.5e-4, would be the next settings
to try; the linear decay is the safer choice here.

#### Averaging the last checkpoints

The last checkpoints of a run differ by up to 4 points, so which one is kept is partly luck. Their
average, the weights averaged one by one (stochastic weight averaging; `Tools/average_checkpoints.py`),
is a single network that does not depend on that choice. The four last checkpoints of a run are close
in weight space (the 57M and final ones differ by about 5% of the weights' norm). On the same 3000
games:

| Run | Average of the 4 last checkpoints | The 4 checkpoints | Their mean | Difference (95% interval) |
|---|---|---|---|---|
| 12 | 63.9% | 64.9%, 61.6%, 61.8%, 63.8% | 63.0% | +0.9 (−0.9 to +2.8) |
| 13 | 64.3% | 62.7%, 61.8%, 66.0%, 63.7% | 63.5% | +0.7 (−1.1 to +2.6) |
| 15 | 63.5% | 61.1%, 62.3%, 62.6%, 61.0% | 61.7% | +1.8 (−0.1 to +3.6) |

The average is above the mean of its checkpoints in the three runs (+1.1 points on average; no run's
difference is significant on its own, and the three use the same games), never far from the best one,
and the three averages are close to each other (63.5% to 64.3%, against 61.0% to 66.0% for single
checkpoints). It costs nothing, and is a better way to pick a run's final network than any one
checkpoint. It does not move the plateau.

#### The search as teacher inside PPO (runs 17 and 18)

Expert iteration replaces PPO by imitation. The other way, as the KL penalty of RLHF keeps a
policy close to a reference model (course, chapter 15), keeps PPO on the game's rewards and adds a
term that pulls the policy towards the search's choices. The teacher is the fair search (MCTS with
the ghost model learned from watched games, 100 simulations, horizon 10). `Tools/teacher_data.py`
let run 6 play 400 games alone (seeds 70001 to 70400; `Tools/teacher_data_kaggle.ipynb`, on
Kaggle's CPU) and, at a quarter of the positions where the search would be used (a ghost near,
more than one move), kept the search's visit distribution over the moves: 20,404 positions of 399
games, on 1663 of which (8.2%) the search's most visited move differs from the agent's. In the
training (`TEACHER_DATA`, `TEACHER_COEF = 1` in the notebooks), each PPO minibatch adds the
cross-entropy between 256 of these distributions, drawn at random, and the policy, with weight 5
where the search overrides the agent. Up to a constant (the targets' entropy), it is the KL
divergence from the search's distribution to the policy, the loss of expert iteration; here it is
added to PPO's loss instead of replacing it.

Run 17 continues run 6 (100M steps) for 15M steps with this term, at run 6's final learning rate
(2.5e-5), 2 frames, no heat shaping. Run 18 is the control: the same continuation without the
term. On the same 3000 games:

| Same 3000 games | Won |
|---|---|
| run 6 (100M steps) | 64.9% |
| run 18: run 6 + 15M steps, no teacher | 64.9% |
| run 17: run 6 + 15M steps with the search as teacher, at 13M, 14M and 15M | 68.2%, 68.0%, 69.1% |
| the expert iteration agent (`PPO_v2`, the default of `--game v2`) | 67.2% |

| Paired comparison (same 3000 games) | Wins of each | Sign test |
|---|---|---|
| run 17 (15M) against run 6 | 707 / 583 | p = 0.0006 |
| run 17 (15M) against run 18 | 732 / 607 | p = 0.0007 |
| run 17 at 13M and 14M against run 6 | 693 / 596, 697 / 606 | p = 0.008, 0.013 |
| run 17 (15M) against the expert iteration agent | 682 / 625 | p = 0.12 |
| the expert iteration agent against run 6 | 696 / 629 | p = 0.07 |

The control rules out more PPO steps as the cause: without the teacher, the 15M steps changed
nothing (run 18 and run 6 win the same share; 687 and 688 games are won by only one of them). With it,
the three last checkpoints are all about 3 to 4 points above their start, a clear gain. Run 17 is
also above every network trained without a teacher, including the best of all the checkpoints
measured, chosen after the fact (run 13 at 59M, 66.0%: 711 / 619, p = 0.013). Against the expert
iteration agent the difference (+1.9 points) is not significant: both ways of teaching the search
end at about the same level, and this measure cannot rank them. The two did not start from the same
agent (run 5 for expert iteration), and their teachers differ (the exact search for expert iteration,
the fair one here).

What the network learnt: on the teacher's positions, the weighted KL divergence from the search's
distribution to the policy fell from 0.34 nat (run 6) to 0.010. The policy's most likely move is
the search's most visited one on 98.8% of the positions (91.1% for run 6), and on 93% of the
positions where the search overrides the agent (1.6% for run 6; expert iteration reproduced about
65% of its teacher's corrections). The network learnt the 20,404 positions almost by heart, drawn
again and again for 15M steps; the gain on new games shows that part of it carried over to other
positions. How much more new positions would give, or whether the coefficient matters, was not
tested; one run is not a repeated result (lesson 12), but the three checkpoints agree.

The training curve pointed the other way. In training, where the moves are sampled, run 17 won
49.5% of the games started from the beginning (49,571 games), against 57.1% for run 18 (47,571
games), and ate fewer ghosts (1.6 against 2.0 per game); the evaluation plays the most likely move
while a ghost is in the game. Why the sampled play got worse while the greedy play got better was
not tested (lesson 3).

The network is saved as `Trainings/A2C/PPO_v2/pacman_a2c_teacher.pth`:

    python pacman_play.py -g v2 -c Trainings/A2C/PPO_v2/pacman_a2c_teacher.pth -n 1000

**A second round (run 19).** The loop was repeated once from this network, the same way (100
simulations, a quarter of the search positions): `ROUND = 2` in `Tools/teacher_data_kaggle.ipynb`
let it play 400 new games (seeds 70401 to 70800) and labelled 19,495 positions of 399 of them, on
1260 of which (6.5%, against 8.2% for run 6) the search's most visited move differs from the
network's. Run 19 continues run 17 for 15M steps with the first and the second round's targets
(`Trainings/A2C/PPO_v2/teacher_round1` and `teacher_round2`), a tenth of the new games (40 games,
1991 positions, 149 overrides) kept out of the training (`TEACHER_HOLDOUT`, `TEACHER_HOLDOUT_FILES`;
the configuration is in the comment of the training notebook). On the same 3000 games:

| Same 3000 games | 13M | 14M | 15M | Mean |
|---|---|---|---|---|
| run 17 (first round) | 68.2% | 68.0% | 69.1% | 68.4% |
| run 19 (second round) | 69.6% | 67.8% | 67.7% | 68.4% |

The second round gained nothing: the means of the three last checkpoints are equal, and the final
networks differ within the noise (run 19 against run 17: 588 / 629, p = 0.25). Run 19 stays above
run 6 at each checkpoint (p = 0.0001, 0.017, 0.022). Its 13M checkpoint is also above the expert
iteration agent (690 / 617, p = 0.046), but it is the best of three checkpoints, chosen after the
fact, and its two others are not (p = 0.6 and 0.68).

The held-out games show what the second round taught. On their positions, which the network never
trained on, with the KL weighted as in the training:

| Network | Held-out positions: KL, agreement (overrides) | Trained positions of the second round |
|---|---|---|
| run 6 | 0.41 nat, 87.3% (23.5%) | 0.38 nat, 87.5% |
| run 17 (first round) | 0.16 nat, 92.8% (4.0%) | 0.14 nat, 93.7% |
| run 19 (second round), 15M | 0.15 nat, 92.3% (28.9%) | 0.012 nat, 98.5% (89.8%) |

The agreement is how often the network's most likely move is the search's most visited one; the
overrides are the positions where the search differs from run 17, which played these games (run 17
picks the search's move on a few of them because its move was sampled when no ghost was in the
game, or by ties). The first round carried over: on positions new to both, run 17 is much closer
to the search than run 6 (KL 0.16 against 0.41). The second round did not: on the unseen positions
the KL and the agreement stay where run 17 left them, and the network reproduces 29% of the
search's corrections there, against 90% on the positions it trained on, which it learnt by heart.
A likely reason, not tested: what generalises from these targets was learnt in the first round,
and the corrections that remain are particular to their positions; part of them is also noise of a
100-simulation search (a second search repeats only about two thirds of such overrides, "A ghost
model learned from watched games"). In its training games, run 19 won 51.0% of the games started
from the beginning (run 17: 49.5%, run 18 without a teacher: 57.1%). The network of run 19 is not
kept.

**A third round, a stronger teacher (run 20).** The same fair teacher made stronger without
knowing the ghosts' rules: 400 simulations instead of 100, at every search position instead of a
quarter, on new games of run 6 (seeds 71001 and up), collected in 4.8 hours on a Kaggle GPU by the
C++ engine (`ROUND = 3` in `Tools/teacher_data_kaggle.ipynb`; 885 games started, 757 finished,
the others stopped by the deadline and kept as far as they went). 165,166 positions, eight times
the first round's, on 18,782 of which (11.4%, against 8.2% in the first round) the search's most
visited move differs from run 6's (`Trainings/A2C/PPO_v2/teacher_round3`). Run 20 continues run 6
for 15M steps with these targets, run 17's settings otherwise, a tenth of the games (88 games,
16,531 positions) kept out of the training. On the same 3000 games (played by the C++ engine, the
same games as the Python code, checked on 200 games of run 6):

| Same 3000 games | 13M | 14M | 15M | Mean |
|---|---|---|---|---|
| run 17 (first round, 100 simulations) | 68.2% | 68.0% | 69.1% | 68.4% |
| run 20 (stronger teacher, 400 simulations) | 69.3% | 69.3% | 70.3% | 69.6% |

Run 20's final network is the best agent alone so far, but not shown better than run 17's: 632
games won only by run 20, 595 only by run 17 (p = 0.30), and the means of the three checkpoints
differ by 1.2 points, within the spread of one run (two identical runs differ by up to 4 points).
It is clearly above run 6 (743 / 582, p = 1e-5), run 18 without a teacher (753 / 591, p = 1e-5)
and the expert iteration agent (679 / 585, p = 0.009), which run 17 was not (p = 0.12).

The held-out games show that more of this teacher carried over. With the KL weighted as in the
training, the overrides being the positions where the search differs from run 6, which played
these games:

| Network | Held-out positions (88 games): KL, agreement (overrides) | Trained positions (20,000) |
|---|---|---|
| run 6 | 0.49 nat, 88.3% (0.1%) | 0.49 nat, 87.6% |
| run 17 (first round) | 0.29 nat, 90.5% (40.4%) | 0.29 nat, 90.3% (42.0%) |
| run 20, 13M | 0.19 nat, 91.6% (51.9%) | 0.042 nat, 97.3% (88.5%) |
| run 20, 15M | 0.19 nat, 91.6% (52.6%) | 0.039 nat, 97.5% (90.4%) |

On positions it never trained on, run 20 makes 53% of the stronger search's corrections (run 17,
taught by the weaker search, 40%), and the KL falls from 0.29 to 0.19; it had stopped falling by
13M steps. The gap with the trained positions (90% of the corrections) is still large: part of the
targets was learnt by heart. The closer imitation did not show as a clearly larger gain. A likely
reading, not tested: the agent alone is now near its teacher's level (the fair search with 100
simulations, on top of run 6, won 73% of 310 games), and the corrections it does not carry over
are particular to their positions. In its training games, run 20 won 50.0% of the games started
from the beginning (run 17: 49.5%, run 18: 57.1%), and ate 1.4 ghosts per game (1.6 and 2.0).

The network is saved as `Trainings/A2C/PPO_v2/pacman_a2c_teacher_r3.pth`:

    python pacman_play.py -g v2 -c Trainings/A2C/PPO_v2/pacman_a2c_teacher_r3.pth -n 1000

**A fourth round? A look on the CPU first.** The search of `--realtime` (25 simulations, visits
counted once, the ghosts' routes) lifts run 20 from 68.5% to about 76%. Would run 20, taught by it,
keep a part of this? Before spending GPU hours, this search labelled 300 of run 20's own games
(58,780 positions, `Trainings/A2C/PPO_v2/teacher_round4/`), and `Tools/teacher_offline.py` trained a
copy of the network on four games in five, without playing (about 20 minutes on one core). The other
games tell how many of the search's corrections the student makes in games it has not seen. The data
of round 3, cut to as many positions or to about as many corrections, give the comparison:

| Student, teacher | Positions | Corrections among them | Made in new games | Student's changes that are the search's |
|---|---|---|---|---|
| run 6, round 3 | 47,158 | 5,271 (11.2%) | 51% | 67% |
| run 6, round 3, less data | 17,133 | 1,943 (11.3%) | 49% | 68% |
| run 20, new teacher | 46,933 | 1,858 (4.0%) | 22% (6.5% before training) | 42% |

The new teacher corrects run 20 three times less often, and what it corrects is harder to learn; the
amount of data does not explain it (second line). Part of this is chance: a second search with other
random numbers repeats only about half of these corrections. Run 19, whose round gained nothing,
made 29% of its corrections in new games.

Do the students win more games? Alone, on the same games:

| | first 3000 games | 7000 other games | all 10,000 |
|---|---|---|---|
| run 6 | 64.6% | | |
| its student, all the data of round 3 | 65.0% | | |
| run 20 | 70.4% | 69.8% | 70.0% |
| its student, new teacher | 71.9% | 70.1% | 70.6% |

The student of run 20 is not shown better: +0.7 point (95%: -0.5 to +1.8, p = 0.27); the +1.5 of
the first 3000 games was not found again in the next 7000 (+0.3). But this kind of training
underrates a round: the student of run 6 makes as many corrections in new games as run 20 (54%
against 53%) and wins no more than run 6 (+0.4, -2.0 to +2.8), where run 20, taught by the same data
while it played (PPO), wins 5.8 points more. Copying the search's moves was not enough. So only the
first table compares the rounds, and it says little is left to learn this way: the GPU round was
not run.

#### The taught network inside the search

A search uses its network as prior, as rollout policy and as value. Is the fair search built on the
taught network (run 20) stronger than the one built on run 6? If so it would be a stronger teacher
for a next round. Each network played the same 2000 games (seeds 16001 to 18000) alone and with the
fair search (the learned ghost model, 100 simulations), on a Kaggle T4 in 6.5 hours
(`Tools/search_nets_kaggle.ipynb`; per-game results in
`Trainings/A2C/PPO_v2/search_nets_2000.jsonl`):

| Same 2000 games | Alone | With the fair search | Moves changed by the search |
|---|---|---|---|
| run 6 | 64.2% | 73.5% | 9.6% of the searches |
| run 20 (taught) | 68.8% | 75.0% | 5.9% |

| Paired comparison | Won only by the first | Only by the second | p | Difference (95%) |
|---|---|---|---|---|
| search on run 6 / run 6 alone | 513 | 327 | 1.5e-10 | +9.3 (+6.5 to +12.1) |
| search on run 20 / run 20 alone | 462 | 338 | 1.3e-5 | +6.2 (+3.4 to +9.0) |
| search on run 20 / search on run 6 | 394 | 364 | 0.29 | +1.5 (-1.2 to +4.2) |
| run 20 alone / run 6 alone | 488 | 396 | 0.002 | +4.6 (+1.7 to +7.5) |
| search on run 6 / run 20 alone | 456 | 362 | 0.001 | +4.7 (+1.9 to +7.5) |

* The fair search is a strong player: it adds 9.3 points to run 6, which the 310 games of the
  previous comparison could not establish (+4.8, p = 0.23).
* The better network did not make a measurably better search: +1.5 points, an interval that
  allows at most about 4. With 2000 games and disagreements on 38% of them, a difference of 2.7
  points would have had an even chance of being found, one of 3.9 points four chances in five.
  The search adds less on top of run 20 (6.2 points against 9.3; the difference is not significant,
  p = 0.12) and overrides it less often (5.9% of its searches against 9.6%): the taught network
  does by itself part of what the search did.
* The student is still 4.7 points below the search built on run 6. A next round of teaching would
  use a teacher hardly stronger than the last one; its gain would have to come from the student
  learning more of the same corrections (run 20 carried over about half of them to new positions).

**Four times more simulations.** Is the search limited by its budget? The search on run 20 played
the first 1300 of the same games with 400 simulations instead of 100 (`Tools/search_sims.py`,
`Tools/search_sims_kaggle.ipynb`, the same Kaggle T4, 8.4 hours; per-game results in
`Trainings/A2C/PPO_v2/search_sims_1300.jsonl`). The run first replayed run 20 alone on the 2000
games and the 100-simulation search on 260 of them: all 2260 games ended exactly as above, so the
earlier 100-simulation games were paired with the new ones.

| Run 20, same 1300 games | Won | Moves changed by the search |
|---|---|---|
| alone | 68.5% | |
| with the search, 100 simulations | 74.8% | 5.9% of the searches |
| with the search, 400 simulations | 75.8% | 8.4% |

400 against 100 simulations: 229 games won only by the first, 216 only by the second, p = 0.57,
+1.0 point (95%: -2.2 to +4.2); a difference of 3.2 points had an even chance of being found, 4.5
points four chances in five. A search took 3.7 times as long (21.7 s per game against 5.9 s). The
bigger search overrides the network more often but wins no measurably more: the search is not
limited by its budget beyond 100 simulations. The limit is in the search itself (its learnt ghost
model, its open-loop tree, or its 10-move rollouts ended by the network's value); which of these
matters was tested next.

**What limits the search.** The same 1300 games, played by two more variants of the 100-simulation
search (`Tools/search_sims.py`, 6.6 hours on the same Kaggle T4, the earlier games again reproduced
exactly; per-game results in `Trainings/A2C/PPO_v2/search_variants_1300.jsonl`): one whose simulated
ghosts follow their real rules (not a fair player: a measurement of what a perfect ghost model would
bring), one with rollouts of 20 moves instead of 10.

| Run 20, same 1300 games | Won | Against the fair search (points, 95% interval) |
|---|---|---|
| alone | 68.5% | |
| fair search (100 simulations, rollouts of 10 moves) | 74.8% | |
| with 400 simulations | 75.8% | +1.0 (-2.2 to +4.2), p = 0.57 |
| with rollouts of 20 moves | 75.0% | +0.2 (-3.1 to +3.4), p = 0.96 |
| with the ghosts' real rules | 78.6% | +3.8 (+0.5 to +7.0), p = 0.026 |

Only the ghost model makes a measurable difference: a perfect one would add about 4 points. With
three comparisons, p = 0.026 alone is suggestive rather than conclusive (Bonferroni asks for
p < 0.017), but the earlier 310 games with run 6 went the same way (66 against 49); pooled, 323
against 257, p = 0.007. The learnt model already captures 97% of the predictable log-likelihood of
the ghosts' moves; the remaining 3% probably falls on the moments that decide games (not tested
yet). Longer rollouts cost 1.8 times the time (10.7 s per game against 5.9) for nothing measurable.

**Where the ghost model goes wrong.** `Tools/ghost_errors.py` lets run 20 play 200 games (seeds
30001 on) and, at every ghost move, compares the learnt model's distribution of the ghost's next
cell with the true one (the ghosts' rules written out exactly): the KL divergence, the
log-likelihood the model loses on that move (reports in `Trainings/ghost_errors_v2.txt` and
`_v3.txt`). The error is not where I guessed (near Pacman: within 3 cells the model captures 99.7%):
83% of it comes from 3% of the moves, the crossings where a chasing ghost (0 or 1) has two moves
that both shorten its maze distance to Pacman. The real ghost follows its A* path, so it always
takes the same one for the same two cells; the model, whose features cannot tell the two apart,
splits about evenly (47% of the predictable log-likelihood captured there, the right cell
preferred 59% of the time).

A watcher can learn these routes: `Tools/ghost_model_train.py routes` lets run 20 play 2000 games
(seeds 50001 on) and counts, for each ghost, its cell and Pacman's cell, the moves it takes among
the shortening ones; at such a crossing, the model's probability of the shortening moves is then
shared as the counts say (smoothed towards the model). Which of Pacman's cells to key on (before or
after his move), the smoothing, and which ghosts get routes are chosen on held-out games: the data
chose Pacman's cell before his move for ghost 0 (which moves before him), after it for ghost 1, and
no routes for ghost 2 (whose chase is random). The result, `Trainings/ghost_model_v3.npz`, captures
99.1% of the predictable log-likelihood instead of 96.8% (mean KL 0.0030 nats per move instead of
0.0114), 94% at the crossings, where it now prefers the right cell 98% of the time. The C++ engine
uses the routes too (the same bits as the Python model, `tests/test_cpp.py`).

**The search with the learnt routes.** The same 1300 games, the same Kaggle T4 (2.6 hours, the
earlier games again reproduced exactly; per-game results in
`Trainings/A2C/PPO_v2/search_v3_1300.jsonl`):

| Run 20, same 1300 games, 100 simulations | Won |
|---|---|
| alone | 68.5% |
| search, learnt model (`ghost_model_v2`) | 74.8% |
| search, learnt model with routes (`ghost_model_v3`) | 77.6% |
| search, the ghosts' real rules (not fair) | 78.6% |

With routes against without: 234 games won only by the first, 198 only by the second, p = 0.092,
+2.8 points (95%: -0.4 to +5.9). The real rules against the routes: 229 against 216, p = 0.57, +1.0
point (-2.2 to +4.2). The routes closed about three quarters of the gap to the real rules, and the
search with routes is the best fair player so far (+9.2 points over the network alone), for the same
time per game. But its gain over the old model is not significant by itself: 1300 games find a true
difference of 3.1 points only half the time. Suggestive (the direction was predicted, the size fits
the gap), not proven.

The earlier run had played the old model's search on all 2000 games, so the search with routes
played the other 700 (1.7 hours; per-game results in `Trainings/A2C/PPO_v2/search_v3_700.jsonl`).
On these 700 games alone, which played no part in the decision to look further: 80.4% against
75.4%, 137 games won only with the routes, 102 only without, p = 0.028, +5.0 points (95%: +0.7 to
+9.3). On all 2000 games:

| Run 20, same 2000 games, 100 simulations | Won |
|---|---|
| alone | 68.8% |
| search, learnt model (`ghost_model_v2`) | 75.0% |
| search, learnt model with routes (`ghost_model_v3`) | 78.6% |

With routes against without: 371 against 300, p = 0.007, +3.5 points (95%: +1.0 to +6.1); against
the network alone, +9.8 points (+7.1 to +12.4). The routes are a measured gain.

**A small search, for real time.** In a game played in real time, the search must decide in about a
tenth of a second, and a search of 100 simulations takes 1.4 s on one CPU core. The search with
routes played the first 1300 games again with 10 and with 25 simulations (`--check agent`: only
the network replayed to check the references, 2000 of 2000 games identical; 56 minutes on the same
Kaggle T4; per-game results in `Trainings/A2C/PPO_v2/search_v3_small_1300.jsonl`). The time per
search was measured on one core of this repository's container (one game, the network on the CPU):

| Run 20, same 1300 games | Won | Against 100 simulations | Time per search (one CPU core) |
|---|---|---|---|
| alone | 68.5% | | about 1 ms per move |
| search with routes, 10 simulations | 74.6% | -3.0 (-6.2 to +0.2), p = 0.075 | 0.11 s |
| search with routes, 25 simulations | 76.7% | -0.9 (-4.0 to +2.2), p = 0.59 | 0.25 s |
| search with routes, 100 simulations | 77.6% | | 1.4 s |

Against the network alone: +6.2 points with 10 simulations (p = 0.0003), +8.2 with 25 (p = 1e-6),
+9.2 with 100. 25 simulations keep about nine tenths of the search's gain, 10 about two thirds. A
search runs at about 200 of a game's 250 to 300 moves (when a ghost is near).

Faster: the engine can run a search's simulations in waves (`batch`, as `pacman_mcts.MCTS`): the
simulations of a wave descend together, kept apart by virtual losses, and their positions are
evaluated in one call of the network, which on a CPU costs much less per position than one call
each; LibTorch can also spread a call over several cores. `Tools/search_timing.py`, one game, the
network on this container's CPU (first 120 moves, 90 searches):

| Time per search | 1 core | 2 cores |
|---|---|---|
| 25 simulations, one at a time | 271 ms | 239 ms |
| 25 simulations, waves of 5 | 172 ms | 129 ms |
| 25 simulations, one wave of 25 | 128 ms | 77 ms |
| 10 simulations, one at a time | 114 ms | |
| 10 simulations, one wave of 10 | 59 ms | 38 to 43 ms |

With 2 cores, the search of 25 simulations in one wave takes 77 ms, under a tenth of a second. But
simulations that do not see each other's results make a different search; whether it wins as many
games was measured on Kaggle's CPU (`Tools/search_sims_kaggle_cpu.ipynb`, outside the GPU quota;
a CPU plays other games than a GPU, so the reference search was played again; 650 games in 11.3
hours, per-game results in `Trainings/A2C/PPO_v2/search_waves_cpu_650.jsonl`):

| Run 20, same 650 games (CPU) | Won | Moves changed by the search |
|---|---|---|
| alone | 68.6% | |
| search with routes, 25 simulations one at a time | 77.4% | 3.9% |
| 25 simulations in one wave | 68.0% | 0.6% |
| 10 simulations in one wave | 68.5% | 1.3% |

In one wave the search gains nothing (-0.6 and -0.2 points against the network alone; against 25
simulations one at a time, -9.4 points, p = 9e-5). The reason is in how the move is chosen: the most
visited one. In one wave every simulation chooses its path before any result is known, so the visits
follow only the network's priors (spread by the virtual losses), and the most visited move is
almost always the network's own: the search changes 0.6% of the moves instead of 3.9%. What the
simulations found is only in the moves' mean values. The engine can now choose the move of highest
mean value instead (`choose="value"`, variants `...:BATCH:q`). On the same 650 CPU games (5.7 hours;
per-game results in `Trainings/A2C/PPO_v2/search_value_cpu_650.jsonl`) this was much worse:

| Run 20, same 650 games (CPU) | Won | Moves changed by the search |
|---|---|---|
| alone | 68.6% | |
| 25 simulations one at a time, most visited | 77.4% | 3.9% |
| 25 simulations in one wave, highest mean value | 6.0% | 28.4% |
| 10 simulations in one wave, highest mean value | 50.9% | 22.9% |

The mean values of the moves are too close to tell them apart: from a bad move, the rollout (the
network's own moves for 10 moves, then its value) recovers, so a move the network gives 0.5% gets
about the same mean value as the one it gives 99%. On a position from the games, with 25
simulations in one wave: 23 simulations for the network's move, mean 48.9; 1 each for two other
moves, means 49.2 and 46.3. The highest mean is then mostly that of a move tried once and lucky (the
largest of several noisy estimates is biased upwards), and the search changes a quarter of the
moves for the worse; with 25 simulations, more moves get a single try than with 10, hence the worse
result. The visits, which the network's priors steer, are what keeps the sequential search sound. On the CPU in parallel
games, the waves were also slower, not faster (4000 s against 2900 s per group): one wave per game
makes network calls of thousands of positions.

**The visits counted once.** The search's code had an error, present in every search measured above:
a node below the root got one visit as the move chosen and one more each time a simulation went on
from it, but only one return. After n simulations through a move, the search used 2n - 1 visits, so
a mean value about half the true one. (The searches in one wave stop at the root's moves and were not
affected.) `count_once=True` (`pacman_mcts.MCTS`, the C++ `SearchConfig`, variants `...:1:f` of
`Tools/search_sims.py`) counts each simulation once; the default keeps the earlier count, to
reproduce the earlier results. On the same 650 CPU games (`Tools/search_sims_kaggle_cpu.ipynb`, 8
hours, the 1300 games of the network alone again reproduced; per-game results in
`Trainings/A2C/PPO_v2/search_count_once_cpu_650.jsonl`):

| Run 20 with routes, same 650 games (CPU) | Earlier count | Corrected | Difference (95%) |
|---|---|---|---|
| 25 simulations | 77.4% | 73.2% | -4.2 (-8.5 to +0.2), p = 0.073 |
| 10 simulations | 72.5% | 72.6% | +0.2 (-4.4 to +4.7), p = 1 |

(The network alone: 68.6%.) The correction does not make the search better. It may make the search of
25 simulations worse, but the difference is not significant, and the two counts play almost the same
moves. `Tools/search_count_check.py` runs both on 270 positions of 40 games
(`Trainings/search_count_check.txt`):

| | 10 simulations | 25 | 100 |
|---|---|---|---|
| moves tried, earlier / corrected count | 1.7 / 1.5 | 2.0 / 1.8 | 2.4 / 2.2 |
| only the network's move tried | 53% / 64% | 36% / 48% | 25% / 31% |
| the two counts choose the same move | 96% | 98% | 95% |
| one search repeated with other random numbers chooses the same move | 93% / 95% | 96% / 97% | 95% / 96% |

So the earlier results stand, as measurements of the search as it was coded; the corrected search of
100 simulations was compared on positions only, not on games. The table shows another weakness: when a
search tries only the network's move, it cannot change it. A move not yet tried is given the value 0,
while the returns are mostly positive (in 89% of the searches), so 0 means "worse than what was
tried". The error halved the values of the tried moves and so weakened this pessimism. The usual
remedy is to give an untried move the mean value of its parent (first-play urgency).

**A better value for the untried moves.** `untried="parent"` (`pacman_mcts.MCTS`, the C++ search, flag
`p` of `Tools/search_sims.py`) gives a move not yet tried the mean return of the simulations already
gone on from the same position. On the same 270 positions, 25 simulations:

| 25 simulations | Moves tried | Only the network's move tried | Move played not the network's |
|---|---|---|---|
| earlier count | 2.03 | 36% | 3.7% |
| visits counted once | 1.77 | 48% | 3.1% |
| counted once, untried moves worth their parent | 1.96 | 39% | 3.5% |
| the same, in waves of 5 | 1.96 | 39% | 2.0% |

The new value brings the search back to about the earlier count's number of moves, not beyond: the
network is often simply sure of its move. Waves of 5 change the network's move less often. The games won
(650 CPU games, `Tools/search_sims_kaggle_cpu.ipynb`, 11 hours, the 1300 games of the network alone again
reproduced; per-game results in `Trainings/A2C/PPO_v2/search_untried_cpu_650.jsonl`):

| Run 20 with routes, same 650 games (CPU) | 10 simulations | 25 simulations | 25 in waves of 5 |
|---|---|---|---|
| earlier count | 72.5% | 77.4% | |
| visits counted once | 72.6% | 73.2% | |
| counted once, untried moves worth their parent | 74.8% | 76.2% | 74.8% |

(The network alone: 68.6%.) With the new value, the three searches beat the network alone: +6.2 (10
simulations, p = 0.012), +7.5 (25, p = 0.002) and +6.2 points (waves of 5, p = 0.010). Against 0 for the
untried moves, the new value brings +2.5 points on average over 10 and 25 simulations (95% -0.6 to +5.7,
p = 0.12): not shown, but it is the sounder rule, and it does not do worse than the earlier search (+0.5
point, -2.7 to +3.8). Waves of 5 win exactly as many games as 10 simulations one at a time, which take less
time on one core and on two: they are not used.

**How many simulations for real time?** A displayed game draws each move as an animation of 3 images, each
followed by a pause of 0.12 s (`--speed`): 0.36 s, plus the time to draw. A search that runs in another
thread during this animation does not slow the game down. The time per search with LibTorch, one game at a
time, on this repository's container (`Tools/search_timing.py`; another day's measurements, above, were up
to 40% slower):

| Time per search | 1 core | 2 cores |
|---|---|---|
| 10 simulations, one at a time | 91 ms | 73 ms |
| 25 simulations, one at a time | 211 ms | 172 ms |
| 25 simulations, waves of 5 | 157 ms | 97 ms |

About 95% of this time is spent in the network, evaluated 11 times per simulation. But 90% of the numbers
that enter its layers are zeros, and from one move to the next only a third to a half of the cells change
in each layer. `cpp/src/sparse_net.cpp` skips both: the same outputs up to rounding, 2.3 times faster in a
search (5.6 to 7 ms per simulation against 13.5 to 15 on one core, measured in turn). The real-time player
uses it:

```bash
python pacman_play.py -g v2 --realtime               # run 20 and its search, shown while it plays
python pacman_play.py -g v2 --realtime --speed 0.05  # a faster game, fewer simulations
python pacman_play.py -g v2 --realtime -n 100        # statistics, without display
```

The number of cores does not say how fast a computer is, so `--realtime` (`cpp/live.py`) measures: at the
start, it times searches on 12 positions with the network on 1, 2, 4... cores, keeps the fastest number of
cores, and takes the largest number of simulations with which 9 searches out of 10 fit in the pauses of a
move, at most 25 (`--mcts 50` allows 50); under 5, the network plays alone. Without this limit, it chose 41 to
62 simulations on this container and 53 on a Mac laptop (6.3 to 7 ms each,
0.24 to 0.29 s per search). The player itself was checked: with the same number of simulations, it plays the
same games, move for move, as the program of the evaluations.

**Do more simulations win more games?** Run 20 on 1300 new games (seeds 21001 on), Kaggle's CPU, with the fast
network (`Tools/search_realtime_kaggle_cpu.ipynb`, 10.5 hours; per-game results in
`Trainings/A2C/PPO_v2/search_realtime_cpu_1300.jsonl`):

| Run 20, 1300 new games (CPU) | Won | Moves changed by the search | Against the network alone (95%) |
|---|---|---|---|
| alone | 68.5% | | |
| 25 simulations | 77.0% | 4.0% | +8.5 (+5.2 to +11.7), p = 4e-7 |
| 50 simulations | 74.7% | 4.9% | +6.2 (+2.8 to +9.5), p = 0.0003 |

Both searches are clearly stronger than the network alone. 50 simulations won fewer games than 25, but the
difference may be chance: -2.3 (-5.4 to +0.8), p = 0.16. A second test compares their moves directly:
in 97 games played with 25 simulations, each time a search of 50 would have chosen another move (6.1 times per
game), both moves were played 40 times from this position (`Tools/search_value.py --against 50`; data:
`Trainings/A2C/PPO_v2/search_value_25_against_50.jsonl`). It leans the other way: Pacman is caught within 30
moves after 7.3% of the moves of 25 simulations and 6.8% of those of 50, 3.2 more captures per 100 games with
25 (0.4 to 6.1). Two tests that disagree on a small difference establish none. The player keeps 25, which take
half the time. In all, 25 simulations have now won 76.4% of 2080 games (650 + 1300 + 130), and the network
alone 68.5% of the same games.

**When to search?** The search is used when a ghost is at most 6 cells away (rows + columns), 70% of the
moves. Farther, it would change little: with 25 simulations, on 7000 positions of 120 games, it changes 3.9%
of the network's moves with a ghost within 6 cells, 1.9% at 7 or 8, 1.2% at 9 or 10, 0.8% beyond: about 1
more move per game, for 8 today. Conversely, would it be enough to search when two ghosts are
close? `Tools/search_value.py` plays 124 games with the search and, each time it changes the network's move,
plays both moves from this position, 40 times each, the network alone going on, and counts how often Pacman is
caught within 30 moves (data: `Trainings/A2C/PPO_v2/search_value_124.jsonl`):

| Ghosts within 6 cells | Searches per game | Moves changed | Caught after the network's move / the search's | Saved per change (95%) | Per 100 games |
|---|---|---|---|---|---|
| exactly one | 88 | 3.2 | 6.4% / 5.4% | 1.0 point (0.4 to 1.6) | 3.1 |
| two or three | 102 | 4.3 | 9.9% / 8.4% | 1.5 points (0.7 to 2.3) | 6.5 |
| all | 191 | 7.6 | 8.4% / 7.2% | 1.3 points (0.8 to 1.8) | 9.6 |

The total, about 10 captures avoided per 100 games, agrees with the points that the search wins over the
network alone. A third of them come from positions with a single ghost close: searching only with two would
lose them, to save half of the computation. The condition stays as it is.
(Only 66% of these 124 games were won. This was checked: from the same starts, the evaluation program plays
the same games, 40 out of 40 compared, and wins 71.5% of the 130 games of these seeds with its own starts,
where the network alone wins 67.7%: a hard draw, not a weaker player. The table does not use the results of
the games.)

The 6 cells ignore the walls. The same games, replayed with the distance through the maze (in moves) and
Pacman's power noted at each search:

| Searches | Share | Moves changed | Captures avoided per 100 games (95%) |
|---|---|---|---|
| nearest ghost at most 6 moves away through the maze | 88% | 4.2% | 9.4 |
| nearest ghost farther than 6 moves (behind a wall) | 12% | 2.6% | 0.2 (-0.7 to +1.2) |
| Pacman without power | 91% | 4.2% | 9.0 (5.2 to 13.0) |
| Pacman with power | 9% | 1.7% | 0.6 (0.1 to 1.0) |

The searches for a ghost behind a wall could be skipped, for 12% less computation and no visible loss. Those
with power change few moves, but these are useful: the power lasts 10 moves at most, and the ghosts close when
it ends are dangerous again.

With the CPU games, the small searches have now been played on 1950 games each (1300 on the GPU, 650
on the CPU, earlier count): 73.9% with 10 simulations (+5.4 points against the network alone, 95%
+2.7 to +8.1, p = 0.0001) and 76.9% with 25 (+8.4, +5.7 to +11.1).

**Pincers.** How is Pacman caught? `Tools/trap_analysis.py` lets run 20 play 500 games alone (seeds
70001 on) and classifies every position by the ghosts within 6 moves of Pacman: *chased* if at
least one of his moves leads away from all of them, *pincer* if every move brings him nearer to a
ghost and two different ghosts do the blocking (one in front and one behind in a corridor, or one on
each way out of a crossing). Report in `Trainings/traps_run20.txt`.

| Lost games (153 of 500): position k moves before Pacman is caught | k = 1 | 3 | 5 | 8 |
|---|---|---|---|---|
| pincer | 88% | 84% | 38% | 17% |
| chased (a way out still free) | 10% | 13% | 55% | 73% |

Nearly every loss ends in a pincer, which closes 3 to 5 moves before Pacman is caught. Pincers are
3.4% of all the positions, and Pacman is caught within 5 moves of 12% of them (the ghosts also move
at random, so most pincers open again). Whether the second ghost closes the pincer often depends on
the way it takes around a block: exactly the choice that `ghost_model_v2` could not predict (50/50
at the crossings) and the routes of `ghost_model_v3` now predict (a likely link, to be measured).

Who closes the pincer? In the 134 games lost in a pincer, at Pacman's last move, the way back (the
cell he came from) was blocked by ghost 0 in 92 games, ghost 1 in 61, ghost 2 in 27; the way ahead
by ghost 0 in 29, ghost 1 in 46, ghost 2 in 63 (a way can be blocked by two ghosts). Ghost 0, which
moves before Pacman and so aims at the cell he is leaving, mostly follows his trail; ghost 2, which
heads for the cells nearest to him in a straight line rather than along the maze, mostly comes from
in front; ghost 1, which follows the maze to his new cell, does both. The most frequent pincers:
ghosts 0 and 1 behind with ghost 2 in front (30), ghost 0 behind with ghost 1 in front (28).

**A GPU and a CPU play different games.** Run 20 alone had been evaluated on a CPU on the same
seeds: it won 71.7% of these 2000 games there, 68.8% on the Kaggle GPU, and 804 of the 2000 games
ended differently, about as many as two independent sets of games would (840 for an agent winning
70%). The network's outputs differ in their last bits between the devices; at a near-tie the most
probable move changes, and the game then takes another course. A seed fixes a game only on one
device: the two evaluations are independent samples (their gap, 430 against 374 games, p = 0.05,
is about what luck gives). The comparisons above, all on the same GPU, are paired; comparisons
across devices are not.

#### Death starts (run 8)

Late starts practise the end of the game; death starts practise the situations in which Pacman was
caught. When Pacman loses, a copy of his game taken 5 to 20 moves before (drawn at random) is kept
(at most 2000 copies, each used at most 4 times), and a new game starts from one of these copies
with probability `death_start_prob`; the ghosts draw new random moves each time, so Pacman meets the
same trap with different outcomes. It is a form of prioritised replay of the starting states, as
Prioritized Level Replay replays the levels with the largest value errors. Copying a game costs 7
microseconds, so the last 20 positions of every game are kept.

Run 8 repeats run 6 (100 million steps, 21 hours on Kaggle) with `DEATH_START_PROB = 0.2` and
`LATE_START_PROB = 0.25`: 55% of the games start from the beginning. The death-start games were won
29% of the time at first and 66% at the end, and the games started from the beginning were won 1 to
2 points more often than in run 6 all along the training. But on the same 3000 new games
(`--seed 16001`):

| Same 3000 games | Won |
|---|---|
| run 6 | 64.9% |
| run 8 (death starts) | 64.4% |

Run 8 wins 665 games that run 6 loses and loses 680 that it wins (p = 0.70): no gain. Pacman learnt
to escape his traps more often in training, without playing better from the start of a game.

#### Do all the agents play alike?

Five agents (runs 4, 6, 7, 8 and the expert agent) played the same 1000 games (`--seed 1`,
`Tools/endgame_maps.py`). For each agent, how often each cell is among the last 10 cookies (top),
and where Pacman is caught (bottom):

![End-game maps of five agents](./Media/v2_endgame_agents.png)

To compare two maps, each is read as a list of 163 numbers, one per open cell of the maze, and the
two lists are compared with the Pearson correlation coefficient

    r(x, y) = sum_c (x_c - mean(x)) (y_c - mean(y)) / sqrt( sum_c (x_c - mean(x))^2  sum_c (y_c - mean(y))^2 )

It is 1 when the two maps are the same up to a scale and an offset (the same cells hot, the same cells
cold), 0 when they are unrelated. It compares the *shape* of the maps, not their level: an agent
that is caught twice as often in the same places gives r = 1.

A correlation needs a reference: two maps of the *same* agent, made from two halves of its games
(even and odd games), are not identical either, because 500 games are a finite sample. These
split-half correlations give the highest value that the noise allows:

| | Between two agents | Same agent, two halves of its games |
|---|---|---|
| Last 10 cookies | 0.90 to 0.97 | 0.96 to 0.98 |
| Where caught | 0.62 to 0.78 | 0.57 to 0.86 |

(A map made from 1000 games is less noisy than one made from 500, so the reference for the full maps
is a little higher than the split-half value.) The maps of the last cookies are almost as alike
between agents as between two halves of one agent's games: all the agents eat the maze in the same
order and leave the same cookies for the end, those of four short corridors under wall blocks (two
at the top, two at the bottom; the maze has no dead end, each corridor joins two junctions). The
maps of the catches are noisier (each comes
from 300 to 450 lost games), and their differences between agents are mostly within that noise.

Which games are lost is another question. If the losses of two agents were independent, the number
of games lost by both would be about `n q_A q_B` (n games, loss rates q_A and q_B). Observed: run 6
and the expert agent lose 101 games in common, 99 expected; over the ten pairs of agents the
observed numbers are within about 15 of the expected ones. 104 games are won by all five agents
(104 expected) and 12 lost by all five (6 expected). There are almost no "hard games": a seed does
not fix a game, since the ghosts' random draws follow different courses as soon as two agents play
differently, and the losses come from situations that arise during the game.

So the agents, however they were trained, learnt the same strategy and differ in how reliably they
carry it out. No change of training tried so far changed the strategy itself.

#### Would another order of the cookies be better?

If the cells left for the end are the dangerous ones, a bonus for eating their cookies early could make
Pacman win more. Before training for it, `Tools/leftover_test.py` tests the idea without training. Run 20
plays 1400 games alone (seeds 17001 on); in the 1205 that reach 25 cookies left, the game is copied and
its end is played from the same position with three placements of the normal cookies left, 3 times each:
where the agent left them; moved onto the 23 cells usually left for the end; moved onto none of these
cells. The moved placements keep the sizes of the groups of cookies and about the same length of the
walk that eats them all. (Per-game results: `Trainings/A2C/PPO_v2/leftover_test_1400.jsonl`.)

| Cookies left (25) | On the 23 cells | Walk to eat them | Won from there |
|---|---|---|---|
| where the agent left them | 8.9 | 61 moves | 81.6% |
| moved onto the usual last cells | 14.1 | 62 moves | 79.1% |
| moved elsewhere | 0 | 62 moves | 81.4% |

These cells are slightly worse to have left at the end: elsewhere against there, +2.2 points (95% +0.4 to
+4.0). But against the agent's own leftovers, having none of them there gains nothing: -0.2 point (-2.0
to +1.5). The network knows its own leftovers better than cookies moved by hand, which may hide a small
gain; the first comparison, between two placements made by hand, suggests about 2.2 x 8.9 / 14.1 = 1.4
points at the end of the game (if the effect is proportional to the number of cookies there), before
counting the risk of going there earlier. That is too little to justify a training: showing it would
take some 15,000 paired games. The end of the game is dangerous mostly wherever the last cookies are.

#### The cookies left alone

Watching the games, Pacman often passes next to a single cookie, leaves it, and comes back for it much
later. `Tools/lone_cookies.py` counts these cookies (he was next to it, no other cookie was next to it, and
he went elsewhere) and tests, without training, what eating them at once would bring. Run 20 alone, 1200
games (seeds 19001 on), the same seeds for three players (per-game results in
`Trainings/A2C/PPO_v2/lone_cookies_1200.jsonl`):

| | Won | Moves per game won | Cookies left alone per game |
|---|---|---|---|
| the agent | 71.5% | 304 | 5.5 |
| with a rule: eat it now if every ghost is more than 6 moves from it, or with power left | 68.8% | 301 | 3.3 |
| the cookies left alone disappear, at no cost (the most a cure could bring) | 73.7% | 276 | 5.5 |

They are expensive: in the games won, 7.4 moves without eating before each of them, against 0.6 for the
other cookies, 44 of the 142 moves without eating of a game. But they cost few games. Even if they vanished
for free, the agent would win +2.2 points (95% -1.1 to +5.4, p = 0.21), and the rule does not help: -2.8
(-6.1 to +0.6, p = 0.12). Pacman often has a reason to go: a ghost is within 6 moves of the cookie in two
cases out of three. (Both changed players put the network in situations that it did not see in training,
which may lower their results a little.)

#### Making the search faster

A search (100 simulations, horizon 10) takes about 2 seconds on one CPU core, and a game of game v2
searches at several hundred positions: about 20 minutes per game. Measured on 10 searches, about
65% of the time is the network, called about 940 times per search with one position each (1.3 ms
per call, mostly fixed cost: 0.48 ms per position in calls of 64), 25% the simulation of the game
in Python (the ghosts' moves, the network's input images), and 10% the search's own bookkeeping.
Two changes, neither of which changes a game:

* **The simulation**, in Python: the cells a ghost can reach and the directions of its moves are
  computed once per cell (`ghost_agents.py`), the wall plane of the network's input once per board
  and the cookies drawn by index (`pacman_env.py`), the ghost model's features without numpy
  overhead (`ghost_model.py`). The random draws and the floating-point operations are the same.
* **Many games at once** (`pacman_batch.py`), as the "simul" of the A2C training (one agent, many
  games): the search and the game run as generators (`MCTS.search_steps`,
  `pacman_play.play_game_steps`) that stop at each request for the network; when every game waits,
  the positions of all the requests are evaluated in one call (on the GPU if there is one), and each
  game goes on. Each game keeps its own random numbers, so it plays exactly as alone; the only
  difference is the network's arithmetic, whose last digits change with the number of positions
  of a call on a CPU (with `--chunk K`, every call has K positions and the games no longer depend
  on how they are grouped). `Tools/mcts_eval.py --lanes N` plays N batches of 10 games at once per
  worker.

Checks: the new code replays the games of the old one exactly (400 games with mixed and random
moves, about 50,000 moves with the full state compared at every move; 16 games with each ghost
model's search; 60 games of the agent alone), and many games at once give exactly the games played
one at a time with the same calls (`--chunk`). The outcomes also match the earlier evaluations: the
first 100 games of the 3000-game evaluation of the agent alone, and 40 games with a short search
played by `Tools/mcts_eval.py` with and without `--lanes`. `tests/test_pacman.py` checks both.

| Seconds per search (this computer's CPU, one core) | exact ghosts | learned model |
|---|---|---|
| before: one game at a time | 1.89 (network 1.35) | 1.98 (network 1.39) |
| one game at a time, faster simulation | 1.78 (network 1.37) | 1.86 (network 1.39) |
| 16 games at once, on the CPU | 0.90 (network 0.59) | 0.96 (network 0.62) |

On this CPU the gain is about 2 times. On Kaggle (`Tools/batch_speed_kaggle.ipynb`, which runs
`Tools/batch_speed.py`; learned model, games of 30 moves):

| Seconds per search, Kaggle (one process) | Total | Network | The rest |
|---|---|---|---|
| before: one game at a time (CPU) | 1.84 | | |
| 1 game at once, network on the T4 GPU | 1.52 | 0.77 | 0.76 |
| 8 games at once, GPU | 0.83 | 0.16 | 0.67 |
| 32 games at once, GPU | 0.73 | 0.07 | 0.66 |
| 64 games at once, GPU | 0.75 | 0.06 | 0.69 |
| 16 games at once, CPU only | 1.47 | 0.78 | 0.69 |

On the GPU the network's share almost disappears from 32 games at once, and the search is 2.5 times
faster (an estimate of 5 times, made before this measurement, assumed Kaggle's CPU as fast as this
computer's: it runs the Python part about twice as slowly). What is left, about 0.66 s per search,
is the simulation of the game and the search's bookkeeping in Python; a Kaggle GPU session has 4
CPU cores, so 4 processes (`Tools/mcts_eval.py --workers 4 --lanes 8`) share the GPU. Going further
means moving that part out of Python. On Kaggle's CPU alone, batching gains almost nothing: the
network costs as much per position there in calls of 10.

**The C++ engine** (`cpp/`, course `CourseCpp/pacman_cpp.pdf`) does that: the game, the ghost
models, the search and the many games at once in C++, the network through LibTorch. It plays the
same games as the Python code, bit for bit with the same calls (`--chunk`): 40 searches with each
ghost model, 12 games with the search and 80 games of the agent alone were compared, and
`tests/test_cpp.py` repeats smaller checks. (numpy's legacy multinomial changed in numpy 2.5: a
category of probability 0 now costs a draw, which it did not up to 2.4; the engine follows the
installed numpy, and the Python games themselves differ between the two.) `Tools/mcts_eval.py --engine cpp` plays the evaluations
with it (configurations agent, exact and learned). On this computer's CPU (one core, learned
model, games of 30 moves; `Tools/cpp_speed.py`):

| Seconds per search, one CPU core | Total | Network | The rest |
|---|---|---|---|
| Python, one game at a time | 1.98 | 1.39 | 0.59 |
| C++, one game at a time | 1.13 | 1.10 | 0.031 |
| C++, 16 games at once | 0.56 | 0.54 | 0.013 |
| C++, 64 games at once | 0.51 | 0.49 | 0.016 |

The rest is 37 times smaller; on a CPU only the network is left. On Kaggle, with a T4 GPU
(`Tools/cpp_speed_kaggle.ipynb`, same session for both codes; learned model, games of 30 moves):

| Seconds per search, Kaggle | Total | Network | The rest |
|---|---|---|---|
| Python, one game at a time (CPU) | 1.39 | | |
| Python, 32 games at once, GPU | 0.63 | 0.068 | 0.56 |
| C++, one game at a time, GPU | 0.55 | 0.53 | 0.023 |
| C++, 32 games at once, GPU | 0.057 | 0.043 | 0.014 |
| C++, 64 games at once, GPU | 0.049 | 0.036 | 0.014 |
| C++, 128 games at once, GPU | 0.046 | 0.032 | 0.014 |
| C++, 256 games at once, GPU | 0.045 | 0.031 | 0.014 |
| C++, 64 games at once, CPU only | 0.70 | 0.68 | 0.020 |

The rest, 0.014 s per search, runs on one CPU core; the engine can share the games between threads
(`threads=` in `cpp/play.py`, `--threads` in `Tools/mcts_eval.py` and `Tools/cpp_speed.py`), which
does not change the games:

| Seconds per search, Kaggle | 1 thread | 2 threads | 4 threads |
|---|---|---|---|
| GPU, 64 games at once | 0.049 | 0.045 | 0.059 |
| GPU, 128 games at once | 0.046 | 0.037 | 0.046 |
| GPU, 256 games at once | 0.045 | 0.035 | 0.038 |
| CPU only, 64 games at once | 0.70 | | 0.27 |

The best setting measured, 256 games in 2 threads, takes 0.035 s per search: 40 times less than the
Python code with one game, 18 times less than with 32 games on the GPU. Four threads do worse than
two on the GPU, likely because each thread's calls are smaller and all the calls queue on the same
GPU stream (not measured). For an evaluation on a Kaggle GPU session: `Tools/mcts_eval.py ...
--engine cpp --workers 1 --threads 2 --lanes 26` (260 games at once).

Porting the checks to two games in one process found a bug in the Python caches computed once per
board (the ghosts' moves, their shortest paths, the network's wall plane, the distances): they were
keyed by `id()` of the board, and Python gives the id of a freed object to new ones, so a `v2`
board created after a `v1` one was freed could get the `v1` entries (14 of 163 cells in a test).
They are now keyed by `pacman_maps.board_key`, never reused. The trainings and evaluations play a
single game per process and were not affected.

#### When is a lost game lost?

The real-time player (run 20 and its search of 25 simulations) played 765 new games and lost 160.
`Tools/lost_games.py` (`Tools/lost_games_kaggle_cpu.ipynb`) took 159 of them back 2 to 40 moves before
the capture and played every possible move 30 times from there, the same player going on with other
random numbers (157,890 replays, 10 simulations per search). The risk of a move is the share of the
replays in which Pacman is caught within 40 moves; the best move is chosen on half of the replays and
measured on the other half:

| Moves before the capture | Risk of the move played | Saved by the best move (points) |
|---|---|---|
| 40 | 3.3% (2.5 to 4.1) | 0.3 (-0.2 to 0.9) |
| 30 | 5.8% (4.8 to 6.9) | 0.5 (-0.2 to 1.2) |
| 22 | 7.9% (6.7 to 9.3) | 0.3 (-0.5 to 1.2) |
| 16 | 11.4% (9.8 to 12.9) | 0.9 (-0.1 to 1.9) |
| 11 | 17.1% (14.5 to 19.9) | 0.6 (-0.5 to 1.8) |
| 7 | 31.2% (27.3 to 35.0) | 1.2 (0.1 to 2.4) |
| 4 | 56.1% (51.4 to 60.8) | 1.2 (0.0 to 2.6) |
| 2 | 78.8% (75.2 to 82.3) | -0.1 (-1.0 to 0.8) |
| games won, as many cookies left | 4.1% (3.4 to 4.9) | 0.0 (-0.4 to 0.4) |

![Lost games](Media/v2_lost_games.png)

The danger comes late, and Pacman chooses well: 7 moves before the capture, the other moves are 23
points riskier than his. No single move would have saved many games: over the last 11 moves, the best
one saves 0.7 point (0.2 to 1.2) of a risk of 46%. But these small savings, added over the last 40
moves, would make about 5 points of games won (2 to 8; a rough order of magnitude, since a capture
avoided for 40 moves can still come later). Only one move is changed at a time: another route through
the maze is not tested. The data are in `Trainings/A2C/PPO_v2/lost_games_31001.jsonl` and
`lost_games_51001.jsonl`.

#### A search that fears a capture more

The search adds up the rewards of the game, chosen to train the network. With them, one more move costs
0.15 plus the delay of what follows (1% of a value of about 13), 0.28 in all, and a capture 35 plus this
value, 48: Pacman accepts a risk of 0.28 / 48, about 0.6%, to save one move, when one more move only
carries about 0.1% of risk (4.1% over 40 moves in games won). Is he in too much of a hurry? The penalty of
a capture was raised in the search's simulations only (`Tools/search_penalty_kaggle_cpu.ipynb`, 1300 new
games, `Trainings/A2C/PPO_v2/search_penalty_cpu_1300.jsonl`):

| Player | Moves changed per game | Won | Against the penalty 35 |
|---|---|---|---|
| run 20 alone | | 68.6% | |
| search, penalty 35 | 7.7 | 73.8% | |
| search, penalty 70 | 11.1 | 73.7% | -0.2 (-3.3 to +3.0), p = 0.96 |
| search, penalty 140 | 15.9 | 73.2% | -0.7 (-3.9 to +2.5), p = 0.71 |

A more fearful search overrules the network more often and wins no more games: a large gain is excluded (a
gain of one or two points is not), and the penalty stays at 35.

#### A better judge at the end of the rollouts

After about ten moves, the search asks the network's value how good the position is. This value was learnt
during PPO, from games without a search. The real-time player played 4800 new games, 1180 of them lost
(`Tools/search_games.py`, `Trainings/A2C/PPO_v2/search_games_100001.jsonl`), and a second network, the judge,
learnt from the ends of 4320 of them (`Tools/judge.py`, `judge_run20.pth`; one pass, about 25 minutes on two CPU
cores; it learns the games by heart after that). On the 480 other games, the AUC (the probability that a
position followed by a capture is judged more dangerous than one that is not; 0.5: chance):

| Capture within | Network's value | Judge | Difference (95%) |
|---|---|---|---|
| 10 moves | 0.875 | 0.936 | 0.04 to 0.08 |
| 20 moves | 0.801 | 0.876 | 0.05 to 0.10 |
| 40 moves | 0.727 | 0.758 | 0.01 to 0.05 |

The search then used the judge in place of the value (`Tools/search_judge_kaggle_cpu.ipynb`): its discounted
return ("return"), or the end of the game, 30 if won and -35 if lost, and 0.8 for each cookie left ("win").
Two runs, 2340 games played by all:

| End of the rollouts | Won | Against the value |
|---|---|---|
| run 20 alone, no search | 69.5% | |
| the network's value | 75.9% | |
| judge, "return" | 74.7% | -1.2 (-3.5 to +1.1), p = 0.33 |
| judge, "win" | 76.6% | +0.6 (-1.7 to +3.0), p = 0.62 |

![A better judge](Media/v2_judge.png)

The judge sees the danger better and wins no more games: the first 1300 games gave +2.2 points to "win", the
next 1040 gave -1.2. The search keeps the network's value, which also costs less time (a search with the judge
takes 1.2 to 1.4 times as long). Over all the games started from the same positions, the real-time player has
now won 75.2% of 14040 games against 69.2% for run 20 alone, +6.0 points (+5.0 to +7.0).

#### Can Pacman be out of the corridor first?

A human player checks, before entering a long corridor, that he can leave it at the other end before the
ghosts close it. A way out of a crossing is called safe if the closest ghost needs more moves than Pacman to
be at the next crossing. In the 4800 games of the real-time player
(`python3 Tools/exit_rule.py --entries Trainings/A2C/PPO_v2/search_games_100001.jsonl`), a ghost could be first
at the exit in 10% of the entries into a corridor, and in 90% of the last entries before a capture. In 79% of
these last ones, no other way was safe: the mistake had been made earlier.

The exit rule (`ExitRule` in `cpp/src/mcts.hpp`): at a crossing, without the power, if the way chosen is not
safe, take the safe way that the network prefers. For run 20 alone, without search (`Tools/exit_rule.py`,
`Trainings/A2C/PPO_v2/exit_rule.jsonl`):

| The rule is followed | Games | Against run 20 alone |
|---|---|---|
| always | 3000 | -5.0 (-7.2 to -2.8), p = 0.00002 |
| if the network gives the safe way at least 0.3 times the probability of its choice | 3000 | +2.0 (+0.3 to +3.7), p = 0.03 |
| the same, new games | 15000 | **+1.2 (+0.4 to +1.9), p = 0.003** (70.3% against 69.2%) |
| the same, and a safe way must go on to a 2nd, 3rd or 4th crossing | 5000 | +1.5, +1.1, +0.9 (+0.7 without) |

![The exit rule](Media/v2_exits.png)

Imposed, the rule costs 5 points; as advice when the network hesitates, it brings about one point at almost
no cost (1.4 moves changed per game).

In the real-time player (`Tools/search_exits_kaggle_cpu.ipynb`; the rule on the moves played without a search,
in the rollouts, and as one more reason to search), the decision was fixed in advance: kept if p < 0.05. On 4160
new games (`search_exits_111001.jsonl`, `search_exits_121001.jsonl`), it won 75.2% of the games with the rule and
74.7% without: +0.5 point (-0.9 to +2.0), p = 0.52. The rule is not kept there; a gain of about one point is not
excluded. A likely reason, not tested: the search already follows Pacman into the corridor and meets the ghost.

**Keeping a power cookie for later?** In the same 4800 games, 85% of the captures come after the four power cookies
have been eaten; the last one is eaten at move 85 (median), and the games last about 276 moves. But the end of the
game is also its longest part, and at the same move number the games with a power cookie left do not have fewer
captures. A rule that refuses the last 1, 2 or 4 power cookies while no ghost is within 4 to 10 moves was tried on
run 20 alone (six versions, 3000 games each): -2.3 to +0.1 points, no gain. Its code was not kept.

Run 21 (`Tools/train_power_kaggle.ipynb`) repeats run 6 from the beginning (100M steps, 16 hours on a Kaggle T4)
with one change: eating a power cookie pays 0 instead of 1.3. On the same 3000 games (`--seed 13001`), alone
(`Tools/power_habit.py`, `Trainings/A2C/PPO_v2/power_habit.npz`):

| | Run 6 | Run 21 | Run 20 |
|---|---|---|---|
| Reward of a power cookie | 1.3 | 0 | 1.3 |
| Games won | 64.1% | 63.4% (62.2% to 62.8% at 97M to 99M) | 69.4% |
| Last power cookie eaten at move (median) | 89 | 107 | 84 |
| A ghost within 6 moves when one is eaten | 51% | 58% | 46% |

![When the power cookies are eaten](Media/v2_power_habit.png)

Pacman eats his last power cookie 18 moves later, but he does not win more: -0.7 point against run 6 (-3.2 to +1.8,
p = 0.59). Its network is `Trainings/A2C/PPO_v2/pacman_a2c_run21.pth`.

Does the real-time search use these power cookies better? It was compared on top of run 20 and on top of run 21, in
which a power cookie then also pays 0 in the search (`Tools/search_run21_kaggle_cpu.ipynb`, 4160 new games,
`search_run21_131001.jsonl`, `search_run21_141001.jsonl`):

| | Run 20 | Run 21 | Run 21 against run 20 |
|---|---|---|---|
| Network alone | 68.9% | 63.1% | -5.8 (-7.9 to -3.8) |
| With the real-time search | **74.8%** | 69.4% | **-5.4 (-7.4 to -3.5), p < 0.000001** |

The search adds about as much to both (+5.9 and +6.3 points): run 20 stays.

#### The last attempts, together

![The last attempts at a stronger Pacman](Media/v2_attempts.png)

The exit rule helps the network alone, by about one point. Nothing helped the real-time player measurably: the final
player of `v2` is run 20 with its search of 25 simulations (`python pacman_play.py -g v2 --realtime`), 75.2% of
14040 games.

#### What game v2 taught

The work on `v2` went through several wrong turns; the methods that got it out of them are worth
more than the numbers. The course (chapter 16, "Game v2: an RL project from start to finish")
tells the story in detail.

1. **Evaluate on many games, and on games that were not used to decide.** With 1000 games the
   standard error of a win rate is 1.6 points (2.2 for a difference); with 3000, 0.9 (1.3). Run 1
   was chosen over run 2 on 1000 games where it won 56.3%; on 3000 new games it won 50.1%. Most
   comparisons then used fresh games, and the best of several agents was confirmed on others.
2. **Compare agents on the same games, game by game.** Only the games where they disagree carry
   information, and the sign test on them is exact: the MCTS's 82% against 68% on 100 games is
   significant (p = 0.034), expert iteration's +1.3 points on 3000 games is not. Pairing is never
   less precise than comparing different games, and much more precise when some games are hard for
   both players; on Pacman the gain is small, since a seed does not fix a game.
3. **The training curve is not the agent.** It shows the games played with sampled actions. Run 2
   rose in training and not in evaluation; run 5 stayed flat in training while its best action kept
   improving (60.0% to 64.5%); at the end of run 6, a falling entropy alone kept lifting the curve.
   Run 17 went the other way: its training games got worse than its control's (49.5% against
   57.1%) while its evaluation rose by 4 points.
4. **Look at how the agent loses before changing anything.** Counting the losses by stage of the
   game, then by distance to the ghosts, then drawing where the last cookies are, turned "the agent
   is weak" into "the agent leaves the top corners for the end and is caught at their entrances",
   which suggested the late starts.
5. **Watch the agent play, and read the rewards it is given.** Pacman hunting ghosts with his power
   was not a mistake of the agent but what the rewards of `v1` asked for in a game where the ghosts
   come back. Fixing them was worth about 2 points at the same training budget (run 4 against
   run 3 at 50 million steps); run 2's 35 million extra steps had brought nothing.
6. **Prefer changes that do not encode the answer.** The late starts (exploring starts: practise
   the states where the agent's own games are lost) were preferred to a reward for the cookies of
   the top corners, which would have worked on this maze only.
7. **Measure the ceiling before investing.** A slow but strong player (the MCTS) showed that the
   agent, not the game, was the bottleneck, and gave a target (82%). Say what the reference player
   knows: this one knew the ghosts' rules. With the rules estimated by watching the ghosts within
   one game, the same search did no better than the agent alone; with a model learned from 1000
   watched games, its decisions matched those made with the rules, within the search's own noise
   (lesson 15).
8. **Check a search against the agent alone before trusting it.** The first MCTS lost to the agent
   (3 of 20 games against 14): the value of a move did not include its own reward, so walking into a
   ghost looked best.
9. **Recognise a plateau.** When several independent routes (more training, a teacher, a longer
   schedule) stop at the same level, look at the agent's design rather than at more training. What
   first moved the agent alone clearly was the search's choices, kept as a second target inside the
   PPO training rather than replacing it (run 17: +4 points against the same training without it).
10. **Check a faster version against the slow one.** The waves made the search twice as fast, and
    were not compared with one simulation at a time on enough games before being used; when a
    control with the same code disagreed with an earlier result, it was the code that had changed,
    not the conclusion that had to be trusted. Decide on the complete set of games: a difference
    that looked clear on 50 games shrank on the next 20.
11. **Fix a stopping rule before the experiment, and check its reasoning.** Before measuring the
    fair search, it was agreed that near 70% (the agent's level) a learned world model would not be
    worth building, on the argument that the estimated model, knowing the form of the ghosts'
    behaviour, was an optimistic bound. The argument was wrong: the form was not the ghosts' own,
    which a measurement of the model (rather than of the search) showed.
12. **A final checkpoint is a sample.** Within one run, the last checkpoints differed by up to 5
    points, more than the difference between two settings being measured: evaluate several
    checkpoints near the end of a run, and repeat a run before crediting its setting. Continuing a
    run at a small learning rate tells whether it had stopped too early.
13. **Compare behaviours, not only scores.** Maps of what the agents do (the last cookies, where
    they are caught), compared with a split-half reference, showed that all the agents learnt the
    same strategy.
14. **Check that a new input is used before concluding about it.** The distance planes changed
    nothing in the score; replacing them with wrong ones made the agent lose every game. So the
    network read the information (it did not ignore it), and the information was not what was
    missing, a stronger conclusion than "no gain".
15. **Judge a model by its planner's decisions, against the planner's own noise.** The one-step
    likelihood cannot say whether a model's errors matter, and won games need hundreds of games. On
    990 positions, the search with the learned ghost model chose the exact search's move about as
    often as a second exact search did (within 2 points). (A first write-up explained a 5.5-point gap in won games by the
    model's errors; that gap was not significant, p = 0.14, and should not have been explained.)

## Some explanations about the software

### The files

`pacman_maps.py` is where to find the class ```PacmanMap``` use to create boards from
array of '0' and '1's.

Boards are defined as an array of '0' and '1'.

Below is and example.
```bash
pacman_map3 = PacmanMap([[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],
                         [1,0,0,0,0,0,0,1,0,0,0,0,0,0,1],
                         [1,0,1,0,1,1,0,1,0,1,1,0,1,0,1],
                         [1,0,1,0,0,0,0,0,0,0,0,0,1,0,1],
                         [1,0,1,1,0,1,1,1,1,1,0,1,1,0,1],
                         [1,0,0,0,0,0,0,0,0,0,0,0,0,0,1],
                         [1,1,1,0,1,1,0,1,0,1,1,0,1,1,1],
                         [1,0,0,0,1,0,0,0,0,0,1,0,0,0,1],
                         [1,0,1,0,1,0,1,1,1,0,1,0,1,0,1],
                         [1,0,0,0,0,0,1,1,1,0,0,0,0,0,1],
                         [1,1,1,1,1,1,1,1,1,1,1,1,1,1,1]])
```
Gives the board:

![board_example](./Media/board.png)

To see a board, use `pacman_show_map.py`. It also prints the size of the maze, its number of free
cells and dead ends, and whether it is left-right symmetric:
```bash
python pacman_show_map.py                     # board of game v2 at the start of a game
python pacman_show_map.py -g v1 --seed 3      # game v1; the seed makes the random start reproducible
python pacman_show_map.py --map pacman_map2   # any maze of pacman_maps.py, with the rules of v2
python pacman_show_map.py --empty             # the maze alone, without the pieces
python pacman_show_map.py -o board_v2.png     # save the image instead of opening a window
```

`algorithms.py` contains the algorithms for the agent.
Currently, two algorithms are defined, DQN and A2C.

`ghost_agents.py` contains the class `PacmanGhost` that defines the ghosts and their behaviors.

`memories.py` contains the n-step replay memory used by DQN.

`neural_net.py` is for the definition of the convolutional neural networks used in DQN (`DuelingCNN`)
and A2C (`ActorCriticCNN`), and for the selection of the device (GPU or CPU).

`pacman_agents.py` is where to find the classes for the DQN and A2C agents

`pacman_env.py` is dedicated for the definition of the Pacman environment.  
`pacman_display.py` draws a game in a window: the maze is drawn once and kept, and only what moves is drawn again.

`pacman_conf.py` just contain a dataclass used for the configuration of the game.

`pacman_search.py` contains the look-ahead search used by `pacman_play.py --search`.

`pacman_mcts.py` contains the Monte Carlo tree search used by `pacman_play.py --mcts`.

`pacman_batch.py` plays many games at once and evaluates their positions together ("Making the
search faster"); `Tools/batch_speed.py` (and `Tools/batch_speed_kaggle.ipynb`) measures its speed.

`cpp/` is the C++ engine ported from the Python code (the game, the ghost models, the network
through LibTorch, the search and many games at once), checked bit for bit against it
(`tests/test_cpp.py`); `cpp/play.py` plays games with it, `Tools/cpp_speed.py` (and
`Tools/cpp_speed_kaggle.ipynb`) measures its speed, and `CourseCpp/pacman_cpp.pdf` is the course
that follows the port.

`ghost_model.py` contains a model of the ghosts learnt from watched games, for a fair search
(`pacman_play.py --mcts 100 --mcts-ghosts learned --mcts-model Trainings/ghost_model_v2.npz`); it is
fitted by `Tools/ghost_model_train.py`; `Tools/planner_agreement.py` compares the search's decisions
with a model and with the true rules.

`Tools/average_checkpoints.py` averages the weights of several checkpoints of a run ("Averaging the
last checkpoints").

`Tools/ceiling.py` replays positions shortly before the agent's losses with players of increasing
strength ("Were the agent's losses already lost?").

`Tools/course_figures.py` makes the figures of game v2 used here and in the course (danger map,
distance planes, ghost model, planner agreement, plateau).

`tests/test_pacman.py` holds quick checks (under a minute): the saved agents load and play, a game
depends only on its seed, a network trained with the distance planes is recognised, the learned
ghost model and the MCTS work, a few PPO updates run with the KL-adaptive learning rate and the
search's targets, and many games played at once are the games played one at a time. Run them with `python3 -m pytest tests -q`.

`pacman_expert.py` trains the A2C agent with the look-ahead search or the MCTS as teacher (expert
iteration).

And we already talked about `pacman_play.py` and `pacman_training.py`.

### The code

#### Agents (`pacman_agents.py`)

`PacmanAgent` is the parent of all derived agents, `DQN_PacmanAgent` and `A2C_PacmanAgent`.
It builds the states (stacks of the last `n_frames` images of each environment, see
`stacked_observation()`), chooses the start positions of new games (`reset_env()`), and
provides `reset_episode()` and `observe()` to play games (see `pacman_play.py`).

The function `run_episodes()` is used for the training. Both agents step all the environments
in lockstep: the network chooses the actions for all the environments in a single batched forward
pass, every environment performs one move, and finished games are restarted immediately.
- `DQN_PacmanAgent` stores each transition in the replay memory and updates the network after each move.
- `A2C_PacmanAgent` collects `n_steps` moves in every environment, computes the advantages, then updates the network.

#### Algorithms (`algorithms.py`)

##### About the A2C / PPO implementation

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

##### About the DQN implementation

`DQN.learn()` uses Double DQN n-step targets
```math
y = \sum_{k=0}^{m-1}\gamma^k r_{t+k} + \gamma^m (1-d)\, Q_{target}\big(s_{t+m}, \arg\max_a Q(s_{t+m}, a)\big)
```
with the Huber loss, and updates the target network with $`\theta' \leftarrow \tau\theta + (1-\tau)\theta'`$.

## TODO
<ul>
<li> The search as teacher inside PPO, further (run 17 gained 4 points with one set of 20,404
positions of run 6's games and a coefficient of 1; a second round on run 17's games gained
nothing, run 19): a stronger teacher (400 simulations, whose corrections a second search repeats
more often), a smaller coefficient, and a repeated run. A stronger teacher (400 simulations,
eight times more positions, run 20) carried over better but did not win clearly more (70.3%
against 69.1%). The fair search on top of the taught network was not measurably stronger than on
run 6 (75.0% against 73.5% of 2000 games, p = 0.29), and the taught network alone is still 4.7
points below it. A next round labelled by the search on run 20 was only tried on the CPU, without
playing: it promises little ("A fourth round?"). Untried: a closed-loop
search, or the search itself at play time. 400 simulations instead of 100 did not make the fair search
measurably stronger (+1.0 point on 1300 games, at most about 4): the limit is in the search itself
(ghost model, open-loop tree or short rollouts), not in its budget; nor did rollouts of 20 moves.
The ghosts' real rules in the search added 3.8 points (p = 0.026): the limit is the learnt ghost
model. Its error is mostly at crossings where a chasing ghost has two equally short moves; the
routes learnt from watched games remove three quarters of it (`ghost_model_v3.npz`). The fair
search with them won 78.6% of 2000 games (+3.5 points, p = 0.007). A search of 25 simulations keeps
about nine tenths of the gain (76.7% on 1300 games) at 0.25 s per search on one CPU core, 10
simulations two thirds (74.6%) at 0.11 s. In waves (one network call for the simulations of a wave)
on 2 cores, 25 simulations take 77 ms, but in one wave the search gains nothing (68.0%): the
most visited move ignores the results; choosing by mean value instead is far worse (6.0%, the
winner's curse). The real-time candidate is the search of 10 simulations one at a time (74.6%,
0.11 s per search on one core). An error in the search's visit count was found and corrected
(`count_once=True`); the corrected search does not win more ("The visits counted once"), so the
earlier results stand. A move not yet tried now gets the mean value of its parent instead of 0
(`untried="parent"`): 74.8% with 10 simulations and 76.2% with 25, against 68.6% for the network alone on
the same games. On 1300 new games: 77.0% with 25, 74.7%
with 50, 68.5% alone. `pacman_play.py --realtime` plays with this search, up to 25 simulations if the computer
can do them between two moves </li>
<li> A KL-adaptive learning rate for PPO (raise it when the KL between successive policies is well
below a target, lower it when well above) instead of the fixed linear decay (see the course,
chapter 9, "Choosing the learning rate"). Implemented (`KL_TARGET` in the training notebooks); with
a target of 0.005 and a ceiling of 1e-3 it did much worse than the linear decay (run 16); a lower
target or a ceiling at 2.5e-4 is untried </li>
</ul>



