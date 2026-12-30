# The C++ engine

A port of the Pacman game (games v1 and v2) and of its Monte Carlo tree search from Python to C++, checked
bit for bit against the Python code; explained step by step in the course
[`../CourseCpp/pacman_cpp.pdf`](../CourseCpp/pacman_cpp.pdf).

Built as a Python module with `torch.utils.cpp_extension` (a C++20 compiler and `pip install ninja`
are needed; the first build takes about half a minute):

    from cpp.build import load
    pacman_cpp = load()

The parts:
* `src/board.hpp`, `board.cpp`: the board, the maze distances and the ghosts' A* search
  (`Board.dist`, `Board.astar_path`, `Board.chase_step`);
* `src/random.hpp`: numpy's legacy random generator (`Random`: `seed`, `random`, `randint`,
  `binomial`, `multinomial`, `get_state`, `set_state`);
* `src/game.hpp`, `game.cpp`: the rules of the game (`Game.step`, `Game.copy`), the planes given
  to the network (`Game.feature_image`); `bridge.py` copies a Python game into the engine
  (`bridge.game_from_env`) and writes a Python game's state in the engine's form
  (`bridge.env_state`);
* `src/ghost_model.hpp`, `ghost_model.cpp`: the learnt ghost model (`GhostModel`, made by
  `bridge.make_ghost_model`; `Game.set_ghost_model` makes the ghosts of a game move by it);
* `src/net.hpp`, `net.cpp`: the actor-critic network with LibTorch (`Network(state_dict, device)`,
  `forward`), PyTorch's outputs bit for bit for the same batch;
* `src/sparse_net.hpp`, `sparse_net.cpp`: the same network without LibTorch, for the CPU
  (`Network(state_dict, "cpu", sparse=True)`): it skips the zeros (90% of the numbers) and the cells
  that did not change since the last board; the same outputs up to rounding, about twice as fast
  for one position at a time;
* `src/steps.hpp`: `Steps<T>`, a C++20 coroutine that stops at each request for the network (the
  Python generators of `pacman_mcts.py` and `pacman_play.py`);
* `src/pyfloat.hpp`: `PyFloat`, a number with numpy's type (Python float or float32), so that the
  search rounds as the Python code does;
* `src/mcts.hpp`, `mcts.cpp`: the search (`Search.search`, `select_action`; `search(...)` from
  Python), the statistics of `MCTS.search` bit for bit;
* `src/play.hpp`, `play.cpp`: whole games, many at once, their positions evaluated together
  (`play_games`); `play.py` starts the games in Python as `pacman_batch.py` does and hands them to
  the engine:

      from cpp.play import CppPlayer
      player = CppPlayer(agent, ghost_model="learned", ghost_model_file="Trainings/ghost_model_v2.npz",
                         lanes=64, chunk=None, device="cuda")
      records = player.play([range(0, 10), range(10, 20)], base_seed=16001)

  With the same `chunk` as `pacman_batch.Evaluator`, the games are those of the Python code, bit
  for bit. `threads=T` shares the games between T CPU threads (the same games). `Tools/mcts_eval.py
  --engine cpp [--threads 4]` plays the evaluations with it. With `label=True` the agent plays its
  own moves and the search only labels the positions (`Tools/teacher_data.py collect --engine cpp`,
  the targets of the search as teacher; the same positions and targets as the Python code); with
  `max_seconds` the games stop cleanly at a deadline, keeping what they did.

* `live.py`: the search at play time (`pacman_play.py --realtime`): it measures the time per
  simulation on the computer and chooses the number of simulations that fits between two moves.

* `escape_solve.cpp` (a program of its own), `escape.py`: the escape table, the exact probability of escaping from
  every position, by dynamic programming (`python3 -m cpp.escape`); `src/escape.hpp`, `escape.cpp`: its use by the
  engine (`EscapeTable`, `EscapeRule`), and `escape.EscapePlayer` by `pacman_play.py --escape`.

Not ported: the estimated ghost model of the search (`--mcts-ghosts estimated`) and the DQN agent's
RGB images.

Checks: `python3 -m pytest tests/test_cpp.py -q` (skipped if the module cannot be built). Speed:
`python3 Tools/cpp_speed.py` (`Tools/cpp_speed_kaggle.ipynb` on a Kaggle GPU).
