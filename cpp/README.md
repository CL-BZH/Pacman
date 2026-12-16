# The C++ engine

A port of the Pacman game (game v2) and of its Monte Carlo tree search from Python to C++, checked
bit for bit against the Python code; explained step by step in the course
[`../CourseCpp/pacman_cpp.pdf`](../CourseCpp/pacman_cpp.pdf).

Built as a Python module with `torch.utils.cpp_extension` (a C++20 compiler and `pip install ninja`
are needed; the first build takes about half a minute):

    from cpp.build import load
    pacman_cpp = load()

Done so far:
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
  `forward`), PyTorch's outputs bit for bit for the same batch.

Checks: `python3 -m pytest tests/test_cpp.py -q` (skipped if the module cannot be built).
