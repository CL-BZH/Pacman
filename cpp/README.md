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
  `binomial`, `multinomial`, `get_state`, `set_state`).

Checks: `python3 -m pytest tests/test_cpp.py -q` (skipped if the module cannot be built).
