# A C++ Engine for Pacman — the course

[`pacman_cpp.pdf`](pacman_cpp.pdf) follows the port of the Pacman game of this repository, and of
the tree search that plays it, from Python to C++ (the engine is in [`../cpp`](../cpp)). It is
written as the port is made: each chapter describes one part of the engine once it works and has
been checked bit for bit against the Python code. Its companion is the course
[Reinforcement Learning with Pacman](../Course), which explains what the game, the agent and the
search do.

| Chapter | Content |
|---|---|
| 1. Why a C++ engine | Where the search's time goes, Amdahl's law, the plan, checking bit for bit |
| 2. A C++ module for Python | The layout, building with `torch.utils.cpp_extension`, pybind11, the tests |
| 3. The board | Tables of pairs of cells, maze distances, an exact port of the ghosts' A* search |
| 4. Random numbers, bit for bit | numpy's legacy Mersenne Twister, its doubles, bounded integers, binomial and multinomial draws |
| 5. The rules of the game | A game as a value, one move, the ghosts' moves, the planes given to the network, the bridge from Python |
| 6. The ghosts' model | The learnt model, a Python reference that depended on the processor, the draw |
| 7. The network with LibTorch | The actor-critic network, its mirror symmetry (with proof), the forward pass in C++, bit-exact agreement and speed |
| 8. The search, many games at once | C++20 coroutines for a search that stops at each evaluation, the same random streams, numpy's float32 roundings (`PyFloat`), the tree in a vector, the driver of many games, the checks and the speed |

Build: `latexmk -pdf pacman_cpp.tex`. The figures are made by `figures/make_figures.py`
(from the repository's root).
