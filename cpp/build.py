'''
Build (or load, if it is up to date) the C++ module pacman_cpp with torch.utils.cpp_extension: the
same compiler options and the same LibTorch as the installed PyTorch. Needs a C++20 compiler and
ninja (pip install ninja). The first build takes about a minute; later imports are immediate.

    from cpp.build import load
    pacman_cpp = load()
'''
import os
import subprocess
from torch.utils.cpp_extension import load as _load

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = ["board.cpp", "game.cpp", "ghost_model.cpp", "escape.cpp", "escape_plan.cpp", "sparse_net.cpp", "net.cpp", "mcts.cpp", "play.cpp",
           "bindings.cpp"]


def load(verbose=False):
    m = _load(name="pacman_cpp", sources=[os.path.join(HERE, "src", s) for s in SOURCES],
              extra_cflags=["-O3", "-std=c++20", "-ffp-contract=off"] + _coroutine_flag(),
              build_directory=_build_dir(), verbose=verbose)
    m.set_multinomial_skips_zero(numpy_multinomial_skips_zero())
    return m


def numpy_multinomial_skips_zero():
    '''
    Whether the installed numpy's legacy multinomial makes no draw for a category of probability
    0 (numpy up to 2.4; numpy 2.5 draws). The engine follows the installed numpy.
    '''
    import numpy as np
    rs = np.random.RandomState(0)
    rs.multinomial(1, [0., 1.])
    return rs.get_state()[2] == 624          # (no draw: the state is still the fresh one)


def _coroutine_flag():
    '''GCC 10 needs -fcoroutines for the coroutines of C++20 (later versions enable them with
    -std=c++20).'''
    try:
        out = subprocess.run([os.environ.get("CXX", "c++"), "--version"], capture_output=True,
                             text=True).stdout
        version = subprocess.run([os.environ.get("CXX", "c++"), "-dumpversion"], capture_output=True,
                                 text=True).stdout.strip()
        if "clang" not in out.lower() and version.split(".")[0] == "10":
            return ["-fcoroutines"]
    except OSError:
        pass
    return []


def _build_dir():
    d = os.path.join(HERE, "build")
    os.makedirs(d, exist_ok=True)
    return d


if __name__ == "__main__":
    m = load(verbose=True)
    print("built", m.__file__)
