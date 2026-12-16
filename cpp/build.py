'''
Build (or load, if it is up to date) the C++ module pacman_cpp with torch.utils.cpp_extension: the
same compiler options and the same LibTorch as the installed PyTorch. Needs a C++20 compiler and
ninja (pip install ninja). The first build takes about a minute; later imports are immediate.

    from cpp.build import load
    pacman_cpp = load()
'''
import os
from torch.utils.cpp_extension import load as _load

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = ["board.cpp", "game.cpp", "ghost_model.cpp", "net.cpp", "bindings.cpp"]


def load(verbose=False):
    return _load(name="pacman_cpp", sources=[os.path.join(HERE, "src", s) for s in SOURCES],
                 extra_cflags=["-O3", "-std=c++20", "-ffp-contract=off"],
                 build_directory=_build_dir(), verbose=verbose)


def _build_dir():
    d = os.path.join(HERE, "build")
    os.makedirs(d, exist_ok=True)
    return d


if __name__ == "__main__":
    m = load(verbose=True)
    print("built", m.__file__)
