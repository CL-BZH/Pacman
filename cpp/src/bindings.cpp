// The Python module pacman_cpp (built by cpp/build.py with torch.utils.cpp_extension).
#include <torch/extension.h>

#include "board.hpp"
#include "random.hpp"

namespace py = pybind11;
using pacman::Board;
using pacman::Cell;
using pacman::Random;

static py::tuple to_py(const Cell& x) { return py::make_tuple(x.r, x.c); }
static Cell to_cell(const py::tuple& t) { return Cell{t[0].cast<int>(), t[1].cast<int>()}; }

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "The Pacman game and its search in C++ (see cpp/README.md)";
    py::class_<Board>(m, "Board")
        .def(py::init<int, int, std::vector<int>>(), py::arg("rows"), py::arg("columns"), py::arg("grid"))
        .def_property_readonly("rows", &Board::rows)
        .def_property_readonly("columns", &Board::columns)
        .def("dist", [](const Board& b, py::tuple a, py::tuple z) {
            const Cell x = to_cell(a), y = to_cell(z);
            return static_cast<int>(b.dist(x.r, x.c, y.r, y.c));
        })
        .def("astar_path", [](const Board& b, py::tuple a, py::tuple z) {
            py::list out;
            for (const Cell& x : b.astar_path(to_cell(a), to_cell(z))) out.append(to_py(x));
            return out;
        })
        .def("chase_step", [](const Board& b, py::tuple a, py::tuple z) {
            return to_py(b.chase_step(to_cell(a), to_cell(z)));
        });
    py::class_<Random>(m, "Random")
        .def(py::init<std::uint32_t>(), py::arg("seed") = 5489u)
        .def("seed", &Random::seed_with)
        .def("get_state", [](const Random& r) { return py::make_tuple(r.key(), r.pos()); })
        .def("set_state", &Random::set_state)
        .def("next_uint32", &Random::next_uint32)
        .def("random", &Random::next_double)
        .def("randint", &Random::randint)
        .def("binomial", &Random::binomial)
        .def("multinomial", &Random::multinomial);
}
