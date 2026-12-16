#include "board.hpp"

#include <atomic>

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>
#include <tuple>

namespace pacman {

Board::Board(int rows, int columns, std::vector<int> grid)
    : rows_(rows), columns_(columns),
      max_dist_(std::sqrt(static_cast<double>(rows * rows + columns * columns))),
      grid_(std::move(grid)), ghost_moves_(static_cast<std::size_t>(rows) * columns) {
    if (static_cast<int>(grid_.size()) != rows * columns)
        throw std::invalid_argument("Board: the grid must have rows * columns values");
    compute_distances();
    chase_.assign(dist_.size(), 0);
}

void Board::fill_chase_table() const {
    for (int r1 = 0; r1 < rows_; ++r1)
        for (int c1 = 0; c1 < columns_; ++c1) {
            if (!free(r1, c1)) continue;
            for (int r2 = 0; r2 < rows_; ++r2)
                for (int c2 = 0; c2 < columns_; ++c2)
                    if (value(r2, c2) != 1) chase_step(Cell{r1, c1}, Cell{r2, c2});
        }
}

// Breadth-first search from every free cell (as PacmanEnvironment.maze_distances).
void Board::compute_distances() {
    dist_.assign(static_cast<std::size_t>(rows_) * columns_ * rows_ * columns_, kFar);
    std::vector<Cell> frontier, next;
    for (int r = 0; r < rows_; ++r)
        for (int c = 0; c < columns_; ++c) {
            if (!free(r, c)) continue;
            dist_[index(r, c, r, c)] = 0;
            frontier.assign(1, Cell{r, c});
            std::uint8_t d = 0;
            while (!frontier.empty()) {
                ++d;
                next.clear();
                for (const Cell& x : frontier)
                    for (const Cell& m : kDirections) {
                        const int nr = x.r + m.r, nc = x.c + m.c;
                        if (free(nr, nc) && dist_[index(r, c, nr, nc)] == kFar) {
                            dist_[index(r, c, nr, nc)] = d;
                            next.push_back(Cell{nr, nc});
                        }
                    }
                frontier.swap(next);
            }
        }
}

// A port of the A* of PacmanGhost._find_path_to, step for step:
//  - the open list is a min-heap of (f, row, column) (Python compares the tuples in this order);
//  - a cell taken from the heap is marked visited, even if it was taken before, and its
//    neighbours are looked at in the order E, N, W, S;
//  - a free neighbour that is not visited is the destination (then the search stops), or
//    gets g + 1 and h = the straight-line distance to the destination, and is pushed if it had
//    no f yet or if the new f is smaller;
//  - the path is traced back from the destination through the parents.
// The floating-point operations are those of the Python code: h = sqrt(dr^2 + dc^2) of integers
// (exact squares, a correctly rounded square root), f = g + h.
std::vector<Cell> Board::astar_path(Cell from, Cell to) const {
    std::vector<Cell> path;
    if (inside(to.r, to.c) && value(to.r, to.c) == 1) return path;   // (is_blocked: walls only)
    if (from == to) return path;

    const std::size_t n = static_cast<std::size_t>(rows_) * columns_;
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<char> closed(n, 0);
    std::vector<double> f(n, inf), g(n, inf);
    std::vector<int> parent(n, -1);
    auto at = [this](int r, int c) { return static_cast<std::size_t>(r) * columns_ + c; };

    using Entry = std::tuple<double, int, int>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> open;
    f[at(from.r, from.c)] = 0.;
    g[at(from.r, from.c)] = 0.;
    parent[at(from.r, from.c)] = static_cast<int>(at(from.r, from.c));
    open.emplace(0., from.r, from.c);

    bool found = false;
    while (!open.empty()) {
        const auto [fx, r, c] = open.top();
        open.pop();
        closed[at(r, c)] = 1;
        for (const Cell& m : kDirections) {
            const int nr = r + m.r, nc = c + m.c;
            if (!free(nr, nc) || closed[at(nr, nc)]) continue;
            if (nr == to.r && nc == to.c) {
                parent[at(nr, nc)] = static_cast<int>(at(r, c));
                found = true;
                break;
            }
            const double g_new = g[at(r, c)] + 1.0;
            const double dr = nr - to.r, dc = nc - to.c;
            const double h_new = std::sqrt(dr * dr + dc * dc);
            const double f_new = g_new + h_new;
            if (f[at(nr, nc)] == inf || f_new < f[at(nr, nc)]) {
                open.emplace(f_new, nr, nc);
                f[at(nr, nc)] = f_new;
                g[at(nr, nc)] = g_new;
                parent[at(nr, nc)] = static_cast<int>(at(r, c));
            }
        }
        if (found) {
            int k = static_cast<int>(at(to.r, to.c));
            while (parent[k] != k) {
                path.push_back(Cell{k / columns_, k % columns_});
                k = parent[k];
            }
            path.push_back(from);
            std::reverse(path.begin(), path.end());
            break;
        }
    }
    return path;
}

Cell Board::chase_step(Cell from, Cell to) const {
    // (atomic: games in several threads may fill the same entry; they write the same value)
    std::atomic_ref<std::uint8_t> entry(chase_[index(from.r, from.c, to.r, to.c)]);
    std::uint8_t code = entry.load(std::memory_order_relaxed);
    if (code == 0) {
        const std::vector<Cell> path = astar_path(from, to);
        code = 5;
        if (path.size() > 1)
            for (int k = 0; k < 4; ++k)
                if (path[1].r - from.r == kDirections[k].r && path[1].c - from.c == kDirections[k].c)
                    code = static_cast<std::uint8_t>(1 + k);
        entry.store(code, std::memory_order_relaxed);
    }
    if (code == 5) return from;
    const Cell& m = kDirections[code - 1];
    return Cell{from.r + m.r, from.c + m.c};
}

}  // namespace pacman
