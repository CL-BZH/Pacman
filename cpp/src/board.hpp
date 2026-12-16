// The board of the game: its cells, the moves between them, the maze distances and the
// ghosts' shortest paths (a port of PacmanMap, PacmanEnvironment.maze_distances and
// PacmanGhost._find_path_to, see ../../ghost_agents.py).
//
// Positions are (row, column) pairs, as in the Python code. The tables indexed by two cells are
// stored in one flat std::vector and read through accessors taking the four coordinates:
// dist(r1, c1, r2, c2) is the element ((r1 * C + c1) * R + r2) * C + c2 of the vector.
#pragma once
#include <array>
#include <cstdint>
#include <vector>

namespace pacman {

struct Cell {
    int r = 0, c = 0;
    bool operator==(const Cell& o) const { return r == o.r && c == o.c; }
    bool operator!=(const Cell& o) const { return !(*this == o); }
};

// The four directions, in the order of PacmanEnvironment.dir (E, N, W, S): the order in which
// A* looks at the neighbours of a cell, which decides between equally short paths.
constexpr std::array<Cell, 4> kDirections{{{0, 1}, {-1, 0}, {0, -1}, {1, 0}}};

class Board {
public:
    // grid: rows * columns values (row-major), 0 = free cell, 1 = wall, 2 = ghost house.
    Board(int rows, int columns, std::vector<int> grid);

    int rows() const { return rows_; }
    int columns() const { return columns_; }
    int value(int r, int c) const { return grid_[r * columns_ + c]; }
    bool inside(int r, int c) const { return r >= 0 && r < rows_ && c >= 0 && c < columns_; }
    bool free(int r, int c) const { return inside(r, c) && value(r, c) == 0; }

    // Maze distance (number of moves between free cells; kFar if one is not a free cell).
    static constexpr std::uint8_t kFar = 255;
    std::uint8_t dist(int r1, int c1, int r2, int c2) const {
        return dist_[index(r1, c1, r2, c2)];
    }

    // The ghosts' shortest path from 'from' to 'to', as PacmanGhost._find_path_to computes it
    // (A* with the straight-line distance as heuristic): the cells from 'from' to 'to'
    // included, or an empty path ('to' is a wall, or 'to' == 'from', or no path).
    std::vector<Cell> astar_path(Cell from, Cell to) const;

    // The first step of that path (its second cell; 'from' itself if the path has fewer than two
    // cells): the move of a chasing ghost. Computed once per pair of cells, then read from a table.
    Cell chase_step(Cell from, Cell to) const;
    // Computes every entry of that table (before several threads read it).
    void fill_chase_table() const;

    // sqrt(rows^2 + columns^2) (PacmanMap.max_dist).
    double max_dist() const { return max_dist_; }

    // The ghost house: its cells (ghost i waits in house[i % size]) and its door.
    void set_house(std::vector<Cell> house, Cell door) { house_ = std::move(house); door_ = door; }
    const std::vector<Cell>& house() const { return house_; }
    Cell door() const { return door_; }

    // The cells a ghost can reach in one move from a free cell (staying included), in the order
    // of the Python code (a Python set, whose order the C++ code cannot compute: it is given by
    // the bridge, cpp/bridge.py).
    void set_ghost_moves(Cell x, std::vector<Cell> cells) { ghost_moves_[x.r * columns_ + x.c] = std::move(cells); }
    const std::vector<Cell>& ghost_moves(Cell x) const { return ghost_moves_[x.r * columns_ + x.c]; }

private:
    std::size_t index(int r1, int c1, int r2, int c2) const {
        return ((static_cast<std::size_t>(r1) * columns_ + c1) * rows_ + r2) * columns_ + c2;
    }
    void compute_distances();

    int rows_, columns_;
    double max_dist_;
    std::vector<int> grid_;
    std::vector<Cell> house_;
    Cell door_;
    std::vector<std::vector<Cell>> ghost_moves_;  // rows * columns
    std::vector<std::uint8_t> dist_;             // rows * columns * rows * columns
    // First steps of the ghosts' paths, filled when first needed: 0 = not computed yet,
    // otherwise 1 + the direction (0 to 3) of the step, or 5 for "stay".
    mutable std::vector<std::uint8_t> chase_;
};

}  // namespace pacman
