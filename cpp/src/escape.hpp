// The escape table: for each position of Pacman and of the three ghosts, the best probability that Pacman is
// not caught, if he only tries to escape (Tools/escape.py computes it by dynamic programming, with the ghosts'
// moves given by the model learnt from watched games). The cookies and the power are not in the table.
#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "game.hpp"
#include "ghost_model.hpp"

namespace pacman {

class EscapeTable {
public:
    // file: 16-bit values, 65535 * V[Pacman][ghost 1][ghost 2][ghost 0]; Pacman: the index of his cell in 'cells';
    // a ghost: the index of its cell, or cells.size() if it is in the house. The file is mapped, not read.
    EscapeTable(const std::string& file, std::vector<Cell> cells, std::shared_ptr<const GhostModel> model);
    ~EscapeTable();
    EscapeTable(const EscapeTable&) = delete;
    EscapeTable& operator=(const EscapeTable&) = delete;

    double value(int pacman, int g0, int g1, int g2) const {
        const std::size_t s = cells_.size() + 1;
        return (1. / 65535.) * v_[((static_cast<std::size_t>(pacman) * s + g1) * s + g2) * s + g0];
    }

    // For each action, the probability of escaping after it: the first move of each ghost with its real
    // direction, then the table. 1 for a move that leaves Pacman with his power.
    std::array<float, kActions> escape(const Game& game) const;

private:
    using Moves = std::vector<std::pair<int, double>>;     // (index of the next cell, probability)
    Moves ghost_moves(const Game& game, int id, const Situation& sit) const;
    int index(Cell x) const { return index_[x.r * columns_ + x.c]; }
    std::vector<Cell> cells_;
    std::vector<int> index_;
    int columns_ = 0;
    std::shared_ptr<const GhostModel> model_;
    const std::uint16_t* v_ = nullptr;
    std::size_t bytes_ = 0;
};

// How Pacman uses the table. Two ways:
//  - tolerance > 0, a veto: only the moves whose probability of escaping is within 'tolerance' of the best one
//    are allowed; among them, he plays the one that his network prefers.
//  - tolerance = 0, prices: he plays the move of highest
//        log(probability of escaping) - walk * (length of the walk that eats the cookies left)
//            + network * log(probability that his network gives to the move).
//    walk: the risk that he accepts to shorten this walk by one move; network: the same for the network's opinion.
struct EscapeRule {
    std::shared_ptr<const EscapeTable> table;   // (none: no rule)
    double tolerance = 0.;
    double walk = 0.001;
    double network = 0.002;
};

// The way from 'from' to the nearest cookie, plus the minimum spanning tree of the cookies (0: no cookie left;
// a cookie at 'from' is eaten).
double walk_left(const Game& game, Cell from);

int escape_rule(const Game& game, int action, const float* probs, const EscapeRule& rule);

}  // namespace pacman
