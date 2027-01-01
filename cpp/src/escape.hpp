// The escape table: for each position of Pacman and of the three ghosts, the best probability that Pacman is
// not caught, if he only tries to escape (Tools/escape.py computes it by dynamic programming, with the ghosts'
// moves given by the model learnt from watched games). The cookies and the power are not in the table.
#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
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
    // direction, then the table.
    // Pacman's power: 1 while it lasts more than 'power_moves' moves (at least 1). In its last 'power_moves' moves,
    // the end of the power is computed exactly, by the same dynamic programming over the cells that Pacman and the
    // ghosts can reach before it, with the ghosts' moves of the model while he has power (escape_power). A ghost
    // eaten goes to the house.
    std::array<float, kActions> escape(const Game& game, int power_moves = 1) const;

    // A search of 'steps' moves (escape_plan.cpp), without power. At the end of a route, the value is
    // (probability of escaping, by the table) * exp(-price * (walk that is left)); before, it is the mean over the
    // ghosts' moves, all of them, and the best of Pacman's. Returns the value of each action.
    // save > 0: a power cookie is kept for later as long as other cookies are left: it is not in the walk, and eating it
    // multiplies the value by exp(-save).
    std::array<double, kActions> plan(const Game& game, int steps, double price, double save = 0.) const;

private:
    struct Law {                                           // the moves of a ghost: places and probabilities
        int n = 0;
        std::array<int, 6> to;
        std::array<float, 6> w;
    };
    void make_laws(const Board& board, double exit_prob) const;
    mutable std::vector<Law> laws_;
    mutable std::once_flag laws_made_;
    using Moves = std::vector<std::pair<int, double>>;     // (index of the next cell, probability)
    Moves ghost_moves(const Game& game, int id, const Situation& sit) const;
    std::array<float, kActions> escape_power(const Game& game) const;
    // The moves of ghost 'id' from 'place' averaged over the directions it can come from, Pacman on p.
    Moves mean_moves(const Board& board, int id, int place, int p, bool power_before, bool power_after) const;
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
//        log(probability of escaping) + hunting
//            + hurry * (network * log(probability that his network gives to the move)
//                       - walk * (length of the walk that eats the cookies left)).
//    walk: the risk that he accepts to shorten this walk by one move; network: the same for the network's opinion
//    (it must be positive).
struct EscapeRule {
    std::shared_ptr<const EscapeTable> table;   // (none: no rule)
    double tolerance = 0.;
    double walk = 0.001;
    double network = 0.002;
    int power_moves = 4;                        // (EscapeTable.escape)
    // patience > 0: hurry = moves played / patience, between 0.25 and 4: Pacman accepts little risk at first, and
    // more and more as the limit of 800 moves comes nearer. (0: hurry = 1)
    double patience = 500.;
    // hunting: while his power lasts more than power_moves moves, 'hunt' for each ghost that the move brings
    // nearer, among those that he can reach before the end of his power.
    double hunt = 0.003;
    // plan > 1: without power, a search of 'plan' moves replaces the look at the next move only (EscapeTable.plan);
    // the network's opinion and the price of a step are the same.
    int plan = 1;
    // save > 0: the price of a power cookie, the risk that it must spare to be worth eating, as long as other cookies
    // are left (they alone make the walk then).
    double save = 0.;
};

// The same rule as a term for each action, to add to the network's logits: the score above without the network's
// term, divided by hurry * network, and shifted so that the largest is 0. The move of highest score is the most
// likely one of softmax(logits + guide), and a network can be trained with this policy
// (A2C_PacmanAgent.run_episodes, guide).
std::array<double, kActions> escape_guide(const Game& game, const EscapeRule& rule);

// The way from 'from' to the nearest cookie, plus the minimum spanning tree of the cookies (0: no cookie left;
// a cookie at 'from' is eaten).
double walk_left(const Game& game, Cell from);
std::vector<Cell> cookies_of(const Game& game, bool keep_power = false);           // (the power cookies too)
int nearest(const Board& b, Cell from, const std::vector<Cell>& c);   // the way to the nearest of the cells c
double tree(const Board& b, std::vector<Cell> c);         // the length of their minimum spanning tree

int escape_rule(const Game& game, int action, const float* probs, const EscapeRule& rule);

}  // namespace pacman
