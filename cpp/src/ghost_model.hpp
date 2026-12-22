// The model of the ghosts learnt from watched games (a port of ghost_model.py): for each ghost,
// the probabilities of its candidate cells from generic features, a mixture of K log-linear
// choices per context. The search's simulations move their ghosts with it (the fair search).
#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

#include "board.hpp"

namespace pacman {

constexpr int kFeatures = 11;   // stay, ahead, back, closer/farther before/after, log distances
                                // before/after, on Pacman before/after (ghost_model.FEATURES)

// What a ghost's move depends on besides the ghost: Pacman's cell and power before his move and
// after it (ghost_model.situation, computed before the step).
struct Situation {
    Cell before, after;
    bool power_before = false, power_after = false;
};

class GhostModel {
public:
    // W: contexts * K * kFeatures weights, A: contexts * K mixture logits (row-major, as the .npz).
    GhostModel(int contexts, int k, std::vector<double> W, std::vector<double> A);

    int contexts() const { return contexts_; }
    int k() const { return k_; }

    // The candidate cells of a ghost at 'pos' (sorted, staying included) and their features
    // (rows of kFeatures floats), as ghost_model.features.
    void features(const Board& board, Cell pos, int heading, const Situation& sit,
                  std::vector<Cell>& cells, std::vector<std::array<float, kFeatures>>& X) const;

    // The probabilities of the rows of X in context ctx (ghost_model.GhostModel.probs).
    std::vector<double> probs(const std::vector<std::array<float, kFeatures>>& X, int ctx) const;

    // The routes of the chasing ghosts (ghost_model.GhostModel.routes): for each ghost id, the mode
    // (0: none, 1: keyed by Pacman's cell before his move, 2: after it) and the pseudo-count beta;
    // rows (ghost, cell r, c, Pacman's cell r, c, next cell r, c, count), as the .npz.
    void set_routes(const std::vector<int>& modes, const std::vector<double>& betas,
                    const std::vector<std::array<std::int64_t, 8>>& rows);

    // The probabilities p of the candidate cells with the ghost's routes
    // (ghost_model.GhostModel.adjust): the same arithmetic in the same order.
    void adjust(const Board& board, int ghost_id, Cell pos, const Situation& sit,
                const std::vector<Cell>& cells, std::vector<double>& p) const;

    static int context(int ghost_id, const Situation& s) {
        return 4 * ghost_id + 2 * static_cast<int>(s.power_before) + static_cast<int>(s.power_after);
    }

private:
    struct Routes {
        int mode = 0;
        double beta = 0.;
        std::unordered_map<std::uint32_t, std::vector<std::pair<Cell, std::int64_t>>> table;
    };
    static std::uint32_t route_key(Cell pos, Cell target) {
        return ((static_cast<std::uint32_t>(pos.r) * 256u + static_cast<std::uint32_t>(pos.c)) * 256u +
                static_cast<std::uint32_t>(target.r)) * 256u + static_cast<std::uint32_t>(target.c);
    }
    int contexts_, k_;
    std::vector<double> W_, A_;
    std::vector<Routes> routes_;   // by ghost id (empty: no routes)
};

}  // namespace pacman
