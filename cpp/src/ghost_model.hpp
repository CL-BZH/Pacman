// The model of the ghosts learnt from watched games (a port of ghost_model.py): for each ghost,
// the probabilities of its candidate cells from generic features, a mixture of K log-linear
// choices per context. The search's simulations move their ghosts with it (the fair search).
#pragma once
#include <array>
#include <cmath>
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

    static int context(int ghost_id, const Situation& s) {
        return 4 * ghost_id + 2 * static_cast<int>(s.power_before) + static_cast<int>(s.power_after);
    }

private:
    int contexts_, k_;
    std::vector<double> W_, A_;
};

}  // namespace pacman
