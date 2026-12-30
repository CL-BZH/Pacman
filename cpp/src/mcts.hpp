// The Monte Carlo tree search of pacman_mcts.py (MCTS.search_steps, select_action_steps) as
// coroutines (steps.hpp): the search stops at each evaluation it needs, so that a driver can
// evaluate the positions of many searches together.
//
// It makes the same random draws and the same roundings as the Python search: the seeds of
// the simulations are drawn from a copy of the real game's generator (the Python search draws
// them from numpy's global generator, then restores it), each simulation is a copy of the real
// game seeded with its own seed, and the statistics are computed with the types the Python
// code gives them (pyfloat.hpp: the network's outputs are float32, the rewards Python floats).
#pragma once
#include <deque>
#include <memory>
#include <vector>

#include "escape.hpp"
#include "game.hpp"
#include "ghost_model.hpp"
#include "pyfloat.hpp"
#include "steps.hpp"

namespace pacman {

// The exit rule: do not go where a ghost can be at the next crossing before Pacman, if another way
// is safe. A way is safe if the closest ghost needs at least 'margin' moves more than Pacman to
// reach the crossing at its end (distances in the maze). No rule while Pacman has the power.
struct ExitRule {
    int where = 0;       // 0: no rule; 1: at the crossings; 2: at every cell
    int cells = 1;       // only before a corridor of at least this many cells
    int margin = 1;
    int depth = 1;       // the crossings ahead: a way is safe to this depth if Pacman reaches its crossing
                         // first and, from there, another way (not back) is safe to depth - 1
    double ratio = 0.;   // the other way must have at least this times the probability of the move
                         // (the agent's network); 0: always taken, near 1: only if he hesitates
};

// The crossing reached from 'from' by going to 'first' and on, without turning back; the moves to it.
// last: the cell before the crossing.
int next_crossing(const Board& board, Cell from, Cell first, Cell* crossing, Cell* last);

// The move played instead of 'action': the safe way of highest probability, or 'action'.
int exit_rule(const Game& game, int action, const float* probs, const ExitRule& rule);

struct SearchConfig {
    int n_simulations = 100;
    int horizon = 10;           // moves of the agent after a new node, then its value
    int radius = 6;             // search only when a ghost is at most this far (|di| + |dj|)
    int batch = 1;              // simulations per wave
    double c_puct = 1.5;
    double value_scale = 35.;
    double virtual_loss = 10.;
    double gamma = 0.99;        // the agent's discount
    // The move played after a search: the most visited (false, as pacman_mcts.py), or the one of
    // highest mean value among the moves searched (true; C++ only). In a search whose simulations
    // all run in one wave, the visits are chosen before any result is known (by the priors and
    // the virtual losses), so only the values carry what the simulations found.
    bool choose_by_value = false;
    // Each simulation adds one visit to each node of its path (true, the correct count). false
    // (as pacman_mcts.py's default, to reproduce the earlier results): a node below the root
    // also gets a visit each time a simulation goes on to one of its children, so that its N is
    // about twice the simulations through it, and its Q = W / N about half the true one.
    bool count_once = false;
    // The value of a move not yet tried: 0 (false, as pacman_mcts.py's default), or the mean return
    // of the simulations already gone on from the node (true: untried="parent", first-play urgency).
    bool untried_parent = false;
    // Added to the penalty of a capture in the simulations (0: the game's own, lose_reward, as
    // pacman_mcts.py; C++ only). The real game's rewards do not change.
    double extra_penalty = 0.;
    // Every simulation starts with the real game's random state, so that (with the exact ghosts) the
    // simulated ghosts make the moves that the real ones are about to make. Not a player: it measures how
    // much any search of this size could gain at best by knowing the ghosts better (C++ only).
    bool clairvoyant = false;
    ExitRule exits;             // the exit rule on the agent's moves in the rollouts
    ExitRule trigger;           // search also where this rule would change the agent's move
};

// The image the agent sees (agent.observation_of): feature_image, (planes, rows-2, columns-2).
std::vector<float> observation(const Game& game);

// The agent's frame stack (agent.frame_stacks[0]): its last n images, the oldest first.
class Frames {
public:
    Frames() = default;
    Frames(int n, const std::vector<float>& first) : n_(n), images_(n, first) {}
    void push(std::vector<float> image) {
        if (static_cast<int>(images_.size()) == n_) images_.pop_front();
        images_.push_back(std::move(image));
    }
    // The state (the images one after the other: np.concatenate(stack, axis=0)) at the end of 'out'.
    void append_to(std::vector<float>& out) const {
        for (const auto& im : images_) out.insert(out.end(), im.begin(), im.end());
    }
    std::vector<float> state() const {
        std::vector<float> s;
        append_to(s);
        return s;
    }

private:
    int n_ = 0;
    std::deque<std::vector<float>> images_;
};

// A move of the root after a search: (visits, Q, prior), as the dict that search() returns.
struct MoveStats {
    int move = 0;
    int visits = 0;
    PyFloat q;
    PyFloat prior;
};

class Search {
public:
    // model: the simulated ghosts' model (nullptr: the game's own rules, "exact").
    Search(SearchConfig config, std::shared_ptr<const GhostModel> model)
        : config_(config), model_(std::move(model)) {}

    const SearchConfig& config() const { return config_; }

    // The simulations from the real game; the statistics of the root's moves.
    Steps<std::vector<MoveStats>> search(Game real, Frames frames);

    // The move to play: the agent's move far from the ghosts, else the most visited one (the
    // agent's move if it leads to the same cell).
    Steps<int> select_action(Game real, Frames frames, int agent_action, std::vector<float> probs);

    bool ghost_near(const Game& game) const;

    // The moves (indices 0 to 4) that lead to different cells, the first of each cell.
    static std::vector<int> moves(const Game& game);

    long n_searches = 0;
    long n_changed = 0;

private:
    SearchConfig config_;
    std::shared_ptr<const GhostModel> model_;
};

}  // namespace pacman
