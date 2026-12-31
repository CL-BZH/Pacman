// The rules of the game: a port of PacmanEnvironment.step and PacmanGhost.move (pacman_env.py,
// ghost_agents.py), with the same random draws in the same order, and of feature_image, the
// planes given to the network.
//
// A Game is a value: copying it copies the whole state of a game, its random generator
// included (the search copies the real game for each simulation). The board and the
// configuration, which do not change, are shared between the copies.
#pragma once
#include <memory>
#include <vector>

#include "board.hpp"
#include "ghost_model.hpp"
#include "random.hpp"

namespace pacman {

// What a ghost does while Pacman has power (EdibleGhostBehaviors in ghost_agents.py).
enum class Edible { FleeSlow = 1, FleeFast = 2, Freeze = 3, Random = 4, Kamikaze = 5 };

// The rules that do not change during a game (PacmanConf, pacman_conf.py).
struct GameConfig {
    int max_power_credit = 10;
    double eat_cookie_reward = 0.8;
    double eat_power_cookie_reward = 1.3;
    bool cookie_reward_with_power = true;
    bool power_cookie_ghost_bonus = false;
    double eat_ghost_reward = 5;
    double living_cost = -0.15;
    double lose_reward = -35;
    double win_reward = 30;
    double penalty_per_ghost = 0;
    int ghost_respawn_delay = 15;
    int ghost_respawn_min_distance = 6;
    bool ghost_keep_direction = true;
    bool respawn_in_house = true;        // ghost_respawn == "house"
    double ghost_house_exit_prob = 0.1;
    bool pacman_blocks_door = false;
};

// A ghost. Its heading is the direction of its last move (0 to 3 for E, N, W, S, as
// kDirections) or kNone (no move yet, or it stayed).
constexpr int kNone = -1;

struct Ghost {
    int id = 0;
    Cell pos;
    int heading = kNone;
    int age = 0;
    double aggressiveness = 0;
    Edible edible = Edible::FleeFast;
    int eaten_at = 0;
    Cell eaten_pos;
};

// Pacman's moves, in the order of PacmanEnvironment.actions: E, N, W, S and I (stay).
constexpr int kActions = 5;

class Game {
public:
    Game(std::shared_ptr<const Board> board, std::shared_ptr<const GameConfig> config)
        : board_(std::move(board)), config_(std::move(config)) {}

    // The ghosts move by the learnt model instead of their own rules (the search's simulations;
    // GhostModel.attach in ghost_model.py), or by their rules again (nullptr).
    void set_ghost_model(std::shared_ptr<const GhostModel> model) { model_ = std::move(model); }

    const Board& board() const { return *board_; }
    const GameConfig& config() const { return *config_; }

    // One move of Pacman (0 to 4: E, N, W, S, stay) and the ghosts' moves; returns the reward.
    double step(int action);

    // The cell Pacman reaches with 'action' from where he is (he stays if a wall is in the way).
    Cell target(int action) const;

    // The planes of PacmanEnvironment.feature_image, as (planes, rows - 2, columns - 2) in
    // 'out' (the agent's layout, borders removed): walls, cookies, power cookies, Pacman, one
    // plane per ghost (a ghost in the house is shown there), Pacman's power.
    int n_planes() const { return 5 + n_ghosts; }
    void feature_image(float* out) const;

    int n_ghosts_in_game() const { return static_cast<int>(ghosts.size() + house_ghosts.size()); }
    bool has_cookie(Cell x) const { return cookie[x.r * board_->columns() + x.c] != 0; }

    // The state (public: the Python bridge and the tests read and write it)
    int n_ghosts = 0;
    Cell pacman;
    int pacman_heading = kNone;
    std::vector<std::uint8_t> cookie;    // rows * columns: 1 where a (normal) cookie is
    int n_cookies = 0;
    std::vector<Cell> power_cookies;
    int power_credit = 0;
    int n_steps = 0;
    int n_eaten_power_cookies = 0;
    int n_ghosts_eaten = 0;
    bool end = false;
    bool dead = false;
    bool died_on_pacman_move = false;
    double cumulated_reward = 0;
    std::vector<Ghost> ghosts;           // on the board, sorted by id
    std::vector<Ghost> dead_ghosts;      // eaten, waiting to come back at a random cell
    std::vector<Ghost> house_ghosts;     // in the ghost house, sorted by id
    Random rng;

private:
    double update_pacman(int action);
    double eat_cookie();
    double eat_ghosts();
    double check_collision(std::size_t k);   // ghosts[k] against Pacman
    double move_ghost(std::size_t k);
    void ghost_move(Ghost& g);
    void model_move(Ghost& g);
    void respawn_ghosts();
    double release_ghosts();
    Cell house_cell(int id) const;
    static void sort_by_id(std::vector<Ghost>& v);

    std::shared_ptr<const Board> board_;
    std::shared_ptr<const GameConfig> config_;
    std::shared_ptr<const GhostModel> model_;
    Situation sit_;                          // (for the model: Pacman before and after his move)
};

}  // namespace pacman
