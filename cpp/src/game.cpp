#include "game.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace pacman {

namespace {

// The direction (0 to 3, as kDirections) of the move from a to b, or kNone if b == a
// (PacmanEnvironment.heading: the move's displacement looked up in 'headings').
int heading_of(Cell a, Cell b) {
    for (int k = 0; k < 4; ++k)
        if (b.r - a.r == kDirections[k].r && b.c - a.c == kDirections[k].c) return k;
    return kNone;
}

}  // namespace

Cell Game::target(int action) const {
    if (action == 4) return pacman;
    const Cell n{pacman.r + kDirections[action].r, pacman.c + kDirections[action].c};
    return board_->free(n.r, n.c) ? n : pacman;
}

Cell Game::house_cell(int id) const {
    const auto& h = board_->house();
    return h[static_cast<std::size_t>(id) % h.size()];
}

void Game::sort_by_id(std::vector<Ghost>& v) {
    std::stable_sort(v.begin(), v.end(), [](const Ghost& a, const Ghost& b) { return a.id < b.id; });
}

// PacmanEnvironment.step. The loops over the ghosts use an index and erase an eaten ghost from
// the vector at that index, then go on with the next index: as the Python loop over a list from
// which the current element is removed, the ghost that followed the eaten one is skipped.
double Game::step(int action) {
    const GameConfig& cf = *config_;
    if (model_) {                            // ghost_model.situation, before the step
        const Cell after = target(action);
        sit_ = Situation{pacman, after, power_credit > 0,
                         power_credit > 1 || std::find(power_cookies.begin(), power_cookies.end(), after)
                                                  != power_cookies.end()};
    }
    ++n_steps;
    double reward = 0;
    if (cf.ghost_respawn_delay > 0) respawn_ghosts();
    if (!house_ghosts.empty()) {
        reward = release_ghosts();
        if (end) {                           // Pacman was on the door
            cumulated_reward += reward;
            return reward;
        }
    }
    for (std::size_t k = 0; k < ghosts.size(); ++k) {
        ghosts[k].age += 1;
        if (ghosts[k].id == 0) {             // the ghost 0 moves before Pacman
            reward = move_ghost(k);
            if (end) {
                cumulated_reward += reward;
                return reward;
            }
        }
    }
    reward += update_pacman(action);
    if (end) {
        cumulated_reward += reward;
        return reward;
    }
    for (std::size_t k = 0; k < ghosts.size(); ++k) {
        if (ghosts[k].id == 0) continue;
        reward += move_ghost(k);
        if (end) break;
    }
    cumulated_reward += reward;
    return reward;
}

// PacmanEnvironment._move_ghost: the ghost moves, then meets Pacman or not. If it is eaten, it
// leaves 'ghosts' (check_collision erases it).
double Game::move_ghost(std::size_t k) {
    ghost_move(ghosts[k]);
    return check_collision(k);
}

// PacmanEnvironment._check_collision for ghosts[k].
double Game::check_collision(std::size_t k) {
    Ghost& g = ghosts[k];
    if (pacman != g.pos) return 0;
    if (power_credit != 0) {                 // Pacman eats the ghost
        Ghost eaten = g;
        ghosts.erase(ghosts.begin() + static_cast<std::ptrdiff_t>(k));
        ++n_ghosts_eaten;
        eaten.eaten_at = n_steps;
        eaten.eaten_pos = eaten.pos;
        if (config_->respawn_in_house) {
            eaten.pos = house_cell(eaten.id);
            eaten.heading = kNone;
            house_ghosts.push_back(eaten);
            sort_by_id(house_ghosts);
        } else {
            dead_ghosts.push_back(eaten);
        }
        return config_->eat_ghost_reward;
    }
    dead = true;                             // the ghost eats Pacman
    end = true;
    return config_->lose_reward;
}

// PacmanEnvironment._eat_ghost: Pacman has moved; the ghosts on his cell (a copy of the list:
// the loop sees every ghost that was there when Pacman arrived).
double Game::eat_ghosts() {
    double reward = 0;
    std::vector<int> ids;
    for (const Ghost& g : ghosts) ids.push_back(g.id);
    for (int id : ids) {
        std::size_t k = 0;
        while (k < ghosts.size() && ghosts[k].id != id) ++k;
        if (k == ghosts.size()) continue;
        reward += check_collision(k);
        if (dead) break;
    }
    return reward;
}

// PacmanEnvironment._update_pacman_pos.
double Game::update_pacman(int action) {
    const GameConfig& cf = *config_;
    double reward = 0;
    if (power_credit == 0 || n_ghosts_in_game() == 0) reward = cf.living_cost;
    const Cell next = target(action);
    pacman_heading = heading_of(pacman, next);
    if ((power_credit != 0 || n_ghosts_in_game() == 0) && pacman == next)
        reward = cf.living_cost * 5;         // staying with power, or with no ghost left
    pacman = next;
    power_credit = std::max(0, power_credit - 1);
    reward += eat_ghosts();
    died_on_pacman_move = dead;
    if (!dead) reward += eat_cookie();
    return reward;
}

// PacmanEnvironment._eat_cookie.
double Game::eat_cookie() {
    const GameConfig& cf = *config_;
    double reward = 0;
    const std::size_t at = static_cast<std::size_t>(pacman.r) * board_->columns() + pacman.c;
    const auto power = std::find(power_cookies.begin(), power_cookies.end(), pacman);
    if (cookie[at]) {
        cookie[at] = 0;
        --n_cookies;
        if (power_credit == 0 || n_ghosts_in_game() == 0 || cf.cookie_reward_with_power)
            reward = cf.eat_cookie_reward;
    } else if (power != power_cookies.end()) {
        power_cookies.erase(power);
        ++n_eaten_power_cookies;
        if (n_ghosts_in_game() == 0) {
            reward = cf.eat_cookie_reward;
        } else if (!cf.power_cookie_ghost_bonus) {
            reward = cf.eat_power_cookie_reward;
        } else {
            // The power cookie is worth more when Pacman has little power left and a ghost is
            // near (game v1)
            double benefit = 1.0 - static_cast<double>(power_credit) / static_cast<double>(cf.max_power_credit);
            double min_dist = std::numeric_limits<double>::infinity();
            auto look = [&](const std::vector<Ghost>& v) {
                for (const Ghost& g : v) {
                    double d = std::abs(pacman.r - g.pos.r) + std::abs(pacman.c - g.pos.c);
                    if (d < 1.0) d = 1.0;
                    if (d < min_dist) min_dist = d;
                }
            };
            look(ghosts);
            look(house_ghosts);
            benefit *= static_cast<double>(cf.max_power_credit) / min_dist;
            reward = cf.eat_power_cookie_reward * benefit;
        }
        power_credit = cf.max_power_credit;
    }
    if (n_cookies + static_cast<int>(power_cookies.size()) == 0) {
        reward += cf.win_reward + (cf.penalty_per_ghost * n_ghosts_in_game());
        end = true;
    }
    return reward;
}

// The learnt model's move (GhostModel._mover in ghost_model.py): the probabilities of the
// candidate cells, their cumulative sums, and the first cell whose cumulative sum reaches
// U times the total (numpy's searchsorted).
void Game::model_move(Ghost& g) {
    std::vector<Cell> cells;
    std::vector<std::array<float, kFeatures>> X;
    model_->features(*board_, g.pos, g.heading, sit_, cells, X);
    std::vector<double> p = model_->probs(X, GhostModel::context(g.id, sit_));
    model_->adjust(*board_, g.id, g.pos, sit_, cells, p);
    std::vector<double> cum(p.size());
    double total = 0.;
    for (std::size_t k = 0; k < p.size(); ++k) cum[k] = (total += p[k]);
    const double u = rng.next_double() * cum.back();
    std::size_t k = 0;
    while (k < cum.size() && cum[k] < u) ++k;
    const Cell next = cells[std::min(k, cells.size() - 1)];
    g.heading = heading_of(g.pos, next);
    g.pos = next;
}

// PacmanGhost.move (ghost_agents.py): the same draws and the same arithmetic.
void Game::ghost_move(Ghost& g) {
    if (model_) {
        model_move(g);
        return;
    }
    const GameConfig& cf = *config_;
    const std::vector<Cell>& moves = board_->ghost_moves(g.pos);
    const std::size_t n = moves.size();
    auto keeps_heading = [&](std::size_t k) {
        return cf.ghost_keep_direction && g.heading != kNone && heading_of(g.pos, moves[k]) == g.heading;
    };
    auto dist_to_pacman = [&](std::size_t k) {
        const double dr = static_cast<double>(pacman.r - moves[k].r);
        const double dc = static_cast<double>(pacman.c - moves[k].c);
        return std::sqrt(dr * dr + dc * dc);
    };
    // numpy's sum of a few numbers (fewer than 8: one after the other), the probabilities, and
    // the index of the multinomial draw
    auto draw = [&](const std::vector<double>& w) {
        double s = 0.;
        for (double x : w) s += x;
        std::vector<double> p(n);
        for (std::size_t k = 0; k < n; ++k) p[k] = w[k] / s;
        const std::vector<std::int64_t> counts = rng.multinomial(1, p);
        return static_cast<std::size_t>(std::max_element(counts.begin(), counts.end()) - counts.begin());
    };

    const double aggressiveness = (power_credit == 0) ? g.aggressiveness : 0.0;
    Cell next;
    if (rng.binomial(1, aggressiveness)) {   // chase Pacman
        if (g.id == 0 || g.id == 1) {
            next = board_->chase_step(g.pos, pacman);
        } else {
            std::vector<double> w(n, board_->max_dist());
            for (std::size_t k = 0; k < n; ++k) {
                if (moves[k] == g.pos) {
                    w[k] = 0.;
                    continue;
                }
                if (g.heading != kNone && keeps_heading(k)) w[k] *= 1.5;
                double d = dist_to_pacman(k);
                d += 0.0001;
                w[k] /= d * d;
            }
            next = moves[draw(w)];
        }
    } else {
        std::vector<double> w(n, 1.);
        for (std::size_t k = 0; k < n; ++k) {
            if (aggressiveness == 0) {           // Pacman has power
                if (g.edible == Edible::Freeze) {
                    w[k] = (moves[k] == g.pos) ? 1. : 0.;
                } else {
                    double d = dist_to_pacman(k);
                    const bool on_pacman = moves[k] == pacman;
                    if (g.edible == Edible::FleeSlow) {
                        w[k] *= std::sqrt(d);
                    } else if (g.edible == Edible::FleeFast) {
                        w[k] *= d;
                        if (on_pacman) w[k] = 0.;
                    } else if (g.edible == Edible::Kamikaze) {
                        d += 0.0001;
                        w[k] *= 1. / (d * d);
                    } else {                     // Random
                        w[k] = on_pacman ? 0. : 1.;
                    }
                }
            } else if (keeps_heading(k)) {
                w[k] *= 1.5;
            }
        }
        next = moves[draw(w)];
    }
    g.heading = heading_of(g.pos, next);
    g.pos = next;
}

// PacmanEnvironment._respawn_ghosts (eaten ghosts that come back at a random cell).
void Game::respawn_ghosts() {
    if (power_credit > 0) return;
    const GameConfig& cf = *config_;
    const std::vector<Ghost> waiting = dead_ghosts;
    for (const Ghost& w : waiting) {
        if (n_steps - w.eaten_at < cf.ghost_respawn_delay) continue;
        auto occupied = [&](Cell x) {
            for (const Ghost& g : ghosts)
                if (g.pos == x) return true;
            return false;
        };
        // the free cells reachable from Pacman, in the order of Python's sorted tuples
        std::vector<Cell> cells, near;
        for (int r = 0; r < board_->rows(); ++r)
            for (int c = 0; c < board_->columns(); ++c) {
                const int d = board_->dist(pacman.r, pacman.c, r, c);
                if (d == Board::kFar || occupied(Cell{r, c})) continue;
                if (d >= cf.ghost_respawn_min_distance) cells.push_back(Cell{r, c});
                if (Cell{r, c} != pacman) near.push_back(Cell{r, c});
            }
        if (cells.empty()) cells = near;     // (a very small board)
        auto it = std::find_if(dead_ghosts.begin(), dead_ghosts.end(),
                               [&](const Ghost& g) { return g.id == w.id; });
        Ghost g = *it;
        dead_ghosts.erase(it);
        g.pos = cells[static_cast<std::size_t>(rng.randint(0, static_cast<std::int64_t>(cells.size())))];
        g.heading = kNone;
        g.age = n_steps - 1;
        ghosts.push_back(g);
        sort_by_id(ghosts);
    }
}

// PacmanEnvironment._release_ghosts: each ghost of the house leaves it with a probability
// (drawn even when the door is taken). It catches Pacman if he is on the door.
double Game::release_ghosts() {
    if (power_credit > 0) return 0;
    const Cell door = board_->door();
    const std::vector<Ghost> waiting = house_ghosts;
    for (const Ghost& w : waiting) {
        if (rng.next_double() >= config_->ghost_house_exit_prob) continue;
        bool taken = config_->pacman_blocks_door && door == pacman;
        for (const Ghost& g : ghosts) taken = taken || g.pos == door;
        if (taken) continue;
        auto it = std::find_if(house_ghosts.begin(), house_ghosts.end(),
                               [&](const Ghost& g) { return g.id == w.id; });
        Ghost g = *it;
        house_ghosts.erase(it);
        g.pos = door;
        g.heading = kNone;
        g.age = n_steps - 1;
        ghosts.push_back(g);
        sort_by_id(ghosts);
        if (door == pacman) {
            std::size_t k = 0;
            while (ghosts[k].id != w.id) ++k;
            return check_collision(k);
        }
    }
    return 0;
}

void Game::feature_image(float* out) const {
    const int rows = board_->rows() - 2, columns = board_->columns() - 2;
    const std::size_t plane = static_cast<std::size_t>(rows) * columns;
    std::fill(out, out + plane * n_planes(), 0.f);
    auto put = [&](int p, Cell x) {
        if (x.r >= 1 && x.r <= rows && x.c >= 1 && x.c <= columns)
            out[p * plane + static_cast<std::size_t>(x.r - 1) * columns + (x.c - 1)] = 1.f;
    };
    for (int r = 1; r <= rows; ++r)
        for (int c = 1; c <= columns; ++c) {
            if (board_->value(r, c) != 0) put(0, Cell{r, c});
            if (has_cookie(Cell{r, c})) put(1, Cell{r, c});
        }
    for (const Cell& x : power_cookies) put(2, x);
    put(3, pacman);
    for (const Ghost& g : ghosts) put(4 + g.id, g.pos);
    for (const Ghost& g : house_ghosts) put(4 + g.id, g.pos);
    const float power = static_cast<float>(static_cast<double>(power_credit) / config_->max_power_credit);
    std::fill(out + plane * (n_planes() - 1), out + plane * n_planes(), power);
}

}  // namespace pacman
