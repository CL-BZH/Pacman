#include "mcts.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>

namespace pacman {

std::vector<float> observation(const Game& game) {
    const Board& b = game.board();
    std::vector<float> img(static_cast<std::size_t>(game.n_planes()) * (b.rows() - 2) * (b.columns() - 2));
    game.feature_image(img.data());
    return img;
}

std::vector<int> Search::moves(const Game& game) {
    std::vector<int> out;
    std::vector<Cell> targets;
    for (int a = 0; a < kActions; ++a) {
        const Cell t = game.target(a);
        if (std::find(targets.begin(), targets.end(), t) == targets.end()) {
            targets.push_back(t);
            out.push_back(a);
        }
    }
    return out;
}

bool Search::ghost_near(const Game& game) const {
    for (const Ghost& g : game.ghosts)
        if (std::abs(game.pacman.r - g.pos.r) + std::abs(game.pacman.c - g.pos.c) <= config_.radius)
            return true;
    return false;
}

int next_crossing(const Board& board, Cell from, Cell first, Cell* crossing, Cell* last) {
    Cell before = from, x = first;
    for (int moves = 1;; ++moves) {
        int ways = 0;
        Cell next = x;
        for (const Cell& d : kDirections) {
            const Cell y{x.r + d.r, x.c + d.c};
            if (!board.free(y.r, y.c)) continue;
            ++ways;
            if (y != before) next = y;
        }
        if (ways != 2 || moves > board.rows() * board.columns()) {
            *crossing = x;
            *last = before;
            return moves;
        }
        before = x;
        x = next;
    }
}

namespace {

// Whether the way from 'from' to 'first' is safe to 'depth' crossings, 'spent' moves being already made.
bool safe_way(const Game& game, Cell from, Cell first, int spent, int depth, int margin) {
    const Board& board = game.board();
    Cell crossing, last;
    spent += next_crossing(board, from, first, &crossing, &last);
    for (const Ghost& g : game.ghosts)
        if (board.dist(g.pos.r, g.pos.c, crossing.r, crossing.c) < spent + margin) return false;
    if (depth <= 1) return true;
    for (const Cell& d : kDirections) {
        const Cell y{crossing.r + d.r, crossing.c + d.c};
        if (board.free(y.r, y.c) && y != last && safe_way(game, crossing, y, spent, depth - 1, margin))
            return true;
    }
    return false;
}

}  // namespace

int exit_rule(const Game& game, int action, const float* probs, const ExitRule& rule) {
    if (rule.where == 0 || game.power_credit > 0 || game.ghosts.empty()) return action;
    const Board& board = game.board();
    const Cell here = game.pacman;
    const Cell chosen = game.target(action);
    if (chosen == here) return action;
    if (rule.where == 1) {
        int ways = 0;
        for (const Cell& d : kDirections) ways += board.free(here.r + d.r, here.c + d.c);
        if (ways < 3) return action;
    }
    Cell crossing, last;
    if (next_crossing(board, here, chosen, &crossing, &last) - 1 < rule.cells) return action;
    if (safe_way(game, here, chosen, 0, rule.depth, rule.margin)) return action;
    int best = action;
    float p = std::max(-1.f, static_cast<float>(rule.ratio) * probs[action] - 1e-9f);
    for (int m = 0; m < kActions; ++m) {
        const Cell t = game.target(m);
        if (t == here || t == chosen || probs[m] <= p) continue;
        if (safe_way(game, here, t, 0, rule.depth, rule.margin)) {
            best = m;
            p = probs[m];
        }
    }
    return best;
}

namespace {

using F = PyFloat;

// A node of the tree: the statistics of the move that leads to it (N, W, P) and its children,
// tree[first] to tree[first + count - 1] (count 0: not expanded), in the order of the moves.
struct Node {
    int N = 0;
    F W = F::py(0.);
    F P = F::py(1.);
    int move = -1;
    int first = -1;
    int count = 0;
};

// The children of tree[idx]: the distinct moves, their priors the agent's probabilities
// normalised over them (sum(probs[m] for m in moves) or 1.: a sum of float32 numbers).
void expand(std::vector<Node>& tree, int idx, const Game& game, const float* probs) {
    const std::vector<int> ms = Search::moves(game);
    F total = F::py(0.);
    for (int m : ms) total = total + F::np32(probs[m]);
    if (total.v == 0.) total = F::py(1.);
    tree[idx].first = static_cast<int>(tree.size());
    tree[idx].count = static_cast<int>(ms.size());
    for (int m : ms) {
        Node n;
        n.move = m;
        n.P = F::np32(probs[m]) / total;
        tree.push_back(n);
    }
}

// A simulation of a wave: its game, its frames, its path from the root and its return.
struct Sim {
    Game game;
    Frames frames;
    std::vector<int> path;
    std::vector<double> rewards;
    F ret = F::py(0.);
    double disc = 1.;
};

int argmax(const float* p, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i)
        if (p[i] > p[best]) best = i;
    return best;
}

}  // namespace

Steps<std::vector<MoveStats>> Search::search(Game real, Frames frames) {
    const SearchConfig c = config_;
    const int n = c.n_simulations;

    // The seeds (np.random.randint(0, 2**31 - 1, size=n), the real generator then restored)
    std::vector<std::uint32_t> seeds(n);
    {
        Random r = real.rng;
        for (auto& s : seeds) s = static_cast<std::uint32_t>(r.randint(0, 2147483647));
    }

    std::vector<Node> tree;
    tree.reserve(1 + static_cast<std::size_t>(kActions) * (n + 1));   // (no reallocation)
    tree.push_back(Node{});
    {
        const Answer& a = co_await Ask{1, frames.state()};
        expand(tree, 0, real, a.probs.data());
    }

    int done = 0;
    while (done < n) {
        // The descents of the wave, with virtual losses
        std::vector<Sim> wave;
        for (int k = done; k < std::min(done + c.batch, n); ++k) {
            Sim s{real, frames, {0}, {}};
            if (!c.clairvoyant) s.game.rng.seed_with(seeds[k]);   // (else the copy keeps the real state)
            s.game.set_ghost_model(model_);
            int node = 0;
            while (!s.game.end && tree[node].count > 0) {
                const double sq = std::sqrt(static_cast<double>(tree[node].N + 1));
                F q0 = F::py(0.);   // the value of a move not yet tried
                if (c.untried_parent) {
                    F w = F::py(0.);
                    int visits = 0;
                    for (int i = tree[node].first; i < tree[node].first + tree[node].count; ++i)
                        if (tree[i].N) {
                            w = w + tree[i].W;
                            visits += tree[i].N;
                        }
                    if (visits) q0 = w / F::py(visits) / F::py(c.value_scale);
                }
                int best = -1;
                F best_score = F::py(-std::numeric_limits<double>::infinity());
                for (int i = tree[node].first; i < tree[node].first + tree[node].count; ++i) {
                    const Node& ch = tree[i];
                    const F q = ch.N ? ch.W / F::py(ch.N) / F::py(c.value_scale) : q0;
                    const F sc = q + F::py(c.c_puct) * ch.P * F::py(sq) / F::py(1 + ch.N);
                    if (sc > best_score) {
                        best = i;
                        best_score = sc;
                    }
                }
                tree[best].N += 1;
                tree[best].W = tree[best].W - F::py(c.virtual_loss);
                if (node == 0 || !c.count_once) tree[node].N += 1;   // (the root's own visit)
                s.rewards.push_back(s.game.step(tree[best].move));
                if (s.game.dead) s.rewards.back() -= c.extra_penalty;
                if (!s.game.end) s.frames.push(observation(s.game));
                node = best;
                s.path.push_back(node);
            }
            wave.push_back(std::move(s));
        }
        done += static_cast<int>(wave.size());

        // The rollouts of the wave, their evaluations together
        std::vector<int> active;
        for (int i = 0; i < static_cast<int>(wave.size()); ++i)
            if (!wave[i].game.end) active.push_back(i);
        for (int h = 0; h <= c.horizon && !active.empty(); ++h) {
            std::vector<float> states;
            for (int i : active) wave[i].frames.append_to(states);
            const Answer& a = co_await Ask{static_cast<int>(active.size()), std::move(states),
                                                false, false, h == c.horizon};
            std::vector<int> still;
            for (std::size_t j = 0; j < active.size(); ++j) {
                Sim& s = wave[active[j]];
                const float* p = a.probs.data() + j * kActions;
                const int leaf = s.path.back();
                if (h == 0 && tree[leaf].count == 0) expand(tree, leaf, s.game, p);
                if (h == c.horizon) {
                    s.ret = s.ret + F::py(s.disc) * F::np32(a.values[j]);
                    continue;
                }
                double r = s.game.step(exit_rule(s.game, argmax(p, kActions), p, c.exits));
                if (s.game.dead) r -= c.extra_penalty;
                s.ret = s.ret + F::py(s.disc) * F::py(r);
                s.disc *= c.gamma;
                if (!s.game.end) {
                    s.frames.push(observation(s.game));
                    still.push_back(active[j]);
                }
            }
            active = std::move(still);
        }

        // The backups (the virtual losses removed)
        for (Sim& s : wave) {
            F g = s.ret;
            for (std::size_t d = s.path.size() - 1; d >= 1; --d) {
                g = F::py(s.rewards[d - 1]) + F::py(c.gamma) * g;
                Node& nd = tree[s.path[d]];
                nd.W = nd.W + (g + F::py(c.virtual_loss));
            }
        }
    }
    ++n_searches;

    std::vector<MoveStats> out;
    for (int i = tree[0].first; i < tree[0].first + tree[0].count; ++i) {
        const Node& ch = tree[i];
        out.push_back({ch.move, ch.N, ch.W / F::py(std::max(1, ch.N)), ch.P});
    }
    co_return out;
}

Steps<int> Search::select_action(Game real, Frames frames, int agent_action,
                                 std::vector<float> probs) {
    if (real.ghosts.empty()) co_return agent_action;
    if (!ghost_near(real) && exit_rule(real, agent_action, probs.data(), config_.trigger) == agent_action)
        co_return agent_action;
    if (moves(real).size() == 1) co_return agent_action;
    const std::vector<MoveStats> stats = co_await search(real, frames);
    // max(stats, key=(visits, Q)): the first of the best; or, with choose_by_value, the move of
    // highest Q among those visited (ties: the most visited, then the first)
    const MoveStats* best = &stats[0];
    if (config_.choose_by_value) {
        best = nullptr;
        for (const MoveStats& s : stats)
            if (s.visits > 0 && (best == nullptr || s.q > best->q ||
                                 (s.q == best->q && s.visits > best->visits)))
                best = &s;
        if (best == nullptr) best = &stats[0];
    } else {
        for (const MoveStats& s : stats)
            if (s.visits > best->visits || (s.visits == best->visits && s.q > best->q)) best = &s;
    }
    if (real.target(best->move) == real.target(agent_action)) co_return agent_action;
    ++n_changed;
    co_return best->move;
}

}  // namespace pacman
