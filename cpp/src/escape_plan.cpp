// The search of several moves with the escape table as the judge of the danger (EscapeTable::plan in escape.hpp).
#include <algorithm>
#include <cmath>
#include <map>

#include "escape.hpp"

namespace pacman {

namespace {
constexpr int kMaxCookies = 64;                           // cookies that a route can eat, in all the routes

Cell go(const Board& b, Cell x, int a) {
    if (a == 4) return x;
    const Cell n{x.r + kDirections[a].r, x.c + kDirections[a].c};
    return b.free(n.r, n.c) ? n : x;
}

// A position of Pacman on a route: his cell and the cookies that he has eaten since the start of the search.
struct Node {
    int cell;
    std::uint64_t eaten;
    bool stop = false;                                    // he has just eaten a power cookie, or the last cookie
    double weight = 1.;                                   // exp(-price * (walk left)), for the last nodes of a route
    std::array<int, kActions> next{-1, -1, -1, -1, -1};   // nodes of the next level (-1: as an earlier action)
};
}  // namespace

// The moves of the ghosts without power, averaged over the directions they can come from, for the steps after the
// first one: law(g, x, place), with x the cell of Pacman when the ghost moves (before his move for ghost 0, after it
// for ghosts 1 and 2). A probability that is missing is that of a ghost that leaves the house onto Pacman.
void EscapeTable::make_laws(const Board& board, double exit_prob) const {
    const int n = static_cast<int>(cells_.size()), door = index(board.door());
    laws_.assign(static_cast<std::size_t>(3) * n * (n + 1), Law{});
    for (int g = 0; g < 3; ++g)
        for (int x = 0; x < n; ++x)
            for (int place = 0; place <= n; ++place) {
                Law& law = laws_[(static_cast<std::size_t>(g) * n + x) * (n + 1) + place];
                const auto add = [&law](int to, double w) {
                    law.to[law.n] = to;
                    law.w[law.n++] = static_cast<float>(w);
                };
                if (place == n) add(n, 1. - exit_prob);
                if (place == n && x == door) continue;
                for (const auto& [to, w] : mean_moves(board, g, place == n ? door : place, x, false, false))
                    if (w > 0.) add(to, place == n ? exit_prob * w : w);
            }
}

// Let U_0(s) = V(s) exp(-price * walk left), and U_n(s) the greatest mean of U_{n-1}(s') over Pacman's moves, 0 if he is
// caught. The result is the mean of U_{steps-1} after each of his moves. Everything is relative to the walk left at
// the start, so that the numbers stay near 1. The ghosts move independently once Pacman's two cells p and q are known:
// the mean is computed one ghost at a time, over the cells that each one can reach.
std::array<double, kActions> EscapeTable::plan(const Game& game, int steps, double price, double save) const {
    const Board& board = game.board();
    std::vector<Cell> cookies = cookies_of(game, save > 0.);
    cookies.erase(std::remove(cookies.begin(), cookies.end(), game.pacman), cookies.end());
    const int house = static_cast<int>(cells_.size()), door = index(board.door());
    std::call_once(laws_made_, [&] { make_laws(board, game.config().ghost_house_exit_prob); });

    // --- the routes: levels[n] = the positions of Pacman after n moves
    std::vector<int> cookie_number(cells_.size(), -1);
    std::vector<char> is_cookie(cells_.size(), 0), is_power(cells_.size(), 0);
    for (const Cell& c : cookies) is_cookie[index(c)] = 1;
    for (const Cell& c : game.power_cookies) is_power[index(c)] = 1;
    std::vector<int> numbered;
    // the walk that is left: to the nearest cookie, and the tree of the cookies (the same for the routes that have
    // eaten the same ones)
    std::map<std::uint64_t, std::pair<std::vector<Cell>, double>> left_of;
    const auto walk_of = [&](int cell, std::uint64_t eaten) {
        const auto [it, added] = left_of.try_emplace(eaten);
        auto& [left, length] = it->second;
        if (added) {
            for (const Cell& c : cookies) {
                const int k = cookie_number[index(c)];
                if (k < 0 || !(eaten >> k & 1)) left.push_back(c);
            }
            length = tree(board, left);
        }
        return nearest(board, cells_[cell], left) + length;
    };
    std::vector<std::vector<Node>> levels(steps + 1);
    levels[0].push_back({index(game.pacman), 0});
    const double start = walk_of(levels[0][0].cell, 0);
    for (int n = 0; n < steps; ++n) {
        std::map<std::pair<int, std::uint64_t>, int> seen;
        for (Node& x : levels[n]) {
            if (x.stop) continue;
            for (int a = 0; a < kActions; ++a) {
                const int q = index(go(board, cells_[x.cell], a));
                std::uint64_t eaten = x.eaten;
                bool stop = false;
                if (is_cookie[q]) {
                    if (cookie_number[q] < 0 && numbered.size() < kMaxCookies) {
                        cookie_number[q] = static_cast<int>(numbered.size());
                        numbered.push_back(q);
                    }
                    const int k = cookie_number[q];
                    if (k >= 0 && !(eaten >> k & 1)) {
                        eaten |= std::uint64_t{1} << k;
                        stop = is_power[q] || __builtin_popcountll(eaten) == static_cast<int>(cookies.size());
                    }
                }
                const bool kept = is_power[q] && !is_cookie[q];          // (a power cookie that he would rather keep)
                stop = stop || kept;
                const auto [it, added] = seen.try_emplace({q, eaten}, static_cast<int>(levels[n + 1].size()));
                if (added) {
                    Node y{q, eaten, stop};
                    // (a route that stops early is credited with the moves that it has left)
                    if (stop || n + 1 == steps)
                        y.weight = std::exp(-price * (walk_of(q, eaten) - (steps - n - 1) - start) - (kept ? save : 0.));
                    levels[n + 1].push_back(y);
                }
                x.next[a] = it->second;
            }
        }
    }

    // --- the places that each ghost can reach after n moves, and their ranks
    std::array<std::vector<std::vector<int>>, 3> reach;
    std::array<int, 3> first{house, house, house};
    for (const Ghost& g : game.ghosts) first[g.id] = index(g.pos);
    for (int g = 0; g < 3; ++g) {
        reach[g].push_back({first[g]});
        for (int n = 1; n <= steps; ++n) {
            std::vector<int> r = reach[g].back();
            for (int x : reach[g].back()) {
                if (x == house) r.push_back(door);
                for (int a = 0; a < 4; ++a) r.push_back(index(go(board, x == house ? board.door() : cells_[x], a)));
            }
            std::sort(r.begin(), r.end());
            r.erase(std::unique(r.begin(), r.end()), r.end());
            reach[g].push_back(r);
        }
    }
    std::array<std::vector<int>, 3> rank;
    const auto law = [&](int g, int x, int place) -> const Law& {
        return laws_[(static_cast<std::size_t>(g) * house + x) * (house + 1) + place];
    };

    // --- backwards: value[y][ghost 1][ghost 2][ghost 0] for the nodes y of level n + 1, then those of level n
    std::vector<std::vector<float>> value, now;
    std::array<double, kActions> out;
    for (int n = steps - 1; n >= 0; --n) {
        const auto &A1 = reach[1][n], &A2 = reach[2][n], &A0 = reach[0][n];              // before the step
        const auto &B1 = reach[1][n + 1], &B2 = reach[2][n + 1], &B0 = reach[0][n + 1];  // after it
        const std::size_t a1 = A1.size(), a2 = A2.size(), a0 = A0.size(), b1 = B1.size(), b2 = B2.size(), b0 = B0.size();
        for (int g = 0; g < 3; ++g) {
            rank[g].assign(house + 1, -1);
            for (std::size_t i = 0; i < reach[g][n + 1].size(); ++i) rank[g][reach[g][n + 1][i]] = static_cast<int>(i);
        }
        const std::vector<Node>& Y = levels[n + 1];
        if (n + 1 == steps) {                             // the table judges the end of the routes
            const std::size_t s = cells_.size() + 1;
            value.assign(Y.size(), {});
            for (std::size_t y = 0; y < Y.size(); ++y) {
                if (Y[y].stop) continue;
                value[y].resize(b1 * b2 * b0);
                float* to = value[y].data();
                const float w = static_cast<float>(Y[y].weight / 65535.);
                for (int g1 : B1)
                    for (int g2 : B2) {
                        const std::uint16_t* row = v_ + ((static_cast<std::size_t>(Y[y].cell) * s + g1) * s + g2) * s;
                        for (int g0 : B0) *to++ = w * row[g0];
                    }
            }
        }
        // after the moves of ghosts 1 and 2: mean[ghost 1 before][ghost 2 before][ghost 0 after], Pacman going to y
        // (from_door: Pacman was on the door, so a ghost of the house is there still, or has caught him)
        const auto moves_of = [&](int g, int place, int q, bool from_door, Cell from) -> Law {
            Law m{};
            if (place == q) return m;                                     // Pacman walks onto it
            if (n == 0) {
                for (const auto& [to, w] : ghost_moves(game, g, Situation{from, cells_[q], false, false}))
                    if (to != q) m.to[m.n] = to, m.w[m.n++] = static_cast<float>(w);
                return m;
            }
            for (int k = 0; k < law(g, q, place).n; ++k) {
                const Law& l = law(g, q, place);
                if (l.to[k] == q || (from_door && place == house && l.to[k] != house)) continue;
                m.to[m.n] = l.to[k], m.w[m.n++] = l.w[k];
            }
            return m;
        };
        const auto after_ghosts = [&](std::size_t y, bool from_door, Cell from) {
            std::vector<float> mean(a1 * a2 * b0, 0.f);
            const int q = Y[y].cell;
            if (Y[y].stop) {                              // the danger is over when Pacman arrives
                const double stay = 1. - game.config().ghost_house_exit_prob;
                for (std::size_t i = 0; i < a1; ++i)
                    for (std::size_t j = 0; j < a2; ++j) {
                        if (A1[i] == q || A2[j] == q) continue;
                        double w = Y[y].weight;
                        if (from_door || q == door) w *= (A1[i] == house ? stay : 1.) * (A2[j] == house ? stay : 1.);
                        std::fill_n(&mean[(i * a2 + j) * b0], b0, static_cast<float>(w));
                    }
                return mean;
            }
            std::vector<float> half(b1 * a2 * b0, 0.f);
            for (std::size_t j = 0; j < a2; ++j) {
                const Law m = moves_of(2, A2[j], q, from_door, from);
                for (int k = 0; k < m.n; ++k)
                    for (std::size_t i = 0; i < b1; ++i) {
                        const float* x = &value[y][(i * b2 + rank[2][m.to[k]]) * b0];
                        float* to = &half[(i * a2 + j) * b0];
                        for (std::size_t l = 0; l < b0; ++l) to[l] += m.w[k] * x[l];
                    }
            }
            for (std::size_t i = 0; i < a1; ++i) {
                const Law m = moves_of(1, A1[i], q, from_door, from);
                for (int k = 0; k < m.n; ++k) {
                    const float* x = &half[rank[1][m.to[k]] * a2 * b0];
                    float* to = &mean[i * a2 * b0];
                    for (std::size_t l = 0; l < a2 * b0; ++l) to[l] += m.w[k] * x[l];
                }
            }
            return mean;
        };
        const std::vector<Node>& X = levels[n];
        now.assign(X.size(), {});
        std::vector<std::vector<float>> usual(Y.size()), door_case(Y.size());
        for (std::size_t x = 0; x < X.size(); ++x) {
            if (X[x].stop) continue;
            const int p = X[x].cell;
            now[x].assign(a1 * a2 * a0, 0.f);
            for (int a = 0; a < kActions; ++a) {
                const int y = X[x].next[a];
                bool done = false;
                for (int b = 0; b < a && !done; ++b)
                    if (X[x].next[b] == y) {
                        done = true;
                        if (n == 0) out[a] = out[b];
                    }
                if (done) continue;
                const int q = Y[y].cell;
                std::vector<float>& mean = (p == door ? door_case : usual)[y];
                if (mean.empty()) mean = after_ghosts(y, p == door, cells_[p]);
                std::vector<Law> first_ghost(a0);
                for (std::size_t i = 0; i < a0; ++i) {
                    Law& m = first_ghost[i];
                    m = Law{};
                    const auto add = [&](int to, double w) {
                        if (to != p && to != q) m.to[m.n] = rank[0][to], m.w[m.n++] = static_cast<float>(w);
                    };
                    if (n == 0) {
                        const Situation sit{cells_[p], cells_[q], false, Y[y].stop && is_power[q]};
                        for (const auto& [to, w] : ghost_moves(game, 0, sit)) add(to, w);
                    } else {
                        const Law& l = law(0, p, A0[i]);
                        for (int k = 0; k < l.n; ++k) add(l.to[k], l.w[k]);
                    }
                }
                double best = 0.;
                for (std::size_t ij = 0; ij < a1 * a2; ++ij) {
                    const float* from = &mean[ij * b0];
                    float* to = &now[x][ij * a0];
                    for (std::size_t i = 0; i < a0; ++i) {
                        const Law& m = first_ghost[i];
                        float e = 0.f;
                        for (int k = 0; k < m.n; ++k) e += m.w[k] * from[m.to[k]];
                        to[i] = std::max(to[i], e);
                        best = e;                         // (at the start, there is only one term)
                    }
                }
                if (n == 0) out[a] = best;
            }
        }
        value = std::move(now);
    }
    return out;
}

}  // namespace pacman
