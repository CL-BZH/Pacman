#include "escape.hpp"

#include <algorithm>
#include <cmath>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace pacman {

namespace {
// The cell reached from x in direction a (4: staying), x itself if a wall is in the way.
Cell go(const Board& b, Cell x, int a) {
    if (a == 4) return x;
    const Cell n{x.r + kDirections[a].r, x.c + kDirections[a].c};
    return b.free(n.r, n.c) ? n : x;
}
}  // namespace

EscapeTable::EscapeTable(const std::string& file, std::vector<Cell> cells, std::shared_ptr<const GhostModel> model)
    : cells_(std::move(cells)), model_(std::move(model)) {
    int rows = 0;
    for (const Cell& x : cells_) {
        rows = std::max(rows, x.r + 2);
        columns_ = std::max(columns_, x.c + 2);
    }
    index_.assign(static_cast<std::size_t>(rows) * columns_, -1);
    for (std::size_t i = 0; i < cells_.size(); ++i) index_[cells_[i].r * columns_ + cells_[i].c] = static_cast<int>(i);
    const std::size_t s = cells_.size() + 1;
    bytes_ = cells_.size() * s * s * s * sizeof(std::uint16_t);
    const int fd = open(file.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("no escape table " + file);
    struct stat st;
    if (fstat(fd, &st) != 0 || static_cast<std::size_t>(st.st_size) != bytes_) {
        close(fd);
        throw std::runtime_error("the escape table " + file + " is not for this board");
    }
    void* p = mmap(nullptr, bytes_, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) throw std::runtime_error("cannot map " + file);
    v_ = static_cast<const std::uint16_t*>(p);
}

EscapeTable::~EscapeTable() {
    if (v_) munmap(const_cast<std::uint16_t*>(v_), bytes_);
}

EscapeTable::Moves EscapeTable::ghost_moves(const Game& game, int id, const Situation& sit) const {
    const Ghost* ghost = nullptr;
    for (const Ghost& g : game.ghosts)
        if (g.id == id) ghost = &g;
    Moves out;
    double scale = 1.;
    Cell from;
    int heading = kNone;
    if (ghost) {
        from = ghost->pos;
        heading = ghost->heading;
    } else {                                              // in the house: it may leave, then it moves
        from = game.board().door();
        scale = sit.power_before ? 0. : game.config().ghost_house_exit_prob;
        out.emplace_back(static_cast<int>(cells_.size()), 1. - scale);
        // If it leaves while Pacman is on the door, or if he then goes onto it there (ghosts 1 and 2 move after him), he is
        // caught: the probability 'scale' is lost.
        if (scale == 0. || from == sit.before || (id != 0 && from == sit.after)) return out;
    }
    std::vector<Cell> next;
    std::vector<std::array<float, kFeatures>> X;
    model_->features(game.board(), from, heading, sit, next, X);
    std::vector<double> p = model_->probs(X, GhostModel::context(id, sit));
    model_->adjust(game.board(), id, from, sit, next, p);
    for (std::size_t k = 0; k < next.size(); ++k) out.emplace_back(index(next[k]), scale * p[k]);
    return out;
}

EscapeTable::Moves EscapeTable::mean_moves(const Board& b, int id, int place, int p, bool power_before,
                                           bool power_after) const {
    const int house = static_cast<int>(cells_.size());
    if (place == house) return {{house, 1.}};             // (nobody leaves the house while Pacman has power)
    const Cell from = cells_[place];
    const Situation sit{cells_[p], cells_[p], power_before, power_after};
    std::vector<Cell> next;
    std::vector<std::array<float, kFeatures>> X;
    Moves out;
    int directions = 0;
    for (int h = 0; h < 4; ++h) {
        const Cell back = go(b, from, (h + 2) % 4);    // where a ghost going in direction h comes from
        if (back == from) continue;
        ++directions;
        model_->features(b, from, h, sit, next, X);
        std::vector<double> q = model_->probs(X, GhostModel::context(id, sit));
        model_->adjust(b, id, from, sit, next, q);
        if (out.empty())
            for (const Cell& c : next) out.emplace_back(index(c), 0.);
        for (std::size_t k = 0; k < next.size(); ++k) out[k].second += q[k];
    }
    for (auto& m : out) m.second /= directions;
    return out;
}

// The last moves of the power. Let F_c be the best probability of escaping when c moves of power are left: F_0 is
// the table, and F_c comes from F_{c-1} by one step of the game with power. In a step made with c >= 2, nobody can
// catch Pacman, and a ghost that he meets goes to the house. In the step made with c = 1, ghost 0 still flees, but
// the power is over when Pacman arrives and when ghosts 1 and 2 move.
std::array<float, kActions> EscapeTable::escape_power(const Game& game) const {
    const int steps = game.power_credit, house = static_cast<int>(cells_.size());
    const Board& board = game.board();
    std::array<float, kActions> out;
    // the places that each one can reach: [who][after n moves], who = 0, 1, 2: the ghosts, 3: Pacman
    std::array<std::vector<std::vector<int>>, 4> reach;
    std::array<int, 4> start{house, house, house, index(game.pacman)};
    for (const Ghost& g : game.ghosts) start[g.id] = index(g.pos);
    for (int w = 0; w < 4; ++w) {
        reach[w].push_back({start[w]});
        for (int n = 1; n < steps; ++n) {
            std::vector<int> r = reach[w].back();
            for (int x : reach[w].back())
                if (x != house)
                    for (int a = 0; a < 4; ++a) r.push_back(index(go(board, cells_[x], a)));
            if (w < 3) r.push_back(house);
            std::sort(r.begin(), r.end());
            r.erase(std::unique(r.begin(), r.end()), r.end());
            reach[w].push_back(r);
        }
    }
    std::vector<double> after;                            // F_{c-1} over the places reached after n + 1 moves
    std::array<std::vector<int>, 4> rank;                 // the rank of a place in this list
    for (int n = steps - 1; n >= 0; --n) {                // the step made after n moves, with c moves of power left
        const int c = steps - n;
        const auto& P = reach[3][n];
        const std::array<const std::vector<int>*, 3> G{&reach[0][n], &reach[1][n], &reach[2][n]};
        std::array<std::size_t, 3> size{G[0]->size(), G[1]->size(), G[2]->size()};
        std::array<std::size_t, 3> width{0, 0, 0};
        if (c > 1)
            for (int g = 0; g < 3; ++g) width[g] = reach[g][n + 1].size();
        std::vector<double> now(P.size() * size[0] * size[1] * size[2], 0.);
        for (std::size_t ip = 0; ip < P.size(); ++ip) {
            const int p = P[ip];
            for (int a = 0; a < kActions; ++a) {
                const Cell t = go(board, cells_[p], a);
                const int q = index(t);
                const bool cookie =
                    std::find(game.power_cookies.begin(), game.power_cookies.end(), t) != game.power_cookies.end();
                const bool power = c > 1 || cookie;       // after Pacman's move
                // the moves of each ghost from each of its places; the probability lost is that of being caught
                std::array<std::vector<Moves>, 3> moves;
                for (int g = 0; g < 3; ++g)
                    for (int x : *G[g]) {
                        if (g > 0 && x == q) {            // Pacman arrives on ghost 1 or 2: he eats it, or dies
                            moves[g].push_back(c > 1 ? Moves{{house, 1.}} : Moves{});
                            continue;
                        }
                        Moves m;
                        if (n == 0) {
                            m = x == house ? Moves{{house, 1.}}
                                           : ghost_moves(game, g, Situation{cells_[p], t, true, power});
                        } else {
                            m = mean_moves(board, g, x, g == 0 ? p : q, true, power);
                        }
                        Moves kept;
                        for (auto [to, w] : m) {
                            if (g == 0 && to == p) to = house;                        // (it meets his power)
                            else if (to == q) {
                                if (g == 0 ? c > 1 : power) to = house;
                                else continue;
                            }
                            kept.emplace_back(to, w);
                        }
                        moves[g].push_back(kept);
                    }
                for (std::size_t i0 = 0; i0 < size[0]; ++i0)
                    for (std::size_t i1 = 0; i1 < size[1]; ++i1)
                        for (std::size_t i2 = 0; i2 < size[2]; ++i2) {
                            double e = 0.;
                            for (const auto& [g0, w0] : moves[0][i0])
                                for (const auto& [g1, w1] : moves[1][i1])
                                    for (const auto& [g2, w2] : moves[2][i2]) {
                                        double v = 1.;    // (a new power cookie: safe)
                                        if (!cookie) {
                                            v = c == 1 ? value(q, g0, g1, g2)
                                                       : after[((rank[3][q] * width[0] + rank[0][g0]) * width[1] +
                                                                rank[1][g1]) * width[2] + rank[2][g2]];
                                        }
                                        e += w0 * w1 * w2 * v;
                                    }
                            if (n == 0) out[a] = static_cast<float>(e);
                            double& best = now[((ip * size[0] + i0) * size[1] + i1) * size[2] + i2];
                            best = std::max(best, e);
                        }
            }
        }
        after = std::move(now);
        for (int w = 0; w < 4; ++w) {
            rank[w].assign(house + 1, 0);
            for (std::size_t i = 0; i < reach[w][n].size(); ++i) rank[w][reach[w][n][i]] = static_cast<int>(i);
        }
    }
    return out;
}

std::array<float, kActions> EscapeTable::escape(const Game& game, int power_moves) const {
    std::array<float, kActions> out;
    out.fill(1.f);
    if (game.power_credit > 0) return game.power_credit <= std::max(1, power_moves) ? escape_power(game) : out;
    const int p = index(game.pacman);
    for (int a = 0; a < kActions; ++a) {
        const Cell t = game.target(a);
        const int q = index(t);
        const bool power = std::find(game.power_cookies.begin(), game.power_cookies.end(), t) != game.power_cookies.end();
        const Situation sit{game.pacman, t, false, power};
        bool caught = false;                              // Pacman walks onto ghost 1 or 2
        for (const Ghost& g : game.ghosts) caught = caught || (g.id != 0 && g.pos == t);
        if (caught) {
            out[a] = 0.f;
            continue;
        }
        const Moves m0 = ghost_moves(game, 0, sit);
        double total = 0.;
        if (power) {
            for (const auto& [g0, p0] : m0)
                if (g0 != p && g0 != q) total += p0;
        } else {
            const Moves m1 = ghost_moves(game, 1, sit), m2 = ghost_moves(game, 2, sit);
            for (const auto& [g0, p0] : m0) {
                if (g0 == p || g0 == q) continue;
                for (const auto& [g1, p1] : m1) {
                    if (g1 == q) continue;
                    for (const auto& [g2, p2] : m2)
                        if (g2 != q) total += p0 * p1 * p2 * value(q, g0, g1, g2);
                }
            }
        }
        out[a] = static_cast<float>(total);
    }
    return out;
}

// The way from 'from' to the nearest of the cells c (0: none).
int nearest(const Board& b, Cell from, const std::vector<Cell>& c) {
    int best = 1000;
    for (const Cell& x : c) best = std::min(best, static_cast<int>(b.dist(from.r, from.c, x.r, x.c)));
    return c.empty() ? 0 : best;
}

// The length of the minimum spanning tree of the cells c (Prim's algorithm).
double tree(const Board& b, std::vector<Cell> c) {
    if (c.empty()) return 0.;
    double total = 0.;
    Cell last = c.back();
    c.pop_back();
    std::vector<int> d(c.size(), 1000);
    while (!c.empty()) {
        std::size_t best = 0;
        for (std::size_t i = 0; i < c.size(); ++i) {
            d[i] = std::min(d[i], static_cast<int>(b.dist(last.r, last.c, c[i].r, c[i].c)));
            if (d[i] < d[best]) best = i;
        }
        total += d[best];
        last = c[best];
        c[best] = c.back();
        d[best] = d[c.size() - 1];
        c.pop_back();
    }
    return total;
}
// keep_power: without the power cookies, unless they are the last ones
std::vector<Cell> cookies_of(const Game& game, bool keep_power) {
    const Board& b = game.board();
    std::vector<Cell> c;
    for (int r = 0; r < b.rows(); ++r)
        for (int k = 0; k < b.columns(); ++k)
            if (game.has_cookie({r, k})) c.push_back({r, k});
    if (!keep_power || c.empty()) c.insert(c.end(), game.power_cookies.begin(), game.power_cookies.end());
    return c;
}

double walk_left(const Game& game, Cell from) {
    std::vector<Cell> c = cookies_of(game);
    c.erase(std::remove(c.begin(), c.end(), from), c.end());
    return nearest(game.board(), from, c) + tree(game.board(), c);
}

std::array<double, kActions> escape_guide(const Game& game, const EscapeRule& rule) {
    const double hurry = rule.patience > 0. ? std::clamp(game.n_steps / rule.patience, 0.25, 4.) : 1.;
    const bool hunting = rule.hunt > 0. && game.power_credit > std::max(1, rule.power_moves);
    const std::vector<Cell> cookies = cookies_of(game, rule.save > 0.);
    std::array<double, kActions> out;
    if (rule.plan > 1 && game.power_credit == 0 && !cookies.empty()) {
        out = rule.table->plan(game, rule.plan, hurry * rule.walk, rule.save);
        for (double& x : out) x = std::log(std::max(x, 1e-9)) / (hurry * rule.network);
        const double top = *std::max_element(out.begin(), out.end());
        for (double& x : out) x -= top;
        return out;
    }
    const std::array<float, kActions> q = rule.table->escape(game, rule.power_moves);
    double whole = -1.;                                   // (the tree of all the cookies: the same for most moves)
    for (int a = 0; a < kActions; ++a) {
        const Cell t = game.target(a);
        double s = std::log(std::max(q[a], 1e-9f)) / hurry;
        if (rule.walk > 0.) {
            if (std::find(cookies.begin(), cookies.end(), t) != cookies.end()) {
                s -= rule.walk * walk_left(game, t);
            } else {
                if (whole < 0.) whole = tree(game.board(), cookies);
                s -= rule.walk * (nearest(game.board(), t, cookies) + whole);
            }
        }
        if (rule.save > 0. && std::find(cookies.begin(), cookies.end(), t) == cookies.end() &&
            std::find(game.power_cookies.begin(), game.power_cookies.end(), t) != game.power_cookies.end())
            s -= rule.save / hurry;                       // (a power cookie that is not among the last ones)
        if (hunting) {
            for (const Ghost& g : game.ghosts) {
                const int now = game.board().dist(game.pacman.r, game.pacman.c, g.pos.r, g.pos.c);
                const int then = game.board().dist(t.r, t.c, g.pos.r, g.pos.c);
                if (now <= game.power_credit && then < now) s += rule.hunt / hurry;
            }
        }
        out[a] = s / rule.network;
    }
    const double top = *std::max_element(out.begin(), out.end());
    for (double& x : out) x -= top;
    return out;
}

int escape_rule(const Game& game, int action, const float* probs, const EscapeRule& rule) {
    if (!rule.table) return action;
    std::array<double, kActions> score;
    if (rule.tolerance > 0.) {
        if (game.power_credit > 1 || game.ghosts.empty()) return action;
        const std::array<float, kActions> q = rule.table->escape(game);
        const double limit = *std::max_element(q.begin(), q.end()) - rule.tolerance;
        if (q[action] >= limit) return action;
        for (int a = 0; a < kActions; ++a) score[a] = q[a] >= limit ? probs[a] : -1.;
    } else {
        score = escape_guide(game, rule);
        for (int a = 0; a < kActions; ++a) score[a] += std::log(std::max(probs[a], 1e-9f));
    }
    return static_cast<int>(std::max_element(score.begin(), score.end()) - score.begin());
}

}  // namespace pacman
