#include "escape.hpp"

#include <algorithm>
#include <cmath>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace pacman {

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
        scale = from == sit.before || sit.power_before ? 0. : game.config().ghost_house_exit_prob;
        out.emplace_back(static_cast<int>(cells_.size()), 1. - scale);
        if (scale == 0.) return out;
    }
    std::vector<Cell> next;
    std::vector<std::array<float, kFeatures>> X;
    model_->features(game.board(), from, heading, sit, next, X);
    std::vector<double> p = model_->probs(X, GhostModel::context(id, sit));
    model_->adjust(game.board(), id, from, sit, next, p);
    for (std::size_t k = 0; k < next.size(); ++k) out.emplace_back(index(next[k]), scale * p[k]);
    return out;
}

std::array<float, kActions> EscapeTable::escape(const Game& game) const {
    std::array<float, kActions> out;
    out.fill(1.f);
    if (game.power_credit > 1) return out;
    const int p = index(game.pacman);
    for (int a = 0; a < kActions; ++a) {
        const Cell t = game.target(a);
        const int q = index(t);
        const bool power = std::find(game.power_cookies.begin(), game.power_cookies.end(), t) != game.power_cookies.end();
        const Situation sit{game.pacman, t, game.power_credit > 0, power};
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

double walk_left(const Game& game, Cell from) {
    const Board& b = game.board();
    std::vector<Cell> c;
    for (int r = 0; r < b.rows(); ++r)
        for (int k = 0; k < b.columns(); ++k)
            if (game.has_cookie({r, k}) && !(from == Cell{r, k})) c.push_back({r, k});
    for (const Cell& x : game.power_cookies)
        if (!(x == from)) c.push_back(x);
    // Prim's algorithm from 'from': its first edge is the way to the nearest cookie, and the others grow the tree
    // from the cookies only
    if (c.empty()) return 0.;
    std::vector<int> d(c.size());
    std::size_t next = 0;
    for (std::size_t i = 0; i < c.size(); ++i) {
        d[i] = b.dist(from.r, from.c, c[i].r, c[i].c);
        if (d[i] < d[next]) next = i;
    }
    double total = d[next];
    std::fill(d.begin(), d.end(), 1000);
    std::vector<char> in(c.size(), 0);
    for (std::size_t n = 1;; ++n) {
        in[next] = 1;
        if (n == c.size()) return total;
        std::size_t best = c.size();
        for (std::size_t i = 0; i < c.size(); ++i) {
            if (in[i]) continue;
            d[i] = std::min(d[i], static_cast<int>(b.dist(c[next].r, c[next].c, c[i].r, c[i].c)));
            if (best == c.size() || d[i] < d[best]) best = i;
        }
        total += d[best];
        next = best;
    }
}

int escape_rule(const Game& game, int action, const float* probs, const EscapeRule& rule) {
    if (!rule.table) return action;
    if (rule.tolerance > 0. && (game.power_credit > 1 || game.ghosts.empty())) return action;
    const std::array<float, kActions> q = rule.table->escape(game);
    int best = action;
    if (rule.tolerance > 0.) {
        const double limit = *std::max_element(q.begin(), q.end()) - rule.tolerance;
        if (q[action] >= limit) return action;
        best = -1;
        for (int a = 0; a < kActions; ++a)
            if (q[a] >= limit && (best < 0 || probs[a] > probs[best])) best = a;
        return best;
    }
    double top = -1e300;
    for (int a = 0; a < kActions; ++a) {
        double s = std::log(std::max(q[a], 1e-9f)) + rule.network * std::log(std::max(probs[a], 1e-9f));
        if (rule.walk > 0.) s -= rule.walk * walk_left(game, game.target(a));
        if (s > top) {
            top = s;
            best = a;
        }
    }
    return best;
}

}  // namespace pacman
