#include "ghost_model.hpp"

#include <algorithm>
#include <stdexcept>

namespace pacman {

GhostModel::GhostModel(int contexts, int k, std::vector<double> W, std::vector<double> A)
    : contexts_(contexts), k_(k), W_(std::move(W)), A_(std::move(A)) {
    if (static_cast<int>(W_.size()) != contexts * k * kFeatures || static_cast<int>(A_.size()) != contexts * k)
        throw std::invalid_argument("GhostModel: W must have contexts * k * 11 values, A contexts * k");
}

namespace {

// The heading (0 to 3: E, N, W, S) of the displacement (dr, dc), or -1 (headings.get in Python).
int heading_of_delta(int dr, int dc) {
    for (int k = 0; k < 4; ++k)
        if (dr == kDirections[k].r && dc == kDirections[k].c) return k;
    return -1;
}

}  // namespace

void GhostModel::features(const Board& board, Cell pos, int heading, const Situation& sit,
                          std::vector<Cell>& cells, std::vector<std::array<float, kFeatures>>& X) const {
    // neighbour_cells: the cells reached by the five actions, sorted (the action I gives pos)
    cells.clear();
    cells.push_back(pos);
    for (const Cell& m : kDirections)
        if (board.free(pos.r + m.r, pos.c + m.c)) cells.push_back(Cell{pos.r + m.r, pos.c + m.c});
    std::sort(cells.begin(), cells.end(),
              [](const Cell& a, const Cell& b) { return a.r != b.r ? a.r < b.r : a.c < b.c; });
    X.assign(cells.size(), {});
    const Cell ps[2] = {sit.before, sit.after};
    for (std::size_t n = 0; n < cells.size(); ++n) {
        const Cell c = cells[n];
        auto& x = X[n];
        if (c == pos) {
            x[0] = 1.f;
        } else if (heading != -1) {
            x[1] = heading_of_delta(c.r - pos.r, c.c - pos.c) == heading ? 1.f : 0.f;
            x[2] = heading_of_delta(pos.r - c.r, pos.c - c.c) == heading ? 1.f : 0.f;
        }
        for (int k = 0; k < 2; ++k) {
            const Cell p = ps[k];
            const int d = static_cast<int>(board.dist(c.r, c.c, p.r, p.c)) -
                          static_cast<int>(board.dist(pos.r, pos.c, p.r, p.c));
            x[3 + 2 * k] = d < 0 ? 1.f : 0.f;
            x[4 + 2 * k] = d > 0 ? 1.f : 0.f;
            // math.hypot of integers (correctly rounded: the root of the exact sum of squares)
            const double dr = c.r - p.r, dc = c.c - p.c;
            x[7 + k] = static_cast<float>(std::log(std::max(std::sqrt(dr * dr + dc * dc), 0.5)));
            x[9 + k] = c == p ? 1.f : 0.f;
        }
    }
}

std::vector<double> GhostModel::probs(const std::vector<std::array<float, kFeatures>>& X, int ctx) const {
    const std::size_t n = X.size();
    const double* W = &W_[static_cast<std::size_t>(ctx) * k_ * kFeatures];
    const double* A = &A_[static_cast<std::size_t>(ctx) * k_];
    // s = X W^T (cells x K), then a softmax over the cells in each column
    std::vector<double> s(n * k_);
    for (std::size_t c = 0; c < n; ++c)
        for (int j = 0; j < k_; ++j) {
            double v = 0.;
            for (int f = 0; f < kFeatures; ++f) v += static_cast<double>(X[c][f]) * W[j * kFeatures + f];
            s[c * k_ + j] = v;
        }
    for (int j = 0; j < k_; ++j) {
        double m = s[j];
        for (std::size_t c = 1; c < n; ++c) m = std::max(m, s[c * k_ + j]);
        double sum = 0.;
        for (std::size_t c = 0; c < n; ++c) {
            s[c * k_ + j] = std::exp(s[c * k_ + j] - m);
            sum += s[c * k_ + j];
        }
        for (std::size_t c = 0; c < n; ++c) s[c * k_ + j] /= sum;
    }
    // the mixture weights: a softmax of A
    std::vector<double> pi(k_);
    double m = A[0];
    for (int j = 1; j < k_; ++j) m = std::max(m, A[j]);
    double sum = 0.;
    for (int j = 0; j < k_; ++j) {
        pi[j] = std::exp(A[j] - m);
        sum += pi[j];
    }
    for (int j = 0; j < k_; ++j) pi[j] /= sum;
    std::vector<double> out(n);
    for (std::size_t c = 0; c < n; ++c) {
        double v = 0.;
        for (int j = 0; j < k_; ++j) v += s[c * k_ + j] * pi[j];
        out[c] = v;
    }
    return out;
}

void GhostModel::set_routes(const std::vector<int>& modes, const std::vector<double>& betas,
                            const std::vector<std::array<std::int64_t, 8>>& rows) {
    if (modes.size() != betas.size()) throw std::invalid_argument("set_routes: modes and betas differ in size");
    routes_.assign(modes.size(), Routes{});
    for (std::size_t g = 0; g < modes.size(); ++g) {
        routes_[g].mode = modes[g];
        routes_[g].beta = betas[g];
    }
    for (const auto& r : rows) {
        if (r[0] < 0 || r[0] >= static_cast<std::int64_t>(routes_.size()) || !routes_[r[0]].mode) continue;
        const Cell pos{static_cast<int>(r[1]), static_cast<int>(r[2])};
        const Cell target{static_cast<int>(r[3]), static_cast<int>(r[4])};
        routes_[r[0]].table[route_key(pos, target)].push_back(
            {Cell{static_cast<int>(r[5]), static_cast<int>(r[6])}, r[7]});
    }
}

void GhostModel::adjust(const Board& board, int ghost_id, Cell pos, const Situation& sit,
                        const std::vector<Cell>& cells, std::vector<double>& p) const {
    if (ghost_id < 0 || ghost_id >= static_cast<int>(routes_.size())) return;
    const Routes& r = routes_[ghost_id];
    if (!r.mode || sit.power_before || sit.power_after) return;
    const Cell target = r.mode == 1 ? sit.before : sit.after;
    const auto it = r.table.find(route_key(pos, target));
    if (it == r.table.end()) return;
    auto count = [&](Cell c) -> std::int64_t {
        for (const auto& e : it->second)
            if (e.first == c) return e.second;
        return 0;
    };
    const int d0 = board.dist(pos.r, pos.c, target.r, target.c);
    std::vector<std::size_t> shorter;
    for (std::size_t k = 0; k < cells.size(); ++k)
        if (board.dist(cells[k].r, cells[k].c, target.r, target.c) < d0) shorter.push_back(k);
    if (shorter.size() < 2) return;
    std::int64_t N = 0;
    for (std::size_t k : shorter) N += count(cells[k]);
    if (N == 0) return;
    double M = 0.;
    for (std::size_t k : shorter) M += p[k];
    if (M <= 0.) return;
    for (std::size_t k : shorter)
        p[k] = M * (static_cast<double>(count(cells[k])) + r.beta * (p[k] / M)) /
               (static_cast<double>(N) + r.beta);
}

}  // namespace pacman
