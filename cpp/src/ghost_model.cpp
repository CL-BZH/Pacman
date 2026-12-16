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

}  // namespace pacman
