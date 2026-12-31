// The escape game, solved exactly by dynamic programming (a program of its own, run by cpp/escape.py).
//
// The state: Pacman's cell p and the cells of the three ghosts g0, g1, g2 (one more value: "in the house"). Pacman
// only tries not to be caught. V(p, g0, g1, g2) is the best probability that he is not caught during a number of
// moves drawn from a geometric law: after each move the game goes on with probability gamma. It satisfies
//     V(p, g0, g1, g2) = (1 - gamma) + gamma max_q E[ V(q, g0', g1', g2') ],     (0 if he is caught)
// where q is the cell of Pacman after his move. In one step of the game, ghost 0 moves first (it sees p), then
// Pacman goes to q, then ghosts 1 and 2 move (they see q). Given p and q the three ghosts move independently, so
// the expectation is computed one ghost at a time: about 110 products per state become about 31.
// A ghost leaves the house at the start of a step. If Pacman is then on the door, it catches him: from p = door, only
// the first move of a ghost in the house, to stay there (k = 0), leaves him alive.
//
//     escape_solve transitions.bin table.bin gamma sweeps threads
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 6) return 2;
    const float gamma = std::atof(argv[3]);
    const int sweeps = std::atoi(argv[4]), threads = std::max(1, std::atoi(argv[5]));
    std::FILE* f = std::fopen(argv[1], "rb");
    int head[3];
    if (!f || std::fread(head, 4, 3, f) != 3) return 3;
    const int N = head[0], K = 6, door = head[2];        // cells; moves of a ghost (at most); door of the house
    const std::size_t S = N + 1, B = S * S * S;          // S: a ghost's places (N: in the house)
    std::vector<int> moves(N * 5), next(3 * N * S * K);  // moves: the cells q Pacman can reach (-1: none)
    std::vector<float> prob(next.size());                // of a ghost's move, by ghost, Pacman's cell, its place
    if (head[1] != K || std::fread(moves.data(), 4, moves.size(), f) != moves.size() ||
        std::fread(next.data(), 4, next.size(), f) != next.size() ||
        std::fread(prob.data(), 4, prob.size(), f) != prob.size()) return 3;
    std::fclose(f);
    auto at = [&](int g, int p, std::size_t s) { return ((g * N + p) * S + s) * K; };

    std::vector<float> V(N * B, 1.f);                    // V[p][g1][g2][g0]
    // One sweep over Pacman's cell p: V(p, ...) is replaced by its new value.
    struct Work { std::vector<float> after2, after1, best; };
    auto update = [&](int p, Work& w) {
        std::fill(w.best.begin(), w.best.end(), 0.f);
        for (int m = 0; m < 5 && moves[p * 5 + m] >= 0; ++m) {
            const int q = moves[p * 5 + m];
            const float* Vq = &V[q * B];
            // ghost 2, then ghost 1. Pacman is caught if one of them is on q before its move, or goes there.
            std::fill(w.after2.begin(), w.after2.end(), 0.f);
            for (std::size_t g1 = 0; g1 < S; ++g1) {
                if (static_cast<int>(g1) == q) continue;
                for (std::size_t g2 = 0; g2 < S; ++g2) {
                    if (static_cast<int>(g2) == q) continue;
                    float* out = &w.after2[(g1 * S + g2) * S];
                    for (int k = 0; k < (p == door && g2 == S - 1 ? 1 : K); ++k) {
                        const std::size_t i = at(2, q, g2) + k;
                        if (prob[i] == 0.f || next[i] == q) continue;
                        const float c = prob[i], *v = Vq + (g1 * S + next[i]) * S;
                        for (std::size_t x = 0; x < S; ++x) out[x] += c * v[x];
                    }
                }
            }
            std::fill(w.after1.begin(), w.after1.end(), 0.f);
            for (std::size_t g1 = 0; g1 < S; ++g1) {
                if (static_cast<int>(g1) == q) continue;
                float* out = &w.after1[g1 * S * S];
                for (int k = 0; k < (p == door && g1 == S - 1 ? 1 : K); ++k) {
                    const std::size_t i = at(1, q, g1) + k;
                    if (prob[i] == 0.f || next[i] == q) continue;
                    const float c = prob[i], *v = &w.after2[next[i] * S * S];
                    for (std::size_t x = 0; x < S * S; ++x) out[x] += c * v[x];
                }
            }
            // ghost 0 moves before Pacman: caught if it goes to p, or if Pacman then goes onto it. Then the best q.
            float c0[K][256];
            int n0[K][256];
            for (int k = 0; k < K; ++k)
                for (std::size_t x = 0; x < S; ++x) {
                    const std::size_t i = at(0, p, x) + k;
                    n0[k][x] = next[i];
                    c0[k][x] = next[i] == p || next[i] == q ? 0.f : prob[i];
                }
            for (std::size_t r = 0; r < S * S; ++r) {
                const float* u = &w.after1[r * S];
                float* best = &w.best[r * S];
                for (std::size_t x = 0; x < S; ++x) {
                    float y = 0.f;
                    for (int k = 0; k < K; ++k) y += c0[k][x] * u[n0[k][x]];
                    best[x] = best[x] > y ? best[x] : y;
                }
            }
        }
        float change = 0.f, *v = &V[p * B];
        for (std::size_t i = 0; i < B; ++i) {
            const float x = (1.f - gamma) + gamma * w.best[i];
            change = std::max(change, std::fabs(x - v[i]));
            v[i] = x;
        }
        return change;
    };

    std::vector<Work> work(threads);
    for (Work& w : work) w.after2.resize(B), w.after1.resize(B), w.best.resize(B);
    for (int sweep = 0; sweep < sweeps; ++sweep) {
        const auto start = std::chrono::steady_clock::now();
        std::atomic<int> todo{0};
        std::vector<float> change(threads, 0.f);
        std::vector<std::thread> pool;
        // (the threads read values that others are writing: old or new, both are valid in value iteration)
        for (int t = 0; t < threads; ++t)
            pool.emplace_back([&, t] {
                for (int i; (i = todo++) < N;) change[t] = std::max(change[t], update(sweep % 2 ? N - 1 - i : i, work[t]));
            });
        for (std::thread& t : pool) t.join();
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::printf("\rsweep %d of %d, %.1f s each, largest change %.1e   ", sweep + 1, sweeps, seconds,
                    *std::max_element(change.begin(), change.end()));
        std::fflush(stdout);
    }
    std::printf("\n");
    if (!(f = std::fopen(argv[2], "wb"))) return 4;
    std::vector<std::uint16_t> out(B);
    for (int p = 0; p < N; ++p) {
        for (std::size_t i = 0; i < B; ++i)
            out[i] = static_cast<std::uint16_t>(std::lround(65535.f * std::min(1.f, std::max(0.f, V[p * B + i]))));
        if (std::fwrite(out.data(), 2, B, f) != B) return 4;
    }
    return std::fclose(f) ? 4 : 0;
}
