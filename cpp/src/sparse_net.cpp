// (a * b + c in one instruction where the processor has it: this file does not have to round as
// PyTorch does, unlike the rest of the engine, compiled with -ffp-contract=off)
#if defined(__clang__)
#pragma clang fp contract(fast)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=fast")
#endif

#include "sparse_net.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <stdexcept>

namespace pacman {
namespace {

#define ALWAYS_INLINE inline __attribute__((always_inline))

template <int BYTES>
struct Vec {
    typedef float type __attribute__((vector_size(BYTES), aligned(4), may_alias));
};

// y[0 .. M * BYTES / 4) += sum over k < n of value[k] * row[k][...], with M registers.
template <int BYTES, int M>
ALWAYS_INLINE void block(const float* const* row, const float* value, int n, float* y) {
    typedef typename Vec<BYTES>::type V;
    constexpr int L = BYTES / 4;
    V acc[M];
    for (int m = 0; m < M; ++m) acc[m] = *reinterpret_cast<const V*>(y + m * L);
    int k = 0;
    for (; k + 4 <= n; k += 4) {
        const V a = V{} + value[k], b = V{} + value[k + 1], c = V{} + value[k + 2], d = V{} + value[k + 3];
        for (int m = 0; m < M; ++m) {
            acc[m] += a * *reinterpret_cast<const V*>(row[k] + m * L);
            acc[m] += b * *reinterpret_cast<const V*>(row[k + 1] + m * L);
            acc[m] += c * *reinterpret_cast<const V*>(row[k + 2] + m * L);
            acc[m] += d * *reinterpret_cast<const V*>(row[k + 3] + m * L);
        }
    }
    for (; k < n; ++k) {
        const V a = V{} + value[k];
        for (int m = 0; m < M; ++m) acc[m] += a * *reinterpret_cast<const V*>(row[k] + m * L);
    }
    for (int m = 0; m < M; ++m) *reinterpret_cast<V*>(y + m * L) = acc[m];
}

// y[0 .. size) += the same sum, the registers holding M * BYTES / 4 numbers at a time (few rows).
template <int BYTES, int M>
ALWAYS_INLINE void narrow(const float** row, const float* value, int n, int size, float* y) {
    constexpr int STEP = M * BYTES / 4;
    for (int first = 0; first < size; first += STEP) {
        block<BYTES, M>(row, value, n, y + first);
        for (int k = 0; k < n; ++k) row[k] += STEP;
    }
}

// The same for many rows: four rows at a time over the whole of y.
template <int BYTES>
ALWAYS_INLINE void wide(const float* const* row, const float* value, int n, int size, float* y) {
    typedef typename Vec<BYTES>::type V;
    constexpr int L = BYTES / 4;
    int k = 0;
    for (; k + 4 <= n; k += 4) {
        const V a = V{} + value[k], b = V{} + value[k + 1], c = V{} + value[k + 2], d = V{} + value[k + 3];
        for (int h = 0; h < size; h += L) {
            V t = *reinterpret_cast<const V*>(y + h);
            t += a * *reinterpret_cast<const V*>(row[k] + h);
            t += b * *reinterpret_cast<const V*>(row[k + 1] + h);
            t += c * *reinterpret_cast<const V*>(row[k + 2] + h);
            t += d * *reinterpret_cast<const V*>(row[k + 3] + h);
            *reinterpret_cast<V*>(y + h) = t;
        }
    }
    for (; k < n; ++k)
        for (int h = 0; h < size; ++h) y[h] += value[k] * row[k][h];
}

using NarrowFn = void (*)(const float**, const float*, int, int, float*);
using WideFn = void (*)(const float* const*, const float*, int, int, float*);

// 16 bytes: SSE (every x86-64 processor) and NEON (every 64-bit ARM processor, Apple's included).
#if defined(__aarch64__)
constexpr int M16 = 8;      // 32 registers
#else
constexpr int M16 = 4;      // 16 registers
#endif
void narrow_16(const float** row, const float* v, int n, int size, float* y) {
    narrow<16, M16>(row, v, n, size, y);
}
void wide_16(const float* const* row, const float* v, int n, int size, float* y) {
    wide<16>(row, v, n, size, y);
}
#if defined(__x86_64__)
__attribute__((target("avx2,fma"))) void narrow_32(const float** row, const float* v, int n, int size,
                                                    float* y) {
    narrow<32, 4>(row, v, n, size, y);
}
__attribute__((target("avx2,fma"))) void wide_32(const float* const* row, const float* v, int n, int size,
                                                  float* y) {
    wide<32>(row, v, n, size, y);
}
#endif

struct Kernels {
    NarrowFn narrow = narrow_16;
    WideFn wide = wide_16;
    // The fastest version that this processor can run (AVX-512 was no faster here).
    Kernels() {
#if defined(__x86_64__)
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
            narrow = narrow_32;
            wide = wide_32;
        }
#endif
    }
};

// The numbers of a layer that are not zero: for the cell c, count[c] pairs (channel, value), kept
// from the place c * channels; and whether they differ from those of the board before.
struct Layer {
    int channels = 0;
    std::vector<int32_t> count, channel;
    std::vector<float> value;
    std::vector<char> changed;

    void reset(int cells, int channels_) {
        channels = channels_;
        count.assign(cells, -1);                // (no board before: every cell changes)
        channel.assign(static_cast<std::size_t>(cells) * channels, 0);
        value.assign(static_cast<std::size_t>(cells) * channels, 0.f);
        changed.assign(cells, 1);
    }
    // Set the cell c from its 'channels' numbers, one every 'stride': keep those not zero (or,
    // with relu, those above zero).
    template <bool RELU>
    ALWAYS_INLINE void set(int c, const float* y, int stride, int32_t* new_channel, float* new_value) {
        int n = 0;
        for (int k = 0; k < channels; ++k) {
            const float v = y[k * stride];
            new_channel[n] = k;                 // (written always, kept or not: no branch to predict)
            new_value[n] = v;
            n += RELU ? v > 0 : v != 0;
        }
        int32_t* old_channel = channel.data() + static_cast<std::size_t>(c) * channels;
        float* old_value = value.data() + static_cast<std::size_t>(c) * channels;
        changed[c] = n != count[c] || std::memcmp(new_value, old_value, n * sizeof(float)) != 0
                     || std::memcmp(new_channel, old_channel, n * sizeof(int32_t)) != 0;
        if (!changed[c]) return;
        count[c] = n;
        std::memcpy(old_channel, new_channel, n * sizeof(int32_t));
        std::memcpy(old_value, new_value, n * sizeof(float));
    }
};

// What a thread keeps of the last board it evaluated (one for the board, one for its mirror image)
struct LastBoard {
    std::uint64_t network = 0;
    std::vector<Layer> layers;                  // the planes, then the output of each convolution
};

struct Workspace {
    LastBoard last[2][2];       // [slot][mirrored]: two networks can take turns (Network::Judge)
    int oldest = 0;             // the slot that a third network would take
    std::vector<const float*> row;
    std::vector<float> factor, y, h, new_value;
    std::vector<int32_t> new_channel;
};

std::vector<float> numbers(const torch::Tensor& t) {
    const torch::Tensor c = t.to(torch::kCPU, torch::kFloat32).contiguous();
    return std::vector<float>(c.data_ptr<float>(), c.data_ptr<float>() + c.numel());
}

}  // namespace

SparseNet::SparseNet(const std::vector<std::pair<torch::Tensor, torch::Tensor>>& convs,
                     const torch::Tensor& fc_w, const torch::Tensor& fc_b, const torch::Tensor& policy_w,
                     const torch::Tensor& policy_b, const torch::Tensor& value_w, const torch::Tensor& value_b) {
    static std::atomic<std::uint64_t> created{0};
    id_ = ++created;
    for (const auto& [w, b] : convs) {          // w [out, in, 3, 3]
        Conv c;
        c.out = static_cast<int>(w.size(0));
        c.in = static_cast<int>(w.size(1));
        if (w.size(2) != 3 || w.size(3) != 3 || c.out % 32)
            throw std::invalid_argument("SparseNet: 3x3 convolutions with a multiple of 32 channels only");
        c.w = numbers(w.permute({2, 3, 1, 0}));
        c.b = numbers(b);
        convs_.push_back(std::move(c));
    }
    hidden_ = static_cast<int>(fc_w.size(0));
    if (hidden_ % 16) throw std::invalid_argument("SparseNet: a hidden layer with a multiple of 16 units only");
    const int channels = convs_.back().out;
    cells_ = static_cast<int>(fc_w.size(1)) / channels;
    // PyTorch flattens [channel][cell]; here the numbers come cell by cell.
    fc_w_ = numbers(fc_w.view({hidden_, channels, cells_}).permute({2, 1, 0}));
    fc_b_ = numbers(fc_b);
    policy_w_ = numbers(policy_w);
    policy_b_ = numbers(policy_b);
    value_w_ = numbers(value_w);
    value_b_ = numbers(value_b)[0];
}

void SparseNet::forward(const float* planes, int rows, int columns, bool flip, float* logits,
                        float* value) const {
    static const Kernels kernels;
    thread_local Workspace the_workspace;
    Workspace& work = the_workspace;            // (one access: each one to a thread_local is a call)
    const int cells = rows * columns;
    if (cells != cells_) throw std::invalid_argument("SparseNet: a board of another size");

    int slot = 0;
    while (slot < 2 && work.last[slot][flip].network != id_) ++slot;
    if (slot == 2) slot = work.oldest;          // (a network not seen lately)
    work.oldest = 1 - slot;
    LastBoard& board = work.last[slot][flip];
    if (board.network != id_) {
        board.network = id_;
        board.layers.resize(convs_.size() + 1);
        board.layers[0].reset(cells, convs_.front().in);
        for (std::size_t l = 0; l < convs_.size(); ++l) board.layers[l + 1].reset(cells, convs_[l].out);
    }
    int most = cells;                           // the most rows added up at once
    for (const Layer& layer : board.layers) most = std::max(most, std::max(9, cells) * layer.channels);
    work.row.resize(most);
    work.factor.resize(most);
    work.y.resize(most);
    work.new_value.resize(most);
    work.new_channel.resize(most);
    const float** row = work.row.data();
    float *factor = work.factor.data(), *y = work.y.data(), *new_value = work.new_value.data();
    int32_t* new_channel = work.new_channel.data();

    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < columns; ++c)
            board.layers[0].set<false>(r * columns + c, planes + r * columns + (flip ? columns - 1 - c : c), cells,
                                       new_channel, new_value);

    for (std::size_t l = 0; l < convs_.size(); ++l) {
        const Conv& conv = convs_[l];
        const Layer& x = board.layers[l];
        Layer& out = board.layers[l + 1];
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < columns; ++c) {
                const int r0 = r > 0 ? -1 : 0, r1 = r < rows - 1 ? 1 : 0;
                const int c0 = c > 0 ? -1 : 0, c1 = c < columns - 1 ? 1 : 0;
                bool changed = false;
                for (int dr = r0; dr <= r1; ++dr)
                    for (int dc = c0; dc <= c1; ++dc) changed |= x.changed[(r + dr) * columns + c + dc] != 0;
                const int cell = r * columns + c;
                if (!changed) {
                    out.changed[cell] = 0;
                    continue;
                }
                int n = 0;
                for (int dr = r0; dr <= r1; ++dr)
                    for (int dc = c0; dc <= c1; ++dc) {
                        const int from = (r + dr) * columns + c + dc;
                        const float* w = conv.w.data()
                                         + static_cast<std::size_t>((dr + 1) * 3 + dc + 1) * conv.in * conv.out;
                        const int32_t* channel = x.channel.data() + static_cast<std::size_t>(from) * x.channels;
                        const float* v = x.value.data() + static_cast<std::size_t>(from) * x.channels;
                        for (int k = 0; k < x.count[from]; ++k, ++n) {
                            row[n] = w + static_cast<std::size_t>(channel[k]) * conv.out;
                            factor[n] = v[k];
                        }
                    }
                std::memcpy(y, conv.b.data(), conv.out * sizeof(float));
                kernels.narrow(row, factor, n, conv.out, y);
                out.set<true>(cell, y, 1, new_channel, new_value);
            }
    }

    const Layer& x = board.layers.back();
    int n = 0;
    for (int c = 0; c < cells; ++c)
        for (int k = c * x.channels; k < c * x.channels + x.count[c]; ++k, ++n) {
            row[n] = fc_w_.data() + static_cast<std::size_t>(c * x.channels + x.channel[k]) * hidden_;
            factor[n] = x.value[k];
        }
    std::vector<float>& h = work.h;
    h = fc_b_;
    kernels.wide(row, factor, n, hidden_, h.data());

    for (int a = 0; a < n_actions(); ++a) logits[a] = policy_b_[a];
    *value = value_b_;
    for (int k = 0; k < hidden_; ++k) {
        if (h[k] <= 0) continue;
        for (int a = 0; a < n_actions(); ++a) logits[a] += h[k] * policy_w_[a * hidden_ + k];
        *value += h[k] * value_w_[k];
    }
}

}  // namespace pacman
