// The network of net.hpp evaluated without LibTorch, for the CPU, several times faster for one
// position at a time. It skips two kinds of useless work:
// - the zeros: about 90% of the numbers that enter the layers are zeros (planes of 0 and 1, then
//   outputs of ReLUs), so a list of the others is kept for each cell of the board;
// - the cells that did not change: each thread keeps the layers of the last board it evaluated,
//   and computes again only the cells whose 3x3 neighbourhood changed. In a search, the next board
//   is often the same one a move later. A cell is always computed from scratch, so the outputs do
//   not depend on the boards seen before.
// The same function as Network's up to rounding: the sums are made in another order, so the
// outputs differ in their last digits, and a game may differ where two moves are nearly equal.
#pragma once
#include <cstdint>
#include <vector>

#include <torch/torch.h>

namespace pacman {

class SparseNet {
public:
    SparseNet() = default;
    // The weights of Network: 3x3 convolutions (padding 1) with a multiple of 32 output channels, a
    // hidden layer (a multiple of 16 units), the two heads.
    SparseNet(const std::vector<std::pair<torch::Tensor, torch::Tensor>>& convs, const torch::Tensor& fc_w,
              const torch::Tensor& fc_b, const torch::Tensor& policy_w, const torch::Tensor& policy_b,
              const torch::Tensor& value_w, const torch::Tensor& value_b);

    // One board: x [planes, rows, columns] (mirrored left-right if 'flip'); logits [actions], value.
    void forward(const float* x, int rows, int columns, bool flip, float* logits, float* value) const;

    int n_actions() const { return static_cast<int>(policy_b_.size()); }

private:
    struct Conv {
        int in = 0, out = 0;
        std::vector<float> w;      // [9 positions of the kernel][in][out]
        std::vector<float> b;      // [out]
    };
    std::vector<Conv> convs_;
    int hidden_ = 0, cells_ = 0;
    std::vector<float> fc_w_, fc_b_;            // [cell][channel][hidden], [hidden]
    std::vector<float> policy_w_, policy_b_;    // [actions][hidden], [actions]
    std::vector<float> value_w_;                // [hidden]
    float value_b_ = 0;
    std::uint64_t id_ = 0;                      // (a thread's last board is that of this network)
};

}  // namespace pacman
