// The actor-critic network (ActorCriticCNN in neural_net.py) in C++ with LibTorch: three 3x3
// convolutions with ReLU, a hidden layer, a policy head and a value head, made symmetric under
// the left-right mirror of the board when the checkpoint has an 'action_mirror'.
//
// The weights are those of a PyTorch checkpoint (its state_dict, given by name). The forward
// pass calls the same ATen operations as PyTorch's modules, in the same order, so that for the
// same batch on the same device the outputs are the same, bit for bit.
#pragma once
#include <map>
#include <string>
#include <vector>

#include <torch/torch.h>

#include "sparse_net.hpp"

namespace pacman {

class Network {
public:
    // sparse: on the CPU, evaluate the network with SparseNet (several times faster for one position
    // at a time, the same outputs up to rounding). state_dict: the checkpoint's tensors by name ("features.0.weight", ..., "action_mirror").
    explicit Network(const std::map<std::string, torch::Tensor>& state_dict,
                     torch::Device device = torch::kCPU, bool sparse = false);

    // (logits [B, actions], values [B]) for states [B, planes, rows, columns].
    std::pair<torch::Tensor, torch::Tensor> forward(const torch::Tensor& states) const;

    torch::Device device() const { return device_; }
    int in_planes() const { return static_cast<int>(convs_.front().first.size(1)); }
    int n_actions() const { return static_cast<int>(policy_w_.size(0)); }

private:
    std::pair<torch::Tensor, torch::Tensor> trunk(const torch::Tensor& x) const;
    std::pair<torch::Tensor, torch::Tensor> forward_sparse(const torch::Tensor& states) const;

    torch::Device device_;
    std::vector<std::pair<torch::Tensor, torch::Tensor>> convs_;   // (weight, bias)
    torch::Tensor fc_w_, fc_b_, policy_w_, policy_b_, value_w_, value_b_;
    bool sparse_;
    SparseNet sparse_net_;
    torch::Tensor mirror_;                                         // empty if not symmetric
};

}  // namespace pacman
