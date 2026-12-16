#include "net.hpp"

#include <stdexcept>

namespace pacman {

Network::Network(const std::map<std::string, torch::Tensor>& sd, torch::Device device) : device_(device) {
    auto get = [&](const std::string& name) {
        auto it = sd.find(name);
        if (it == sd.end()) throw std::invalid_argument("Network: no tensor " + name + " in the state_dict");
        return it->second.to(device_).contiguous();
    };
    // features.0, features.2, ... (the ReLUs are features.1, features.3, ...)
    for (int k = 0; sd.count("features." + std::to_string(k) + ".weight"); k += 2)
        convs_.emplace_back(get("features." + std::to_string(k) + ".weight"),
                            get("features." + std::to_string(k) + ".bias"));
    if (convs_.empty()) throw std::invalid_argument("Network: no convolution in the state_dict");
    fc_w_ = get("fc.0.weight");
    fc_b_ = get("fc.0.bias");
    policy_w_ = get("policy.weight");
    policy_b_ = get("policy.bias");
    value_w_ = get("value.weight");
    value_b_ = get("value.bias");
    if (sd.count("action_mirror")) mirror_ = get("action_mirror").to(torch::kLong);
}

// ActorCriticCNN._forward: the trunk and the two heads.
std::pair<torch::Tensor, torch::Tensor> Network::trunk(const torch::Tensor& x0) const {
    torch::Tensor x = x0;
    for (const auto& [w, b] : convs_)
        x = torch::relu(torch::conv2d(x, w, b, /*stride=*/1, /*padding=*/1));
    x = x.flatten(1);
    x = torch::relu(torch::linear(x, fc_w_, fc_b_));
    return {torch::linear(x, policy_w_, policy_b_), torch::linear(x, value_w_, value_b_).squeeze(-1)};
}

// ActorCriticCNN.forward: with the mirror, the batch and its mirror image go through the trunk
// together, and the outputs of the image are averaged with those of the board (the policy's
// actions permuted by the mirror: East <-> West).
std::pair<torch::Tensor, torch::Tensor> Network::forward(const torch::Tensor& states) const {
    torch::NoGradGuard no_grad;
    const torch::Tensor s = states.to(device_, torch::kFloat32);
    if (!mirror_.defined()) return trunk(s);
    auto [logits, values] = trunk(torch::cat({s, torch::flip(s, {-1})}));
    const int64_t b = s.size(0);
    logits = (logits.slice(0, 0, b) + logits.slice(0, b).index_select(1, mirror_)) / 2;
    values = (values.slice(0, 0, b) + values.slice(0, b)) / 2;
    return {logits, values};
}

}  // namespace pacman
