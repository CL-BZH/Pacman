#include "net.hpp"

#include <stdexcept>

namespace pacman {

Network::Network(const std::map<std::string, torch::Tensor>& sd, torch::Device device, bool sparse)
    : device_(device), sparse_(sparse) {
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
    if (sparse_) {
        if (!device_.is_cpu()) throw std::invalid_argument("Network: sparse=true is for the CPU");
        sparse_net_ = SparseNet(convs_, fc_w_, fc_b_, policy_w_, policy_b_, value_w_, value_b_);
    }
}

// forward() with SparseNet: the boards one by one, shared between the threads of LibTorch.
std::pair<torch::Tensor, torch::Tensor> Network::forward_sparse(const torch::Tensor& states) const {
    const torch::Tensor s = states.contiguous();
    const int64_t b = s.size(0), size = s.numel() / b;
    const int rows = static_cast<int>(s.size(2)), columns = static_cast<int>(s.size(3)), n = n_actions();
    const float* x = s.data_ptr<float>();
    // The boards, then (with the mirror) their images: as many separate jobs for the threads
    const int64_t jobs = mirror_.defined() ? 2 * b : b;
    torch::Tensor l = torch::empty({jobs, n}), v = torch::empty({jobs});
    float *lp = l.data_ptr<float>(), *vp = v.data_ptr<float>();
    at::parallel_for(0, jobs, 1, [&](int64_t from, int64_t to) {
        for (int64_t k = from; k < to; ++k)
            sparse_net_.forward(x + k % b * size, rows, columns, k >= b, lp + k * n, vp + k);
    });
    if (!mirror_.defined()) return {l, v};
    torch::Tensor logits = torch::empty({b, n}), values = torch::empty({b});
    float *out = logits.data_ptr<float>(), *out_v = values.data_ptr<float>();
    const int64_t* mirror = mirror_.data_ptr<int64_t>();
    for (int64_t k = 0; k < b; ++k) {
        for (int a = 0; a < n; ++a) out[k * n + a] = (lp[k * n + a] + lp[(b + k) * n + mirror[a]]) / 2;
        out_v[k] = (vp[k] + vp[b + k]) / 2;
    }
    return {logits, values};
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
    if (sparse_) return forward_sparse(s);
    if (!mirror_.defined()) return trunk(s);
    auto [logits, values] = trunk(torch::cat({s, torch::flip(s, {-1})}));
    const int64_t b = s.size(0);
    logits = (logits.slice(0, 0, b) + logits.slice(0, b).index_select(1, mirror_)) / 2;
    values = (values.slice(0, 0, b) + values.slice(0, b)) / 2;
    return {logits, values};
}

void Network::set_judge(std::shared_ptr<const Network> net, std::vector<double> weights,
                        std::vector<int> cookie_planes) {
    if (net->n_actions() != 5 || weights.size() != 7 || net->in_planes() != in_planes())
        throw std::invalid_argument("Network::set_judge: a network of 5 outputs and 7 weights");
    judge_ = std::make_shared<const Judge>(Judge{std::move(net), std::move(weights),
                                                 std::move(cookie_planes)});
}

}  // namespace pacman
