#include "play.hpp"

#include <ATen/CPUGeneratorImpl.h>
#include <chrono>
#include <exception>
#include <thread>

namespace pacman {

Steps<GameRecord> play_game(Game game, Search* search, PlayConfig config) {
    GameRecord rec;
    const long s0 = search ? search->n_searches : 0, c0 = search ? search->n_changed : 0;
    Frames frames(config.n_frames, observation(game));
    while (!game.end) {
        int action;
        if (game.n_ghosts_in_game() > 0) {
            action = (co_await Ask{1, frames.state(), true, false}).move;
            if (search) action = co_await search->select_action(game, frames, action);
        } else {
            action = (co_await Ask{1, frames.state(), true, config.stochastic}).move;
        }
        rec.power_before.push_back(game.power_credit);
        rec.actions.push_back(action);
        game.step(action);
        frames.push(observation(game));
        if (static_cast<int>(rec.actions.size()) > config.max_moves) {
            rec.aborted = true;
            break;
        }
    }
    rec.dead = game.dead;
    rec.died_on_pacman_move = game.died_on_pacman_move;
    rec.n_ghosts_in_game = game.n_ghosts_in_game();
    rec.n_eaten_power_cookies = game.n_eaten_power_cookies;
    rec.moves = game.n_steps;
    rec.cumulated_reward = game.cumulated_reward;
    if (search) {
        rec.searches = search->n_searches - s0;
        rec.changed = search->n_changed - c0;
    }
    co_return rec;
}

std::pair<torch::Tensor, torch::Tensor> evaluate(const Network& net, const std::vector<float>& states,
                                                 int n, std::vector<int64_t> shape, int chunk) {
    shape.insert(shape.begin(), n);
    // (from_blob does not copy: 'states' outlives the calls)
    const torch::Tensor x = torch::from_blob(const_cast<float*>(states.data()), shape, torch::kFloat32);
    if (chunk <= 0) {
        auto [l, v] = net.forward(x);
        return {l.cpu(), v.reshape(-1).cpu()};
    }
    std::vector<torch::Tensor> ls, vs;
    for (int k = 0; k < n; k += chunk) {
        torch::Tensor part = x.slice(0, k, std::min(k + chunk, n));
        const int m = static_cast<int>(part.size(0));
        if (m < chunk) {
            std::vector<int64_t> pad = shape;
            pad[0] = chunk - m;
            part = torch::cat({part, torch::zeros(pad, part.options())});
        }
        auto [l, v] = net.forward(part);
        ls.push_back(l.slice(0, 0, m).cpu());
        vs.push_back(v.reshape(-1).slice(0, 0, m).cpu());
    }
    return {torch::cat(ls), torch::cat(vs)};
}

void answer_all(const Network& net, const std::vector<StepsFrame*>& asks,
                const std::vector<at::Generator*>& gens, const std::vector<int64_t>& shape, int chunk,
                double reward_scale, PlayStats* stats) {
    const std::size_t state_size = static_cast<std::size_t>(shape[0] * shape[1] * shape[2]);
    std::vector<float> states;
    std::vector<std::pair<int, int>> slices;
    for (StepsFrame* f : asks) {
        const Ask& r = f->request;
        const int a = static_cast<int>(states.size() / state_size);
        states.insert(states.end(), r.states.begin(), r.states.end());
        slices.emplace_back(a, a + r.n);
    }
    const int total = static_cast<int>(states.size() / state_size);
    const auto t0 = std::chrono::steady_clock::now();
    auto [logits, values] = evaluate(net, states, total, shape, chunk);
    if (stats) {
        stats->calls += 1;
        stats->positions += total;
        stats->net_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    const torch::Tensor probs = torch::softmax(logits, 1).contiguous();
    const float* P = probs.data_ptr<float>();
    const torch::Tensor vals = values.contiguous();
    const float* V = vals.data_ptr<float>();
    const int n_actions = static_cast<int>(logits.size(1));
    const float scale = static_cast<float>(reward_scale);   // (numpy: a float32 array / a float)

    for (std::size_t i = 0; i < asks.size(); ++i) {
        StepsFrame* f = asks[i];
        const auto [a, b] = slices[i];
        if (f->request.policy) {
            const torch::Tensor row = logits.slice(0, a, a + 1);
            if (f->request.stochastic) {
                // (as Categorical(logits=row).sample(), with the game's own generator)
                const torch::Tensor l = row - row.logsumexp(-1, true);
                const torch::Tensor p = torch::softmax(l, -1);
                f->answer.move = static_cast<int>(
                    at::multinomial(p, 1, true, *gens[i]).index({0, 0}).item<int64_t>());
            } else {
                f->answer.move = static_cast<int>(row.argmax(1).index({0}).item<int64_t>());
            }
        } else {
            f->answer.probs.assign(P + static_cast<std::size_t>(a) * n_actions,
                                   P + static_cast<std::size_t>(b) * n_actions);
            f->answer.values.resize(b - a);
            for (int j = a; j < b; ++j) f->answer.values[j - a] = V[j] / scale;
        }
    }
}

std::vector<int64_t> state_shape(const Game& game, int n_frames) {
    return {static_cast<int64_t>(n_frames) * game.n_planes(), game.board().rows() - 2,
            game.board().columns() - 2};
}

std::vector<MoveStats> search_alone(const Network& net, Search& search, const Game& game,
                                    const Frames& frames, int n_frames, double reward_scale, int chunk) {
    Steps<std::vector<MoveStats>> steps = search.search(game, frames);
    const std::vector<int64_t> shape = state_shape(game, n_frames);
    steps.advance();
    while (!steps.done()) {
        answer_all(net, {steps.asking()}, {nullptr}, shape, chunk, reward_scale, nullptr);
        steps.advance();
    }
    return steps.take();
}

namespace {

struct Lane {
    Search search;
    Steps<GameRecord> steps;
    int game = -1;
    at::Generator gen;
};

}  // namespace

namespace {

// The games of one thread, played config.lanes at a time.
std::vector<GameRecord> play_lanes(const Network& net, std::vector<GameStart> games, PlayConfig config,
                                   std::optional<SearchConfig> search,
                                   std::shared_ptr<const GhostModel> model, PlayStats* stats) {
    const int n_games = static_cast<int>(games.size());
    std::vector<GameRecord> records(n_games);
    if (n_games == 0) return records;
    const std::vector<int64_t> shape = state_shape(games[0].game, config.n_frames);

    std::vector<Lane> lanes;
    for (int k = 0; k < std::max(1, config.lanes); ++k)
        lanes.push_back(Lane{Search(search.value_or(SearchConfig{}), model), {}, -1, {}});
    int next = 0;
    std::vector<Lane*> running;

    // Start the lane's next game (or none), run it until its first request
    auto start = [&](Lane& lane) {
        while (next < n_games) {
            lane.game = next++;
            GameStart& gs = games[lane.game];
            lane.gen = at::make_generator<at::CPUGeneratorImpl>();
            if (gs.torch_state.defined()) lane.gen.set_state(gs.torch_state);
            lane.steps = play_game(std::move(gs.game), search ? &lane.search : nullptr, config);
            lane.steps.advance();
            if (!lane.steps.done()) return true;
            records[lane.game] = lane.steps.take();
        }
        lane.game = -1;
        return false;
    };
    for (Lane& lane : lanes)
        if (start(lane)) running.push_back(&lane);

    while (!running.empty()) {
        std::vector<StepsFrame*> asks;
        std::vector<at::Generator*> gens;
        for (Lane* lane : running) {
            asks.push_back(lane->steps.asking());
            gens.push_back(&lane->gen);
        }
        answer_all(net, asks, gens, shape, config.chunk, config.reward_scale, stats);
        std::vector<Lane*> still;
        for (Lane* lane : running) {
            lane->steps.advance();
            if (lane->steps.done()) {
                records[lane->game] = lane->steps.take();
                if (!start(*lane)) continue;
            }
            still.push_back(lane);
        }
        running = std::move(still);
    }
    return records;
}

}  // namespace

std::vector<GameRecord> play_games(const Network& net, std::vector<GameStart> games, PlayConfig config,
                                   std::optional<SearchConfig> search,
                                   std::shared_ptr<const GhostModel> model, PlayStats* stats) {
    const auto t0 = std::chrono::steady_clock::now();
    const int n_games = static_cast<int>(games.size());
    const int T = std::max(1, std::min(config.threads, n_games));
    std::vector<GameRecord> records(n_games);
    if (n_games == 0) return records;
    if (T == 1) {
        records = play_lanes(net, std::move(games), config, search, model, stats);
    } else {
        // The ghosts' chase table is filled once before the threads share it (it is filled
        // lazily otherwise: correct, but each thread would compute the same paths)
        games[0].game.board().fill_chase_table();
        // Thread t plays the games t, t + T, t + 2T, ... with its share of the lanes
        std::vector<std::vector<GameStart>> parts(T);
        for (int i = 0; i < n_games; ++i) parts[i % T].push_back(std::move(games[i]));
        PlayConfig c = config;
        c.lanes = std::max(1, (config.lanes + T - 1) / T);
        std::vector<std::vector<GameRecord>> out(T);
        std::vector<PlayStats> st(T);
        std::vector<std::exception_ptr> errors(T);
        std::vector<std::thread> threads;
        for (int t = 0; t < T; ++t)
            threads.emplace_back([&, t] {
                try {
                    out[t] = play_lanes(net, std::move(parts[t]), c, search, model, &st[t]);
                } catch (...) {
                    errors[t] = std::current_exception();
                }
            });
        for (auto& th : threads) th.join();
        for (int t = 0; t < T; ++t)
            if (errors[t]) std::rethrow_exception(errors[t]);
        for (int t = 0; t < T; ++t) {
            for (std::size_t k = 0; k < out[t].size(); ++k) records[t + k * T] = std::move(out[t][k]);
            if (stats) {
                stats->calls += st[t].calls;
                stats->positions += st[t].positions;
                stats->net_seconds += st[t].net_seconds;
            }
        }
    }
    if (stats) stats->seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return records;
}

}  // namespace pacman
