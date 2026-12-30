#include "play.hpp"

#include <cmath>
#include <numeric>
#include <ATen/CPUGeneratorImpl.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <exception>
#include <thread>

namespace pacman {

Steps<bool> play_game(Game game, Search* search, PlayConfig config, GameRecord* rec,
                      std::vector<std::vector<float>> previous, std::vector<int> first) {
    rec->started = true;
    const long s0 = search ? search->n_searches : 0, c0 = search ? search->n_changed : 0;
    Frames frames(config.n_frames, previous.empty() ? observation(game) : previous[0]);
    for (std::size_t k = 1; k < previous.size(); ++k) frames.push(std::move(previous[k]));
    if (!previous.empty()) frames.push(observation(game));
    while (!game.end) {
        int action;
        if (rec->actions.size() < first.size()) {
            action = first[rec->actions.size()];
        } else if (game.n_ghosts_in_game() > 0) {
            const Answer answer = co_await Ask{1, frames.state(), true, false};
            const long searches = search ? search->n_searches : 0;
            action = answer.move;
            if (search && config.label) {
                // The agent's move is played; the search only labels the position
                if (!game.ghosts.empty() && search->ghost_near(game) && Search::moves(game).size() > 1) {
                    std::vector<float> state = frames.state();
                    const std::vector<MoveStats> stats = co_await search->search(game, frames);
                    std::array<float, kActions> target{};
                    float total = 0.f;
                    for (const MoveStats& m : stats) target[m.move] = static_cast<float>(m.visits);
                    for (float x : target) total += x;          // (integers: exact in any order)
                    for (float& x : target) x /= total;
                    const MoveStats* best = &stats[0];
                    for (const MoveStats& m : stats)
                        if (m.visits > best->visits || (m.visits == best->visits && m.q > best->q)) best = &m;
                    rec->label_states.insert(rec->label_states.end(), state.begin(), state.end());
                    rec->label_targets.insert(rec->label_targets.end(), target.begin(), target.end());
                    rec->label_changed.push_back(game.target(best->move) == game.target(action) ? 0 : 1);
                }
            } else if (search) {
                action = co_await search->select_action(game, frames, action, answer.probs);
            }
            if (config.exits.where && !(search && search->n_searches > searches)) {
                const int chosen = exit_rule(game, action, answer.probs.data(), config.exits);
                rec->exits += chosen != action;
                action = chosen;
            }
            if (config.escape.table) {
                const int chosen = escape_rule(game, action, answer.probs.data(), config.escape);
                rec->exits += chosen != action;
                action = chosen;
            }
        } else {
            action = (co_await Ask{1, frames.state(), true, config.stochastic}).move;
        }
        rec->power_before.push_back(game.power_credit);
        rec->actions.push_back(action);
        game.step(action);
        frames.push(observation(game));
        rec->moves = game.n_steps;
        if (search) {
            rec->searches = search->n_searches - s0;
            rec->changed = search->n_changed - c0;
        }
        if (static_cast<int>(rec->actions.size()) > config.max_moves) {
            rec->aborted = true;
            break;
        }
    }
    rec->dead = game.dead;
    rec->died_on_pacman_move = game.died_on_pacman_move;
    rec->n_ghosts_in_game = game.n_ghosts_in_game();
    rec->n_eaten_power_cookies = game.n_eaten_power_cookies;
    rec->moves = game.n_steps;
    rec->cumulated_reward = game.cumulated_reward;
    rec->finished = true;
    co_return true;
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

namespace {

// The values of the positions at the ends of the rollouts, from the network's judge.
void judge_leaves(const Network& net, const std::vector<StepsFrame*>& asks,
                  const std::vector<int64_t>& shape, int chunk, PlayStats* stats) {
    const Network::Judge& judge = *net.judge();
    const std::size_t plane = static_cast<std::size_t>(shape[1] * shape[2]);
    const std::size_t state_size = static_cast<std::size_t>(shape[0]) * plane;
    std::vector<float> states;
    for (StepsFrame* f : asks)
        if (f->request.leaf) states.insert(states.end(), f->request.states.begin(), f->request.states.end());
    if (states.empty()) return;
    const int total = static_cast<int>(states.size() / state_size);
    std::vector<double> cookies(total, 0.);
    for (int k = 0; k < total; ++k)
        for (int p : judge.cookie_planes) {
            const float* x = states.data() + k * state_size + p * plane;
            cookies[k] += std::accumulate(x, x + plane, 0.);
        }
    const auto t0 = std::chrono::steady_clock::now();
    const torch::Tensor out = evaluate(*judge.net, states, total, shape, chunk).first.contiguous();
    if (stats) {
        stats->calls += 1;
        stats->positions += total;
        stats->net_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    const float* o = out.data_ptr<float>();
    const std::vector<double>& w = judge.weights;
    int k = 0;
    for (StepsFrame* f : asks) {
        if (!f->request.leaf) continue;
        for (float& value : f->answer.values) {
            double v = w[4] * o[5 * k + 4] + w[5] * cookies[k] + w[6];
            for (int i = 0; i < 4; ++i) v += w[i] / (1. + std::exp(-static_cast<double>(o[5 * k + i])));
            value = static_cast<float>(v);
            ++k;
        }
    }
}

}  // namespace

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
            f->answer.probs.assign(P + static_cast<std::size_t>(a) * n_actions,
                                   P + static_cast<std::size_t>(b) * n_actions);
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
    if (net.judge()) judge_leaves(net, asks, shape, chunk, stats);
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
    Steps<bool> steps;
    int game = -1;
    at::Generator gen;
};

using Clock = std::chrono::steady_clock;

// Progress of play_games (PlayConfig.progress_seconds): the games finished and the searches made
// in all the threads, printed by the first thread.
struct Progress {
    std::atomic<long> games{0};
    std::atomic<long> searches{0};
    Clock::time_point t0;
    double every = 0;
};

// The games of one thread, played config.lanes at a time, each writing its record in *outs[i].
// After the deadline, no game is started and the games in progress are left where they are
// (their records hold what they did so far; finished stays false).
void play_lanes(const Network& net, std::vector<GameStart> games, std::vector<GameRecord*> outs,
                PlayConfig config, std::optional<SearchConfig> search,
                std::shared_ptr<const GhostModel> model, PlayStats* stats,
                std::optional<Clock::time_point> deadline, Progress* progress, bool reporter) {
    const int n_games = static_cast<int>(games.size());
    if (n_games == 0) return;
    const std::vector<int64_t> shape = state_shape(games[0].game, config.n_frames);
    auto late = [&] { return deadline && Clock::now() >= *deadline; };

    std::vector<Lane> lanes;
    for (int k = 0; k < std::max(1, config.lanes); ++k)
        lanes.push_back(Lane{Search(search.value_or(SearchConfig{}), model), {}, -1, {}});
    int next = 0;
    std::vector<Lane*> running;

    // Start the lane's next game (or none), run it until its first request
    auto start = [&](Lane& lane) {
        while (next < n_games && !late()) {
            lane.game = next++;
            GameStart& gs = games[lane.game];
            lane.gen = at::make_generator<at::CPUGeneratorImpl>();
            if (gs.torch_state.defined()) lane.gen.set_state(gs.torch_state);
            lane.steps = play_game(std::move(gs.game), search ? &lane.search : nullptr, config,
                                   outs[lane.game], std::move(gs.previous), std::move(gs.first));
            lane.steps.advance();
            if (!lane.steps.done()) return true;
            lane.steps.take();
        }
        lane.game = -1;
        return false;
    };
    for (Lane& lane : lanes)
        if (start(lane)) running.push_back(&lane);
    auto next_report = Clock::now() + std::chrono::duration_cast<Clock::duration>(
                                          std::chrono::duration<double>(progress->every));

    while (!running.empty() && !late()) {
        if (reporter && progress->every > 0 && Clock::now() >= next_report) {
            const double m = std::chrono::duration<double>(Clock::now() - progress->t0).count() / 60;
            std::fprintf(stderr, "[%.0f min] %ld games finished, %ld searches\n", m,
                         progress->games.load(), progress->searches.load());
            std::fflush(stderr);
            next_report += std::chrono::duration_cast<Clock::duration>(
                std::chrono::duration<double>(progress->every));
        }
        std::vector<StepsFrame*> asks;
        std::vector<at::Generator*> gens;
        for (Lane* lane : running) {
            asks.push_back(lane->steps.asking());
            gens.push_back(&lane->gen);
        }
        answer_all(net, asks, gens, shape, config.chunk, config.reward_scale, stats);
        std::vector<Lane*> still;
        for (Lane* lane : running) {
            const long before = outs[lane->game]->searches;
            lane->steps.advance();
            progress->searches += outs[lane->game]->searches - before;
            if (lane->steps.done()) {
                lane->steps.take();
                ++progress->games;
                if (!start(*lane)) continue;
            }
            still.push_back(lane);
        }
        running = std::move(still);
    }
}

}  // namespace

std::vector<GameRecord> play_games(const Network& net, std::vector<GameStart> games, PlayConfig config,
                                   std::optional<SearchConfig> search,
                                   std::shared_ptr<const GhostModel> model, PlayStats* stats) {
    const auto t0 = Clock::now();
    std::optional<Clock::time_point> deadline;
    if (config.max_seconds > 0)
        deadline = t0 + std::chrono::duration_cast<Clock::duration>(
                            std::chrono::duration<double>(config.max_seconds));
    const int n_games = static_cast<int>(games.size());
    const int T = std::max(1, std::min(config.threads, n_games));
    std::vector<GameRecord> records(n_games);
    if (n_games == 0) return records;
    Progress progress;
    progress.t0 = t0;
    progress.every = config.progress_seconds;
    if (T == 1) {
        std::vector<GameRecord*> outs;
        for (auto& r : records) outs.push_back(&r);
        play_lanes(net, std::move(games), outs, config, search, model, stats, deadline, &progress, true);
    } else {
        // The ghosts' chase table is filled once before the threads share it (it is filled
        // lazily otherwise: correct, but each thread would compute the same paths)
        games[0].game.board().fill_chase_table();
        // Thread t plays the games t, t + T, t + 2T, ... with its share of the lanes
        std::vector<std::vector<GameStart>> parts(T);
        std::vector<std::vector<GameRecord*>> outs(T);
        for (int i = 0; i < n_games; ++i) {
            parts[i % T].push_back(std::move(games[i]));
            outs[i % T].push_back(&records[i]);
        }
        PlayConfig c = config;
        c.lanes = std::max(1, (config.lanes + T - 1) / T);
        std::vector<PlayStats> st(T);
        std::vector<std::exception_ptr> errors(T);
        std::vector<std::thread> threads;
        for (int t = 0; t < T; ++t)
            threads.emplace_back([&, t] {
                try {
                    play_lanes(net, std::move(parts[t]), outs[t], c, search, model, &st[t], deadline,
                               &progress, t == 0);
                } catch (...) {
                    errors[t] = std::current_exception();
                }
            });
        for (auto& th : threads) th.join();
        for (int t = 0; t < T; ++t)
            if (errors[t]) std::rethrow_exception(errors[t]);
        if (stats)
            for (int t = 0; t < T; ++t) {
                stats->calls += st[t].calls;
                stats->positions += st[t].positions;
                stats->net_seconds += st[t].net_seconds;
            }
    }
    if (stats) stats->seconds += std::chrono::duration<double>(Clock::now() - t0).count();
    return records;
}

}  // namespace pacman
