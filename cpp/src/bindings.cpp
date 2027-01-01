// The Python module pacman_cpp (built by cpp/build.py with torch.utils.cpp_extension).
// The conversions between the engine's state and Python objects are in cpp/bridge.py.
#include <torch/extension.h>
#include <pybind11/numpy.h>

#include "board.hpp"
#include "game.hpp"
#include "ghost_model.hpp"
#include "mcts.hpp"
#include "net.hpp"
#include "play.hpp"
#include "random.hpp"

namespace py = pybind11;
using namespace pacman;

static py::tuple to_py(const Cell& x) { return py::make_tuple(x.r, x.c); }
static Cell to_cell(const py::handle& t) {
    const auto s = t.cast<py::sequence>();
    return Cell{s[0].cast<int>(), s[1].cast<int>()};
}
static std::vector<Cell> to_cells(const py::handle& l) {
    std::vector<Cell> out;
    for (const auto& x : l) out.push_back(to_cell(x));
    return out;
}
static py::list to_py(const std::vector<Cell>& v) {
    py::list out;
    for (const Cell& x : v) out.append(to_py(x));
    return out;
}

static py::dict ghost_to_py(const Ghost& g) {
    py::dict d;
    d["id"] = g.id; d["pos"] = to_py(g.pos); d["heading"] = g.heading; d["age"] = g.age;
    d["aggressiveness"] = g.aggressiveness; d["edible"] = static_cast<int>(g.edible);
    d["eaten_at"] = g.eaten_at; d["eaten_pos"] = to_py(g.eaten_pos);
    return d;
}
static Ghost ghost_from_py(const py::dict& d) {
    Ghost g;
    g.id = d["id"].cast<int>(); g.pos = to_cell(d["pos"]); g.heading = d["heading"].cast<int>();
    g.age = d["age"].cast<int>(); g.aggressiveness = d["aggressiveness"].cast<double>();
    g.edible = static_cast<Edible>(d["edible"].cast<int>());
    g.eaten_at = d["eaten_at"].cast<int>(); g.eaten_pos = to_cell(d["eaten_pos"]);
    return g;
}
static std::vector<Ghost> ghosts_from_py(const py::handle& l) {
    std::vector<Ghost> out;
    for (const auto& d : l) out.push_back(ghost_from_py(d.cast<py::dict>()));
    return out;
}
static py::list ghosts_to_py(const std::vector<Ghost>& v) {
    py::list out;
    for (const Ghost& g : v) out.append(ghost_to_py(g));
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "The Pacman game and its search in C++ (see cpp/README.md)";

    py::class_<Board, std::shared_ptr<Board>>(m, "Board")
        .def(py::init<int, int, std::vector<int>>(), py::arg("rows"), py::arg("columns"), py::arg("grid"))
        .def_property_readonly("rows", &Board::rows)
        .def_property_readonly("columns", &Board::columns)
        .def("dist", [](const Board& b, py::tuple a, py::tuple z) {
            const Cell x = to_cell(a), y = to_cell(z);
            return static_cast<int>(b.dist(x.r, x.c, y.r, y.c));
        })
        .def("astar_path", [](const Board& b, py::tuple a, py::tuple z) {
            return to_py(b.astar_path(to_cell(a), to_cell(z)));
        })
        .def("chase_step", [](const Board& b, py::tuple a, py::tuple z) {
            return to_py(b.chase_step(to_cell(a), to_cell(z)));
        })
        .def("fill_chase_table", &Board::fill_chase_table)
        .def("set_house", [](Board& b, py::list house, py::tuple door) { b.set_house(to_cells(house), to_cell(door)); })
        .def("set_ghost_moves", [](Board& b, py::tuple x, py::list cells) { b.set_ghost_moves(to_cell(x), to_cells(cells)); });

    py::class_<Random>(m, "Random")
        .def(py::init<std::uint32_t>(), py::arg("seed") = 5489u)
        .def("seed", &Random::seed_with)
        .def("get_state", [](const Random& r) { return py::make_tuple(r.key(), r.pos()); })
        .def("set_state", &Random::set_state)
        .def("next_uint32", &Random::next_uint32)
        .def("random", &Random::next_double)
        .def("randint", &Random::randint)
        .def("binomial", &Random::binomial)
        .def("multinomial", &Random::multinomial);

    m.def("set_multinomial_skips_zero", [](bool v) { Random::multinomial_skips_zero = v; });
    m.def("multinomial_skips_zero", []() { return Random::multinomial_skips_zero; });

    py::class_<GhostModel, std::shared_ptr<GhostModel>>(m, "GhostModel")
        .def(py::init<int, int, std::vector<double>, std::vector<double>>(),
             py::arg("contexts"), py::arg("k"), py::arg("W"), py::arg("A"))
        .def("features", [](const GhostModel& gm, std::shared_ptr<Board> b, py::tuple pos, int heading,
                            py::tuple sit) {
            Situation s{to_cell(sit[0]), to_cell(sit[1]), sit[2].cast<bool>(), sit[3].cast<bool>()};
            std::vector<Cell> cells;
            std::vector<std::array<float, kFeatures>> X;
            gm.features(*b, to_cell(pos), heading, s, cells, X);
            py::array_t<float> out({static_cast<py::ssize_t>(X.size()), static_cast<py::ssize_t>(kFeatures)});
            for (std::size_t n = 0; n < X.size(); ++n)
                for (int f = 0; f < kFeatures; ++f) out.mutable_at(n, f) = X[n][f];
            return py::make_tuple(to_py(cells), out);
        })
        .def("probs", [](const GhostModel& gm, py::array_t<float> X, int ctx) {
            std::vector<std::array<float, kFeatures>> rows(X.shape(0));
            for (py::ssize_t n = 0; n < X.shape(0); ++n)
                for (int f = 0; f < kFeatures; ++f) rows[n][f] = X.at(n, f);
            return gm.probs(rows, ctx);
        })
        .def("set_routes", &GhostModel::set_routes, py::arg("modes"), py::arg("betas"), py::arg("rows"))
        .def("adjust", [](const GhostModel& gm, std::shared_ptr<Board> b, int ghost_id, py::tuple pos,
                          py::tuple sit, py::list cells, std::vector<double> p) {
            Situation s{to_cell(sit[0]), to_cell(sit[1]), sit[2].cast<bool>(), sit[3].cast<bool>()};
            gm.adjust(*b, ghost_id, to_cell(pos), s, to_cells(cells), p);
            return p;
        });

    py::class_<Network, std::shared_ptr<Network>>(m, "Network")
        .def(py::init([](const std::map<std::string, torch::Tensor>& sd, const std::string& device,
                         bool sparse) {
                 return std::make_shared<Network>(sd, torch::Device(device), sparse);
             }), py::arg("state_dict"), py::arg("device") = "cpu", py::arg("sparse") = false)
        .def("forward", [](const Network& n, const torch::Tensor& x) {
            auto [l, v] = n.forward(x);
            return py::make_tuple(l, v);
        })
        .def("set_judge", [](Network& n, std::shared_ptr<Network> judge, std::vector<double> weights,
                             std::vector<int> cookie_planes) {
            n.set_judge(std::move(judge), std::move(weights), std::move(cookie_planes));
        }, py::arg("judge"), py::arg("weights"), py::arg("cookie_planes"))
        .def_property_readonly("in_planes", &Network::in_planes)
        .def_property_readonly("n_actions", &Network::n_actions);

    py::class_<GameConfig, std::shared_ptr<GameConfig>>(m, "GameConfig")
        .def(py::init<>())
        .def_readwrite("max_power_credit", &GameConfig::max_power_credit)
        .def_readwrite("eat_cookie_reward", &GameConfig::eat_cookie_reward)
        .def_readwrite("eat_power_cookie_reward", &GameConfig::eat_power_cookie_reward)
        .def_readwrite("cookie_reward_with_power", &GameConfig::cookie_reward_with_power)
        .def_readwrite("power_cookie_ghost_bonus", &GameConfig::power_cookie_ghost_bonus)
        .def_readwrite("eat_ghost_reward", &GameConfig::eat_ghost_reward)
        .def_readwrite("living_cost", &GameConfig::living_cost)
        .def_readwrite("lose_reward", &GameConfig::lose_reward)
        .def_readwrite("win_reward", &GameConfig::win_reward)
        .def_readwrite("penalty_per_ghost", &GameConfig::penalty_per_ghost)
        .def_readwrite("ghost_respawn_delay", &GameConfig::ghost_respawn_delay)
        .def_readwrite("ghost_respawn_min_distance", &GameConfig::ghost_respawn_min_distance)
        .def_readwrite("ghost_keep_direction", &GameConfig::ghost_keep_direction)
        .def_readwrite("respawn_in_house", &GameConfig::respawn_in_house)
        .def_readwrite("ghost_house_exit_prob", &GameConfig::ghost_house_exit_prob)
        .def_readwrite("pacman_blocks_door", &GameConfig::pacman_blocks_door);

    py::class_<Game>(m, "Game")
        .def(py::init([](std::shared_ptr<Board> b, std::shared_ptr<GameConfig> c) {
            return Game(std::move(b), std::move(c));
        }))
        .def("step", &Game::step)
        .def("set_ghost_model", [](Game& g, std::shared_ptr<GhostModel> m) { g.set_ghost_model(std::move(m)); },
             py::arg("model").none(true))
        .def("target", [](const Game& g, int a) { return to_py(g.target(a)); })
        .def("copy", [](const Game& g) { return Game(g); })
        .def("feature_image", [](const Game& g) {
            const int h = g.board().rows() - 2, w = g.board().columns() - 2;
            py::array_t<float> out({g.n_planes(), h, w});
            g.feature_image(out.mutable_data());
            return out;
        })
        .def("get_rng_state", [](const Game& g) { return py::make_tuple(g.rng.key(), g.rng.pos()); })
        .def("set_rng_state", [](Game& g, const std::vector<std::uint32_t>& key, int pos) { g.rng.set_state(key, pos); })
        .def("get_state", [](const Game& g) {
            py::dict d;
            std::vector<Cell> cookies;
            for (int r = 0; r < g.board().rows(); ++r)
                for (int c = 0; c < g.board().columns(); ++c)
                    if (g.has_cookie(Cell{r, c})) cookies.push_back(Cell{r, c});
            d["n_ghosts"] = g.n_ghosts; d["pacman"] = to_py(g.pacman);
            d["pacman_heading"] = g.pacman_heading; d["cookies"] = to_py(cookies);
            d["power_cookies"] = to_py(g.power_cookies); d["power_credit"] = g.power_credit;
            d["n_steps"] = g.n_steps; d["n_eaten_power_cookies"] = g.n_eaten_power_cookies;
            d["n_ghosts_eaten"] = g.n_ghosts_eaten; d["end"] = g.end; d["dead"] = g.dead;
            d["died_on_pacman_move"] = g.died_on_pacman_move;
            d["cumulated_reward"] = g.cumulated_reward;
            d["ghosts"] = ghosts_to_py(g.ghosts); d["dead_ghosts"] = ghosts_to_py(g.dead_ghosts);
            d["house_ghosts"] = ghosts_to_py(g.house_ghosts);
            return d;
        })
        .def("set_state", [](Game& g, const py::dict& d) {
            g.n_ghosts = d["n_ghosts"].cast<int>(); g.pacman = to_cell(d["pacman"]);
            g.pacman_heading = d["pacman_heading"].cast<int>();
            g.cookie.assign(static_cast<std::size_t>(g.board().rows()) * g.board().columns(), 0);
            g.n_cookies = 0;
            for (const Cell& x : to_cells(d["cookies"])) {
                g.cookie[static_cast<std::size_t>(x.r) * g.board().columns() + x.c] = 1;
                ++g.n_cookies;
            }
            g.power_cookies = to_cells(d["power_cookies"]); g.power_credit = d["power_credit"].cast<int>();
            g.n_steps = d["n_steps"].cast<int>(); g.n_eaten_power_cookies = d["n_eaten_power_cookies"].cast<int>();
            g.n_ghosts_eaten = d["n_ghosts_eaten"].cast<int>(); g.end = d["end"].cast<bool>();
            g.dead = d["dead"].cast<bool>(); g.died_on_pacman_move = d["died_on_pacman_move"].cast<bool>();
            g.cumulated_reward = d["cumulated_reward"].cast<double>();
            g.ghosts = ghosts_from_py(d["ghosts"]); g.dead_ghosts = ghosts_from_py(d["dead_ghosts"]);
            g.house_ghosts = ghosts_from_py(d["house_ghosts"]);
        });
    py::class_<ExitRule>(m, "ExitRule")
        .def(py::init<>())
        .def_readwrite("where", &ExitRule::where)
        .def_readwrite("cells", &ExitRule::cells)
        .def_readwrite("margin", &ExitRule::margin)
        .def_readwrite("depth", &ExitRule::depth)
        .def_readwrite("ratio", &ExitRule::ratio);
    m.def("exit_rule", [](const Game& g, int action, const std::vector<float>& probs, const ExitRule& rule) {
        return exit_rule(g, action, probs.data(), rule);
    });

    py::class_<EscapeTable, std::shared_ptr<EscapeTable>>(m, "EscapeTable")
        .def(py::init([](const std::string& file, const py::object& cells, std::shared_ptr<GhostModel> model) {
            return std::make_shared<EscapeTable>(file, to_cells(cells), model);
        }))
        .def("escape", &EscapeTable::escape, py::arg("game"), py::arg("power_moves") = 1)
        .def("plan", &EscapeTable::plan, py::arg("game"), py::arg("steps"), py::arg("price"), py::arg("save") = 0.)
        .def("value", &EscapeTable::value);
    py::class_<EscapeRule>(m, "EscapeRule")
        .def(py::init<>())
        .def_property("table", [](const EscapeRule& r) { return std::const_pointer_cast<EscapeTable>(r.table); },
                      [](EscapeRule& r, std::shared_ptr<EscapeTable> t) { r.table = t; })
        .def_readwrite("tolerance", &EscapeRule::tolerance)
        .def_readwrite("walk", &EscapeRule::walk)
        .def_readwrite("network", &EscapeRule::network)
        .def_readwrite("power_moves", &EscapeRule::power_moves)
        .def_readwrite("patience", &EscapeRule::patience)
        .def_readwrite("hunt", &EscapeRule::hunt)
        .def_readwrite("plan", &EscapeRule::plan)
        .def_readwrite("save", &EscapeRule::save);
    m.def("escape_guide", &escape_guide);
    m.def("escape_rule", [](const Game& g, int action, const std::vector<float>& probs, const EscapeRule& rule) {
        return escape_rule(g, action, probs.data(), rule);
    });
    m.def("walk_left", [](const Game& g) { return walk_left(g, g.pacman); });

    py::class_<SearchConfig>(m, "SearchConfig")
        .def(py::init<>())
        .def_readwrite("n_simulations", &SearchConfig::n_simulations)
        .def_readwrite("horizon", &SearchConfig::horizon)
        .def_readwrite("radius", &SearchConfig::radius)
        .def_readwrite("batch", &SearchConfig::batch)
        .def_readwrite("choose_by_value", &SearchConfig::choose_by_value)
        .def_readwrite("count_once", &SearchConfig::count_once)
        .def_readwrite("untried_parent", &SearchConfig::untried_parent)
        .def_readwrite("exits", &SearchConfig::exits)
        .def_readwrite("trigger", &SearchConfig::trigger)
        .def_readwrite("extra_penalty", &SearchConfig::extra_penalty)
        .def_readwrite("clairvoyant", &SearchConfig::clairvoyant)
        .def_readwrite("c_puct", &SearchConfig::c_puct)
        .def_readwrite("value_scale", &SearchConfig::value_scale)
        .def_readwrite("virtual_loss", &SearchConfig::virtual_loss)
        .def_readwrite("gamma", &SearchConfig::gamma);

    py::class_<PlayConfig>(m, "PlayConfig")
        .def(py::init<>())
        .def_readwrite("n_frames", &PlayConfig::n_frames)
        .def_readwrite("stochastic", &PlayConfig::stochastic)
        .def_readwrite("max_moves", &PlayConfig::max_moves)
        .def_readwrite("reward_scale", &PlayConfig::reward_scale)
        .def_readwrite("chunk", &PlayConfig::chunk)
        .def_readwrite("lanes", &PlayConfig::lanes)
        .def_readwrite("threads", &PlayConfig::threads)
        .def_readwrite("exits", &PlayConfig::exits)
        .def_readwrite("escape", &PlayConfig::escape)
        .def_readwrite("label", &PlayConfig::label)
        .def_readwrite("max_seconds", &PlayConfig::max_seconds)
        .def_readwrite("progress_seconds", &PlayConfig::progress_seconds);

    // One search from 'game' (frames: the agent's last images, the oldest first); returns
    // {move: (visits, Q, prior)} as MCTS.search, and the search's counters.
    m.def("search", [](const Network& net, const Game& game, const std::vector<py::array_t<float>>& frames,
                       const SearchConfig& cfg, std::shared_ptr<GhostModel> model, double reward_scale,
                       int chunk) {
        Frames fr(static_cast<int>(frames.size()), std::vector<float>(frames[0].data(), frames[0].data() + frames[0].size()));
        for (std::size_t k = 1; k < frames.size(); ++k)
            fr.push(std::vector<float>(frames[k].data(), frames[k].data() + frames[k].size()));
        Search search(cfg, model);
        std::vector<MoveStats> stats;
        {
            py::gil_scoped_release release;
            stats = search_alone(net, search, game, fr, static_cast<int>(frames.size()), reward_scale, chunk);
        }
        py::dict out;
        for (const MoveStats& st : stats)
            out[py::int_(st.move)] = py::make_tuple(st.visits, st.q.v, st.prior.v);
        return out;
    }, py::arg("net"), py::arg("game"), py::arg("frames"), py::arg("config"), py::arg("model").none(true),
       py::arg("reward_scale"), py::arg("chunk") = 0);

    // Play the games (a list of (Game, torch generator state or None), and to start in the middle
    // of a game, the images before it and the first moves to play), config.lanes at a time;
    // search: a SearchConfig, or None for the agent alone. Returns (records, counters).
    m.def("play_games", [](const Network& net, const py::list& starts, const PlayConfig& cfg,
                           std::optional<SearchConfig> search, std::shared_ptr<GhostModel> model) {
        std::vector<GameStart> games;
        for (const auto& item : starts) {
            const auto t = item.cast<py::tuple>();
            GameStart gs{t[0].cast<Game>(), {}};
            if (!t[1].is_none()) gs.torch_state = t[1].cast<torch::Tensor>();
            if (t.size() > 2)
                for (const auto& im : t[2].cast<std::vector<py::array_t<float>>>())
                    gs.previous.emplace_back(im.data(), im.data() + im.size());
            if (t.size() > 3) gs.first = t[3].cast<std::vector<int>>();
            games.push_back(std::move(gs));
        }
        std::vector<GameRecord> recs;
        PlayStats st;
        {
            py::gil_scoped_release release;
            recs = play_games(net, std::move(games), cfg, search, model, &st);
        }
        py::list out;
        for (const GameRecord& r : recs) {
            py::dict d;
            d["dead"] = r.dead; d["aborted"] = r.aborted; d["died_on_pacman_move"] = r.died_on_pacman_move;
            d["n_ghosts_in_game"] = r.n_ghosts_in_game; d["n_eaten_power_cookies"] = r.n_eaten_power_cookies;
            d["moves"] = r.moves; d["cumulated_reward"] = r.cumulated_reward;
            d["power_before"] = r.power_before; d["actions"] = r.actions;
            d["exits"] = r.exits; d["searches"] = r.searches; d["changed"] = r.changed;
            d["started"] = r.started; d["finished"] = r.finished;
            if (cfg.label) {
                const py::ssize_t n = static_cast<py::ssize_t>(r.label_changed.size());
                py::array_t<float> states({n, static_cast<py::ssize_t>(n ? r.label_states.size() / n : 0)});
                std::copy(r.label_states.begin(), r.label_states.end(), states.mutable_data());
                py::array_t<float> targets({n, static_cast<py::ssize_t>(kActions)});
                std::copy(r.label_targets.begin(), r.label_targets.end(), targets.mutable_data());
                py::array_t<bool> changed(n);
                for (py::ssize_t k = 0; k < n; ++k) changed.mutable_data()[k] = r.label_changed[k] != 0;
                d["label_states"] = states; d["label_targets"] = targets; d["label_changed"] = changed;
            }
            out.append(d);
        }
        py::dict stats;
        stats["calls"] = st.calls; stats["positions"] = st.positions;
        stats["net_seconds"] = st.net_seconds; stats["seconds"] = st.seconds;
        return py::make_tuple(out, stats);
    }, py::arg("net"), py::arg("starts"), py::arg("config"), py::arg("search").none(true),
       py::arg("model").none(true));
}
