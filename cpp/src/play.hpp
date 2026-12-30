// Games played by the agent, with or without the search, many at once (pacman_play.py's
// play_game_steps and pacman_batch.py's run_jobs): each game is a coroutine that stops at each
// request for the network; when every game waits, the positions of all the requests are
// evaluated in one batch, and each game goes on with its answer.
#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include <torch/torch.h>

#include "game.hpp"
#include "mcts.hpp"
#include "net.hpp"

namespace pacman {

// A game to play: its start (a reset game, with its random state) and the state of the torch
// generator that samples the agent's moves when all the ghosts are eaten (stochastic play).
struct GameStart {
    Game game;
    torch::Tensor torch_state;    // (empty: greedy play only)
    // To start in the middle of a game (Tools/lost_games.py): the agent's images before this
    // position, the oldest first (empty: the start of a game, whose first image is repeated),
    // and the moves to play first, instead of the agent's.
    std::vector<std::vector<float>> previous = {};
    std::vector<int> first = {};
};

// What play_game returns (Python computes the cause of a loss from power_before).
struct GameRecord {
    bool started = false;             // (a game not started before the deadline: false)
    bool finished = false;            // (a game stopped by the deadline: false)
    bool dead = false;
    bool aborted = false;
    bool died_on_pacman_move = false;
    int n_ghosts_in_game = 0;
    int n_eaten_power_cookies = 0;
    int moves = 0;
    double cumulated_reward = 0;
    std::vector<int> power_before;    // Pacman's power before each move
    std::vector<int> actions;         // the moves played
    long exits = 0;                  // moves changed by the exit rule (PlayConfig.exits)
    long searches = 0;                // searches made, and moves changed by the search
    long changed = 0;
    // With PlayConfig.label: the positions labelled by the search, one after the other: the
    // agent's state, the search's visit distribution over the actions, and whether the search's
    // most visited move leads to another cell than the agent's.
    std::vector<float> label_states;
    std::vector<float> label_targets;
    std::vector<std::uint8_t> label_changed;
};

struct PlayConfig {
    int n_frames = 2;
    bool stochastic = true;      // sample the moves when no ghost is in the game
    int max_moves = 800;
    double reward_scale = 0.1;   // the agent's: the values in game units are value / reward_scale
    int chunk = 0;               // positions per network call, padded (0: one call per batch)
    int lanes = 1;               // games at once (in all the threads together)
    int threads = 1;             // CPU threads, each with its share of the games and lanes
    ExitRule exits;              // the exit rule on the moves played without a search
    EscapeRule escape;           // the veto of the escape table, on every move played
    bool label = false;          // the agent plays its own moves; the search labels the positions
                                 // where it would be used (Tools/teacher_data.py)
    double max_seconds = 0;      // > 0: no game is started after this time, and the games in
                                 // progress are stopped (their records kept, unfinished)
    double progress_seconds = 0; // > 0: print the progress (to stderr) this often
};

// One game (play_game_steps): the agent's moves, changed by the search near the ghosts (or only
// labelled by it, with config.label). The record is written in *rec as the game goes.
// previous, first: as in GameStart.
Steps<bool> play_game(Game game, Search* search, PlayConfig config, GameRecord* rec,
                      std::vector<std::vector<float>> previous = {}, std::vector<int> first = {});

// The network's outputs for n states: (logits [n, actions], values [n]) on the CPU, the calls
// of exactly 'chunk' states if chunk > 0 (as pacman_batch.Evaluator).
std::pair<torch::Tensor, torch::Tensor> evaluate(const Network& net, const std::vector<float>& states,
                                                 int n, std::vector<int64_t> shape, int chunk);

// Counters of play_games: network calls, positions evaluated, seconds in the network (the
// calls, the copies to and from the device included) and in all.
struct PlayStats {               // (with threads: calls, positions and net_seconds summed)
    long calls = 0;
    long positions = 0;
    double net_seconds = 0;
    double seconds = 0;
};

// Answer the requests of the coroutines 'asks' (one network call for all their positions):
// gens[i], the generator of the sampled moves of asks[i] (a policy request, stochastic).
void answer_all(const Network& net, const std::vector<StepsFrame*>& asks,
                const std::vector<at::Generator*>& gens, const std::vector<int64_t>& shape, int chunk,
                double reward_scale, PlayStats* stats);

// The shape of a state: (n_frames * planes, rows - 2, columns - 2).
std::vector<int64_t> state_shape(const Game& game, int n_frames);

// One search on its own (MCTS.search with the evaluations of pacman_batch.Evaluator(chunk)).
std::vector<MoveStats> search_alone(const Network& net, Search& search, const Game& game,
                                    const Frames& frames, int n_frames, double reward_scale, int chunk);

// Play the games, config.lanes at a time, in config.threads threads (each plays its share of the
// games with its share of the lanes, and makes its own network calls); the records in the order
// of the games.
// search: the search's configuration (none: the agent alone); model: the simulated ghosts'
// model (nullptr: exact). Counters added to *stats if given.
std::vector<GameRecord> play_games(const Network& net, std::vector<GameStart> games, PlayConfig config,
                                   std::optional<SearchConfig> search,
                                   std::shared_ptr<const GhostModel> model, PlayStats* stats = nullptr);

}  // namespace pacman
