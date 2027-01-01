'''
Games played by the C++ engine: the agent alone or with the search (MCTS), many games at once.
Python starts each game (its seed, the start position chosen from the agent's weights, as
pacman_batch.games_job does); the C++ engine plays it to its end.

    from cpp.play import CppPlayer
    player = CppPlayer(agent, ghost_model="exact", sims=100, lanes=32, chunk=32)
    records = player.play([range(0, 10), range(10, 20)], base_seed=16001)

The records are those of pacman_batch.games_job (lost, aborted, ghosts, power_cookies, cause,
moves) with the moves played and the search's counters of each game.
'''
import numpy as np
import torch

from cpp.build import load
from cpp import bridge


class CppPlayer:
    def __init__(self, agent, ghost_model=None, ghost_model_file=None, sims=100, horizon=10,
                 batch=1, lanes=32, chunk=None, device="cpu", stochastic=True, max_moves=800,
                 threads=1, label=False, max_seconds=0, progress_seconds=0, choose="visits",
                 count_once=False, untried="zero", sparse=False, penalty=None,
                 judge=None, judge_weights=None, exits="", clairvoyant=False,
                 escape=None, tolerance=0., walk=0.001, network=0.002,
                 power_moves=4, patience=500., hunt=0.003, plan=1, save=0.):
        '''
        agent: the A2C agent (its network and its environment).
        ghost_model: None (the agent alone), "exact" or "learned" (ghost_model_file: its .npz).
        sims, horizon, batch: as pacman_mcts.MCTS. choose: the move played after a search, the
        most visited ("visits", as pacman_mcts) or the one of highest mean value ("value", for
        searches in one wave, whose visits ignore the results). count_once: as pacman_mcts.MCTS
        (one visit per simulation for each node of its path; False: the earlier count). untried:
        as pacman_mcts.MCTS (the value of a move not yet tried, "zero" or "parent"). lanes: games
        at once. chunk: positions per network call (padded; None: one call per batch of
        requests). device: of the network.
        threads: CPU threads; each plays its share of the games with lanes / threads lanes and
        makes its own network calls (with a chunk, the games do not depend on it).
        label: the agent plays its own moves and the search labels the positions where it would
        be used (the records get label_states, label_targets, label_changed; Tools/teacher_data.py).
        max_seconds: > 0, no game is started after this time and the games in progress stop
        (their records have finished False; the games not started are left out).
        progress_seconds: > 0, the engine prints the games finished and the searches this often.
        sparse: on the CPU, the network of src/sparse_net.cpp (the same outputs up to rounding: a few
        games differ), about twice as fast with one lane per thread (lanes = threads).
        penalty: the penalty of a capture in the search's simulations (None: the game's, 35 in v2).
        judge: a file of Tools/judge.py, the network that judges the ends of the rollouts in place of
        the agent's value; judge_weights: "return", "win" or the 7 numbers of src/net.hpp.
        exits: where the exit rule is used (Tools/exit_rule.py; ExitRule in src/mcts.hpp), at the crossings:
        letters n (on the moves played without a search), r (on the agent's moves in the rollouts), both if
        the safe way has at least 0.3 times the probability of the agent's move; t (search also where a
        ghost can be at the end of the chosen way first and another way is safe). "": no rule.
        escape: the file of the escape table (cpp/escape.py); every move played is then chosen with it:
        tolerance > 0, a veto on the moves whose probability of escaping is more than 'tolerance' below the best
        one; tolerance = 0, the prices 'walk' and 'network' (with power_moves, patience and hunt: EscapeRule in
        src/escape.hpp).
        clairvoyant: the simulated ghosts make the real ghosts' coming moves (ghost_model "exact"): not a
        fair player, a measure of what a search of this size could gain at best.
        stochastic: the moves sampled when no ghost is in the game (pacman_play's default).
        '''
        self.pc = load()
        self.agent = agent
        sd = {k: v.detach().cpu() for k, v in agent.A2C.a2c_net.state_dict().items()}
        self.net = self.pc.Network(sd, device, sparse)
        if judge:
            self.set_judge(judge, judge_weights or "return", device, sparse)
        self.model = None
        if ghost_model == "learned":
            from ghost_model import GhostModel
            self.model = bridge.make_ghost_model(self.pc, GhostModel.load(ghost_model_file))
        elif ghost_model not in (None, "exact"):
            raise ValueError(f"The C++ search has no ghost model '{ghost_model}'")
        self.search = None
        if ghost_model is not None:
            s = self.pc.SearchConfig()
            s.n_simulations, s.horizon, s.batch = sims, horizon, batch
            if choose not in ("visits", "value"):
                raise ValueError(f"choose: 'visits' or 'value', not {choose!r}")
            s.choose_by_value = choose == "value"
            s.count_once = count_once
            if untried not in ("zero", "parent"):
                raise ValueError(f"untried: 'zero' or 'parent', not {untried!r}")
            s.untried_parent = untried == "parent"
            s.gamma = float(agent.A2C.gamma)
            if clairvoyant and ghost_model != "exact":
                raise ValueError("clairvoyant: only with the ghost model 'exact'")
            s.clairvoyant = clairvoyant
            if penalty is not None:
                s.extra_penalty = float(penalty + agent.pacman_envs[0].lose_reward)
            if "r" in exits:
                s.exits.where, s.exits.ratio = 1, 0.3
            if "t" in exits:
                s.trigger.where, s.trigger.ratio = 1, 0.
            self.search = s
        c = self.pc.PlayConfig()
        if "n" in exits:
            c.exits.where, c.exits.ratio = 1, 0.3
        if escape:
            from cpp.escape import load_table
            self.escape_table = load_table(agent.pacman_envs[0], escape, ghost_model_file)
            c.escape.table, c.escape.tolerance = self.escape_table, tolerance
            c.escape.walk, c.escape.network, c.escape.power_moves = walk, network, power_moves
            c.escape.patience, c.escape.hunt, c.escape.plan, c.escape.save = patience, hunt, plan, save
        c.n_frames, c.stochastic, c.max_moves = agent.n_frames, stochastic, max_moves
        c.reward_scale = float(agent.A2C.reward_scale)
        c.chunk, c.lanes, c.threads = chunk or 0, lanes, threads
        c.label, c.max_seconds = label, float(max_seconds)
        c.progress_seconds = float(progress_seconds)
        self.config = c
        self.stats = {"calls": 0, "positions": 0, "net_seconds": 0., "seconds": 0.}

    # "return": the discounted return learnt from the search's games, in game units (/ reward_scale).
    # "win": the end of the game, 30 if won and -35 if lost, and 0.8 for each cookie left to eat.
    JUDGES = {"return": (0, 0, 0, 0, 10, 0, 0), "win": (0, 0, 0, -65, 0, 0.8, 30)}

    def set_judge(self, path, weights, device="cpu", sparse=False):
        weights = self.JUDGES[weights] if isinstance(weights, str) else weights
        sd = torch.load(path, map_location="cpu", weights_only=True)
        n = self.agent.pacman_envs[0].feature_image.shape[-1]            # planes of one image
        last = sd["features.0.weight"].shape[1] - n                      # (the last image's planes)
        self.net.set_judge(self.pc.Network(sd, device, sparse), list(map(float, weights)),
                           [last + 1, last + 2])

    def starts(self, jobs, base_seed):
        '''
        The games of 'jobs' (lists of game numbers i, seeds base_seed + i) after their start,
        as games_job starts them: the start-position weights reset at each job.
        '''
        from pacman_play import set_seed
        agent, env = self.agent, self.agent.pacman_envs[0]
        out = []
        for games in jobs:
            agent.weights = np.ones_like(agent.weights)
            for i in games:
                set_seed(base_seed + i)
                torch_state = torch.get_rng_state() if self.config.stochastic else None
                agent.reset_episode()
                out.append((bridge.game_from_env(self.pc, env), torch_state))
        return out

    def play(self, jobs, base_seed):
        '''Play the games of 'jobs'; their records, in the order of the jobs.'''
        from pacman_play import loss_cause
        jobs = [list(j) for j in jobs]
        recs, stats = self.pc.play_games(self.net, self.starts(jobs, base_seed), self.config,
                                         self.search, self.model)
        for k in self.stats:
            self.stats[k] += stats[k]
        out = []
        k = 0
        for games in jobs:
            for i in games:
                r = recs[k]
                k += 1
                if not r["started"]:
                    continue
                cause = loss_cause(r["power_before"], r["died_on_pacman_move"]) if r["dead"] else None
                out.append({"game": i + 1, "seed": base_seed + i, "lost": r["dead"],
                            "aborted": r["aborted"], "ghosts": r["n_ghosts_in_game"],
                            "power_cookies": r["n_eaten_power_cookies"], "cause": cause,
                            "moves": r["moves"], "actions": r["actions"],
                            "searches": r["searches"], "changed": r["changed"], "exits": r["exits"],
                            "finished": r["finished"]})
                if self.config.label:
                    out[-1].update(states=r["label_states"], targets=r["label_targets"],
                                   label_changed=r["label_changed"], won=bool(r["finished"] and not r["dead"]
                                                                              and not r["aborted"]))
        return out
