'''
The search at play time (pacman_play.py --realtime): the fair tree search of pacman_mcts.MCTS, run
by the C++ engine, with as many simulations as this computer can do between two moves.

    search = LiveSearch(agent, "Trainings/ghost_model_v3.npz", budget=0.12)
    search.calibrate()                      # a few seconds: measures the time per simulation
    move = search.select_action(env, agent.frame_stacks[0], agent_move)     # as MCTS

The simulations run one at a time: each uses the results of the ones before. (In waves, 25 simulations
won no more games than 10 one at a time: see README.md, "How many simulations for real time?".)
'''
import os
import time
import numpy as np
import torch
from pacman_mcts import MCTS
from cpp import bridge
from cpp.build import load


class LiveSearch(MCTS):
    MIN_SIMULATIONS = 5     # below, the agent plays alone (fewer than 10 were never evaluated)
    MAX_SIMULATIONS = 100   # above, the search gained little (400 against 100: +1 point, p = 0.57)

    MARGIN = 0.8            # share of the budget planned for the search: between the drawings of a
                            # displayed game, the searches measured 20% slower than in calibrate()

    def __init__(self, agent, ghost_model_file, budget, n_simulations=10, horizon=10, radius=6):
        '''
        agent: an A2C_PacmanAgent. ghost_model_file: the learnt model of the ghosts (.npz).
        budget: seconds between two moves. n_simulations: per search, until calibrate() sets it.
        horizon, radius: as MCTS. The visits are counted once and a move not yet tried is worth the
        mean value of its parent (count_once=True, untried="parent").
        '''
        super().__init__(agent, n_simulations=n_simulations, horizon=horizon, radius=radius,
                         ghost_model="learned", ghost_model_file=ghost_model_file,
                         count_once=True, untried="parent")
        self.budget = budget
        self.pc = load()
        state = {k: v.detach().cpu() for k, v in agent.A2C.a2c_net.state_dict().items()}
        self.net = self.pc.Network(state, "cpu")
        self.model = bridge.make_ghost_model(self.pc, self.learned)
        self.times = []                     # seconds of each search of the games

    def _config(self):
        c = self.pc.SearchConfig()
        c.n_simulations, c.horizon, c.radius = self.n_simulations, self.horizon, self.radius
        c.c_puct, c.gamma, c.value_scale = self.c_puct, self.gamma, self.value_scale
        c.count_once, c.untried_parent = True, True
        return c

    def search_steps(self, env, frames):
        '''As MCTS.search_steps, but the engine evaluates the network itself: nothing is yielded.'''
        t = time.perf_counter()
        r = self.pc.search(self.net, bridge.game_from_env(self.pc, env), list(frames), self._config(),
                           self.model, self.reward_scale, 0)
        self.times.append(time.perf_counter() - t)
        self.n_searches += 1
        self.last = {int(m): v for m, v in r.items()}
        return self.last
        yield                               # (makes this function a generator)

    def select_action_steps(self, env, frames, agent_action):
        if self.n_simulations < 1:
            return agent_action
        return (yield from super().select_action_steps(env, frames, agent_action))

    def _positions(self, n):
        '''n positions near a ghost (copies of the game and of the agent's frames), one move in three.'''
        env, agent, found, moves = self.agent.pacman_envs[0], self.agent, [], 0
        while len(found) < n:
            agent.reset_episode()
            state = agent.current_state[0]
            while not env.end and len(found) < n:
                if moves % 3 == 0 and env.ghosts and self.ghost_near(env) and len(self._moves(env)) > 1:
                    found.append((env.clone(), [f.copy() for f in agent.frame_stacks[0]]))
                env.step(agent.actions[agent.select_action(state)[0]])
                state = agent.observe(0)
                moves += 1
        return found

    def calibrate(self, positions=12):
        '''
        Measure the time per simulation on this computer, with the network on 1, 2, 4... cores, keep
        the fastest number of cores and set the number of simulations that fits in the budget (0: too
        slow, the agent plays alone). Returns (cores, milliseconds per simulation, simulations).
        '''
        weights = self.agent.weights.copy()             # (the games played here change them)
        python_state = np.random.get_state()
        games = self._positions(positions)
        cores, k = [], 1
        while k <= (os.cpu_count() or 1):
            cores.append(k)
            k *= 2
        self.n_simulations, best = 10, None
        for k in cores:
            torch.set_num_threads(k)
            run = lambda env, frames: self.search(env, frames)
            for g in games[:3]:                         # (the first calls are slower)
                run(*g)
            self.times = []
            for g in games:
                run(*g)
            # a slow search rather than the mean one: 9 searches out of 10 are faster
            t = float(np.quantile(self.times, 0.9)) / self.n_simulations
            if best is None or t < best[1]:
                best = (k, t)
        torch.set_num_threads(best[0])
        n = int(self.MARGIN * self.budget / best[1])
        self.n_simulations = 0 if n < self.MIN_SIMULATIONS else min(n, self.MAX_SIMULATIONS)
        self.times, self.n_searches, self.n_changed = [], 0, 0
        self.agent.weights = weights
        np.random.set_state(python_state)
        return best[0], 1000 * best[1], self.n_simulations

    def report(self):
        '''One line on the times of the searches made since calibrate().'''
        if not self.times:
            return "No search was made."
        t = np.array(self.times)
        return (f"Time per search: {1000 * t.mean():.0f} ms on average, {1000 * t.max():.0f} ms at most; "
                f"{100 * np.mean(t > self.budget):.1f}% of the searches took more than the "
                f"{1000 * self.budget:.0f} ms of a move")
