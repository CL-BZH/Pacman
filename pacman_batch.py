'''
Many games at once with one network: the games' requests for the network are evaluated together.

The search (pacman_mcts.py) needs about a thousand network evaluations per move, one after the
other, each of a single position; on a CPU a call costs about as much for one position as for
several, and on a GPU a call of a few hundred positions costs about as much as one. Here many
games are played at once, like a "simul" in a chess exhibition: each game runs as a generator
(pacman_play.play_game_steps, MCTS.search_steps) that stops at each request for the network;
when every game is waiting, the positions of all the requests are evaluated in one call, and
each game receives its answer and goes on to its next request.

Each game keeps its own random numbers, so it draws the same ones as when it is played alone:
    - numpy's global generator (the ghosts, the start positions) is saved when a game asks for
      its move ("policy") and restored when it gets it. The search does not need it to be kept
      across its own requests ("eval"): it saves the game's generator when it starts, gives each
      simulation its own state before using it, and restores the game's generator at its end
      (MCTS.search_steps). A generator that yields "eval" requests must do the same.
    - torch's generator samples the agent's moves when it plays stochastically: games_job gives
      each game its own (agent.torch_generator), seeded as the game's seed seeds torch's.
    - Python's generator is used only when a game starts (the board), before its first request.
The only possible difference with the games played one by one is the network's
arithmetic: the CPU kernels change with the number of positions of a call, which changes the
last digits of the outputs and, rarely, a decision. With Evaluator(chunk=K), every call has
exactly K positions (the last group padded), so the outputs of a position do not depend on the
others: the games are then the same whatever the number of games played at once (checked by
tests/test_pacman.py), though not bit for bit those of play_game (one position per call).

Usage: Tools/mcts_eval.py --lanes N (the games of the evaluation, N at a time).
'''
import copy
from collections import deque
import numpy as np
import torch
from pacman_play import play_game_steps, set_seed


class Evaluator:
    '''
    The network's outputs (logits, values; CPU tensors) for a batch of states (N, C, H, W).
    chunk: if set, the forward passes have exactly 'chunk' states (the last one padded with
    zeros), so that the outputs of a state do not depend on the other states of the batch.
    '''

    def __init__(self, net, device, chunk=None):
        self.net, self.device, self.chunk = net, device, chunk
        self.n_calls = 0
        self.n_states = 0

    @torch.no_grad()
    def __call__(self, states):
        n = len(states)
        self.n_calls += 1
        self.n_states += n
        x = torch.from_numpy(states)
        if self.chunk is None:
            logits, values = self.net(x.to(self.device, dtype=torch.float32))
            return logits.cpu(), values.view(-1).cpu()
        out_l, out_v = [], []
        for k in range(0, n, self.chunk):
            part = x[k:k + self.chunk]
            if len(part) < self.chunk:
                part = torch.cat([part, part.new_zeros((self.chunk - len(part),) + part.shape[1:])])
            logits, values = self.net(part.to(self.device, dtype=torch.float32))
            m = min(self.chunk, n - k)
            out_l.append(logits[:m].cpu())
            out_v.append(values.view(-1)[:m].cpu())
        return torch.cat(out_l), torch.cat(out_v)


def lane_player(env_config, agent, search_factory=None):
    '''
    A player for one lane: its own environment and its own copy of the agent's per-game state
    (the network is shared), and its own search (search_factory(agent), or None).
    '''
    from pacman_env import PacmanEnvironment
    env = PacmanEnvironment(env_config)
    a = copy.copy(agent)               # (shares the network, the actions, the configuration)
    a.pacman_envs = [env]
    a.n_envs = 1
    a.weights = np.ones_like(agent.weights)
    a.frame_stacks = [deque(maxlen=agent.n_frames)]
    a.current_state = [None]
    a.episode_rewards = []
    search = search_factory(a) if search_factory is not None else None
    return env, a, search


def games_job(games, base_seed, stockastic=True, max_moves=800):
    '''
    A job of run_jobs: the games of numbers 'games' (seeds base_seed + i), played in order by one
    lane as pacman_play.play_games plays them (the start-position weights reset once, before the
    first game). Returns the records of play_games, and the search's counters of these games.
    '''
    def steps(env, agent, search):
        agent.weights = np.ones_like(agent.weights)
        s0 = (search.n_searches, search.n_changed) if search is not None else (0, 0)
        records = []
        for i in games:
            weights = agent.weights.copy()
            set_seed(base_seed + i)
            # The game's own generator for its sampled moves (the global one, seeded by the game)
            agent.torch_generator = torch.Generator()
            agent.torch_generator.set_state(torch.get_rng_state())
            lost, aborted, n_ghost, n_power, cause = yield from play_game_steps(
                env, agent, stockastic, max_moves, search)
            records.append({"game": i + 1, "seed": base_seed + i, "lost": lost, "aborted": aborted,
                            "ghosts": n_ghost, "power_cookies": n_power, "cause": cause,
                            "moves": env.n_steps, "weights": weights if lost else None})
        counters = ((search.n_searches - s0[0], search.n_changed - s0[1])
                    if search is not None else (0, 0))
        return records, counters
    return steps


class _Lane:
    __slots__ = ("player", "job", "steps", "request", "rng")

    def __init__(self, player):
        self.player = player
        self.job = None


def run_jobs(players, jobs, evaluate, reward_scale):
    '''
    Run the jobs (functions job(env, agent, search) returning a generator, as games_job), as
    many at once as there are players (lanes), evaluating the requests of all the running jobs
    together with evaluate(states) -> (logits, values) (an Evaluator).
    reward_scale: the agent's reward scale (the search's values are in game units).
    Yields (job index, result) as the jobs end (not in order).
    '''
    pending = iter(enumerate(jobs))
    lanes = [_Lane(p) for p in players]
    running = []

    def advance(lane, answer=None, first=False):
        '''Run the lane's job until its next request; start the next job when it ends.'''
        while True:
            try:
                lane.request = next(lane.steps) if first else lane.steps.send(answer)
                if lane.request[0] == "policy":
                    lane.rng = np.random.get_state()   # (see the module description)
                return None
            except StopIteration as end:
                done = (lane.job, end.value)
                nxt = next(pending, None)
                if nxt is None:
                    lane.job = None
                    return done
                lane.job, job = nxt
                lane.steps = job(*lane.player)
                first, answer = True, None
                finished.append(done)

    finished = []
    for lane in lanes:
        nxt = next(pending, None)
        if nxt is None:
            break
        lane.job, job = nxt
        lane.steps = job(*lane.player)
        done = advance(lane, first=True)
        if done is not None:
            finished.append(done)
        if lane.job is not None:
            running.append(lane)
    while finished:
        yield finished.pop(0)

    while running:
        # The positions of every request, in one batch
        states, slices = [], []
        for lane in running:
            kind, payload = lane.request[0], lane.request[1]
            start = len(states)
            if kind == "policy":
                states.append(payload.numpy()[0] if torch.is_tensor(payload) else payload[0])
            else:
                states.extend(np.concatenate(list(f), axis=0) for f in payload)
            slices.append((start, len(states)))
        logits, values = evaluate(np.stack(states).astype(np.float32, copy=False))
        probs = torch.softmax(logits, dim=1).numpy()
        values = values.numpy() / reward_scale

        still = []
        for lane, (a, b) in zip(running, slices):
            if lane.request[0] == "policy":
                np.random.set_state(lane.rng)
                row = logits[a:b]
                if lane.request[2]:
                    # (as Categorical.sample, with the game's own generator)
                    p = torch.distributions.Categorical(logits=row).probs
                    gen = getattr(lane.player[1], "torch_generator", None)
                    answer = int(torch.multinomial(p, 1, True, generator=gen)[0, 0])
                else:
                    answer = int(row.argmax(dim=1)[0])
            else:
                answer = (probs[a:b], values[a:b])
            done = advance(lane, answer)
            if done is not None:
                finished.append(done)
            if lane.job is not None:
                still.append(lane)
        running = still
        while finished:
            yield finished.pop(0)
