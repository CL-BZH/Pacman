'''
A model of the ghosts learnt from watched games (a "world model" of the ghosts), for a fair search.

The search with the ghosts' own rules (pacman_mcts.py, ghost_model="exact") wins about 80% of the
games of v2, but it uses the game's code. The fair "estimated" model (generic chase/flee, two
parameters per ghost estimated during the game) did no better than the agent alone: its form is
not the ghosts' own. This model keeps the search fair (it uses only what Pacman can see, and learns
from games he has watched) without imposing one form.

What is predicted: the distribution of a ghost's next cell among the cells it can reach in one move
(staying included), from the board before and after Pacman's move. A player watching the game sees
the board once per step, after everybody has moved, so each ghost's move is related both to
Pacman's cell before his move and to his cell after it (he knows his own move: it is deterministic);
the model learns, for each ghost, which one matters.

Features of a candidate cell c of a ghost at cell g (generic quantities, nothing taken from the
ghosts' code):
    stay              c == g
    ahead             the move g -> c keeps the ghost's last direction
    back              the move g -> c reverses it
    closer_before     c is nearer than g to Pacman's cell before his move (maze distance)
    farther_before    c is farther than g from it
    closer_after      the same with Pacman's cell after his move
    farther_after
    log_dist_before   log of the straight-line distance from c to Pacman's cell before his move
    log_dist_after    the same after his move
    on_pacman_before  c is Pacman's cell before his move
    on_pacman_after   c is Pacman's cell after his move
Context: the ghost's id (the ghosts are told apart by their colour), and whether Pacman has his
power before and after the move: 4 x n_ghosts contexts.

Form: for each context, a mixture of K log-linear choices,
    P(c) = sum_k pi_k softmax_c(w_k . x_c),
fitted by maximum likelihood. A mixture can express "chase with some probability, otherwise move
at random", and a log-linear choice can weigh distances, directions and staying in any way; the
model is told none of the weights, nor which feature matters for which ghost.

Not modelled (left to the game's code in the simulations, as for the "estimated" model): when a
ghost leaves the house and where an eaten ghost comes back.

Routes (optional, learnt by Tools/ghost_model_train.py routes): a chasing ghost at a crossing often
has two moves that both shorten its maze distance to Pacman, and the features above cannot tell
which it takes; but a ghost that always takes the same route between two cells shows it to whoever
watches. For the ghosts given routes, a table counts, for each (ghost, its cell, Pacman's cell
before or after his move, whichever the data showed to matter), the moves watched among the
shortening ones; when Pacman has no power, the model's probability of the shortening moves is then
shared among them as the counts say, smoothed towards the model:
    p'(c) = M (n_c + beta p(c) / M) / (N + beta),   M = sum of p over the shortening moves,
N the number of watched moves at that key, beta a pseudo-count chosen on held-out games.

The parameters are saved in a .npz file; predicting uses numpy only (fast enough for the search,
with a cache of the distributions); fitting uses torch.

Usage: see Tools/ghost_model_train.py (record games, fit, report).
'''
import math
import numpy as np
from pacman_maps import board_cache, board_key
from pacman_search import distance_table, neighbour_cells

FEATURES = ("stay", "ahead", "back", "closer_before", "farther_before", "closer_after",
            "farther_after", "log_dist_before", "log_dist_after", "on_pacman_before",
            "on_pacman_after")
MAX_CELLS = 5   # a cell has at most 4 neighbours, plus staying

_DISTANCES = board_cache()


def distances(env):
    '''Maze distances dist[a][b] of the board, computed once per board.'''
    key = board_key(env.map)
    if key not in _DISTANCES:
        _DISTANCES[key] = distance_table(env)
    return _DISTANCES[key]


def situation(env, action):
    '''
    Pacman's cell and power before and after his move 'action', known before the step (his moves
    are deterministic): (cell before, cell after, power before, power after).
    '''
    i, j = env.current_pacman_pos
    after = tuple(int(c) for c in env.map_actions[i, j, env.actions[action][0]])
    power_after = env.power_credit > 1 or after in env.power_cookies
    return (tuple(int(c) for c in env.current_pacman_pos), after, env.power_credit > 0, power_after)


def context(ghost_id, sit):
    return 4 * ghost_id + 2 * int(sit[2]) + int(sit[3])


def features(env, pos, heading, sit):
    '''Candidate cells of a ghost at 'pos' (last direction 'heading') and their features.'''
    dist = distances(env)
    before, after = sit[0], sit[1]
    cells = neighbour_cells(env, pos)
    d_pos = dist[pos]
    rows = []
    for c in cells:
        x = [0.] * len(FEATURES)
        if c == pos:
            x[0] = 1.
        elif heading is not None:
            x[1] = float(env.headings.get((c[0] - pos[0], c[1] - pos[1])) == heading)
            x[2] = float(env.headings.get((pos[0] - c[0], pos[1] - c[1])) == heading)
        d_c = dist[c]
        for k, p in ((0, before), (1, after)):
            d = d_c[p] - d_pos[p]
            x[3 + 2 * k] = float(d < 0)
            x[4 + 2 * k] = float(d > 0)
            x[7 + k] = math.log(max(math.hypot(c[0] - p[0], c[1] - p[1]), 0.5))
            x[9 + k] = float(c == p)
        rows.append(x)
    # (float32, as the model was fitted: the logs are rounded as before)
    return cells, np.array(rows, dtype=np.float32)


class GhostModel:
    '''The fitted model: weights W (contexts, K, features) and mixture logits A (contexts, K).'''

    def __init__(self, W, A, routes=None):
        self.W, self.A = np.asarray(W, dtype=np.float64), np.asarray(A, dtype=np.float64)
        # routes: {ghost id: (mode, beta, {(cell, Pacman's cell): {next cell: count}})}, mode 1:
        # Pacman's cell before his move, 2: after it (see the module's docstring)
        self.routes = routes or {}
        self._cache = {}

    @classmethod
    def load(cls, filename):
        data = np.load(filename)
        if tuple(data["features"]) != FEATURES:
            raise ValueError(f"{filename}: the model was fitted with other features")
        routes = {}
        if "route_modes" in data:
            for gid, (mode, beta) in enumerate(zip(data["route_modes"], data["route_betas"])):
                if mode:
                    routes[gid] = (int(mode), float(beta), {})
            for g, pr, pc, tr, tc, cr, cc, n in data["route_rows"].tolist():
                if g in routes:
                    routes[g][2].setdefault(((pr, pc), (tr, tc)), {})[(cr, cc)] = n
        return cls(data["W"], data["A"], routes)

    def save(self, filename):
        extra = {}
        if self.routes:
            G = max(self.routes) + 1
            modes, betas = np.zeros(G, dtype=np.int64), np.zeros(G)
            rows = []
            for g, (mode, beta, table) in sorted(self.routes.items()):
                modes[g], betas[g] = mode, beta
                for (pos, target), counts in sorted(table.items()):
                    for c, n in sorted(counts.items()):
                        rows.append((g, *pos, *target, *c, n))
            extra = dict(route_modes=modes, route_betas=betas,
                         route_rows=np.array(rows, dtype=np.int64).reshape(-1, 8))
        np.savez(filename, W=self.W, A=self.A, features=np.array(FEATURES), **extra)

    def adjust(self, env, ghost_id, pos, sit, cells, p):
        '''
        The probabilities p of the candidate cells, with the ghost's routes if it has some (see
        the module's docstring). Plain floats in a fixed order, as probs (and the C++ engine).
        '''
        r = self.routes.get(ghost_id)
        if r is None or sit[2] or sit[3]:
            return p
        mode, beta, table = r
        target = sit[0] if mode == 1 else sit[1]
        counts = table.get((pos, target))
        if counts is None:
            return p
        dist = distances(env)
        d0 = dist[pos][target]
        short = [k for k, c in enumerate(cells) if dist[c][target] < d0]
        if len(short) < 2:
            return p
        N = 0
        for k in short:
            N += counts.get(cells[k], 0)
        if N == 0:
            return p
        p = [float(v) for v in p]
        M = 0.
        for k in short:
            M += p[k]
        if M <= 0.:
            return np.array(p)
        for k in short:
            p[k] = M * (counts.get(cells[k], 0) + beta * (p[k] / M)) / (N + beta)
        return np.array(p)

    def probs(self, X, ctx):
        '''
        Probabilities of the candidate cells (rows of X) in context ctx: the softmax over the cells
        of X W_k for each component k, mixed with the weights softmax(A).
        Computed with plain floats, in a fixed order (sums from left to right, math.exp): numpy's
        exp and matrix products use the processor's vector instructions, whose results can differ
        in the last bits from one computer to another; this order gives the same bits everywhere,
        and in the C++ engine (cpp/src/ghost_model.cpp).
        '''
        W, A = self.W[ctx].tolist(), self.A[ctx].tolist()
        rows = X.tolist()
        K = len(A)
        s = []
        for x in rows:                             # s[c][k] = x_c . W_k
            s_c = []
            for w in W:
                v = 0.
                for xf, wf in zip(x, w):
                    v += xf * wf
                s_c.append(v)
            s.append(s_c)
        for k in range(K):                         # softmax of each column over the cells
            m = max(s_c[k] for s_c in s)
            total = 0.
            for s_c in s:
                s_c[k] = math.exp(s_c[k] - m)
                total += s_c[k]
            for s_c in s:
                s_c[k] /= total
        m = max(A)
        pi = [math.exp(a - m) for a in A]          # the mixture's weights
        total = 0.
        for v in pi:
            total += v
        pi = [v / total for v in pi]
        out = []
        for s_c in s:
            v = 0.
            for k in range(K):
                v += s_c[k] * pi[k]
            out.append(v)
        return np.array(out)

    def distribution(self, env, ghost_id, pos, heading, sit):
        '''(candidate cells, cumulative probabilities), cached.'''
        key = (board_key(env.map), ghost_id, pos, heading, sit)
        out = self._cache.get(key)
        if out is None:
            cells, X = features(env, pos, heading, sit)
            p = self.adjust(env, ghost_id, pos, sit, cells, self.probs(X, context(ghost_id, sit)))
            out = (cells, np.cumsum(p))
            if len(self._cache) > 500_000:
                self._cache.clear()
            self._cache[key] = out
        return out

    def attach(self, env):
        '''
        Make the ghosts of 'env' (a copy of the real game, for a simulation) move by the model.
        env.step is wrapped to note Pacman's move before the ghosts move. Uses only np.random
        (for the common random numbers of the simulations).
        '''
        note = {}
        real_step = env.step

        def step(action):
            note["sit"] = situation(env, action)
            return real_step(action)
        env.step = step
        for ghost in env.ghosts + env.dead_ghosts + env.house_ghosts:
            ghost.move = self._mover(ghost, note)
        return env

    def _mover(self, ghost, note):
        def move(env):
            pos = tuple(int(c) for c in ghost.pos)
            cells, cum = self.distribution(env, ghost.id, pos, ghost.heading, note["sit"])
            new_pos = cells[min(int(np.searchsorted(cum, np.random.random() * cum[-1])), len(cells) - 1)]
            ghost.heading = env.heading(np.asarray(pos), np.asarray(new_pos))
            ghost.pos = new_pos
        return move


def record_game(env, agent, seed, max_moves=1000):
    '''
    Let the agent play the game of seed 'seed' (greedy, as in the evaluations) and record every
    observed ghost move: list of (context, features of the candidate cells, index of the cell it
    moved to). The last move of a lost game is not recorded (some ghosts may not have moved).
    '''
    import pacman_play as pp
    state = pp.new_game(agent, seed)
    records = []
    n = 0
    while not env.end and n < max_moves and env.n_ghosts_in_game > 0:
        n += 1
        _, action = agent.select_action(state, stockastic=False)
        sit = situation(env, action)
        before = {g.id: (tuple(int(c) for c in g.pos), g.heading) for g in env.ghosts}
        env.step(action)
        if env.end:
            break
        state = agent.observe(0)
        for g in env.ghosts:
            if g.id not in before:
                continue   # released from the house during this move
            pos, heading = before[g.id]
            cells, X = features(env, pos, heading, sit)
            obs = tuple(int(c) for c in g.pos)
            if obs in cells:
                records.append((context(g.id, sit), X, cells.index(obs)))
    return records


def record_moves(env, agent, seed, max_moves=1000):
    '''
    As record_game, but the raw observations, for learning routes: list of (ghost id, its cell,
    its heading, the situation (ghost_model.situation), the cell it moved to).
    '''
    import pacman_play as pp
    state = pp.new_game(agent, seed)
    records = []
    n = 0
    while not env.end and n < max_moves and env.n_ghosts_in_game > 0:
        n += 1
        _, action = agent.select_action(state, stockastic=False)
        sit = situation(env, action)
        before = {g.id: (tuple(int(c) for c in g.pos), g.heading) for g in env.ghosts}
        env.step(action)
        if env.end:
            break
        state = agent.observe(0)
        for g in env.ghosts:
            if g.id in before:
                records.append((int(g.id), before[g.id][0], before[g.id][1], sit,
                                tuple(int(c) for c in g.pos)))
    return records


def to_arrays(records):
    '''Padded arrays: X (N, MAX_CELLS, F), mask (N, MAX_CELLS), y (N,), ctx (N,).'''
    N = len(records)
    X = np.zeros((N, MAX_CELLS, len(FEATURES)), dtype=np.float32)
    mask = np.zeros((N, MAX_CELLS), dtype=bool)
    y = np.zeros(N, dtype=np.int64)
    ctx = np.zeros(N, dtype=np.int64)
    for n, (c, x, k) in enumerate(records):
        X[n, :len(x)] = x
        mask[n, :len(x)] = True
        y[n], ctx[n] = k, c
    return X, mask, y, ctx


def log_likelihoods(W, A, X, mask, y, ctx):
    '''Log-probability of each observed move (torch tensors).'''
    import torch
    s = torch.einsum("nmf,nkf->nmk", X, W[ctx])                     # (N, cells, K)
    s = s.masked_fill(~mask[:, :, None], -1e9)
    logp = s.log_softmax(dim=1)                                      # choice within each component
    logp = logp.gather(1, y[:, None, None].expand(-1, 1, s.shape[2])).squeeze(1)   # (N, K)
    return torch.logsumexp(logp + A[ctx].log_softmax(dim=1), dim=1)


def fit(X, mask, y, ctx, n_contexts, K=3, epochs=60, batch=4096, lr=0.03, l2=1e-4, seed=0,
        verbose=True):
    '''Maximum likelihood (Adam on minibatches, a small L2 penalty). Returns a GhostModel.'''
    import torch
    g = torch.Generator().manual_seed(seed)
    X, mask, y, ctx = (torch.as_tensor(a) for a in (X, mask, y, ctx))
    W = (0.1 * torch.randn(n_contexts, K, X.shape[2], generator=g)).requires_grad_()
    A = torch.zeros(n_contexts, K).requires_grad_()
    opt = torch.optim.Adam([W, A], lr=lr)
    N = len(y)
    for epoch in range(epochs):
        perm = torch.randperm(N, generator=g)
        total = 0.
        for start in range(0, N, batch):
            idx = perm[start:start + batch]
            ll = log_likelihoods(W, A, X[idx], mask[idx], y[idx], ctx[idx])
            loss = -ll.mean() + l2 * W.pow(2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += -ll.sum().item()
        if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
            print(f"epoch {epoch:3d}: mean log-likelihood {-total / N:.4f}", flush=True)
    return GhostModel(W.detach().numpy(), A.detach().numpy())
