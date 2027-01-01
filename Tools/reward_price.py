'''
What does a reward ask for? The risk of being caught that it is worth taking to save one move (course, chapter 19).

Let V be the discounted sum of the rewards to come if Pacman is not caught, l the living cost (negative), L the reward
of a lost game (negative) and g the discount factor. One move for nothing gives l + g V instead of V: it costs
(1 - g) V - l. To be caught instead of living on costs g V - L. The two are equal if the probability of being caught is
    p = ((1 - g) V - l) / (g V - L).
In the same way, a reward r is worth a risk of r / (g V - L): that is the price of a ghost, with r the reward for eating one.
V is measured in games of the final player (run 20 with the escape table), replayed with each reward.

    python3 Tools/reward_price.py [--games 60] [--game v3]
'''
import argparse, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
CHECKPOINT = os.path.join(ROOT, "Trainings/A2C/PPO_v2/pacman_a2c_teacher_r3.pth")


def games_played(n, seed=1, game="v2"):
    '''For each game: (rewards without the living cost, number of living costs paid at each move, caught or not).'''
    from pacman_env import PacmanEnvironment
    from pacman_training import GAMES
    from pacman_agents import A2C_PacmanAgent
    from cpp.escape import Guide
    np.random.seed(seed)
    env = PacmanEnvironment(GAMES[game])
    agent = A2C_PacmanAgent([env], n_frames=2)
    agent.load(CHECKPOINT)
    guide, actions, games = Guide(env), list(env.actions), []
    for _ in range(n):
        env.reset()
        state, rewards, costs = agent.stacked_observation(0, reset=True), [], []
        while not env.end and env.n_steps < 800:
            action = agent.A2C.act(state[None], stochastic=False, guide=np.array([guide(env)], np.float32))[0][0]
            power, before = env.power_credit > 0, tuple(env.current_pacman_pos)
            reward = float(env.step(actions[int(action)]))
            costs.append((5 if tuple(env.current_pacman_pos) == before else 0) if power else 1)
            rewards.append(reward - costs[-1] * env.living_cost)
            state = agent.stacked_observation(0)
        games.append((np.array(rewards), np.array(costs), env.dead))
    return games


def price(games, gamma, living, lose):
    '''(price of a move, mean of V).'''
    values = []
    for rewards, costs, caught in games:
        r = rewards + living * costs
        if caught:
            r[-1] = 0.
        v = 0.
        for x in r[::-1]:
            v = x + gamma * v
            values.append(v)
    v = np.mean(values)
    return ((1 - gamma) * v - living) / (gamma * v - lose), v


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--games", type=int, default=60)
    p.add_argument("--game", default="v2")
    a = p.parse_args()
    from pacman_training import GAMES
    games = games_played(a.games, game=a.game)
    print(f"{len(games)} games, {sum(c for *_, c in games)} lost, {np.mean([len(r) for r, *_ in games]):.0f} moves per game")
    ghost = GAMES[a.game].eat_ghost_reward
    print("gamma  living cost  lost game  price of a move  price of a ghost   mean V")
    for gamma, living, lose in ((0.99, -0.15, -35), (0.99, -0.03, -35), (0.997, -0.15, -35), (0.997, -0.03, -35),
                                (0.997, -0.03, -100), (0.999, -0.15, -35), (0.999, -0.03, -35)):
        x, v = price(games, gamma, living, lose)
        print(f"{gamma:<6} {living:<12} {lose:<10} {100 * x:.2f}%            {100 * ghost / (gamma * v - lose):.1f}%               {v:.0f}")
