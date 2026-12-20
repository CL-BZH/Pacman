"""
Rock-paper-scissors, played by two learners (chapter 14, "Self-play").
  * Best response to the latest opponent: each player plays the best reply
    to the action the other played at the previous round. The play cycles
    rock -> paper -> scissors forever.
  * Fictitious play: each player plays the best reply to the empirical
    frequencies of the other's past actions (ties broken by the first
    action). The empirical frequencies tend to (1/3, 1/3, 1/3), the
    equilibrium, although every single action is deterministic.
Usage: python3 fictitious_play.py [figure.png]
"""
import sys
import numpy as np

# A[j, k]: gain of player 1 playing j against k (0 rock, 1 paper, 2 scissors)
A = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]])
T = 3000


def best_response_play(T):
    a1, a2, out = 0, 0, []
    for _ in range(T):
        out.append(a1)
        a1, a2 = int(np.argmax(A[:, a2])), int(np.argmax(A[:, a1]))
    return np.array(out)


def fictitious_play(T):
    c1, c2 = np.zeros(3), np.zeros(3)
    c1[0] = c2[0] = 1                       # one fictitious past rock each
    freq = []
    for _ in range(T):
        a1 = int(np.argmax(A @ c2))         # best reply to 2's frequencies
        a2 = int(np.argmax(A @ c1))         # (the game is symmetric)
        c1[a1] += 1
        c2[a2] += 1
        freq.append(c1 / c1.sum())
    return np.array(freq)


if __name__ == "__main__":
    br = best_response_play(T)
    fp = fictitious_play(T)
    print("best response, first 9 actions of player 1:", br[:9])
    for t in (10, 100, 1000, 3000):
        print(f"fictitious play, frequencies after {t:4d} rounds:",
              np.round(fp[t - 1], 3))
    if len(sys.argv) > 1:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cols = ["#4c78a8", "#e45756", "#54a24b"]
        names = ["rock", "paper", "scissors"]
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
        ax = axs[0]
        ax.plot(np.arange(1, 13), br[:12], "o-", color="#555555", ms=4,
                lw=1)
        ax.set_xticks(range(1, 13))
        ax.set_yticks([0, 1, 2], names)
        ax.set_xlabel("round")
        ax.set_title("best response to the last action", fontsize=9)
        ax = axs[1]
        for j in range(3):
            ax.plot(np.arange(1, T + 1), fp[:, j], color=cols[j], lw=1.6,
                    label=names[j])
        ax.axhline(1 / 3, color="#999999", lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_ylim(0, 1)
        ax.set_xlabel("round (log scale)")
        ax.set_ylabel("frequency so far")
        ax.set_title("fictitious play", fontsize=9)
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        for ax in axs:
            ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(sys.argv[1], dpi=150)
        print("saved", sys.argv[1])
