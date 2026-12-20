"""
Plot of the Bernoulli testbed of chapter 2 (the table of the remark "A
testbed", produced by bandits.py with its default settings: 100 bandits of
10 arms, 100,000 rounds). The values are copied from that table.
Usage: python3 bandit_regret_plot.py figure.png
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

T = [100, 1_000, 10_000, 100_000]
TABLE = [  # name, regrets at T, colour, marker
    ("greedy", [8.8, 28.2, 218.6, 2121.9], "#9e9e9e", "o"),
    (r"$\varepsilon$-greedy, $\varepsilon = 0.1$",
     [12.2, 57.1, 441.0, 4177.5], "#e45756", "s"),
    (r"$\varepsilon$-greedy, $\varepsilon = 0.01$",
     [9.8, 36.5, 227.2, 857.0], "#f28e2b", "D"),
    ("UCB1", [27.6, 132.8, 362.1, 692.9], "#4c78a8", "^"),
    ("Thompson sampling", [13.9, 27.4, 44.6, 64.1], "#54a24b", "v"),
]

fig, ax = plt.subplots(figsize=(5.6, 3.3))
DY = {"UCB1": -6, r"$\varepsilon$-greedy, $\varepsilon = 0.01$": 6}
for name, r, c, m in TABLE:
    ax.plot(T, r, marker=m, color=c, lw=1.6, ms=5)
    ax.annotate(name, (T[-1], r[-1]), xytext=(6, DY.get(name, 0)),
                textcoords="offset points", va="center", fontsize=8,
                color="#333333")
ax.plot([120, 1_500], [300, 3_750], ls="--", color="#bbbbbb", lw=1)
ax.text(420, 420, "dashed: slope 1,\nlinear growth", fontsize=8,
        color="#888888")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(70, 2_000_000)
ax.set_xticks(T)
ax.set_xlabel("rounds $T$")
ax.set_ylabel("regret")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(sys.argv[1], dpi=150)
print("saved", sys.argv[1])
