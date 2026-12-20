"""
The optimal policy of the KL-regularised objective (chapter 15):
pi*(y) = pi_ref(y) exp(r(y) / beta) / Z, on three answers with
pi_ref = (0.5, 0.3, 0.2) and rewards r = (0, 1, 2), for beta = 2, 1, 0.5.
Prints pi*, the mean reward and the KL divergence to pi_ref.
Usage: python3 kl_tilt.py [figure.png]
"""
import sys
import numpy as np

REF = np.array([0.5, 0.3, 0.2])
R = np.array([0.0, 1.0, 2.0])
BETAS = (2.0, 1.0, 0.5)


def tilt(beta):
    w = REF * np.exp(R / beta)
    return w / w.sum()


if __name__ == "__main__":
    print(f"reference: {REF}, mean reward {REF @ R:.3f}")
    for b in BETAS:
        p = tilt(b)
        kl = float(p @ np.log(p / REF))
        print(f"beta = {b}: pi* = {np.round(p, 3)}, mean reward {p @ R:.3f},"
              f" KL {kl:.3f}")
    if len(sys.argv) > 1:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        series = [("reference", REF, "#b0b0b0")]
        blues = ["#9ecae1", "#4c78a8", "#08306b"]
        for b, c in zip(BETAS, blues):
            series.append((rf"$\beta = {b:g}$", tilt(b), c))
        fig, ax = plt.subplots(figsize=(5.4, 2.8))
        width = 0.2
        x = np.arange(3)
        for i, (name, p, c) in enumerate(series):
            ax.bar(x + (i - 1.5) * width, p, width * 0.92, color=c,
                   label=name)
        ax.set_xticks(x, [f"answer {k + 1}\nreward {R[k]:g}"
                          for k in range(3)])
        ax.set_ylabel("probability")
        ax.set_ylim(0, 0.85)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(sys.argv[1], dpi=150)
        print("saved", sys.argv[1])
