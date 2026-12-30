'''
Average the weights of several checkpoints of one training (stochastic weight averaging, SWA).

    python3 Tools/average_checkpoints.py OUT.pth CHECKPOINT [CHECKPOINT ...]

The last checkpoints of a run differ by up to 4 points of games won (on 3000 games), so which one
is kept is partly luck. Their average (the parameters averaged one by one; other entries taken from
the last checkpoint) is close to all of them in weight space (the 57M and final checkpoints of the
v2 runs differ by about 5% of the weights' norm) and plays at least as well as their mean (LOGBOOK,
"Averaging the last checkpoints"). Use checkpoints of the same run, with the same network.
'''
import sys
import torch


def average(paths):
    states = [torch.load(p, map_location="cpu") for p in paths]
    keys = set(states[0])
    if any(set(s) != keys for s in states):
        raise ValueError("the checkpoints do not have the same network")
    out = {}
    for k, v in states[-1].items():
        if torch.is_tensor(v) and v.is_floating_point():
            out[k] = torch.stack([s[k].float() for s in states]).mean(0).to(v.dtype)
        else:
            out[k] = v
    return out


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    torch.save(average(sys.argv[2:]), sys.argv[1])
    print(f"average of {len(sys.argv) - 2} checkpoints saved to {sys.argv[1]}")
