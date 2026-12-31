'''
Train a network of game v2 with the escape table (course, chapter 19): the policy is softmax(logits + guide), where
the guide says what the table knows (cpp.escape.Guide). The network learns the rest: where to go, and when.

    python3 -m cpp.escape                                                       # first: the table
    python3 Tools/train_escape.py --start run20 --out Tmp/escape_run20          # continue run 20
    python3 Tools/train_escape.py --start scratch --out Tmp/escape_scratch      # from the beginning
    python3 Tools/escape.py risks --checkpoint Trainings/A2C/PPO_v2/pacman_a2c_teacher_r3.pth Tmp/*/pacman_a2c_final.pth

A training that was stopped is continued by the same command (--previous: the folder in which its last checkpoint
is, if it is not --out). On Kaggle: Tools/train_escape_kaggle.ipynb.
'''
import argparse, glob, json, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RUN20 = os.path.join(ROOT, "Trainings/A2C/PPO_v2/pacman_a2c_teacher_r3.pth")


def last_checkpoint(folder):
    '''(step, file) of the last checkpoint of a training that is not finished, or None.'''
    found = []
    for f in glob.glob(os.path.join(folder, "pacman_a2c_*.pth")):
        m = re.match(r"pacman_a2c_(\d+)\.pth$", os.path.basename(f))
        if m:
            found.append((int(m.group(1)), f))
    return max(found) if found else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", choices=["run20", "scratch"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--previous")
    p.add_argument("--steps", type=int, default=40_000_000)
    p.add_argument("--hours", type=float)
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--save", type=int, default=1_000_000)
    p.add_argument("--log", type=int, default=1000, help="games between two lines of the log")
    p.add_argument("--lr", type=float, help="initial learning rate (1e-4 for run20, 2.5e-4 for scratch; it goes down to 2.5e-5)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    import numpy as np
    import pandas as pd
    import torch
    from pacman_training import GAMES
    from pacman_env import PacmanEnvironment
    from pacman_agents import A2C_PacmanAgent
    from cpp.escape import Guide
    if os.path.isfile(os.path.join(a.out, "pacman_a2c_final.pth")):
        print("This training is finished:", a.out)
        return
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    # From the beginning: as run 6. To continue run 20: 1e-4, since 2.5e-5 hardly changes the policy with the guide (a KL of
    # 1e-4 per update, against 1e-3)
    scratch = a.start == "scratch"
    lr, curriculum = (2.5e-4, 0.2) if scratch else (1e-4, 0.)
    lr = a.lr or lr
    agent = A2C_PacmanAgent([PacmanEnvironment(GAMES["v2"]) for _ in range(a.envs)], n_frames=2, initial_lr=lr)
    step, history = 0, None
    last = last_checkpoint(a.previous or a.out)
    if last:
        step, name = last
        folder = os.path.dirname(name)
        progress = json.load(open(os.path.join(folder, "pacman_a2c_progress.json")))
        total, agent.lr = progress["total_steps"], progress["initial_lr"]
        if total != a.steps:
            raise ValueError(f"the training in {folder} is one of {total} steps, not {a.steps}")
        agent.load(name)
        restored = agent.A2C.load_optimizer(os.path.join(folder, "pacman_a2c_optimizer.pth"), step)
        log = os.path.join(folder, "pacman_a2c_training_log.csv")
        if os.path.getsize(log) > 10:                 # (otherwise, no game was finished)
            log = pd.read_csv(log)
            history = log[log["step"] <= step].to_dict("records")
        print(f"Continuing {name}, step {step} of {total}; Adam's state restored: {restored}")
        np.random.seed(a.seed + step)
        torch.manual_seed(a.seed + step)
    elif a.previous:
        raise FileNotFoundError(f"no checkpoint pacman_a2c_<step>.pth in {a.previous}")
    elif not scratch:
        agent.load(RUN20)
    agent.run_episodes(total_steps=a.steps, n_steps=128, episode_max_length=1000, min_lr=2.5e-5,
                       curriculum_fraction=curriculum, curriculum_start=0.3,
                       late_start_prob=0.25, late_start_cookies=(10, 40),
                       guide=Guide(agent.pacman_envs[0]), log_interval=a.log, save_interval=a.save, save_dir=a.out,
                       start_step=step, history=history, max_seconds=None if a.hours is None else 3600 * a.hours)


if __name__ == "__main__":
    main()
