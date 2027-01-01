'''
Train a network of game v2 or v3 with the escape table (course, chapter 19): the policy is softmax(logits + guide), where
the guide says what the table knows (cpp.escape.Guide). The network learns the rest: where to go, and when.

    python3 -m cpp.escape                                                       # first: the table
    python3 Tools/train_escape.py --start run20 --out Tmp/escape_run20          # continue run 20
    python3 Tools/train_escape.py --start scratch --out Tmp/escape_scratch      # from the beginning
    python3 Tools/train_escape.py --game v3 --start trial --out Tmp/v3_trial    # continue the trial of game v3
    python3 Tools/escape.py risks --checkpoint Trainings/A2C/PPO_v2/pacman_a2c_teacher_r3.pth Tmp/*/pacman_a2c_final.pth

A training that was stopped is continued by the same command (--previous: the folder in which its last checkpoint
is, if it is not --out). On Kaggle: Tools/train_escape_kaggle.ipynb (v2), Tools/train_v3_kaggle.ipynb (--game v3).

Game v3: its rewards (pacman_training.py) and the discount 0.997 ask for care, a risk of about 0.1% to save a move, the
constant price of the guide (patience = 0), 0.05%: half the one of the trial of January 2027, as in the player of v3. The network does not see the number of moves played, so a price that grows with
it would be noise for it. No easier ghosts at the start: the table already keeps a new network alive, and it is computed for
the real ghosts.
'''
import argparse, dataclasses, glob, json, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
STARTS = {"run20": "Trainings/A2C/PPO_v2/pacman_a2c_teacher_r3.pth",    # the network of the final player of v2
          "trial": "Trainings/A2C/PPO_v3/pacman_a2c_trial.pth"}         # run 20 after 12M steps on v3


# For each game: the agent, the guide, the longest game, and for a training from the beginning the curriculum on the ghosts
SETTINGS = {
    "v2": dict(agent={}, guide={}, length=1000, curriculum=0.2),
    # reward_scale: the values stay near 1 for the critic, as in v2. entropy_coef: a capture costs about three times
    # more, and the advantages are divided by their standard deviation, so the other ones shrink by about 2
    "v3": dict(agent=dict(gamma=0.997, reward_scale=0.04, entropy_coef=0.015), length=800, curriculum=0.,
               guide=dict(patience=0., walk=0.0005, network=0.001))}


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
    p.add_argument("--start", choices=["scratch", *STARTS], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--game", choices=list(SETTINGS), default="v2")
    p.add_argument("--previous")
    p.add_argument("--steps", type=int, default=40_000_000)
    p.add_argument("--hours", type=float)
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--save", type=int, default=1_000_000)
    p.add_argument("--log", type=int, default=1000, help="games between two lines of the log")
    p.add_argument("--lr", type=float, help="initial learning rate (2.5e-4 for scratch, otherwise 1e-4; it goes down to 2.5e-5)")
    p.add_argument("--ghost-reward", type=float, help="reward for eating a ghost (default: the one of the game)")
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
    settings = SETTINGS[a.game]
    lr, curriculum = (2.5e-4, settings["curriculum"]) if scratch else (1e-4, 0.)
    lr = a.lr or lr
    conf = GAMES[a.game]
    if a.ghost_reward is not None:
        conf = dataclasses.replace(conf, eat_ghost_reward=a.ghost_reward)
    print(f"Game {a.game}, start: {a.start}, reward for a ghost: {conf.eat_ghost_reward}")
    agent = A2C_PacmanAgent([PacmanEnvironment(conf) for _ in range(a.envs)], n_frames=2, initial_lr=lr,
                            **settings["agent"])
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
        agent.load(os.path.join(ROOT, STARTS[a.start]))
    agent.run_episodes(total_steps=a.steps, n_steps=128, episode_max_length=settings["length"], min_lr=2.5e-5,
                       curriculum_fraction=curriculum, curriculum_start=0.3,
                       late_start_prob=0.25, late_start_cookies=(10, 40),
                       guide=Guide(agent.pacman_envs[0], **settings["guide"]), log_interval=a.log, save_interval=a.save,
                       save_dir=a.out,
                       start_step=step, history=history, max_seconds=None if a.hours is None else 3600 * a.hours)


if __name__ == "__main__":
    main()
