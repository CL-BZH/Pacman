'''
Record a game as an animated GIF, drawn as pacman_play.py draws it (without a screen).

    python3 Tools/make_demo.py CHECKPOINT OUT.gif [--game v2] [--frames 2] [--seed S] [--won]
                                                  [--frame-ms 100] [--width 460]

The agent plays the game of seed S (pacman_play.new_game: the same seed gives the same game); with
--won, the first won game from seed S on. Every picture drawn by the game's own display
(PacmanEnvironment.colormap, three per move) becomes a frame of the GIF.
'''
import sys, os, argparse
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from PIL import Image


def play(env, agent, seed, max_moves=1000):
    '''The copies of the environment after each move, and whether the game was won.'''
    import pacman_play as pp
    state = pp.new_game(agent, seed)
    frames = [env.clone()]
    while not env.end and len(frames) <= max_moves:
        _, action = agent.select_action(state, stockastic=env.n_ghosts_in_game == 0)
        env.step(action)
        state = agent.observe(0)
        frames.append(env.clone())
    return frames, not env.dead


def record(frames, width_px):
    '''The pictures drawn by colormap for each copy (captured at each pause of the display).'''
    images = []
    env = frames[0]
    rows, columns = env.state[0].shape[0], env.state[0].shape[1]
    m = max(rows, columns)
    width, height = 5 * columns / m, 5 * rows / m
    fig, ax = plt.subplots(1, 1)
    fig.set_size_inches(width, height)
    dpi = width_px / width

    def capture(_=None):
        ax.set_axis_off()   # (the display turns the axes off only after its pause)
        fig.canvas.draw()
        im = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
        images.append(im.resize((int(width_px), int(height * dpi))) if im.size[0] != int(width_px) else im)
    real_pause = plt.pause
    plt.pause = capture
    fig.set_dpi(dpi)
    try:
        for e in frames:
            ax.cla()
            e.points = e.cumulated_reward   # (the display updates the score only on its last picture)
            e.colormap(width, height, fig, ax, 0.)
    finally:
        plt.pause = real_pause
    plt.close(fig)
    return images


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("out")
    p.add_argument("--game", default="v2")
    p.add_argument("--frames", type=int, default=2)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--won", action="store_true", help="the first won game from --seed on")
    p.add_argument("--frame-ms", type=int, default=100, help="duration of a picture (3 per move)")
    p.add_argument("--width", type=int, default=460)
    a = p.parse_args()
    import torch
    import pacman_play as pp
    torch.set_num_threads(1)
    sys.argv = ["pacman_play.py", "-g", a.game, "-a", "a2c", "-f", str(a.frames)]
    env, agent, _, _ = pp.make_player(pp.parse_args(), a.checkpoint, quiet=True)
    seed = a.seed
    while True:
        frames, won = play(env, agent, seed)
        if won or not a.won:
            break
        seed += 1
    print(f"game of seed {seed}: {'won' if won else 'lost'} in {len(frames) - 1} moves")
    images = record(frames, a.width)
    images += [images[-1]] * int(2000 / a.frame_ms)   # (the end stays on screen for 2 seconds)
    # One palette for all the frames (a much smaller file), built from frames spread over the game
    # and from swatches of the game's own colours, so that no colour is merged with another (the
    # red and the magenta ghost, the green power cookies)
    from matplotlib.colors import to_rgb
    swatches = ["red", "magenta", "skyblue", "darkorange", "gold", "#00FF00", "yellow", "#0000FF",
                "white", "black", "silver", "#9b7bc4", "lime", "red"]
    sample = images[::max(1, len(images) // 24)]
    w, h = sample[0].size
    mosaic = Image.new("RGB", (w * len(sample), h + 20), "white")
    for k, im in enumerate(sample):
        mosaic.paste(im, (k * w, 0))
    for k, c in enumerate(swatches):
        mosaic.paste(tuple(int(255 * v) for v in to_rgb(c)), (k * 20, h, k * 20 + 20, h + 20))
    palette = mosaic.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    images = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    images[0].save(a.out, save_all=True, append_images=images[1:], duration=a.frame_ms, loop=0,
                   optimize=True, disposal=1)
    print(f"{len(images)} frames saved to {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB)")
