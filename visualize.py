"""See the Snake neural network and how training changes it.

python visualize.py                   pop-up window: drag the slider through training
python visualize.py --save nn.png     save the latest snapshot as a picture

Needs: pip install matplotlib
Run train.py first; it writes the snapshots/ folder.
"""
import argparse, glob, sys
import numpy as np
import torch
import matplotlib

ap = argparse.ArgumentParser()
ap.add_argument("--save")
args = ap.parse_args()
if args.save:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.widgets import Slider

files = sorted(glob.glob("snapshots/iter_*.pt"))
if len(files) < 2:
    sys.exit("Need at least 2 snapshots. Run:  python train.py --minutes 5 --device cpu")
iters = [int(f[-9:-3]) for f in files]
snaps = [{k: v.numpy() for k, v in torch.load(f, map_location="cpu").items()} for f in files]

# layers drawn left to right: (title, number of circles)
LAYERS = [("Input\n4 pictures", 4), ("Conv 1\n32 filters", 32), ("Conv 2\n64 filters", 64),
          ("Conv 3\n64 filters", 64), ("Dense\n32 of 256", 32), ("Move\n3 choices", 3)]
# show the 32 dense neurons that matter most to the move at the end of training
SHOWN = np.sort(np.argsort(np.abs(snaps[-1]["policy.weight"]).sum(0))[-32:])


def connections(s):
    """One number per line in the diagram, as a (to, from) table for each gap."""
    conv = [s[f"features.{i}.weight"].sum((2, 3)) for i in (0, 2, 4)]     # add up each 3x3 filter
    dense = s["features.7.weight"].reshape(256, 64, 36).sum(2)[SHOWN]     # add up each 6x6 area
    return conv + [dense, s["policy.weight"][:, SHOWN]]


def positions(layer):
    n = LAYERS[layer][1]
    height = min(1.0, n / 32)
    return np.stack([np.full(n, layer), np.linspace(height, -height, n) / 2], 1)


def draw_network(ax, i):
    ax.clear()
    now, before = connections(snaps[i]), connections(snaps[max(i - 1, 0)])
    for layer in range(5):
        for row, (values, keep, width) in enumerate([(now[layer], 90, 1.6),
                                                     (now[layer] - before[layer], 90, 1.6)]):
            flat = values.ravel()
            top = np.argsort(np.abs(flat))[-keep:]                        # strongest lines only
            to, frm = np.unravel_index(top, values.shape)
            strength = np.abs(flat[top]) / (np.abs(flat[top]).max() + 1e-12)
            a, b = positions(layer)[frm], positions(layer + 1)[to]
            shift = np.array([0, -1.25 * row])                            # row 1 = the change
            color = np.where(flat[top][:, None] > 0, [[0.10, 0.55, 0.25]], [[0.85, 0.20, 0.20]])
            rgba = np.hstack([color, (0.12 + 0.8 * strength)[:, None]])
            ax.add_collection(LineCollection(np.stack([a, b], 1) + shift, colors=rgba,
                                             linewidths=0.3 + width * strength))
    for row in (0, 1):
        for layer, (name, _) in enumerate(LAYERS):
            p = positions(layer)
            ax.scatter(p[:, 0], p[:, 1] - 1.25 * row, s=18, c="#333", zorder=3)
            if row == 0:
                ax.text(layer, 0.56, name, ha="center", va="bottom", fontsize=9)
    for y, name in zip(positions(5)[:, 1], ["left", "straight", "right"]):
        for row in (0, 1):
            ax.text(5.08, y - 1.25 * row, name, va="center", fontsize=9)
    ax.text(-0.45, 0, "WEIGHTS\nnow", rotation=90, ha="center", va="center", weight="bold")
    ax.text(-0.45, -1.25, "CHANGE since\nlast snapshot", rotation=90, ha="center", va="center", weight="bold")
    ax.set_xlim(-0.6, 5.45)
    ax.set_ylim(-1.8, 0.72)
    ax.axis("off")


def draw_filters(axes, i):
    """The first layer's 32 filters for the 'food' picture: now, and what changed."""
    now = snaps[i]["features.0.weight"][:, 2]
    diff = now - snaps[max(i - 1, 0)]["features.0.weight"][:, 2]
    for ax, values, title in zip(axes, (now, diff), ("Conv 1 'food' filters: now", "change")):
        grid = np.full((4 * 4 - 1, 8 * 4 - 1), np.nan)
        for k in range(32):
            r, c = divmod(k, 8)
            grid[r * 4:r * 4 + 3, c * 4:c * 4 + 3] = values[k]
        ax.clear()
        limit = np.abs(values).max() + 1e-12
        ax.imshow(grid, cmap="RdYlGn", vmin=-limit, vmax=limit)
        ax.set_title(title, fontsize=9)
        ax.axis("off")


fig = plt.figure(figsize=(12, 8.5))
net_ax = fig.add_axes([0.02, 0.22, 0.96, 0.70])
filter_axes = [fig.add_axes([0.08, 0.075, 0.38, 0.13]), fig.add_axes([0.54, 0.075, 0.38, 0.13])]


def show(i):
    i = int(i)
    draw_network(net_ax, i)
    draw_filters(filter_axes, i)
    total = sum(np.abs(snaps[i][k] - snaps[max(i - 1, 0)][k]).sum() for k in snaps[i])
    count = sum(v.size for v in snaps[i].values())
    fig.suptitle(f"Iteration {iters[i]}   (green = positive, red = negative)\n"
                 f"average change per weight since iteration {iters[max(i - 1, 0)]}: {total / count:.5f}",
                 fontsize=11)
    fig.canvas.draw_idle()


show(len(files) - 1)
if args.save:
    fig.savefig(args.save, dpi=130)
    print("saved", args.save)
else:
    slider = Slider(fig.add_axes([0.2, 0.02, 0.6, 0.03]), "snapshot", 0, len(files) - 1,
                    valinit=len(files) - 1, valstep=1)
    slider.on_changed(show)

    def key(event):                                       # left/right arrows step through training
        step = {"left": -1, "right": 1}.get(event.key)
        if step:
            slider.set_val(min(max(slider.val + step, 0), len(files) - 1))

    fig.canvas.mpl_connect("key_press_event", key)
    plt.show()
