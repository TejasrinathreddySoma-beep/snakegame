"""Watch the trained CNN play Snake.

python play.py                  watch in a pop-up window
python play.py --terminal       watch in the terminal
python play.py --gif demo.gif   save a game as a GIF (needs pillow)
python play.py --eval 500       score statistics over 500 games
"""
import argparse, os, time
import numpy as np
import torch

from model import SnakeCNN
from snake_env import SnakeEnv, N

ap = argparse.ArgumentParser()
ap.add_argument("--gif")
ap.add_argument("--terminal", action="store_true")
ap.add_argument("--eval", type=int)
ap.add_argument("--model", default="snake_cnn.pt")
ap.add_argument("--delay", type=float, default=0.08)
ap.add_argument("--seed", type=int)
args = ap.parse_args()

torch.set_num_threads(1)
weights = torch.load(args.model, map_location="cpu")
net = SnakeCNN(hidden=weights["policy.weight"].shape[1])     # works for pruned models too
net.load_state_dict(weights)
net.eval()


@torch.no_grad()
def act(env):
    return net(torch.from_numpy(env.observe()))[0].argmax(1).numpy()


def evaluate(games):
    env = SnakeEnv(games, seed=123)
    result = np.full(games, -1)
    while (result < 0).any():
        _, done, score = env.step(act(env))
        first = done & (result < 0)                 # count each slot's first game only
        result[first] = score[first]
    print(f"{games} games: mean {result.mean():.1f}, median {np.median(result):.0f}, "
          f"min {result.min()}, max {result.max()} (board limit {N * N - 3})")


def frames():
    env = SnakeEnv(1, seed=args.seed)
    while True:
        body, food = env.body[0].copy(), tuple(env.food[0])
        head, score = tuple(env.head[0]), int(env.length[0]) - 3
        yield body, head, food, score
        _, done, _ = env.step(act(env))
        if done[0]:
            return


def terminal():
    os.system("")                                   # enables screen clearing on Windows
    for body, head, food, score in frames():
        rows = []
        for r in range(N):
            rows.append("".join(
                "@ " if (r, c) == head else "o " if body[r, c] else "* " if (r, c) == food else ". "
                for c in range(N)))
        print("\033[H\033[J" + "\n".join(rows) + f"\nscore: {score}", flush=True)
        time.sleep(args.delay)


def gif(path):
    from PIL import Image, ImageDraw
    S, images = 36, []
    for body, head, food, score in frames():
        im = Image.new("RGB", (N * S, N * S + 24), (18, 20, 28))
        d = ImageDraw.Draw(im)
        for r in range(N):
            for c in range(N):
                color = ((140, 240, 140) if (r, c) == head else (60, 170, 90) if body[r, c]
                         else (230, 80, 80) if (r, c) == food else (30, 34, 46))
                d.rectangle([c * S + 1, r * S + 1, c * S + S - 2, r * S + S - 2], fill=color)
        d.text((8, N * S + 6), f"score: {score}", fill=(230, 230, 230))
        images.append(im)
    images[0].save(path, save_all=True, append_images=images[1:] + [images[-1]] * 20,
                   duration=70, loop=0)
    print(f"saved {path} ({len(images)} moves, score {score})")


def window():
    import tkinter as tk                                # comes with Python
    S = 48                                              # cell size in pixels
    root = tk.Tk()
    root.title("Snake CNN")
    root.resizable(False, False)
    label = tk.Label(root, font=("Segoe UI", 14, "bold"))
    label.pack(pady=6)
    canvas = tk.Canvas(root, width=N * S, height=N * S, bg="#12141c", highlightthickness=0)
    canvas.pack()
    tk.Label(root, text="Space: pause    R: new game    Up/Down: speed    Esc: quit").pack(pady=6)
    state = {"game": frames(), "paused": False, "best": 0, "delay": max(int(args.delay * 1000), 1)}

    def cell(r, c, color):
        canvas.create_rectangle(c * S + 2, r * S + 2, (c + 1) * S - 2, (r + 1) * S - 2,
                                fill=color, outline="")

    def tick():
        wait = state["delay"]
        if not state["paused"]:
            frame = next(state["game"], None)
            if frame is None:                           # game over: pause briefly, restart
                label.config(text=label.cget("text") + "   GAME OVER")
                state["game"], wait = frames(), 1500
            else:
                body, head, food, score = frame
                state["best"] = max(state["best"], score)
                label.config(text=f"Score: {score}    Best: {state['best']}")
                canvas.delete("all")
                for r in range(N):
                    for c in range(N):
                        cell(r, c, "#8cf08c" if (r, c) == head else "#3caa5a" if body[r, c]
                             else "#e65050" if (r, c) == food else "#1e222e")
        state["timer"] = root.after(wait, tick)

    def key(event):
        if event.keysym == "space":
            state["paused"] = not state["paused"]
        elif event.keysym.lower() == "r":
            state["game"] = frames()
        elif event.keysym == "Up":
            state["delay"] = max(state["delay"] // 2, 5)
        elif event.keysym == "Down":
            state["delay"] = min(state["delay"] * 2, 1000)
        elif event.keysym == "Escape":
            root.destroy()

    root.bind("<Key>", key)
    root.lift()
    root.attributes("-topmost", True)                   # pop up above other windows
    root.after(500, lambda: root.attributes("-topmost", False))
    root.focus_force()
    tick()
    root.mainloop()


if args.eval:
    evaluate(args.eval)
elif args.gif:
    gif(args.gif)
elif args.terminal:
    terminal()
else:
    window()
