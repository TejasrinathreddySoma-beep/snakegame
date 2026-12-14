# Snake AI: a CNN that learns to play Snake

A small convolutional neural network learns Snake from scratch using reinforcement learning (PPO). It needs no dataset: it learns by playing.

![Demo game](demo.gif)

## Results

The pruned model (`snake_cnn_small.pt`), tested over 500 games on a 10×10 board:

| Measure | Food eaten |
|---|---|
| Mean | **77.4** |
| Median | **97** (the whole board) |
| Worst game | 2 |
| Best game | 97 (the maximum) |

A median of 97 means the snake filled the board in at least half of the games.

**Training run:** 30 minutes on an Intel Arc GPU, 12.1 million moves, about 6,800 moves per second. The average score during training (which includes exploratory moves) reached about 74. The full log is in `train_log.txt`.

## How it works

**What the network sees:** a 4 × 12 × 12 grid with one layer each for the head, body, food and walls. The board is rotated so the snake always faces up.

**What it decides:** turn left, go straight or turn right.

**Rewards:**

| Event | Reward |
|---|---|
| Eat food | +1 |
| Die | -1 |
| Go too long without food | -0.5 |
| Fill the board | +1 extra |
| Any other move | -0.005 |

**Network:**

| Layer | Output |
|---|---|
| Conv 3×3 + ReLU | 32 × 12 × 12 |
| Conv 3×3, stride 2 + ReLU | 64 × 6 × 6 |
| Conv 3×3 + ReLU | 64 × 6 × 6 |
| Dense + ReLU | 256 |
| Policy head / value head | 3 moves / 1 board rating |

**Training settings:** 256 games at once, 64 moves per round, batch 1024, 3 epochs, learning rate 0.0007 (lowered during the run).

![Network diagram](nn_diagram.png)

## Pruning

`prune.py` removes the least useful neurons in the dense layer (256 → 128), then trains the smaller network to copy the original. This cuts the weights from 647,716 to 352,164 (46% fewer).

## Setup

Python 3 is required. In PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For an Intel Arc GPU, install the XPU build of PyTorch **before** the requirements:

```powershell
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/xpu
```

## Usage

| Task | Command |
|---|---|
| Watch the snake play | `python play.py --model snake_cnn_small.pt` |
| Score over 500 games | `python play.py --model snake_cnn_small.pt --eval 500` |
| Train from scratch | `python train.py --minutes 30` |
| Continue training | `python train.py --minutes 30 --resume` |
| Shrink the trained network | `python prune.py` |
| Explore the network during training | `python visualize.py` |

Training from scratch overwrites `snake_cnn.pt`. `visualize.py` needs the `snapshots/` folder, which training creates. Pruned models cannot be resumed with `train.py`.

In the game window: **Space** pauses, **R** restarts, **Up/Down** changes speed and **Esc** quits.

## Files

| File | Purpose |
|---|---|
| `snake_env.py` | The Snake game |
| `model.py` | The CNN |
| `train.py` | PPO training |
| `play.py` | Watch, test or record the snake |
| `prune.py` | Make the network smaller |
| `visualize.py` | Draw the network and its changes |
| `snake_cnn.pt` | Trained model |
| `snake_cnn_small.pt` | Pruned model |
