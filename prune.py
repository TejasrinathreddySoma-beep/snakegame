"""Make the trained network smaller.

1. Remove the dense-layer neurons that matter least (about 90% of all weights are there).
2. Let the small network practise copying the big one, to win back the lost score.

python prune.py                  256 -> 128 neurons, saves snake_cnn_small.pt
python prune.py --hidden 64        smaller, loses a little score
"""
import argparse
import numpy as np
import torch
import torch.nn.functional as F

from model import SnakeCNN
from snake_env import SnakeEnv

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="snake_cnn.pt")
ap.add_argument("--out", default="snake_cnn_small.pt")
ap.add_argument("--hidden", type=int, default=128)
ap.add_argument("--steps", type=int, default=2000)
args = ap.parse_args()
torch.manual_seed(0)

weights = torch.load(args.model, map_location="cpu")
big = SnakeCNN(hidden=weights["policy.weight"].shape[1])
big.load_state_dict(weights)
big.eval()


@torch.no_grad()
def play(net, env, explore=0.0):
    obs = torch.from_numpy(env.observe())
    action = net(obs)[0].argmax(1).numpy()
    random = env.rng.random(env.n) < explore
    action[random] = env.rng.integers(3, size=random.sum())
    return obs, env.step(action)


def score(net, games=500):
    env, result = SnakeEnv(games, seed=123), np.full(games, -1)
    while (result < 0).any():
        _, (_, done, s) = play(net, env)
        first = done & (result < 0)
        result[first] = s[first]
    return result.mean()


# collect game positions played by the big network
env = SnakeEnv(128, seed=1)
data = torch.cat([play(big, env, explore=0.02)[0] for _ in range(600)])
print(f"collected {len(data)} positions")

# 1. prune: importance = how active a neuron is x how strongly the move depends on it
with torch.no_grad():
    importance = big.features(data[::8]).mean(0) * big.policy.weight.abs().sum(0)
keep = importance.topk(args.hidden).indices.sort().values
small_weights = {k: v.clone() for k, v in weights.items()}
small_weights["features.7.weight"] = weights["features.7.weight"][keep]
small_weights["features.7.bias"] = weights["features.7.bias"][keep]
for head in ("policy", "value"):
    small_weights[f"{head}.weight"] = weights[f"{head}.weight"][:, keep]
small = SnakeCNN(hidden=args.hidden)
small.load_state_dict(small_weights)

count = lambda net: sum(p.numel() for p in net.parameters())
print(f"weights:     {count(big):,} -> {count(small):,}")
print(f"big score:   {score(big):.1f}")
print(f"after cut:   {score(small):.1f}")

# 2. fine-tune: copy the big network's move choices and position ratings
opt = torch.optim.Adam(small.parameters(), lr=5e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
for step in range(args.steps):
    batch = data[torch.randint(len(data), (256,))]
    with torch.no_grad():
        target_logits, target_value = big(batch)
    logits, value = small(batch)
    loss = F.kl_div(logits.log_softmax(1), target_logits.log_softmax(1), log_target=True,
                    reduction="batchmean") + 0.5 * F.mse_loss(value, target_value)
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()

torch.save(small.state_dict(), args.out)
print(f"fine-tuned:  {score(small):.1f}")
print(f"saved {args.out}")
