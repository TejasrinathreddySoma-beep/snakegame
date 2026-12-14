"""Train the Snake CNN with PPO (reinforcement learning).

python train.py --minutes 60              train from scratch
python train.py --minutes 60 --resume     continue from snake_cnn.pt
"""
import argparse, collections, glob, os, time
import numpy as np
import torch

from model import SnakeCNN
from snake_env import SnakeEnv

ap = argparse.ArgumentParser()
ap.add_argument("--minutes", type=float, default=60)
ap.add_argument("--resume", action="store_true")
ap.add_argument("--device", choices=["cpu", "cuda", "xpu"], help="default: GPU if found")
ap.add_argument("--batch", type=int, default=1024, help="lower this if the GPU runs out of resources")
ap.add_argument("--envs", type=int, default=256, help="games played at the same time")
args = ap.parse_args()

ap_device = args.device or ("cuda" if torch.cuda.is_available()           # NVIDIA
                            else "xpu" if torch.xpu.is_available()       # Intel Arc
                            else "cpu")
device = torch.device(ap_device)
print("training on", device, flush=True)
torch.manual_seed(0)
ENVS, STEPS, BATCH, EPOCHS, LR = args.envs, 64, args.batch, 3, 7e-4
GAMMA, LAM, CLIP = 0.99, 0.95, 0.2

env = SnakeEnv(ENVS, seed=0)
net = SnakeCNN().to(device)
if args.resume:
    net.load_state_dict(torch.load("snake_cnn.pt", map_location=device))
opt = torch.optim.Adam(net.parameters(), lr=LR, eps=1e-5)

# snapshots of the network, for visualize.py (the number in the name = training iterations so far)
os.makedirs("snapshots", exist_ok=True)
old = sorted(glob.glob("snapshots/iter_*.pt"))
if not args.resume:
    for f in old:                                          # a fresh run starts a fresh history
        os.remove(f)
    old = []
first = int(old[-1][-9:-3]) if old else 0


def snapshot(iteration):
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, f"snapshots/iter_{iteration:06d}.pt")


snapshot(first)

obs = torch.from_numpy(env.observe())
scores = collections.deque(maxlen=500)
start, total, update = time.time(), 0, 0

while (elapsed := (time.time() - start) / 60) < args.minutes:
    frac = 1 - elapsed / args.minutes                      # anneal over the run
    opt.param_groups[0]["lr"] = LR * max(frac, 0.1)
    O, A, LP, V, R, D = [], [], [], [], [], []
    for _ in range(STEPS):                                 # play
        with torch.no_grad():
            logits, value = net(obs.to(device))
        logp = logits.log_softmax(1)                      # plain tensor ops: torch.distributions
        action = torch.multinomial(logp.exp(), 1)         # failed on some Intel GPUs
        reward, done, score = env.step(action.squeeze(1).cpu().numpy())
        scores.extend(score[done].tolist())
        O.append(obs); A.append(action.squeeze(1)); LP.append(logp.gather(1, action).squeeze(1)); V.append(value)
        R.append(torch.from_numpy(reward).to(device))
        D.append(torch.from_numpy(done).to(device).float())
        obs = torch.from_numpy(env.observe())

    with torch.no_grad():                                  # advantages (GAE)
        nxt = net(obs.to(device))[1]
    adv, gae = [None] * STEPS, 0
    for t in reversed(range(STEPS)):
        delta = R[t] + GAMMA * nxt * (1 - D[t]) - V[t]
        gae = delta + GAMMA * LAM * (1 - D[t]) * gae
        adv[t], nxt = gae, V[t]
    adv = torch.stack(adv).flatten()
    ret = adv + torch.stack(V).flatten()
    O, A, LP = torch.cat(O), torch.cat(A), torch.cat(LP)

    ent_coef = 0.003 + 0.012 * frac
    for _ in range(EPOCHS):                                # learn
        for mb in torch.randperm(len(A)).split(BATCH):
            logits, value = net(O[mb].to(device))
            logp = logits.log_softmax(1)
            ratio = (logp.gather(1, A[mb].unsqueeze(1)).squeeze(1) - LP[mb]).exp()
            entropy = -(logp.exp() * logp).sum(1).mean()
            a = (adv[mb] - adv[mb].mean()) / (adv[mb].std() + 1e-8)
            pi_loss = -torch.min(ratio * a, ratio.clamp(1 - CLIP, 1 + CLIP) * a).mean()
            loss = pi_loss + 0.5 * (value - ret[mb]).pow(2).mean() - ent_coef * entropy
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()

    total += ENVS * STEPS
    update += 1
    if update == 1 or update % 10 == 0:
        snapshot(first + update)
    if update % 10 == 0 and scores:
        torch.save(net.state_dict(), "snake_cnn.pt")
        print(f"min {elapsed:5.1f} | steps {total/1e6:6.2f}M | {total/(time.time()-start):5.0f} steps/s | avg score {np.mean(scores):5.1f}"
              f" | max {max(scores):3d}", flush=True)

torch.save(net.state_dict(), "snake_cnn.pt")
snapshot(first + update)
print("done", total)
