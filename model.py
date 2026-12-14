import torch.nn as nn


class SnakeCNN(nn.Module):
    """CNN with a policy head (which move) and a value head (how good is this board)."""

    def __init__(self, hidden=256):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(4, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),     # 12 -> 6
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 6 * 6, hidden), nn.ReLU(),
        )
        self.policy = nn.Linear(hidden, 3)
        self.value = nn.Linear(hidden, 1)
        nn.init.orthogonal_(self.policy.weight, 0.01)

    def forward(self, x):
        h = self.features(x)
        return self.policy(h), self.value(h).squeeze(-1)
