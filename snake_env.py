"""Many Snake games played at once with NumPy.

Observation (4 x 12 x 12): head, body, food, wall. The board is rotated so the
snake always faces up. Actions: 0 = turn left, 1 = straight, 2 = turn right.
"""
import numpy as np

N = 10                                                     # playable board is N x N
DIRS = np.array([(-1, 0), (0, 1), (1, 0), (0, -1)])        # up, right, down, left


class SnakeEnv:
    def __init__(self, num_envs=1, seed=None):
        self.n = num_envs
        self.rng = np.random.default_rng(seed)
        self.body = np.zeros((num_envs, N, N), np.int16)   # turns until a cell is free
        self.head = np.zeros((num_envs, 2), np.int64)
        self.food = np.zeros((num_envs, 2), np.int64)
        self.dir = np.zeros(num_envs, np.int64)
        self.length = np.zeros(num_envs, np.int64)
        self.hunger = np.zeros(num_envs, np.int64)
        for i in range(num_envs):
            self._reset(i)

    def _reset(self, i):
        d = self.rng.integers(4)
        r, c = self.rng.integers(2, N - 2, size=2)
        self.body[i] = 0
        for k in range(3):                                 # head first, then tail
            self.body[i, r - k * DIRS[d, 0], c - k * DIRS[d, 1]] = 3 - k
        self.head[i], self.dir[i] = (r, c), d
        self.length[i], self.hunger[i] = 3, 0
        self._place_food(i)

    def _place_food(self, i):
        empty = np.flatnonzero(self.body[i].ravel() == 0)
        self.food[i] = divmod(int(self.rng.choice(empty)), N)

    def step(self, actions):
        """Returns reward, done, and the final score of each finished game (else -1)."""
        idx = np.arange(self.n)
        self.dir = (self.dir + actions - 1) % 4
        new = self.head + DIRS[self.dir]
        wall = ((new < 0) | (new >= N)).any(1)
        r, c = new[:, 0].clip(0, N - 1), new[:, 1].clip(0, N - 1)
        eat = ~wall & (new == self.food).all(1)

        self.body -= ((self.body > 0) & ~eat[:, None, None]).astype(np.int16)
        dead = wall | (self.body[idx, r, c] > 0)
        alive = ~dead
        self.length += eat
        self.body[idx[alive], r[alive], c[alive]] = self.length[alive]
        self.head[alive] = new[alive]
        self.hunger = np.where(eat, 0, self.hunger + 1)

        won = alive & (self.length == N * N)
        starved = alive & (self.hunger > 100 + 2 * self.length)
        done = dead | won | starved
        reward = np.where(eat, 1.0, -0.005).astype(np.float32)
        reward[dead] = -1.0
        reward[starved] = -0.5
        reward[won] += 1.0

        score = np.where(done, self.length - 3, -1)
        for i in idx[eat & ~done]:
            self._place_food(i)
        for i in idx[done]:
            self._reset(i)
        return reward, done, score

    def observe(self):
        idx = np.arange(self.n)
        obs = np.zeros((self.n, 4, N + 2, N + 2), np.float32)
        obs[:, 3] = 1
        obs[:, 3, 1:-1, 1:-1] = 0
        obs[idx, 0, self.head[:, 0] + 1, self.head[:, 1] + 1] = 1
        # body value = how long the cell stays blocked, so the net can follow its tail
        obs[:, 1, 1:-1, 1:-1] = self.body / self.length[:, None, None]
        obs[idx, 2, self.food[:, 0] + 1, self.food[:, 1] + 1] = 1
        for d in (1, 2, 3):                                # rotate so heading is "up"
            m = self.dir == d
            if m.any():
                obs[m] = np.rot90(obs[m], k=d, axes=(2, 3))
        return obs
