"""Numpy replay buffer storing CMDP transitions (s, a, r, cost, s', done)."""
from __future__ import annotations

import numpy as np


class ReplayBuffer:
    def __init__(self, capacity: int, state_dim: int, action_dim: int,
                 seed: int = 0):
        self.capacity = int(capacity)
        self.s = np.zeros((self.capacity, state_dim), dtype=np.float32)
        self.a = np.zeros((self.capacity, action_dim), dtype=np.float32)
        self.r = np.zeros(self.capacity, dtype=np.float32)
        self.c = np.zeros(self.capacity, dtype=np.float32)   # CMDP cost
        self.s2 = np.zeros((self.capacity, state_dim), dtype=np.float32)
        self.d = np.zeros(self.capacity, dtype=np.float32)   # done flag
        self.ptr = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def add(self, s, a, r, c, s2, d) -> None:
        i = self.ptr
        self.s[i] = s
        self.a[i] = a
        self.r[i] = r
        self.c[i] = c
        self.s2[i] = s2
        self.d[i] = d
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict:
        idx = self.rng.integers(0, self.size, size=batch_size)
        return dict(s=self.s[idx], a=self.a[idx], r=self.r[idx],
                    c=self.c[idx], s2=self.s2[idx], d=self.d[idx])

    def __len__(self) -> int:
        return self.size
