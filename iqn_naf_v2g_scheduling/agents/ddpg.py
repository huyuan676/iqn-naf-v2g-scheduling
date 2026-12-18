"""DDPG baseline (Lillicrap et al., ICLR 2016) with penalty-shaped reward.

Paper Section 4.2: DDPG cannot be used directly on the CMDP, so the reward
is reshaped as  r' = R_t - sigma * R^c_t  with sigma in {1.2, 0.12}
("larger penalty" / "smaller penalty" in Figs. 1-4, 8-9).
Hyperparameters follow Table 2 (hidden [256,256], batch 256, gamma 0.995,
lr 5e-4). [ASSUMPTION] soft-update tau = 5e-3 and OU exploration noise
(theta 0.15, sigma 0.2) scaled by the action bound -- not reported.
"""
from __future__ import annotations

import copy
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam

try:
    from config import DDPGConfig
    from agents.networks import DeterministicActor, Critic
    from utils.replay_buffer import ReplayBuffer
    from utils.torch_io import load_torch, save_torch
except ImportError:  # package-style import fallback
    from ..config import DDPGConfig  # type: ignore
    from .networks import DeterministicActor, Critic  # type: ignore
    from ..utils.replay_buffer import ReplayBuffer  # type: ignore
    from ..utils.torch_io import load_torch, save_torch  # type: ignore


class OUNoise:
    """Ornstein-Uhlenbeck exploration noise (original DDPG paper)."""

    def __init__(self, dim: int, theta: float = 0.15, sigma: float = 0.2,
                 seed: int = 0):
        self.dim = dim
        self.theta = theta
        self.sigma = sigma
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros(dim, dtype=np.float32)

    def reset(self) -> None:
        self.state = np.zeros(self.dim, dtype=np.float32)

    def sample(self) -> np.ndarray:
        dx = self.theta * (0.0 - self.state) + \
            self.sigma * self.rng.standard_normal(self.dim)
        self.state = self.state + dx.astype(np.float32)
        return self.state


class DDPGAgent:
    """Off-policy DDPG on the penalty-shaped reward r - sigma * c."""

    def __init__(self, cfg: DDPGConfig | None = None, seed: int = 0):
        self.cfg = cfg or DDPGConfig()
        torch.manual_seed(seed)
        self.device = torch.device(self.cfg.device)
        c = self.cfg

        self.actor = DeterministicActor(c.state_dim, c.action_dim, c.hidden,
                                        c.action_bound).to(self.device)
        self.actor_target = copy.deepcopy(self.actor)
        self.critic = Critic(c.state_dim, c.action_dim,
                             c.hidden).to(self.device)
        self.critic_target = copy.deepcopy(self.critic)
        for p in list(self.actor_target.parameters()) + \
                 list(self.critic_target.parameters()):
            p.requires_grad_(False)

        self.opt_actor = Adam(self.actor.parameters(), lr=c.lr)
        self.opt_critic = Adam(self.critic.parameters(), lr=c.lr)

        self.noise = OUNoise(c.action_dim, c.ou_theta, c.ou_sigma, seed=seed)
        self.noise_rng = np.random.default_rng(seed + 2000)
        self._env_steps = 0
        self.buffer = ReplayBuffer(c.buffer_size, c.state_dim, c.action_dim,
                                   seed=seed)

    # ------------------------------------------------------------------ utils
    def _t(self, x) -> torch.Tensor:
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)

    def _soft_update(self) -> None:
        tau = self.cfg.tau
        with torch.no_grad():
            for online, target in ((self.actor, self.actor_target),
                                   (self.critic, self.critic_target)):
                for p, p_t in zip(online.parameters(), target.parameters()):
                    p_t.mul_(1.0 - tau).add_(tau * p)

    # ------------------------------------------------------------------- act
    @torch.no_grad()
    def select_action(self, state: np.ndarray,
                      deterministic: bool = False) -> float:
        s = self._t(np.asarray(state, dtype=np.float32)).unsqueeze(0)
        a = float(self.actor(s).squeeze(0).cpu().numpy()[0])
        if not deterministic:
            if self.cfg.exploration == "scheduled_gaussian":
                frac = min(1.0, self._env_steps /
                           max(1, self.cfg.noise_decay_steps))
                std = self.cfg.noise_start + frac * (
                    self.cfg.noise_end - self.cfg.noise_start)
                a = np.clip(a / self.cfg.action_bound +
                            std * self.noise_rng.standard_normal(), -1.0, 1.0)
                a *= self.cfg.action_bound
            elif self.cfg.exploration == "ou":
                a += float(self.noise.sample()[0]) * \
                    self.cfg.action_bound * self.cfg.noise_scale
            else:
                raise ValueError(f"unknown DDPG exploration {self.cfg.exploration!r}")
        return float(np.clip(a, -self.cfg.action_bound, self.cfg.action_bound))

    def store(self, s, a, r, c, s2, done) -> None:
        # Penalty-shaped reward (Section 4.2); cost channel unused afterwards.
        self.buffer.add(s, a, r - self.cfg.sigma * c, 0.0, s2, float(done))
        self._env_steps += 1

    # ---------------------------------------------------------------- update
    def update(self) -> dict:
        c = self.cfg
        if len(self.buffer) < c.batch_size:
            return {}
        b = self.buffer.sample(c.batch_size)
        s, a = self._t(b["s"]), self._t(b["a"])
        r, s2, d = self._t(b["r"]), self._t(b["s2"]), self._t(b["d"])

        with torch.no_grad():
            a2 = self.actor_target(s2)
            y = r + c.gamma * (1.0 - d) * self.critic_target(s2, a2)
        loss_critic = F.mse_loss(self.critic(s, a), y)
        self.opt_critic.zero_grad(set_to_none=True)
        loss_critic.backward()
        self.opt_critic.step()

        loss_actor = -self.critic(s, self.actor(s)).mean()
        self.opt_actor.zero_grad(set_to_none=True)
        loss_actor.backward()
        self.opt_actor.step()

        self._soft_update()
        return dict(loss_critic=float(loss_critic.item()),
                    loss_actor=float(loss_actor.item()))

    # --------------------------------------------------------------- io
    def save(self, path: str) -> None:
        save_torch(dict(actor=self.actor.state_dict(),
                        critic=self.critic.state_dict(), cfg=vars(self.cfg)),
                   path)

    def load(self, path: str) -> None:
        ckpt = load_torch(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.actor_target = copy.deepcopy(self.actor)
        self.critic_target = copy.deepcopy(self.critic)
