"""SAC baseline with penalty-shaped reward (paper Section 4.2).

Standard maximum-entropy SAC (Haarnoja et al., 2018) applied to the
penalty-shaped reward  r' = R_t - sigma * R^c_t  with sigma in {1.2, 0.12}
("larger/smaller penalty" in Figs. 1-4, 10-11). This is exactly the AL-SAC
backbone minus the cost critics and the augmented-Lagrangian machinery.
Hyperparameters follow Table 2; the entropy multiplier settings are reused
from the AL-SAC row ("partially shared").
"""
from __future__ import annotations

import copy
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam

try:
    from config import PenalizedRLConfig
    from agents.networks import GaussianActor, DoubleCritic
    from utils.replay_buffer import ReplayBuffer
    from utils.torch_io import load_torch, save_torch
except ImportError:  # package-style import fallback
    from ..config import PenalizedRLConfig  # type: ignore
    from .networks import GaussianActor, DoubleCritic  # type: ignore
    from ..utils.replay_buffer import ReplayBuffer  # type: ignore
    from ..utils.torch_io import load_torch, save_torch  # type: ignore


class PenalizedSACAgent:
    def __init__(self, cfg: PenalizedRLConfig | None = None, seed: int = 0):
        self.cfg = cfg or PenalizedRLConfig()
        torch.manual_seed(seed)
        self.device = torch.device(self.cfg.device)
        c = self.cfg

        self.actor = GaussianActor(c.state_dim, c.action_dim, c.hidden,
                                   c.action_bound).to(self.device)
        self.critic = DoubleCritic(c.state_dim, c.action_dim,
                                   c.hidden).to(self.device)
        self.critic_target = copy.deepcopy(self.critic)
        for p in self.critic_target.parameters():
            p.requires_grad_(False)

        self.opt_actor = Adam(self.actor.parameters(), lr=c.lr)
        self.opt_critic = Adam(self.critic.parameters(), lr=c.lr)

        # entropy multiplier (same convention as AL-SAC: projected update)
        self.alpha = float(c.alpha_init)

        self.buffer = ReplayBuffer(c.buffer_size, c.state_dim, c.action_dim,
                                   seed=seed)

    # ------------------------------------------------------------------ utils
    def _t(self, x) -> torch.Tensor:
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)

    def _soft_update(self) -> None:
        tau = self.cfg.tau
        with torch.no_grad():
            for p, p_t in zip(self.critic.parameters(),
                              self.critic_target.parameters()):
                p_t.mul_(1.0 - tau).add_(tau * p)

    # ------------------------------------------------------------------- act
    @torch.no_grad()
    def select_action(self, state: np.ndarray,
                      deterministic: bool = False) -> float:
        s = self._t(np.asarray(state, dtype=np.float32)).unsqueeze(0)
        if deterministic:
            _, _, a_det = self.actor.sample(s)
            return float(a_det.squeeze(0).cpu().numpy()[0])
        a, _, _ = self.actor.sample(s)
        return float(a.squeeze(0).cpu().numpy()[0])

    def store(self, s, a, r, c, s2, done) -> None:
        # Penalty-shaped reward (Section 4.2).
        self.buffer.add(s, a, r - self.cfg.sigma * c, 0.0, s2, float(done))

    # ---------------------------------------------------------------- update
    def update(self) -> dict:
        c = self.cfg
        if len(self.buffer) < c.batch_size:
            return {}
        b = self.buffer.sample(c.batch_size)
        s, a = self._t(b["s"]), self._t(b["a"])
        r, s2, d = self._t(b["r"]), self._t(b["s2"]), self._t(b["d"])

        with torch.no_grad():
            a2, logp2, _ = self.actor.sample(s2)
            q_next = self.critic_target.q_min(s2, a2) - self.alpha * logp2
            y = r + c.gamma * (1.0 - d) * q_next
        q1, q2 = self.critic(s, a)
        loss_critic = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.opt_critic.zero_grad(set_to_none=True)
        loss_critic.backward()
        self.opt_critic.step()

        a_pi, logp, _ = self.actor.sample(s)
        loss_actor = (self.alpha * logp - self.critic.q_min(s, a_pi)).mean()
        self.opt_actor.zero_grad(set_to_none=True)
        loss_actor.backward()
        self.opt_actor.step()

        # projected entropy-multiplier update (same as AL-SAC)
        with torch.no_grad():
            self.alpha = float(max(0.0, self.alpha + c.mult_lr *
                                   (c.target_entropy + logp.mean().item())))

        self._soft_update()
        return dict(loss_critic=float(loss_critic.item()),
                    loss_actor=float(loss_actor.item()), alpha=self.alpha)

    # --------------------------------------------------------------- io
    def save(self, path: str) -> None:
        save_torch(dict(actor=self.actor.state_dict(),
                        critic=self.critic.state_dict(),
                        alpha=self.alpha, cfg=vars(self.cfg)), path)

    def load(self, path: str) -> None:
        ckpt = load_torch(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target = copy.deepcopy(self.critic)
        self.alpha = float(ckpt["alpha"])
