"""AL-SAC: Augmented-Lagrangian Soft Actor-Critic (paper Section 3).

Core ideas implemented here:
  * Off-policy SAC backbone (Eq. 7-8) with experience replay.
  * Double critics for BOTH reward Q_phi (Eq. 14-16) and cost Q^c_varphi
    (Eq. 17-19), each with soft-updated target networks.
  * Augmented-Lagrangian relaxation of the CMDP (Eq. 13, 21): the actor
    maximizes the Lagrangian; multipliers alpha (entropy) and lambda
    (cost) are updated by projected gradient steps (Eq. 22-24).

DEVIATION FROM THE PRINTED EQUATIONS (documented in README.md #D1):
  The dual updates are implemented with the standard primal-dual signs for
  the saddle problem in Eq. (13):
      lambda <- [lambda + lr * (E[Qc] - Jc_bar)]+     (grows under violation)
      alpha  <- [alpha  + lr * (target_entropy + E[log pi])]+
  Read literally, the OCR'd Eq. (23)/(24) would *decrease* a multiplier
  exactly when its constraint is being violated, which cannot enforce the
  constraint; the directions above are the ones consistent with the
  max_pi min_{alpha,lambda} saddle formulation the paper states.
"""
from __future__ import annotations

import copy
import os
from collections import deque

import numpy as np

try:
    import torch
    import torch.nn.functional as F
    from torch.optim import Adam
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "AL-SAC requires PyTorch. A CPU build is sufficient: "
        "pip install torch --index-url https://download.pytorch.org/whl/cpu"
    ) from e

try:
    from config import ALSACConfig
    from agents.networks import GaussianActor, DoubleCritic
    from utils.replay_buffer import ReplayBuffer
    from utils.torch_io import load_torch, save_torch
except ImportError:  # package-style import fallback
    from ..config import ALSACConfig  # type: ignore
    from .networks import GaussianActor, DoubleCritic  # type: ignore
    from ..utils.replay_buffer import ReplayBuffer  # type: ignore
    from ..utils.torch_io import load_torch, save_torch  # type: ignore


class ALSACAgent:
    def __init__(self, cfg: ALSACConfig | None = None, seed: int = 0):
        self.cfg = cfg or ALSACConfig()
        torch.manual_seed(seed)
        self.device = torch.device(self.cfg.device)
        c = self.cfg

        self.actor = GaussianActor(c.state_dim, c.action_dim, c.hidden,
                                   c.action_bound).to(self.device)
        self.critic_r = DoubleCritic(c.state_dim, c.action_dim,
                                     c.hidden).to(self.device)
        self.critic_c = DoubleCritic(c.state_dim, c.action_dim,
                                     c.hidden).to(self.device)
        self.target_critic_r = copy.deepcopy(self.critic_r)
        self.target_critic_c = copy.deepcopy(self.critic_c)
        for p in list(self.target_critic_r.parameters()) + \
                 list(self.target_critic_c.parameters()):
            p.requires_grad_(False)

        self.opt_actor = Adam(self.actor.parameters(), lr=c.lr)
        self.opt_critic_r = Adam(self.critic_r.parameters(), lr=c.lr)
        self.opt_critic_c = Adam(self.critic_c.parameters(), lr=c.lr)

        # Lagrange multipliers (Table 2: init 0, lr 1e-5)
        self.alpha = float(c.alpha_init)
        self.lam = float(c.lambda_init)
        self._recent_session_costs = deque(maxlen=max(1, int(c.dual_window_sessions)))
        self._episode_cost = 0.0
        self._dual_update_due = False

        self.buffer = ReplayBuffer(c.buffer_size, c.state_dim, c.action_dim,
                                   seed=seed)
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ utils
    def _t(self, x: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)

    def _soft_update(self, online, target) -> None:
        tau = self.cfg.tau
        with torch.no_grad():
            for p, p_t in zip(online.parameters(), target.parameters()):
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
        self.buffer.add(s, a, r, c, s2, float(done))
        self._episode_cost += float(c)
        if done:
            self._recent_session_costs.append(self._episode_cost)
            self._episode_cost = 0.0
            self._dual_update_due = True

    # ---------------------------------------------------------------- update
    def update(self) -> dict:
        c = self.cfg
        if len(self.buffer) < c.batch_size:
            return {}
        b = self.buffer.sample(c.batch_size)
        s, a = self._t(b["s"]), self._t(b["a"])
        r, cost = self._t(b["r"]), self._t(b["c"])
        s2, d = self._t(b["s2"]), self._t(b["d"])

        # ---- reward critics (Eq. 14-16), entropy-augmented target ----
        with torch.no_grad():
            a2, logp2, _ = self.actor.sample(s2)
            q_next = self.target_critic_r.q_min(s2, a2) - self.alpha * logp2
            y = r + c.gamma * (1.0 - d) * q_next
        q1, q2 = self.critic_r(s, a)
        loss_r = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.opt_critic_r.zero_grad(set_to_none=True)
        loss_r.backward()
        self.opt_critic_r.step()

        # ---- cost critics (Eq. 17-19), NO entropy term on cost value ----
        with torch.no_grad():
            qc_next = self.target_critic_c.q_min(s2, a2)
            yc = cost + c.cost_gamma * (1.0 - d) * qc_next
        qc1, qc2 = self.critic_c(s, a)
        loss_c = F.mse_loss(qc1, yc) + F.mse_loss(qc2, yc)
        self.opt_critic_c.zero_grad(set_to_none=True)
        loss_c.backward()
        self.opt_critic_c.step()

        # ---- actor: minimize the augmented-Lagrangian SAC objective (Eq. 13/21)
        a_pi, logp, _ = self.actor.sample(s)
        q_r_min = self.critic_r.q_min(s, a_pi)
        q_c_min = self.critic_c.q_min(s, a_pi)
        # For g(theta) = E[cost] - Jc_bar <= 0, the projected
        # augmented-Lagrangian term is
        #   ( [max(0, lambda + rho*g)]^2 - lambda^2 ) / (2*rho).
        # The sampled cost critic estimates the per-session undiscounted sum;
        # rho is c.delta_lam. Keep the -lambda^2 constant in the logged loss
        # so its magnitude matches the stated equation (it has no actor grad).
        g = q_c_min - c.jc_bar
        rho = max(float(c.delta_lam), 1e-12)
        projected = torch.relu(self.lam + rho * g)
        aug_lagrangian = (projected.square() - self.lam ** 2) / (2.0 * rho)
        loss_actor = (
            (self.alpha * logp - q_r_min).mean()
            + aug_lagrangian.mean()
        )
        self.opt_actor.zero_grad(set_to_none=True)
        loss_actor.backward()
        self.opt_actor.step()

        # ---- dual updates, projected to non-negative (Eq. 23-24, see #D1) ----
        with torch.no_grad():
            if self._dual_update_due and self._recent_session_costs:
                recent_cost = float(np.mean(self._recent_session_costs))
                self.lam = float(max(0.0, self.lam + c.mult_lr *
                                     (recent_cost - c.jc_bar)))
                self._dual_update_due = False
            self.alpha = float(max(0.0, self.alpha + c.mult_lr *
                                   (c.target_entropy + logp.mean().item())))

        # ---- soft target updates ----
        self._soft_update(self.critic_r, self.target_critic_r)
        self._soft_update(self.critic_c, self.target_critic_c)

        return dict(loss_r=float(loss_r.item()), loss_c=float(loss_c.item()),
                    loss_actor=float(loss_actor.item()),
                    alpha=self.alpha, lam=self.lam,
                    q_r=float(q_r_min.mean().item()),
                    q_c=float(q_c_min.mean().item()),
                    recent_session_cost=(float(np.mean(self._recent_session_costs))
                                         if self._recent_session_costs else float("nan")))

    # --------------------------------------------------------------- io
    def save(self, path: str) -> None:
        save_torch(dict(actor=self.actor.state_dict(),
                        critic_r=self.critic_r.state_dict(),
                        critic_c=self.critic_c.state_dict(),
                        alpha=self.alpha, lam=self.lam, cfg=vars(self.cfg)),
                   path)

    def load(self, path: str) -> None:
        ckpt = load_torch(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic_r.load_state_dict(ckpt["critic_r"])
        self.critic_c.load_state_dict(ckpt["critic_c"])
        self.target_critic_r = copy.deepcopy(self.critic_r)
        self.target_critic_c = copy.deepcopy(self.critic_c)
        self.alpha, self.lam = float(ckpt["alpha"]), float(ckpt["lam"])
