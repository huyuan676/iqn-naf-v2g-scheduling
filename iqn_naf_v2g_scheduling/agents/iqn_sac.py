"""IQN-SAC: a stochastic actor with a DISTRIBUTIONAL (quantile) critic.

Cell (has-actor, distribution) of the 2x2 design. This algorithm is NOT in the
reference code -- it is defined here so the factorial is complete:

    SAC        = actor-critic + expectation        (twin Q)
    IQN-SAC    = actor-critic + distribution       (twin IQN quantile critic)
    NAF        = no actor     + expectation
    IQN-NAF    = no actor     + distribution

Everything except the critic is kept identical to `agents/sac_penalty.py`, so a
difference between SAC and IQN-SAC is attributable to the distributional critic
alone:
  * same GaussianActor, same reparameterised tanh sample;
  * same penalty-shaped reward  r' = R_t - sigma R^c_t;
  * same PROJECTED entropy-multiplier update
    `alpha <- [alpha + mult_lr (target_entropy + E log pi)]+`;
  * same lr / batch / gamma / tau / buffer.

Distributional detail: the entropy term is subtracted at EVERY quantile level
(`y_j = r' + gamma(1-d)(z'_j - alpha log pi')`), which is the usual
distributional-SAC convention, and the actor maximises the distorted mean of
the critic's quantiles, E_tau[ z(s, a_pi, beta(tau)) ].
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
from torch.optim import Adam

try:
    from config import IQNSACConfig
    from agents.networks import GaussianActor, IQNQuantileCritic
    from utils.replay_buffer import ReplayBuffer
    from utils.risk import beta_tau, quantile_huber
    from utils.torch_io import load_torch, save_torch
except ImportError:  # package-style import fallback
    from ..config import IQNSACConfig  # type: ignore
    from .networks import GaussianActor, IQNQuantileCritic  # type: ignore
    from ..utils.replay_buffer import ReplayBuffer  # type: ignore
    from ..utils.risk import beta_tau, quantile_huber  # type: ignore
    from ..utils.torch_io import load_torch, save_torch  # type: ignore


class IQNSACAgent:
    def __init__(self, cfg: IQNSACConfig | None = None, seed: int = 0):
        self.cfg = cfg or IQNSACConfig()
        torch.manual_seed(seed)
        self.device = torch.device(self.cfg.device)
        c = self.cfg

        self.actor = GaussianActor(c.state_dim, c.action_dim, c.hidden,
                                   c.action_bound).to(self.device)
        self.critic = IQNQuantileCritic(c.state_dim, c.action_dim, c.hidden,
                                        c.n_cos).to(self.device)
        self.critic_target = copy.deepcopy(self.critic)
        for p in self.critic_target.parameters():
            p.requires_grad_(False)

        self.opt_actor = Adam(self.actor.parameters(), lr=c.lr)
        self.opt_critic = Adam(self.critic.parameters(), lr=c.lr)

        self.alpha = float(c.alpha_init)          # projected multiplier, as SAC
        self.buffer = ReplayBuffer(c.buffer_size, c.state_dim, c.action_dim,
                                   seed=seed)

    # ------------------------------------------------------------------ utils
    def _t(self, x) -> torch.Tensor:
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)

    def _beta(self, tau: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        return beta_tau(tau, c.risk, c.xi, c.cvar_alpha)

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
        self.buffer.add(s, a, r - self.cfg.sigma * c, 0.0, s2, float(done))

    # ---------------------------------------------------------------- update
    def update(self) -> dict:
        c = self.cfg
        if len(self.buffer) < c.batch_size:
            return {}
        b = self.buffer.sample(c.batch_size)
        s, a = self._t(b["s"]), self._t(b["a"])
        r, s2, d = self._t(b["r"]), self._t(b["s2"]), self._t(b["d"])
        B = s.shape[0]
        K, K2 = c.n_tau, c.n_tau_prime

        # ---- critic: distorted quantile regression ----
        with torch.no_grad():
            a2, logp2, _ = self.actor.sample(s2)
            tau2 = torch.rand(B, K2, device=self.device)
            btau2 = self._beta(tau2)
            z_next = self.critic_target.z_min(s2, a2, btau2)         # [B,K']
            y = (r.unsqueeze(-1) + c.gamma * (1.0 - d).unsqueeze(-1) *
                 (z_next - self.alpha * logp2.unsqueeze(-1)))

        tau = torch.rand(B, K, device=self.device)
        btau = self._beta(tau)
        z = self.critic.z_min(s, a, btau)                            # [B,K]
        delta = y.unsqueeze(1) - z.unsqueeze(2)                      # [B,K,K']
        hub = quantile_huber(delta, c.kappa)
        w = (btau.unsqueeze(-1) - (delta.detach() < 0).float()).abs()
        loss_critic = (w * hub).mean()

        self.opt_critic.zero_grad(set_to_none=True)
        loss_critic.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), c.grad_clip)
        self.opt_critic.step()

        # ---- actor: distorted mean of the critic's quantiles ----
        a_pi, logp, _ = self.actor.sample(s)
        tau_pi = torch.rand(B, K, device=self.device)
        btau_pi = self._beta(tau_pi)
        z_pi = self.critic.z_min(s, a_pi, btau_pi)                   # [B,K]
        loss_actor = (self.alpha * logp.unsqueeze(-1) - z_pi).mean()

        self.opt_actor.zero_grad(set_to_none=True)
        loss_actor.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), c.grad_clip)
        self.opt_actor.step()

        # ---- projected entropy multiplier (identical to the SAC baseline) ----
        with torch.no_grad():
            self.alpha = float(max(0.0, self.alpha + c.mult_lr *
                                   (c.target_entropy + logp.mean().item())))

        self._soft_update()
        return dict(loss_critic=float(loss_critic.item()),
                    loss_actor=float(loss_actor.item()),
                    alpha=self.alpha, risk=c.risk)

    # -------------------------------------------------------------------- io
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
