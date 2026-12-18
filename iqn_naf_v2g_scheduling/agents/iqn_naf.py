"""IQN-NAF: distributional, actor-free. The method under test.

Cell (no-actor, distribution) of the 2x2 design; see
`iqn_naf_ev_reproduction/扩展对比实验设计.md` and `IQN_NAF_建模过程.md`.

    Z_tau(s,a) = V_tau(s) - 1/2 sum_i d_i(s) (a_i - mu_i(s))^2

with `mu(s)` and `P(s) = diag(d(s))` depending on the STATE ONLY: the quantile
level enters the value head alone through a cosine embedding. Two consequences
(FIX-8 / the risk-invariance lemma):

  1. `argmax_a sum_q w_q Z_{tau_q}(s,a) = mu(s)` for ANY non-negative weights
     and ANY set of quantile levels -- so the executed action is identical for
     risk = none / cpw / cvar, and one forward pass of mu is enough;
  2. at fixed weights, changing `risk` cannot directly change the deployed
     greedy action. Changing the training distortion can nevertheless change
     shared parameters and the learned policy indirectly (E6/E6.1).

The distortion beta(tau) is applied in BOTH places at once (the reference
implementation's [FIX-7]): as the value-head input and as the weight basis of
the quantile-Huber loss. `scripts/smoke_test_iqn.py` T6 guards this.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch.optim import Adam

try:
    from config import IQNNAFConfig
    from agents.networks import IQNNAFNet, naf_advantage
    from utils.replay_buffer import ReplayBuffer
    from utils.risk import beta_tau, quantile_huber
    from utils.torch_io import load_torch, save_torch
except ImportError:  # package-style import fallback
    from ..config import IQNNAFConfig  # type: ignore
    from .networks import IQNNAFNet, naf_advantage  # type: ignore
    from ..utils.replay_buffer import ReplayBuffer  # type: ignore
    from ..utils.risk import beta_tau, quantile_huber  # type: ignore
    from ..utils.torch_io import load_torch, save_torch  # type: ignore


class IQNNAFAgent:
    def __init__(self, cfg: IQNNAFConfig | None = None, seed: int = 0):
        self.cfg = cfg or IQNNAFConfig()
        torch.manual_seed(seed)
        self.device = torch.device(self.cfg.device)
        c = self.cfg

        self.net = IQNNAFNet(c.state_dim, c.action_dim, c.hidden, c.n_cos,
                             c.action_bound).to(self.device)
        self.net_target = copy.deepcopy(self.net)
        for p in self.net_target.parameters():
            p.requires_grad_(False)

        self.opt = Adam(self.net.parameters(), lr=c.lr)
        self.buffer = ReplayBuffer(c.buffer_size, c.state_dim, c.action_dim,
                                   seed=seed)
        self.rng = np.random.default_rng(seed + 1000)
        self._env_steps = 0

    # ------------------------------------------------------------------ utils
    def _t(self, x) -> torch.Tensor:
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)

    def _beta(self, tau: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        return beta_tau(tau, c.risk, c.xi, c.cvar_alpha, c.wang_eta)

    def _online_tau(self, tau: torch.Tensor) -> torch.Tensor:
        """Quantile levels used by the current-state value prediction."""
        return self._beta(tau) if self.cfg.distortion_location in ("both", "loss_only") else tau

    def _target_tau(self, tau: torch.Tensor) -> torch.Tensor:
        """Quantile levels used by the bootstrap target."""
        return self._beta(tau) if self.cfg.distortion_location in ("both", "target_only") else tau

    def _loss_tau(self, tau: torch.Tensor) -> torch.Tensor:
        """Quantile levels that define quantile-regression loss weights."""
        return self._beta(tau) if self.cfg.distortion_location in ("both", "loss_only") else tau

    @property
    def noise_std(self) -> float:
        c = self.cfg
        frac = min(1.0, self._env_steps / max(1, c.noise_decay_steps))
        return float(c.noise_start + frac * (c.noise_end - c.noise_start))

    def _soft_update(self) -> None:
        tau = self.cfg.tau
        with torch.no_grad():
            for p, p_t in zip(self.net.parameters(),
                              self.net_target.parameters()):
                p_t.mul_(1.0 - tau).add_(tau * p)

    # ------------------------------------------------------------------- act
    @torch.no_grad()
    def greedy_action_norm(self, state: np.ndarray,
                           risk: str | None = None) -> np.ndarray:
        """Normalised greedy action. `risk` is accepted only to *demonstrate*
        the lemma -- the returned value must be identical for every setting."""
        s = self._t(np.asarray(state, dtype=np.float32)).unsqueeze(0)
        placeholder = torch.full((1, 1), 0.5, device=self.device)
        mu, _, _ = self.net(s, placeholder)
        return mu.squeeze(0).cpu().numpy()

    @torch.no_grad()
    def select_action(self, state: np.ndarray,
                      deterministic: bool = False) -> float:
        a = self.greedy_action_norm(state)
        if not deterministic:
            a = a + self.noise_std * self.rng.standard_normal(a.shape)
        a = np.clip(a, -1.0, 1.0)
        return float(self.cfg.action_bound * a[0])

    def store(self, s, a, r, c, s2, done) -> None:
        self.buffer.add(s, a, r - self.cfg.sigma * c, 0.0, s2, float(done))
        self._env_steps += 1

    # ---------------------------------------------------------------- update
    def update(self) -> dict:
        c = self.cfg
        if len(self.buffer) < c.batch_size:
            return {}
        b = self.buffer.sample(c.batch_size)
        s, s2 = self._t(b["s"]), self._t(b["s2"])
        r, d = self._t(b["r"]), self._t(b["d"])
        a_norm = self._t(b["a"]) / c.action_bound

        B = s.shape[0]
        K, K2 = c.n_tau, c.n_tau_prime

        if c.distortion_location not in ("both", "loss_only", "target_only"):
            raise ValueError(f"unknown distortion_location {c.distortion_location!r}")
        tau = torch.rand(B, K, device=self.device)
        online_tau = self._online_tau(tau)
        loss_tau = self._loss_tau(tau)
        mu, dvec, v = self.net(s, online_tau)                # v: [B,K]
        z = v - naf_advantage(a_norm, mu, dvec).unsqueeze(-1)  # [B,K]

        with torch.no_grad():
            tau2 = torch.rand(B, K2, device=self.device)
            btau2 = self._target_tau(tau2)
            _, _, v_t = self.net_target(s2, btau2)           # [B,K']
            y = r.unsqueeze(-1) + c.gamma * (1.0 - d).unsqueeze(-1) * v_t

        delta = y.unsqueeze(1) - z.unsqueeze(2)              # [B,K,K']
        hub = quantile_huber(delta, c.kappa)
        # distortion enters the loss weights as well as the network input
        w = (loss_tau.unsqueeze(-1) - (delta.detach() < 0).float()).abs()
        loss = (w * hub).mean()

        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), c.grad_clip)
        self.opt.step()
        self._soft_update()
        return dict(loss_q=float(loss.item()), risk=c.risk,
                    noise_std=self.noise_std)

    # -------------------------------------------------------------------- io
    def save(self, path: str) -> None:
        save_torch(dict(net=self.net.state_dict(), env_steps=self._env_steps,
                        cfg=vars(self.cfg)), path)

    def load(self, path: str) -> None:
        ckpt = load_torch(path, map_location=self.device, weights_only=False)
        self.net.load_state_dict(ckpt["net"])
        self.net_target = copy.deepcopy(self.net)
        self._env_steps = int(ckpt.get("env_steps", 0))
