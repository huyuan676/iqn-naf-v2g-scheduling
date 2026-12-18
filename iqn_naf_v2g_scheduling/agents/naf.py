"""NAF baseline: Normalised Advantage Function, actor-free.

Cell (no-actor, expectation) of the 2x2 design in
`iqn_naf_ev_reproduction/扩展对比实验设计.md`.

    Q(s,a) = V(s) - 1/2 sum_i d_i(s) (a_i - mu_i(s))^2,   P = diag(d) > 0

Because the second term is a negative-definite quadratic, Q(s,.) is strictly
concave in a and

    argmax_a Q(s,a) = mu(s)                       (closed form, no inner loop)

so there is no actor network and no `argmax_a Q` tracking. The TD target is
`y = r' + gamma (1-d) V(s')` (no target-policy smoothing, matching the
reference NAFAgent).

Constraint handling: penalty-shaped reward  r' = R_t - sigma R^c_t, identical
to the DDPG / SAC baselines already in the pipeline.

Action convention: the network works in the NORMALISED action space
mu(s) in (-1, 1); `select_action` scales by `action_bound` so the environment
interface is unchanged. `update` therefore converts the stored (env-unit)
action back to normalised units.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam

try:
    from config import NAFConfig
    from agents.networks import NAFNet, naf_advantage
    from utils.replay_buffer import ReplayBuffer
    from utils.torch_io import load_torch, save_torch
except ImportError:  # package-style import fallback
    from ..config import NAFConfig  # type: ignore
    from .networks import NAFNet, naf_advantage  # type: ignore
    from ..utils.replay_buffer import ReplayBuffer  # type: ignore
    from ..utils.torch_io import load_torch, save_torch  # type: ignore


class NAFAgent:
    def __init__(self, cfg: NAFConfig | None = None, seed: int = 0):
        self.cfg = cfg or NAFConfig()
        torch.manual_seed(seed)
        self.device = torch.device(self.cfg.device)
        c = self.cfg

        self.net = NAFNet(c.state_dim, c.action_dim, c.hidden,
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

    @property
    def noise_std(self) -> float:
        """Exploration noise, annealed over the first `noise_decay_steps`."""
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
    def select_action(self, state: np.ndarray,
                      deterministic: bool = False) -> float:
        s = self._t(np.asarray(state, dtype=np.float32)).unsqueeze(0)
        mu, _, _ = self.net(s)
        a = mu.squeeze(0).cpu().numpy()
        if not deterministic:
            a = a + self.noise_std * self.rng.standard_normal(a.shape)
        a = np.clip(a, -1.0, 1.0)
        return float(self.cfg.action_bound * a[0])

    def store(self, s, a, r, c, s2, done) -> None:
        # penalty-shaped reward, same convention as DDPG / SAC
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
        a_norm = self._t(b["a"]) / c.action_bound      # env units -> normalised

        with torch.no_grad():
            _, _, v_next = self.net_target(s2)
            y = r + c.gamma * (1.0 - d) * v_next
        mu, dvec, v = self.net(s)
        q = v - naf_advantage(a_norm, mu, dvec)
        loss = F.smooth_l1_loss(q, y)

        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), c.grad_clip)
        self.opt.step()
        self._soft_update()
        return dict(loss_q=float(loss.item()), noise_std=self.noise_std)

    # -------------------------------------------------------------------- io
    def save(self, path: str) -> None:
        save_torch(dict(net=self.net.state_dict(), env_steps=self._env_steps,
                        cfg=vars(self.cfg)), path)

    def load(self, path: str) -> None:
        ckpt = load_torch(path, map_location=self.device, weights_only=False)
        self.net.load_state_dict(ckpt["net"])
        self.net_target = copy.deepcopy(self.net)
        self._env_steps = int(ckpt.get("env_steps", 0))
