"""CPO baseline (Achiam et al., 2017; paper Section 4.2).

On-policy constrained policy optimization for the CMDP. Per iteration the
agent collects `steps_per_iter` on-policy samples (paper: 256), then solves
    maximize_d  g^T d   s.t.  c + b^T d <= 0,  (1/2) d^T H d <= delta
in closed form via its 1-D convex dual over the constraint multiplier nu
(the KL multiplier lambda is eliminated analytically), where H is the
Fisher information matrix (analytic Gaussian KL), inverted implicitly by
conjugate gradient with damping. A backtracking line search on the exact
surrogates follows, then the reward/cost value functions are refit.

[ASSUMPTIONS] (not reported in the paper): trust-region delta = 0.01,
Fisher damping 0.1, CG iters 10, GAE lambda 0.95, value nets [64,64] fit
80 iters at lr 1e-3, state-independent Gaussian std (init 1.0), unbounded
Gaussian actions -- the environment clips them to [-6, 6] (README #D3).
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Normal
from torch.optim import Adam

try:
    from config import CPOConfig
    from agents.networks import GaussianPolicyFixedStd, mlp
    from utils.torch_io import load_torch, save_torch
except ImportError:  # package-style import fallback
    from ..config import CPOConfig  # type: ignore
    from .networks import GaussianPolicyFixedStd, mlp  # type: ignore
    from ..utils.torch_io import load_torch, save_torch  # type: ignore


# --------------------------------------------------------------------- utils
def _flat_params(model: torch.nn.Module) -> torch.Tensor:
    return torch.nn.utils.parameters_to_vector(model.parameters()).detach().clone()


def _set_params(model: torch.nn.Module, vec: torch.Tensor) -> None:
    torch.nn.utils.vector_to_parameters(vec, model.parameters())


def _flat_grad(grads) -> torch.Tensor:
    return torch.cat([g.reshape(-1) for g in grads]).detach()


def _cg(f_Ax, b: torch.Tensor, iters: int = 10, tol: float = 1e-10) -> torch.Tensor:
    """Conjugate gradient solve of Ax = b for symmetric PSD A (implicit)."""
    x = torch.zeros_like(b)
    r = b.clone()
    p = b.clone()
    rs = float(r @ r)
    for _ in range(iters):
        Ap = f_Ax(p)
        alpha = rs / (float(p @ Ap) + 1e-16)
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = float(r @ r)
        if rs_new < tol:
            break
        p = r + (rs_new / (rs + 1e-16)) * p
        rs = rs_new
    return x


def _gaussian_kl(mu_old, std_old, mu_new, std_new) -> torch.Tensor:
    """KL(N_old || N_new) for diagonal Gaussians, summed over action dim."""
    var_old, var_new = std_old ** 2, std_new ** 2
    kl = torch.log(std_new / std_old) \
        + (var_old + (mu_old - mu_new) ** 2) / (2.0 * var_new) - 0.5
    return kl.sum(-1)


@torch.no_grad()
def _backtracking_line_search(policy, states, actions, mu_old, std_old,
                             logp_old, advantages, theta0, direction,
                             cost_gradient, cost_residual, delta, recovery,
                             backtrack_iters):
    """Reject invalid trial policies before constructing Normal or accepting KL.

    A very large proposed step can underflow exp(log_std) to zero. That trial
    must be rejected and shortened, just like any KL-violating trial. Do not
    clip the policy variance or accept NaN surrogates; retain the old policy
    if no valid step passes the original acceptance conditions.
    """
    reward0 = float(advantages.mean())
    rejected_invalid = 0
    for j in range(backtrack_iters):
        step = (0.5 ** j) * direction
        candidate = theta0 + step
        if not torch.isfinite(candidate).all():
            rejected_invalid += 1
            continue
        _set_params(policy, candidate)
        mu, std = policy(states)
        if not (torch.isfinite(mu).all() and torch.isfinite(std).all()
                and (std > 0).all()):
            rejected_invalid += 1
            continue
        logp = Normal(mu, std).log_prob(actions).sum(-1)
        kl = float(_gaussian_kl(mu_old, std_old, mu, std).mean())
        ratio = torch.exp(logp - logp_old)
        reward = float((advantages * ratio).mean())
        c_lin = cost_residual + float(cost_gradient @ step)
        if not (torch.isfinite(logp).all() and torch.isfinite(ratio).all()
                and math.isfinite(kl) and math.isfinite(reward)
                and math.isfinite(c_lin)):
            rejected_invalid += 1
            continue
        if kl > delta:
            continue
        if recovery:
            ok = float(cost_gradient @ step) < 0.0
        elif cost_residual < 0.0:
            ok = reward >= reward0 and c_lin <= 0.0
        else:
            ok = reward >= reward0 and c_lin <= cost_residual
        if ok:
            return True, j, kl, rejected_invalid
    _set_params(policy, theta0)
    return False, -1, 0.0, rejected_invalid


class CPOAgent:
    """On-policy CPO with GAE and dual-solved trust-region update."""

    def __init__(self, cfg: CPOConfig | None = None, seed: int = 0):
        self.cfg = cfg or CPOConfig()
        torch.manual_seed(seed)
        self.device = torch.device(self.cfg.device)
        c = self.cfg

        self.policy = GaussianPolicyFixedStd(c.state_dim, c.action_dim,
                                             c.hidden, c.init_log_std).to(self.device)
        self.v_r = mlp([c.state_dim, *c.hidden, 1]).to(self.device)
        self.v_c = mlp([c.state_dim, *c.hidden, 1]).to(self.device)
        self.opt_vr = Adam(self.v_r.parameters(), lr=c.value_lr)
        self.opt_vc = Adam(self.v_c.parameters(), lr=c.value_lr)

        self._buf: dict[str, list] = dict(s=[], a=[], r=[], c=[], s2=[], done=[])
        self._steps_since_update = 0
        self._last_done = True
        self.n_updates = 0

    # ------------------------------------------------------------------- act
    @torch.no_grad()
    def select_action(self, state: np.ndarray,
                      deterministic: bool = False) -> float:
        s = torch.as_tensor(np.asarray(state, dtype=np.float32),
                            device=self.device).unsqueeze(0)
        mu, std = self.policy(s)
        a = mu[0] if deterministic else Normal(mu, std).sample()[0]
        return float(a.cpu().numpy()[0])  # env clips to [-6, 6]

    def store(self, s, a, r, c, s2, done) -> None:
        self._buf["s"].append(np.asarray(s, dtype=np.float32))
        self._buf["a"].append(float(a))
        self._buf["r"].append(float(r))
        self._buf["c"].append(float(c))
        self._buf["s2"].append(np.asarray(s2, dtype=np.float32))
        self._buf["done"].append(bool(done))
        self._steps_since_update += 1
        self._last_done = bool(done)

    # ---------------------------------------------------------------- update
    def update(self) -> dict:
        c = self.cfg
        if self._steps_since_update < c.steps_per_iter or not self._last_done:
            return {}

        # ---- unpack batch (whole episodes only) ----
        s = torch.as_tensor(np.array(self._buf["s"]), dtype=torch.float32,
                            device=self.device)
        a = torch.as_tensor(np.array(self._buf["a"]), dtype=torch.float32,
                            device=self.device).unsqueeze(-1)
        rew = np.array(self._buf["r"], dtype=np.float64)
        cost = np.array(self._buf["c"], dtype=np.float64)
        s2 = torch.as_tensor(np.array(self._buf["s2"]), dtype=torch.float32,
                             device=self.device)
        done = np.array(self._buf["done"], dtype=np.float64)
        n = len(rew)

        # ---- values from the CURRENT (pre-update) nets ----
        with torch.no_grad():
            v_r = self.v_r(s).squeeze(-1).cpu().numpy().astype(np.float64)
            v_r2 = self.v_r(s2).squeeze(-1).cpu().numpy().astype(np.float64)
            v_c = self.v_c(s).squeeze(-1).cpu().numpy().astype(np.float64)
            v_c2 = self.v_c(s2).squeeze(-1).cpu().numpy().astype(np.float64)

        # ---- GAE advantages & returns-to-go ----
        def gae(r_, v_, v2_, gamma):
            adv = np.zeros(n, dtype=np.float64)
            last = 0.0
            for t in reversed(range(n)):
                delta = r_[t] + gamma * v2_[t] * (1.0 - done[t]) - v_[t]
                last = delta + gamma * c.gae_lambda * (1.0 - done[t]) * last
                adv[t] = last
            return adv

        adv_r = gae(rew, v_r, v_r2, c.gamma)
        adv_c = gae(cost, v_c, v_c2, c.cost_gamma)
        ret_r = adv_r + v_r
        ret_c = adv_c + v_c
        adv_c_t = torch.as_tensor(adv_c, dtype=torch.float32, device=self.device)
        adv_r_t = torch.as_tensor(adv_r, dtype=torch.float32, device=self.device)
        adv_r_t = (adv_r_t - adv_r_t.mean()) / (adv_r_t.std() + 1e-8)

        # ---- E3: raw, undiscounted session cost sums -> constraint residual ----
        ep_disc_costs, acc = [], 0.0
        for t in range(n):
            acc += cost[t]
            if done[t] > 0:
                ep_disc_costs.append(acc)
                acc, disc = 0.0, 1.0
        c_scalar = float(np.mean(ep_disc_costs)) - c.jc_bar

        # ---- old (behavior) distribution, detached ----
        with torch.no_grad():
            mu_old, std_old = self.policy(s)
        logp_old = Normal(mu_old, std_old).log_prob(a).sum(-1).detach()

        # ---- policy gradient g (reward) and cost gradient b ----
        params = list(self.policy.parameters())
        mu, std = self.policy(s)
        logp = Normal(mu, std).log_prob(a).sum(-1)
        g = _flat_grad(torch.autograd.grad((logp * adv_r_t).mean(), params,
                                           retain_graph=True))
        b = _flat_grad(torch.autograd.grad((logp * adv_c_t).mean(), params,
                                           retain_graph=True))

        # ---- Fisher-vector product via analytic KL ----
        kl = _gaussian_kl(mu_old, std_old, mu, std).mean()
        kl_grads = torch.autograd.grad(kl, params, create_graph=True)
        kl_flat = torch.cat([t.reshape(-1) for t in kl_grads])

        def fvp(v: torch.Tensor) -> torch.Tensor:
            # retain_graph=True: CG calls fvp repeatedly on the same KL graph
            g2 = torch.autograd.grad((kl_flat * v).sum(), params,
                                     retain_graph=True)
            return _flat_grad(g2) + c.damping * v

        x = _cg(fvp, g, c.cg_iters)          # H^{-1} g
        B = _cg(fvp, b, c.cg_iters)          # H^{-1} b
        q = float(g @ x)                     # g^T H^{-1} g
        r_ = float(g @ B)                    # g^T H^{-1} b
        s_ = max(float(b @ B), 1e-12)        # b^T H^{-1} b
        delta = c.delta_kl

        # ---- step direction: closed-form via 1-D dual over nu ----
        recovery = False
        nu = 0.0
        if float(b @ b) < 1e-12 and c_scalar < 0:
            # no constraint pressure: pure TRPO step
            w = x * math.sqrt(2.0 * delta / max(q, 1e-16))
        elif c_scalar > 0.0 and c_scalar ** 2 >= 2.0 * delta * s_:
            # linearized constraint infeasible inside the trust region
            # (max achievable b^T d is sqrt(2*delta*s) < c): pure recovery
            # step, the nu -> infinity limit of the dual solution
            w = -B * math.sqrt(2.0 * delta / s_)
            recovery = True
        else:
            # minimize convex dual f(nu) = sqrt(2 d (q - 2 nu r + nu^2 s)) - nu c
            def f(nu_: float) -> float:
                val = max(q - 2.0 * nu_ * r_ + nu_ * nu_ * s_, 1e-16)
                return math.sqrt(2.0 * delta * val) - nu_ * c_scalar

            if f(1e-7) >= f(0.0):
                nu = 0.0
            else:
                lo, hi = 0.0, 1.0
                while f(hi) < f(hi / 2.0) and hi < 1e6:
                    hi *= 2.0
                gr = (math.sqrt(5.0) - 1.0) / 2.0
                x1, x2 = hi - gr * (hi - lo), lo + gr * (hi - lo)
                f1, f2 = f(x1), f(x2)
                for _ in range(80):
                    if f1 > f2:
                        lo = x1
                        x1, f1 = x2, f2
                        x2 = lo + gr * (hi - lo)
                        f2 = f(x2)
                    else:
                        hi = x2
                        x2, f2 = x1, f1
                        x1 = hi - gr * (hi - lo)
                        f1 = f(x1)
                nu = 0.5 * (lo + hi)
            lam = math.sqrt(max(q - 2.0 * nu * r_ + nu * nu * s_, 1e-16)
                            / (2.0 * delta))
            w = (x - nu * B) / lam

        # ---- backtracking line search on exact surrogates ----
        theta0 = _flat_params(self.policy)
        accepted, j_used, kl_new, invalid_trials = _backtracking_line_search(
            self.policy, s, a, mu_old, std_old, logp_old, adv_r_t, theta0, w,
            b, c_scalar, delta, recovery, c.backtrack_iters)

        # ---- refit value functions ----
        ret_r_t = torch.as_tensor(ret_r, dtype=torch.float32, device=self.device)
        ret_c_t = torch.as_tensor(ret_c, dtype=torch.float32, device=self.device)
        for _ in range(c.value_iters):
            self.opt_vr.zero_grad(set_to_none=True)
            F.mse_loss(self.v_r(s).squeeze(-1), ret_r_t).backward()
            self.opt_vr.step()
            self.opt_vc.zero_grad(set_to_none=True)
            F.mse_loss(self.v_c(s).squeeze(-1), ret_c_t).backward()
            self.opt_vc.step()

        # ---- clear on-policy buffer ----
        self._buf = dict(s=[], a=[], r=[], c=[], s2=[], done=[])
        self._steps_since_update = 0
        self.n_updates += 1
        return dict(steps=n, ep_ret=float(np.sum(rew)) / max(len(ep_disc_costs), 1),
                    ep_cost=float(np.sum(cost)) / max(len(ep_disc_costs), 1),
                    c_scalar=c_scalar, nu=nu, recovery=recovery,
                    kl=kl_new, accepted=accepted, backtracks=j_used,
                    invalid_policy_trials=invalid_trials)

    # --------------------------------------------------------------- io
    def save(self, path: str) -> None:
        save_torch(dict(policy=self.policy.state_dict(),
                        v_r=self.v_r.state_dict(), v_c=self.v_c.state_dict(),
                        cfg=vars(self.cfg)), path)

    def load(self, path: str) -> None:
        ckpt = load_torch(path, map_location=self.device, weights_only=False)
        self.policy.load_state_dict(ckpt["policy"])
        self.v_r.load_state_dict(ckpt["v_r"])
        self.v_c.load_state_dict(ckpt["v_c"])
