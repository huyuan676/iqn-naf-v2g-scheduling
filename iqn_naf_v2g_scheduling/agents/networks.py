"""Network architectures for AL-SAC (paper Table 2: hidden [256, 256]).

Actor  : stochastic Gaussian policy, reparameterized, tanh-squashed to
         [-action_bound, action_bound]  (paper Eq. 20).
Critics: TWO double-critic sets -- one pair for the reward action-value
         Q_phi(s,a) (Eq. 14-16) and one pair for the cost action-value
         Q^c_varphi(s,a) (Eq. 17-19). Double critics mitigate
         overestimation bias.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0
_LOG_2PI = math.log(2.0 * math.pi)


def mlp(sizes, activation=nn.ReLU) -> nn.Sequential:
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(activation())
    return nn.Sequential(*layers)


class GaussianActor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int,
                 hidden=(256, 256), action_bound: float = 6.0):
        super().__init__()
        self.trunk = mlp([state_dim, *hidden])
        self.mu_head = nn.Linear(hidden[-1], action_dim)
        self.log_std_head = nn.Linear(hidden[-1], action_dim)
        self.action_bound = float(action_bound)

    def forward(self, state):
        h = self.trunk(state)
        mu = self.mu_head(h)
        log_std = torch.clamp(self.log_std_head(h), LOG_STD_MIN, LOG_STD_MAX)
        return mu, log_std

    def sample(self, state):
        """Reparameterized tanh-Gaussian sample (Eq. 20).

        Returns (scaled_action, log_prob, scaled_deterministic_action).
        """
        mu, log_std = self.forward(state)
        std = log_std.exp()
        eps = torch.randn_like(mu)
        u = mu + std * eps                                # reparameterization
        a = torch.tanh(u)
        # Gaussian log-prob + tanh correction (change of variables)
        logp = (-0.5 * eps.pow(2) - log_std - 0.5 * _LOG_2PI).sum(-1)
        logp = logp - torch.log(1.0 - a.pow(2) + 1e-6).sum(-1)
        return self.action_bound * a, logp, self.action_bound * torch.tanh(mu)


class DoubleCritic(nn.Module):
    """Twin Q networks; q_min() implements the double-critic min trick."""

    def __init__(self, state_dim: int, action_dim: int, hidden=(256, 256)):
        super().__init__()
        self.q1 = mlp([state_dim + action_dim, *hidden, 1])
        self.q2 = mlp([state_dim + action_dim, *hidden, 1])

    def forward(self, state, action):
        x = torch.cat([state, action], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)

    def q_min(self, state, action):
        q1, q2 = self.forward(state, action)
        return torch.min(q1, q2)


class DeterministicActor(nn.Module):
    """DDPG actor: deterministic tanh policy scaled to +/- action_bound."""

    def __init__(self, state_dim: int, action_dim: int,
                 hidden=(256, 256), action_bound: float = 6.0):
        super().__init__()
        self.net = mlp([state_dim, *hidden, action_dim])
        self.action_bound = float(action_bound)

    def forward(self, state):
        return self.action_bound * torch.tanh(self.net(state))


class Critic(nn.Module):
    """Single Q network (used by the DDPG baseline)."""

    def __init__(self, state_dim: int, action_dim: int, hidden=(256, 256)):
        super().__init__()
        self.q = mlp([state_dim + action_dim, *hidden, 1])

    def forward(self, state, action):
        x = torch.cat([state, action], dim=-1)
        return self.q(x).squeeze(-1)


class GaussianPolicyFixedStd(nn.Module):
    """CPO/TRPO-style Gaussian policy: state-dependent mean (MLP) with a
    state-independent log-std parameter. Actions are NOT tanh-squashed;
    the environment clips them to the action bounds (README #D3)."""

    def __init__(self, state_dim: int, action_dim: int,
                 hidden=(64, 64), init_log_std: float = 0.0):
        super().__init__()
        self.mu_net = mlp([state_dim, *hidden, action_dim])
        self.log_std = nn.Parameter(
            torch.full((action_dim,), float(init_log_std)))

    def forward(self, state):
        mu = self.mu_net(state)
        std = torch.exp(self.log_std).expand_as(mu)
        return mu, std


# ===========================================================================
# NAF / IQN-NAF family (added 2026-09-22, see iqn_naf_ev_reproduction/
# 扩展对比实验设计.md). All three nets work in the NORMALISED action space
# a_norm in (-1, 1); the agents scale by action_bound on the way out, so the
# environment interface stays unchanged.
# ===========================================================================
P_MIN = 1e-3          # floor of the diagonal precision matrix P(s)


def naf_advantage(a_norm: torch.Tensor, mu: torch.Tensor,
                  d: torch.Tensor) -> torch.Tensor:
    """-1/2 (a - mu)^T P (a - mu) for diagonal P = diag(d).

    `a_norm` is [B, A]; `mu`, `d` are [B, A]. Returns [B].
    Because P is positive definite this term is strictly concave in a, which
    is what makes argmax_a Q(s, a) = mu(s) exact and closed form.
    """
    return 0.5 * (((a_norm - mu) ** 2) * d).sum(-1)


class NAFNet(nn.Module):
    """Normalised Advantage Function net: Q(s,a) with a closed-form max.

        Q(s,a) = V(s) - 1/2 sum_i d_i(s) (a_i - mu_i(s))^2

    Single network, no actor (see the modelling document, section 1).
    """

    def __init__(self, state_dim: int, action_dim: int, hidden=(256, 256),
                 action_bound: float = 6.0, p_min: float = P_MIN):
        super().__init__()
        self.trunk = mlp([state_dim, *hidden])
        self.mu_head = nn.Linear(hidden[-1], action_dim)
        self.p_head = nn.Linear(hidden[-1], action_dim)
        self.v_head = nn.Linear(hidden[-1], 1)
        self.action_bound = float(action_bound)
        self.p_min = float(p_min)

    def forward(self, state):
        phi = self.trunk(state)
        mu = torch.tanh(self.mu_head(phi))
        d = torch.nn.functional.softplus(self.p_head(phi)) + self.p_min
        v = self.v_head(phi).squeeze(-1)
        return mu, d, v

    def q_value(self, state, a_norm, out=None):
        mu, d, v = self.forward(state) if out is None else out
        return v - naf_advantage(a_norm, mu, d)


class IQNNAFNet(nn.Module):
    """Decoupled IQN-NAF net (modelling document section 3.1, FIX-8).

        Z_tau(s,a) = V_tau(s) - 1/2 sum_i d_i(s) (a_i - mu_i(s))^2

    mu(s) and P(s) depend on the state ONLY -- the quantile level enters the
    value head alone, through a cosine embedding. That decoupling is exactly
    what makes the risk-invariant greedy action lemma hold.
    """

    def __init__(self, state_dim: int, action_dim: int, hidden=(256, 256),
                 n_cos: int = 64, action_bound: float = 6.0,
                 p_min: float = P_MIN):
        super().__init__()
        self.trunk = mlp([state_dim, *hidden])              # phi(s)
        self.cos_emb = mlp([n_cos, hidden[-1], hidden[-1]])  # emb(tau)
        self.mu_head = nn.Linear(hidden[-1], action_dim)
        self.p_head = nn.Linear(hidden[-1], action_dim)
        self.v_head = mlp([hidden[-1], hidden[-1], 1])
        self.register_buffer("iota", torch.arange(1, n_cos + 1).float() / n_cos)
        self.action_bound = float(action_bound)
        self.p_min = float(p_min)

    def forward(self, state, beta_tau_levels: torch.Tensor):
        """`beta_tau_levels` is [B, K]; returns (mu [B,A], d [B,A], v [B,K])."""
        phi = self.trunk(state)                                   # [B,H]
        cos = torch.cos(math.pi * beta_tau_levels.unsqueeze(-1) * self.iota)
        emb = torch.relu(self.cos_emb(cos))                       # [B,K,H]
        psi = phi.unsqueeze(1) * emb                              # Hadamard
        v = self.v_head(psi).squeeze(-1)                          # [B,K]
        mu = torch.tanh(self.mu_head(phi))
        d = torch.nn.functional.softplus(self.p_head(phi)) + self.p_min
        return mu, d, v

    def z_value(self, state, a_norm, beta_tau_levels):
        mu, d, v = self.forward(state, beta_tau_levels)
        return v - naf_advantage(a_norm, mu, d).unsqueeze(-1)


class IQNQuantileCritic(nn.Module):
    """Twin IQN critics over (state, action), used by IQN-SAC.

    Same cosine-embedding value head as IQNNAFNet, but the action enters as an
    INPUT (there is no quadratic parameterisation), because IQN-SAC keeps an
    explicit stochastic actor.
    """

    def __init__(self, state_dim: int, action_dim: int, hidden=(256, 256),
                 n_cos: int = 64):
        super().__init__()
        self.trunk1 = mlp([state_dim + action_dim, *hidden])
        self.trunk2 = mlp([state_dim + action_dim, *hidden])
        self.cos_emb = mlp([n_cos, hidden[-1], hidden[-1]])       # shared
        self.v1 = mlp([hidden[-1], hidden[-1], 1])
        self.v2 = mlp([hidden[-1], hidden[-1], 1])
        self.register_buffer("iota", torch.arange(1, n_cos + 1).float() / n_cos)

    def _embed(self, beta_tau_levels: torch.Tensor):
        cos = torch.cos(math.pi * beta_tau_levels.unsqueeze(-1) * self.iota)
        return torch.relu(self.cos_emb(cos))                      # [B,K,H]

    def forward(self, state, action, beta_tau_levels: torch.Tensor):
        """Returns (z1, z2), each [B, K]."""
        x = torch.cat([state, action], dim=-1)
        emb = self._embed(beta_tau_levels)
        z1 = self.v1(self.trunk1(x).unsqueeze(1) * emb).squeeze(-1)
        z2 = self.v2(self.trunk2(x).unsqueeze(1) * emb).squeeze(-1)
        return z1, z2

    def z_min(self, state, action, beta_tau_levels: torch.Tensor):
        z1, z2 = self.forward(state, action, beta_tau_levels)
        return torch.min(z1, z2)
