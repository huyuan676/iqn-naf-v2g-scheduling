"""Risk distortions and quantile losses shared by the IQN agents.

The distortion beta(tau) reshapes the quantile levels so that the same
quantile-regression machinery optimises a *distorted expectation*

    J_beta(pi) = int_0^1 F^{-1}_{Z^pi}(beta(tau)) d tau

instead of the plain mean. Three settings are supported, matching the
modelling document (section 3.3):

    cpw  : beta(tau) = tau^xi / (tau^xi + (1-tau)^xi)^(1/xi)   (xi = 0.71)
    cpw_mirror : beta(tau) = 1 - CPW(1-tau; xi)              (E6.1)
    cvar : beta(tau) = alpha * tau                             (alpha = 0.1)
    wang : beta(tau) = Phi(Phi^-1(tau) + eta)
    none : beta(tau) = tau                                     (risk neutral)

In the both-side setting beta enters the online quantile inputs, quantile
loss weights and bootstrap target inputs. E6 also isolates these sites;
E6.1 retains both-side training. Fixed-weight NAF greedy actions are not
directly conditioned on the quantile transform.
"""
from __future__ import annotations

import numpy as np
import torch

RISK_CHOICES = ("none", "cpw", "cpw_mirror", "cvar", "wang")


def beta_tau(tau: torch.Tensor, risk: str = "none", xi: float = 0.71,
             cvar_alpha: float = 0.1, wang_eta: float = 0.0) -> torch.Tensor:
    """Torch distortion applied to sampled quantile levels."""
    if risk == "cpw":
        n = tau.pow(xi)
        d = (tau.pow(xi) + (1.0 - tau).pow(xi)).pow(1.0 / xi)
        return n / (d + 1e-8)
    if risk == "cpw_mirror":
        if not np.isfinite(xi) or xi <= 0:
            raise ValueError('mirror CPW requires finite xi > 0')
        if xi == 1.0:
            return tau
        # For tau in [0,1] the denominator is strictly positive. Keeping
        # it exact preserves endpoints and the analytical mirror identity.
        n = (1.0 - tau).pow(xi)
        d = (tau.pow(xi) + n).pow(1.0 / xi)
        return (1.0 - n / d).clamp(0.0, 1.0)
    if risk == "cvar":
        return tau * cvar_alpha
    if risk == "wang":
        clipped = tau.clamp(min=1e-7, max=1.0 - 1e-7)
        normal_quantile = 2.0**0.5 * torch.erfinv(2.0 * clipped - 1.0)
        return 0.5 * (1.0 + torch.erf((normal_quantile + wang_eta) / 2.0**0.5))
    if risk == "none":
        return tau
    raise ValueError(f"unknown risk {risk!r}; expected one of {RISK_CHOICES}")


def beta_tau_np(tau: np.ndarray, risk: str = "none", xi: float = 0.71,
                cvar_alpha: float = 0.1, wang_eta: float = 0.0) -> np.ndarray:
    if risk == "cpw":
        n = np.power(tau, xi)
        d = np.power(np.power(tau, xi) + np.power(1.0 - tau, xi), 1.0 / xi)
        return n / (d + 1e-8)
    if risk == "cpw_mirror":
        if not np.isfinite(xi) or xi <= 0:
            raise ValueError('mirror CPW requires finite xi > 0')
        if xi == 1.0:
            return np.asarray(tau).copy()
        n = np.power(1.0 - tau, xi)
        d = np.power(np.power(tau, xi) + n, 1.0 / xi)
        return np.clip(1.0 - n / d, 0.0, 1.0)
    if risk == "cvar":
        return tau * cvar_alpha
    if risk == "wang":
        from scipy.special import ndtr, ndtri
        clipped = np.clip(tau, 1e-15, 1.0 - 1e-15)
        return ndtr(ndtri(clipped) + wang_eta)
    if risk == "none":
        return tau
    raise ValueError(f"unknown risk {risk!r}; expected one of {RISK_CHOICES}")


def quantile_huber(delta: torch.Tensor, kappa: float = 1.0) -> torch.Tensor:
    """Quantile Huber loss L_kappa(delta) (paper's Eq. for rho^kappa)."""
    return torch.where(delta.abs() <= kappa,
                       0.5 * delta ** 2,
                       kappa * (delta.abs() - 0.5 * kappa)) / kappa


# --------------------------------------------------------------- reporting side
#: marker written into eval_log.npz so the tail convention is never ambiguous
CVAR_TAIL = "worst"


def cvar_worst(x: np.ndarray, alpha: float = 0.1) -> float:
    """Mean of the WORST `alpha` fraction of the sample (upper tail).

        CVaR_alpha(X) = E[ X | X >= VaR_{1-alpha}(X) ]

    Both quantities this pipeline reports are "smaller is better": the daily
    cost in EUR (negative = the EV earned money by arbitraging) and the
    constraint violation in kWh. The bad tail is therefore the LARGEST values.

    This is the operator used for probe scoring of the risk-distorted runs
    (decision 5: ``CVaR_alpha(cost) + sigma * CVaR_alpha(violation)``) and for
    the tail-risk reporting layer.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        return float("nan")
    k = max(1, int(np.ceil(alpha * x.size)))
    return float(np.sort(x)[-k:].mean())


def cvar_lower(x: np.ndarray, alpha: float = 0.1) -> float:
    """Mean of the BEST `alpha` fraction (lower tail). NOT a risk measure.

    Kept only for backwards compatibility: the probe scoring before
    2026-09-23 used this by mistake, which scored checkpoints on their
    *cheapest* 10 % of days instead of their *worst* 10 %. That inverted tail
    promoted early, still-arbitraging checkpoints for every cpw/cvar run.
    Do not use it for risk reporting.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        return float("nan")
    k = max(1, int(np.ceil(alpha * x.size)))
    return float(np.sort(x)[:k].mean())


def var_worst(x: np.ndarray, alpha: float = 0.1) -> float:
    """Worst-case VaR: the (1 - alpha) quantile of the sample."""
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        return float("nan")
    return float(np.quantile(x, 1.0 - alpha))


def var_lower(x: np.ndarray, alpha: float = 0.1) -> float:
    """Best-case VaR: the alpha-quantile of the sample."""
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        return float("nan")
    return float(np.quantile(x, alpha))
