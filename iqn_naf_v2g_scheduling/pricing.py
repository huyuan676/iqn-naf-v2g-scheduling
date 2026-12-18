"""Recomputable real-time price model -- Xiao et al. 2024, Eq. (2)-(6).

Why this module exists
======================
`ev_realtime_price.py` computes the price with whole-window statistics::

    Cf0 = z(load) + z(s2) + z(dp)        # z() over the ENTIRE 578-day window
    Cf  = (Cf0 - min) / (max - min)      # min/max over the ENTIRE window
    Ct  = alpha*C0 + (1-alpha)*Cf        # alpha = 0.5

Every ``Ct_t`` therefore depends on data from after ``t``. As a static input
series that is only a construction choice, but it **cannot be used in a closed
loop** -- the loop would need the future to price the present.

Calibration vs evaluation
=========================
The model is split into a one-off CALIBRATION on the historical no-EV base load
and a cheap EVALUATION on whatever load profile is being priced::

    calibrate:   mu/sd of load, mu/sd of dp, the standardised s2 term per
                 hour-of-day, and the 0-1 normalisation min/max
    evaluate:    Cf0(L) = (L - mu_L)/sd_L + s2_std(h) + (dp - mu_dp)/sd_dp
                 Cf     = (Cf0 - cf0_min) / (cf0_max - cf0_min)
                 Ct     = alpha*C0 + (1 - alpha)*Cf

The calibrated constants come from history -- exactly what an operator would
have -- so the closed loop is causal. Feeding the base load back in reproduces
the published CSV pointwise, which :func:`validate_against_csv` asserts.

Scale invariance (loads the whole fleet design)
-----------------------------------------------
z-scores, the z-score of ``dp``, and the min/max normalisation are all invariant
to a pure rescaling of the load. So **scaling the national MW series down to a
community level leaves the baseline price unchanged**, while the EV fleet --
now a meaningful fraction of that smaller load -- can actually move it. The
fleet therefore operates on the price signal with a real elasticity, and the
baseline still reproduces the published curve exactly.

A faithful defect, kept
-----------------------
``s2`` is a per-hour-of-day constant (one value per hour, identical on every
day -- verified on the CSV), so its standardised form contributes only a fixed
diurnal offset and carries no day-to-day information. That is a property of the
original model and is preserved here. If Eq.(3) was meant to capture "how
unusual is *today* at this hour", it should have been a rolling-window
variance; switching to that is a modelling change, not an implementation fix,
so it is offered as an explicit option (:func:`rolling_s2_std`) rather than
silently applied.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np


@dataclass(frozen=True)
class PriceCalibration:
    """Everything the price model needs, fixed once on the base load."""

    alpha: float
    load_mu: float
    load_sd: float
    dp_mu: float
    dp_sd: float
    s2_std_by_hour: np.ndarray      # (24,) standardised s2 term
    cf0_min: float
    cf0_max: float
    n_days: int
    units: str = "CNY/kWh"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["s2_std_by_hour"] = list(map(float, self.s2_std_by_hour))
        return d


def _zscore(x: np.ndarray) -> np.ndarray:
    """z(x) = (x - mu)/sigma with ddof=0, matching the original script."""
    sd = float(np.std(x, ddof=0))
    if sd <= 0:
        return np.zeros_like(x)
    return (x - float(np.mean(x))) / sd


def _time_diff(load_flat: np.ndarray) -> np.ndarray:
    """dp_t = p_t - p_{t-1} over the FLAT series; first point is 0.

    Flattening means the first hour of day d is differenced against the last
    hour of day d-1, exactly as the original script does on the whole series.
    """
    dp = np.empty_like(load_flat)
    dp[0] = 0.0
    dp[1:] = np.diff(load_flat)
    return dp


def s2_by_hour(load_2d: np.ndarray, ddof: int = 0) -> np.ndarray:
    """Eq.(3): variance of the load at each hour-of-day, across all days.

    Returns (24,). This is one value per hour -- see the module docstring on
    why that means the term carries no day-to-day information.
    """
    assert load_2d.ndim == 2 and load_2d.shape[1] == 24, load_2d.shape
    return np.var(load_2d, axis=0, ddof=ddof)


def rolling_s2_std(load_2d: np.ndarray, window_days: int = 30) -> np.ndarray:
    """OPTIONAL causal replacement for Eq.(3): trailing-window variance.

    Returns (n_days, 24) of the standardised s2 term. Days before the window is
    full reuse the expanding-window estimate. Not used by default -- it is a
    different model, offered for a sensitivity check.
    """
    n_days = load_2d.shape[0]
    out = np.empty_like(load_2d)
    for d in range(n_days):
        lo = max(0, d - window_days)
        v = np.var(load_2d[lo:d + 1], axis=0, ddof=0) if d > 0 \
            else np.var(load_2d[:1], axis=0, ddof=0)
        out[d] = v
    return _zscore(out.ravel()).reshape(n_days, 24)


def calibrate(load_2d: np.ndarray, alpha: float = 0.5) -> PriceCalibration:
    """Fix every constant of the price model on the base load.

    `load_2d` must be in the SAME unit as the load that will later be priced
    (the env's scaled community load). Because the model is scale invariant the
    resulting prices are identical to the raw-MW calibration.
    """
    assert load_2d.ndim == 2 and load_2d.shape[1] == 24, load_2d.shape
    flat = load_2d.ravel().astype(np.float64)
    s2h = s2_by_hour(load_2d)
    # the original z-scores the per-timestamp s2 array, each hour appearing
    # n_days times -> the equally-weighted mean/std of the 24 values
    s2_std_h = _zscore(s2h)
    cf0 = _zscore(flat) + np.tile(s2_std_h, load_2d.shape[0]) \
        + _zscore(_time_diff(flat))
    return PriceCalibration(
        alpha=float(alpha),
        load_mu=float(np.mean(flat)), load_sd=float(np.std(flat, ddof=0)),
        dp_mu=float(np.mean(_time_diff(flat))),
        dp_sd=float(np.std(_time_diff(flat), ddof=0)),
        s2_std_by_hour=s2_std_h,
        cf0_min=float(cf0.min()), cf0_max=float(cf0.max()),
        n_days=int(load_2d.shape[0]),
    )


def evaluate(load_2d: np.ndarray, c0_2d: np.ndarray,
             cal: PriceCalibration) -> tuple[np.ndarray, np.ndarray]:
    """Price any load profile under the fixed calibration.

    Returns (cf_2d, price_2d), both (n_days, 24), CNY/kWh. This is what the
    closed loop calls each round.
    """
    assert load_2d.shape == c0_2d.shape and load_2d.shape[1] == 24
    n_days = load_2d.shape[0]
    flat = load_2d.ravel().astype(np.float64)
    span = cal.cf0_max - cal.cf0_min
    if abs(span) < 1e-12:
        raise ValueError("degenerate calibration: cf0_min == cf0_max")
    cf0 = ((flat - cal.load_mu) / cal.load_sd
           + np.tile(cal.s2_std_by_hour, n_days)
           + (_time_diff(flat) - cal.dp_mu) / cal.dp_sd)
    cf = (cf0 - cal.cf0_min) / span
    price = cal.alpha * c0_2d.ravel() + (1.0 - cal.alpha) * cf
    return cf.reshape(n_days, 24), price.reshape(n_days, 24)


def validate_against_csv(dic: dict, cal: PriceCalibration,
                         tol: float = 1e-6) -> dict:
    """Assert that evaluating the base load reproduces the published CSV.

    This is the strongest available check on the module: it pins the calibration
    AND the evaluation against the original script's own output.
    """
    cf, price = evaluate(dic["load_mw"], dic["c0"], cal)
    d_cf = float(np.max(np.abs(cf - dic["cf"])))
    d_pr = float(np.max(np.abs(price - dic["price"])))
    return dict(max_abs_err_cf=d_cf, max_abs_err_price=d_pr,
                ok=bool(d_cf <= tol and d_pr <= tol), tol=tol)


# --------------------------------------------------------------------- closed loop
def close_loop(base_load: np.ndarray, c0_2d: np.ndarray, cal: PriceCalibration,
               ev_load_fn, n_rounds: int = 8, tol: float = 1e-4,
               damping: float = 0.5, verbose: bool = True) -> dict:
    """Iterate price <-> EV response until the aggregate load stops moving.

    `ev_load_fn(price_2d) -> (n_days, 24)` returns the AGGREGATE EV charging
    load in the same unit as `base_load` (positive = net charging). It will
    normally run a simulation with a trained policy held fixed, so the loop
    finds a price/behaviour fixed point rather than retraining.

    Round 0 prices the base load, which is the signal the agents were trained
    on; later rounds price the load the fleet actually creates.

    DAMPING is not optional in practice. The price is built from the load and
    the fleet reacts to the price, which is a POSITIVE feedback: charging moves
    into the newly cheap hours, which lowers those hours further. Undamped
    iteration (damping=1) oscillates and never settles -- measured on this
    system, the relative step stays around 0.5-0.7 of the load's standard
    deviation for every round. `damping` (0, 1] relaxes the update,

        L_{k+1} = (1-d)*L_k + d*(base + EV(price(L_k)))

    which contracts the map. Report the value you used, and whether it
    converged: the oscillation itself is a result about the feedback loop.
    """
    load = base_load.copy()
    hist = []
    converged = False
    for r in range(n_rounds + 1):
        _, price = evaluate(load, c0_2d, cal)
        ev = np.asarray(ev_load_fn(price), dtype=np.float64)
        if ev.shape != base_load.shape:
            raise ValueError(f"ev_load_fn returned {ev.shape}, "
                             f"expected {base_load.shape}")
        new_load = base_load + ev
        if damping < 1.0 and r > 0:
            new_load = (1.0 - damping) * load + damping * new_load
        delta = float(np.std(new_load - load)) / max(cal.load_sd, 1e-12)
        hist.append(dict(round=r, load_std=float(np.std(new_load)),
                         rel_delta=delta))
        if verbose:
            print(f"  [close_loop] round {r}: EV mean load "
                  f"{ev.mean():+.2f}/hour-step | load std {np.std(new_load):,.1f} | "
                  f"rel delta {delta:.2e}", flush=True)
        load = new_load
        if r > 0 and delta < tol:
            converged = True
            if verbose:
                print(f"  [close_loop] converged after {r} round(s)", flush=True)
            break
    if not converged and verbose:
        print(f"  [close_loop] NOT converged after {n_rounds} rounds "
              f"(damping={damping}); the price-load feedback oscillates -- "
              f"the last iterate is reported, treat it with care", flush=True)
    _, price = evaluate(load, c0_2d, cal)
    return dict(price=price, load=load, ev_load=load - base_load,
                history=hist, converged=converged, damping=damping)
