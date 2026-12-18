"""Stage-2 evaluation: how much does the fleet flatten the load?

Protocol
========
Stage 1 trains and scores a policy on the SINGLE-vehicle MDP (n_evs=1): its own
draw is ~1e-7 of the grid, so the price it faces is exogenous and the MDP is
well posed. Stage 2 then FROZEN-runs that same policy on `n_evs` vehicles and
measures the aggregate load. Any flattening is therefore emergent -- the reward
only ever paid for the owner's bill, never for the grid.

Two price modes
---------------
open   : the price stays the baseline (the base load drives it, the fleet does
         not). What the agent was trained on.
closed : `pricing.close_loop` recomputes the price from the load the fleet
         actually creates and iterates to a fixed point. This is the feedback
         the study is about: valley charging lowers the valley price further.

Metrics (all per test day, then averaged)
-----------------------------------------
peak / valley / peak-to-valley / std       absolute kW, and % change vs no-EV
load factor  mean/peak                     higher = flatter
ev_peak_hour_share                         EV energy landing in the base load's
                                           top-3 hours (lower = better)
corr(ev, base)                             negative = valley filling
shifted_energy_kwh                         EV energy above vs below the daily
                                           median base load (positive = shifted
                                           into the low-load half)
"""
from __future__ import annotations

import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG = os.path.dirname(_HERE)
for _p in (_PKG, os.path.join(_PKG, "envs")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pricing as P                                            # noqa: E402
from config import EnvConfig, FleetEnvConfig                   # noqa: E402
from envs import rtprice_data as RD                            # noqa: E402
from envs.fleet_ev_charging_env import (FleetEVChargingEnv,     # noqa: E402
                                        FleetSpec, FleetPlugAndPlay,
                                        scale_base_load)

TOP_K_PEAK_HOURS = 3


# --------------------------------------------------------------------- simulate
def simulate(policy, price: np.ndarray, base_load_kw: np.ndarray,
             n_evs: int = 1, cfg: EnvConfig | None = None,
             price_scale: float = 1.25, seed: int = 0,
             days: np.ndarray | None = None) -> dict:
    """Run `policy` on `n_evs` vehicles over `days`.

    `policy(state (n,25)) -> action (n,)`. The env is reused across days, so the
    vehicle set is re-drawn per day from the same distributions -- i.e. each day
    is an independent draw of the neighbourhood, which is what makes the daily
    aggregate profiles directly comparable to the base load.
    """
    cfg = cfg or EnvConfig()
    env = FleetEVChargingEnv(price, base_load_kw, spec=FleetSpec(n_evs=n_evs),
                             cfg=cfg, price_scale=price_scale, seed=seed)
    if days is None:
        days = np.arange(price.shape[0])
    ev_kw = np.zeros((len(days), 24))
    energy = np.zeros(len(days))
    viol = np.zeros(len(days))
    cost = np.zeros(len(days))
    for i, d in enumerate(days):
        s = env.reset(day_index=int(d))
        for _ in range(24):
            a = policy(s)
            s, r, c, done, info = env.step(a)
        ev_kw[i] = env.ev_load_profile()
        energy[i] = info["episode"]["energy_kwh"].mean()
        viol[i] = info["episode"]["violation_kwh"].mean()
        cost[i] = info["episode"]["charging_cost_cny"].mean()
    return dict(ev_kw=ev_kw, days=np.asarray(days), energy_kwh=energy,
                violation_kwh=viol, cost_cny=cost,
                total_kw=base_load_kw[days] + ev_kw,
                base_kw=base_load_kw[days].copy(), n_evs=int(n_evs))


# ---------------------------------------------------------------------- metrics
def metrics(base_kw: np.ndarray, total_kw: np.ndarray,
            ev_kw: np.ndarray) -> dict:
    """Load-fluctuation metrics, averaged over days. All shapes (n_days, 24)."""
    b_peak = base_kw.max(axis=1)
    t_peak = total_kw.max(axis=1)
    b_p2v = base_kw.max(axis=1) - base_kw.min(axis=1)
    t_p2v = total_kw.max(axis=1) - total_kw.min(axis=1)
    b_std = base_kw.std(axis=1)
    t_std = total_kw.std(axis=1)
    b_lf = base_kw.mean(axis=1) / b_peak
    t_lf = total_kw.mean(axis=1) / t_peak

    # base-load diurnal shape decides which hours count as "peak" -- taking it
    # from the base load, not the total, keeps the definition from being
    # circular (a policy could otherwise flatten its own denominator).
    shape = base_kw.mean(axis=0)
    top = np.argsort(shape)[-TOP_K_PEAK_HOURS:]
    share_peak = ev_kw[:, top].sum(axis=1) / np.maximum(ev_kw.sum(axis=1), 1e-12)

    corr = np.array([np.corrcoef(ev_kw[d], base_kw[d])[0, 1]
                     if ev_kw[d].std() > 1e-12 and base_kw[d].std() > 1e-12
                     else np.nan for d in range(ev_kw.shape[0])])
    corr_mean = float(np.nanmean(corr)) if np.isfinite(corr).any() else float("nan")

    med = np.median(base_kw, axis=1, keepdims=True)
    hi = (ev_kw * (base_kw > med)).sum(axis=1)
    lo = (ev_kw * (base_kw <= med)).sum(axis=1)
    shifted = lo - hi                       # positive = net energy into the valley

    out = dict(
        peak_kw=float(t_peak.mean()), base_peak_kw=float(b_peak.mean()),
        peak_reduction_pct=float((1.0 - t_peak.mean() / b_peak.mean()) * 100.0),
        peak_to_valley_kw=float(t_p2v.mean()),
        base_peak_to_valley_kw=float(b_p2v.mean()),
        p2v_reduction_pct=float((1.0 - t_p2v.mean() / b_p2v.mean()) * 100.0),
        std_kw=float(t_std.mean()), base_std_kw=float(b_std.mean()),
        std_reduction_pct=float((1.0 - t_std.mean() / b_std.mean()) * 100.0),
        load_factor=float(t_lf.mean()),
        base_load_factor=float(b_lf.mean()),
        load_factor_gain_pct=float((t_lf.mean() / b_lf.mean() - 1.0) * 100.0),
        ev_peak_hour_share_pct=float(share_peak.mean() * 100.0),
        ev_base_corr=corr_mean,
        shifted_energy_kwh=float(shifted.mean()),
        ev_energy_kwh=float(ev_kw.sum(axis=1).mean()),
        n_days=int(ev_kw.shape[0]),
    )
    return out


# ------------------------------------------------------------------ closed loop
def closed_loop(policy, dic: dict, fcfg: FleetEnvConfig | None = None,
                cfg: EnvConfig | None = None, price_scale: float = 1.25,
                seed: int = 0, days: np.ndarray | None = None,
                pcfg=None, damping: float = 0.5, verbose: bool = True) -> dict:
    """Iterate price <-> fleet response to a fixed point.

    The OPEN-loop reference is simulated explicitly first: the fleet reacts to
    the baseline (no-EV) price, which is the signal the policy was trained on.
    Reporting `cache["last"]` as the open-loop case would be wrong -- by then it
    already holds the closed-loop round.

    The closed-loop metrics are computed on `base + EV(response to the converged
    price)`. If the loop did not converge, that differs from the damped iterate;
    the gap is reported instead of hidden.
    """
    import config as _cfgmod
    fcfg = fcfg or FleetEnvConfig()
    cfg = cfg or EnvConfig()
    pcfg = pcfg or _cfgmod.PriceModelConfig()
    if days is None:
        days = np.arange(dic["price"].shape[0])
    base = scale_base_load(dic["load_mw"], fcfg.base_peak_kw)[days]
    c0 = dic["c0"][days]
    cal = P.calibrate(base, alpha=pcfg.alpha)

    sim_open = simulate(policy, dic["price"][days], base, n_evs=fcfg.n_evs,
                        cfg=cfg, price_scale=price_scale, seed=seed, days=None)

    def ev_load_fn(price_days):
        return simulate(policy, price_days, base, n_evs=fcfg.n_evs, cfg=cfg,
                        price_scale=price_scale, seed=seed, days=None)["ev_kw"]

    res = P.close_loop(base, c0, cal, ev_load_fn,
                       n_rounds=fcfg.close_loop_rounds,
                       tol=fcfg.close_loop_tol, damping=damping,
                       verbose=verbose)
    sim = simulate(policy, res["price"], base, n_evs=fcfg.n_evs, cfg=cfg,
                   price_scale=price_scale, seed=seed, days=None)

    out = dict(sim=sim, sim_open=sim_open, price=res["price"],
               load=res["load"], ev_kw=res["ev_load"],
               history=res["history"], converged=res["converged"],
               damping=damping,
               loop_load_gap_kw=float(np.abs(res["load"] - sim["total_kw"]).mean()),
               baseline_price=dic["price"][days])
    out["metrics"] = metrics(base, sim["total_kw"], sim["ev_kw"])
    out["metrics_open_loop"] = metrics(sim_open["base_kw"],
                                       sim_open["total_kw"], sim_open["ev_kw"])
    return out


# --------------------------------------------------------------------- policies
def policy_from_agent(agent, device=None):
    """Wrap a trained agent as a batched `state (n,25) -> action (n,)`.

    Agents expose `select_action(state, deterministic=True)` returning either a
    scalar or a length-1 array depending on the state's rank, so the shape is
    normalised here once instead of at every call site.
    """
    def _policy(state: np.ndarray) -> np.ndarray:
        st = np.atleast_2d(np.asarray(state, dtype=np.float32))
        n = st.shape[0]
        actions = []
        for i in range(n):
            a = agent.select_action(st[i], deterministic=True)
            actions.append(float(np.asarray(a).reshape(-1)[0]))
        return np.asarray(actions, dtype=np.float64)

    return _policy


def reference_policy(kind: str = "plug_and_play", **kw):
    """Reference policies that need no training.

    plug_and_play  charge at max whenever home -- the unmanaged baseline
    idle           never charge -- the "EVs present but inert" anchor
    price_greedy   charge at max in the cheapest third of the past 24 hours,
                   idle otherwise. A crude price-RESPONSIVE reference, which is
                   what makes the closed loop non-trivial: because the price is
                   built from the load, moving charging into cheap hours lowers
                   those hours' price further. Reads only the observation
                   (the trailing price window), so it is causal.
    """
    if kind == "plug_and_play":
        pp = FleetPlugAndPlay()
        return lambda state: pp.select_action(state)
    if kind == "idle":
        return lambda state: np.zeros(np.atleast_2d(state).shape[0])
    if kind == "price_greedy":
        def _pg(state: np.ndarray) -> np.ndarray:
            st = np.atleast_2d(np.asarray(state, dtype=np.float64))
            hist = st[:, 1:1 + 24]              # P_{t-23..t} (already scaled)
            cur = hist[:, -1]
            thr = np.quantile(hist, 1.0 / 3.0, axis=1)
            return np.where(cur <= thr, 6.0, 0.0)
        return _pg
    raise ValueError(f"unknown reference policy {kind!r}")


# ------------------------------------------------------------------------ report
def format_metrics(m: dict, title: str = "") -> str:
    rows = [
        ("peak load (kW)", f"{m['base_peak_kw']:,.0f}", f"{m['peak_kw']:,.0f}",
         f"{m['peak_reduction_pct']:+.2f} %"),
        ("peak-to-valley (kW)", f"{m['base_peak_to_valley_kw']:,.0f}",
         f"{m['peak_to_valley_kw']:,.0f}", f"{m['p2v_reduction_pct']:+.2f} %"),
        ("std within day (kW)", f"{m['base_std_kw']:,.0f}", f"{m['std_kw']:,.0f}",
         f"{m['std_reduction_pct']:+.2f} %"),
        ("load factor", f"{m['base_load_factor']:.4f}", f"{m['load_factor']:.4f}",
         f"{m['load_factor_gain_pct']:+.2f} %"),
    ]
    out = [f"-- {title} ({m['n_days']} days) --" if title else
           f"-- load impact ({m['n_days']} days) --",
           f"{'metric':<22}{'no-EV':>12}{'with EV':>12}{'change':>11}",
           "  (change is a REDUCTION on peak / p2v / std and a GAIN on load",
           "   factor; POSITIVE = flatter load = better, NEGATIVE = worse)"]
    for name, a, b, c in rows:
        out.append(f"{name:<22}{a:>12}{b:>12}{c:>11}")
    out += [
        f"{'EV energy (kWh/day)':<22}{'':>12}{m['ev_energy_kwh']:>12,.0f}{'':>11}",
        f"{'EV share in top-3 h':<22}{'':>12}"
        f"{m['ev_peak_hour_share_pct']:>11.1f}%{'':>11}",
        f"{'corr(EV, base load)':<22}{'':>12}{m['ev_base_corr']:>12.3f}{'':>11}",
        f"{'energy into valley (kWh)':<22}{'':>12}"
        f"{m['shifted_energy_kwh']:>12,.0f}{'':>11}",
    ]
    return "\n".join(out)
