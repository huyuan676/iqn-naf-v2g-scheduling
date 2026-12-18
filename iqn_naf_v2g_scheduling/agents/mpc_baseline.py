"""MPC baseline (paper Section 4.2).

Solves the deterministic 24 h charging linear program each day:

    min_a  sum_t  a_t * P_t
    s.t.   SOC_{t+1} = SOC_t + a_t
           -6 <= a_t <= 6,  a_t = 0 while the EV is away
           0 <= SOC_t <= 24,  SOC_t >= 4.8 at home hours
           SOC(departure) = SOC_target  (as reachable)

Two variants:
  * ideal      -- true prices, true arrival/departure times;
  * 10 % error -- forecast prices = true + N(0, (0.1 P_t)^2), departure
                  time sampled from the known distribution (once per day).

[NOTE] The paper solves with the commercial MOSEK solver. We use the open
HiGHS LP solver via scipy.optimize.linprog: for a *linear* program the
optimum is solver-independent, so the resulting schedule/cost are
identical up to numerical tolerance (README #D4). The controller re-solves
every hour (receding horizon), which coincides with a single daily plan in
the ideal variant.
"""
from __future__ import annotations

import numpy as np

try:
    from scipy.optimize import linprog
    _HAS_SCIPY = True
except ImportError:  # pragma: no cover
    _HAS_SCIPY = False

try:
    from config import MPCConfig
except ImportError:  # package-style import fallback
    from ..config import MPCConfig  # type: ignore

HOURS = 24


class MPCController:
    """Receding-horizon LP controller for one EV day (timeline A)."""

    def __init__(self, cfg: MPCConfig | None = None, noisy: bool = False,
                 seed: int = 0):
        self.cfg = cfg or MPCConfig()
        self.noisy = bool(noisy)
        self.rng = np.random.default_rng(seed)
        self.fc_prices: np.ndarray | None = None
        self.pred_arr = 18
        self.pred_dep = 8
        self._plan: dict[int, float] = {}

    # ------------------------------------------------------------ day setup
    def begin_day(self, true_prices: np.ndarray, true_arrival: int,
                  true_departure: int) -> None:
        """Fix the day's forecasts. For the noisy variant the price noise and
        the predicted schedule are sampled ONCE per day (the 'forecast')."""
        c = self.cfg
        true_prices = np.asarray(true_prices, dtype=np.float64)
        if self.noisy:
            noise = self.rng.standard_normal(HOURS) * \
                (c.price_noise_rel * np.abs(true_prices))
            self.fc_prices = true_prices + noise
            # sample predicted schedule from the known distributions (Table 1)
            self.pred_dep = int(np.clip(round(self.rng.normal(8.0, 1.0)), 6, 11))
            self.pred_arr = int(np.clip(round(self.rng.normal(18.0, 1.0)), 15, 21))
        else:
            self.fc_prices = true_prices.copy()
            self.pred_dep = int(true_departure)
            self.pred_arr = int(true_arrival)
        self._plan = {}
        if not c.receding:
            a = self._solve_window(hour_now=0, soc_now=0.0, soc_given=False)
            self._plan = {h: float(a[h]) for h in range(HOURS)}

    def _home(self, h: int) -> bool:
        return (h >= self.pred_arr) or (h < self.pred_dep)

    # ------------------------------------------------------------------ act
    def act(self, hour: int, soc: float) -> float:
        if not self.cfg.receding:
            return self._plan.get(hour, 0.0)
        if not self._home(hour):
            return 0.0
        if hour == self.pred_arr:
            # [ASSUMPTION A3] at the arrival hour the env resamples the SOC
            # (Timeline A2) *inside* env.step, after the action is chosen.
            # A real controller cannot know the fresh SOC before plug-in, so
            # it idles this hour and re-plans from the next hour with the
            # measured SOC. Without this, a planned discharge can push the
            # freshly sampled SOC below SOC_min and cause a spurious
            # violation that has nothing to do with forecast quality.
            return 0.0
        a = self._solve_window(hour_now=int(hour), soc_now=float(soc),
                               soc_given=True)
        return float(a[hour])

    # ------------------------------------------------------------ LP solve
    def _solve_window(self, hour_now: int, soc_now: float,
                      soc_given: bool) -> np.ndarray:
        """Solve min sum p_t a_t over hours [hour_now, 24); return actions for
        all 24 absolute hours (zeros outside the window)."""
        c = self.cfg
        out = np.zeros(HOURS, dtype=np.float64)
        if not _HAS_SCIPY:
            # graceful degradation: greedy P&P-style charging
            for h in range(hour_now, HOURS):
                out[h] = c.p_max_kw if self._home(h) else 0.0
            return out

        W = list(range(hour_now, HOURS))
        n = len(W)
        # variables x = [a_0..a_{n-1}, soc_1..soc_n]; soc_0 = soc_now (fixed)
        fc = self.fc_prices[W]
        cvec = np.concatenate([fc, np.zeros(n)])

        # SOC dynamics: soc_i - soc_{i-1} - a_{i-1} = 0
        A_eq = np.zeros((n, 2 * n))
        b_eq = np.zeros(n)
        for i in range(1, n + 1):
            A_eq[i - 1, i - 1] = -1.0                 # -a_{i-1}
            A_eq[i - 1, n + i - 1] = 1.0              # +soc_i
            if i > 1:
                A_eq[i - 1, n + i - 2] = -1.0         # -soc_{i-1}
            else:
                b_eq[i - 1] = soc_now if soc_given else 0.0

        bounds: list[tuple[float, float]] = []
        for i, h in enumerate(W):
            if self._home(h):
                bounds.append((-c.p_max_kw, c.p_max_kw))
            else:
                bounds.append((0.0, 0.0))             # away: no action
        for i in range(1, n + 1):
            h_abs = hour_now + i                      # SOC at start of hour h_abs
            lb = c.soc_min_kwh if (h_abs < HOURS and self._home(h_abs)) else 0.0
            bounds.append((lb, c.battery_capacity_kwh))

        # terminal constraint at the (predicted) departure hour:
        # at hour pred_dep the EV is away (a = 0), so the SOC measured there
        # equals the SOC at the START of that hour = soc_{pred_dep - hour_now}
        if hour_now < self.pred_dep < HOURS:
            idx = self.pred_dep - hour_now            # soc index (1-based)
            n_home = sum(1 for h in range(hour_now, self.pred_dep + 1)
                         if self._home(h))
            base = soc_now if soc_given else 0.0
            target = min(c.battery_capacity_kwh, base + c.p_max_kw * n_home)
            bounds[n + idx - 1] = (target, target)

        res = linprog(cvec, A_eq=A_eq, b_eq=b_eq, bounds=bounds,
                      method="highs")
        if res.success:
            out[hour_now:] = res.x[:n]
        else:  # fallback: greedy feasible charging
            for h in range(hour_now, HOURS):
                out[h] = c.p_max_kw if self._home(h) else 0.0
        return out


def rollout_day(env, controller: MPCController, day_index: int) -> dict:
    """Execute one env episode controlled by MPC; returns episode metrics."""
    res = env.reset(day_index=day_index)
    state = res[0] if isinstance(res, tuple) else res
    controller.begin_day(env.prices[env.day], env.arrival_hour,
                         env.departure_hour)
    done, info = False, {}
    while not done:
        a = controller.act(env.hour, env.soc)
        state, r, cst, done, info = env.step(a)
    return info.get("episode", {})
