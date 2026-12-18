"""E3 receding-horizon LP controller on the session environment."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog


class SessionMPC:
    def __init__(self, departure_known: bool, seed: int = 0,
                 price_noise_rel: float = 0.1):
        self.departure_known = bool(departure_known)
        self.price_noise_rel = float(price_noise_rel)
        self.rng = np.random.default_rng(seed)
        self.env = None
        self._session_index = None
        self._predicted_departure = None

    def bind_env(self, env) -> None:
        self.env = env

    def _departure(self) -> int:
        env = self.env
        if self.departure_known:
            return int(env.departure_hour)
        if self._session_index != env.session_index or self._predicted_departure is None:
            self._session_index = env.session_index
            # Forecast once per session from the published departure model;
            # actual departure is hidden from the controller in this variant.
            for _ in range(1000):
                value = self.rng.normal(env.cfg.departure_mean, env.cfg.departure_std)
                if env.cfg.departure_low <= value <= env.cfg.departure_high:
                    self._predicted_departure = int(np.floor(value + 0.5))
                    break
            else:
                self._predicted_departure = int(np.clip(
                    np.floor(value + 0.5), env.cfg.departure_low, env.cfg.departure_high))
        return int(self._predicted_departure)

    def select_action(self, state, deterministic=True) -> float:
        if self.env is None:
            raise RuntimeError("MPC must be bound to the active session environment")
        env = self.env
        now = int(env.hour)
        departure = self._departure()
        n = departure - now if now < departure else 24 - now + departure
        n = max(1, int(n))
        first = env._prefix_hours + env._global_hour
        true_prices = np.asarray(env.price_stream[first:first + n], dtype=np.float64)
        if true_prices.size != n:
            raise RuntimeError("price stream ends before the MPC planning horizon")
        forecast = true_prices.copy()
        if n > 1:
            eps = self.rng.standard_normal(n - 1)
            forecast[1:] = true_prices[1:] * (1.0 + self.price_noise_rel * eps)

        if (env.cfg.charge_efficiency != 1 or env.cfg.discharge_efficiency != 1
                or env.cfg.degradation_cny_per_kwh != 0):
            # This E3 controller is not part of E7. Fail explicitly instead
            # of silently planning under efficiency=1 in a different battery.
            raise ValueError('SessionMPC is an E3 unit-efficiency baseline; E7 uses Rule B and the efficiency-aware perfect-information oracle')

        # Variables are the hourly actions; cumulative SOC constraints enforce
        # the same battery bounds as the E1 oracle. Departure target is terminal.
        cum = np.tril(np.ones((n, n), dtype=np.float64))
        soc = float(env.soc)
        cap, low, pmax = (env.cfg.battery_capacity_kwh,
                          env.cfg.soc_min_kwh, env.cfg.p_max_kw)
        A_ub = np.vstack([cum, -cum])
        b_ub = np.concatenate([np.full(n, cap - soc),
                                np.full(n, soc - low)])
        result = linprog(forecast, A_ub=A_ub, b_ub=b_ub,
                         A_eq=np.ones((1, n)), b_eq=[cap - soc],
                         bounds=[(-pmax, pmax)] * n, method="highs")
        if not result.success:
            # If the forecast departure is physically too close for the target,
            # charge at the maximum feasible rate; the actual projection still
            # protects the battery.
            return float(pmax)
        return float(result.x[0])
