"""Electricity-price data handling.

Real data (paper, ref [36]): hourly German day-ahead market prices from the
European Power Exchange, distributed via the SMARD portal
(https://www.smard.de/home), period 2018-10-01 .. 2020-05-01 (579 days =
13,896 hourly rows). The project ships the prepared CSV in `data/`:

    timestamp_ms,datetime_local,price_EUR_per_MWh
    1538352000000,2018-10-01 00:00,51.41
    ...

`load_prices_csv` auto-detects the datetime/price columns, converts
EUR/MWh -> EUR/kWh (the unit used by the paper: Table 3 costs in EUR/day),
pivots to (n_days, 24) and interpolates any residual gaps (DST).

For pipeline tests without the real file, use `generate_synthetic_prices`.
"""
from __future__ import annotations

import os

import numpy as np

DEFAULT_CSV = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "smard_dayahead_price_DE_2018-10-01_2020-05-01.csv")


def generate_synthetic_prices(n_days: int = 579, seed: int = 42) -> np.ndarray:
    """Synthetic hourly prices, shape (n_days, 24), unit EUR/kWh.

    ONLY for pipeline testing -- final reproduction must use real SMARD data.
    """
    rng = np.random.default_rng(seed)
    hours = np.arange(24)
    daily_shape = (
        0.045
        + 0.020 * np.exp(-((hours - 19.0) ** 2) / 8.0)    # evening peak
        + 0.008 * np.exp(-((hours - 8.0) ** 2) / 10.0)    # morning ramp
        - 0.015 * np.exp(-((hours - 3.0) ** 2) / 10.0)    # night valley
    )
    day_level = rng.normal(0.0, 0.008, size=(n_days, 1))
    noise = rng.normal(0.0, 0.004, size=(n_days, 24))
    prices = np.clip(daily_shape + day_level + noise, 0.005, None)
    return prices.astype(np.float32)


def load_prices_csv(path: str = DEFAULT_CSV) -> np.ndarray:
    """Load hourly day-ahead prices -> array (n_days, 24), unit EUR/kWh.

    Auto-detects the datetime column (prefers local time, falls back to a
    millisecond epoch column) and the price column; converts EUR/MWh to
    EUR/kWh when the column name or the magnitude indicates MWh units.
    """
    import pandas as pd  # local import: pandas only needed for real data

    df = pd.read_csv(path)

    # ---- datetime column ----
    time_col = None
    for cand in ("datetime_local", "datetime", "timestamp", "time"):
        if cand in df.columns:
            time_col = cand
            break
    if time_col is not None:
        ts = pd.to_datetime(df[time_col])
    elif "timestamp_ms" in df.columns:
        ts = pd.to_datetime(df["timestamp_ms"], unit="ms")
    else:
        raise ValueError(f"no datetime column found in {list(df.columns)}")

    # ---- price column + unit detection ----
    price_col = None
    for cand in df.columns:
        if "price" in cand.lower():
            price_col = cand
            break
    if price_col is None:
        raise ValueError(f"no price column found in {list(df.columns)}")
    price = pd.to_numeric(df[price_col], errors="coerce")
    # EUR/MWh -> EUR/kWh (paper units; raw SMARD values are ~10-90 EUR/MWh)
    if "mwh" in price_col.lower() or price.median() > 2.0:
        price = price / 1000.0

    out = pd.DataFrame({"date": ts.dt.date, "hour": ts.dt.hour,
                        "price": price.values})
    pivot = out.pivot_table(index="date", columns="hour", values="price",
                            aggfunc="mean")
    pivot = pivot.sort_index().reindex(columns=range(24))
    n_missing = int(pivot.isna().sum().sum())
    if n_missing:
        pivot = pivot.interpolate(axis=1, limit_direction="both")
    prices = pivot.values.astype(np.float32)
    assert prices.shape[1] == 24 and np.isfinite(prices).all(), \
        f"bad price matrix: {prices.shape}, missing {n_missing}"
    return prices


def train_test_split(prices: np.ndarray, n_test: int = 175):
    """Paper protocol: first 404 days train, last 175 days test."""
    assert prices.ndim == 2 and prices.shape[1] == 24
    assert prices.shape[0] > n_test, "not enough days"
    return prices[:-n_test], prices[-n_test:]
