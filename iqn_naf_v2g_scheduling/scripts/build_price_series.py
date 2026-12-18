from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def zscore(values: np.ndarray) -> np.ndarray:
    sd = float(np.std(values, ddof=0))
    if sd <= 0:
        return np.zeros_like(values, dtype=np.float64)
    return (values - float(np.mean(values))) / sd


def tou_price(index: pd.DatetimeIndex, flat: float = 0.5224) -> np.ndarray:
    hour = index.hour.to_numpy()
    peak = ((hour >= 11) & (hour < 12)) | ((hour >= 14) & (hour < 21))
    valley = (hour >= 23) | (hour < 7)
    out = np.full(len(index), flat, dtype=np.float64)
    out[peak] = flat * 1.6
    out[valley] = flat * 0.4
    return out


def build(input_path: Path, price_out: Path, full_out: Path) -> dict:
    raw = pd.read_csv(input_path)
    raw.columns = [str(c).strip() for c in raw.columns]
    if "timestamp" not in raw or "demand" not in raw:
        raise ValueError("Gridwatch input must have timestamp and demand columns")
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], errors="coerce")
    raw["demand"] = pd.to_numeric(raw["demand"], errors="coerce")
    raw = raw.dropna(subset=["timestamp", "demand"]).drop_duplicates("timestamp").sort_values("timestamp")
    if raw.empty:
        raise ValueError("no valid timestamp/demand records in input")
    series = raw.set_index("timestamp")["demand"].astype(float)
    hourly = series.resample("1h", origin="start_day").mean()
    hourly = hourly.interpolate(limit_direction="both")
    # Keep only complete calendar days, matching the 24-step environment split.
    day_counts = hourly.groupby(hourly.index.normalize()).count()
    complete_days = day_counts[day_counts == 24].index
    hourly = hourly[hourly.index.normalize().isin(complete_days)]
    if len(hourly) < 24 * 10 or len(hourly) % 24:
        raise ValueError(f"expected a multi-day complete hourly series, got {len(hourly)} hours")

    load = hourly.to_numpy(dtype=np.float64)
    n_days = len(load) // 24
    load_2d = load.reshape(n_days, 24)
    s2_hour = np.var(load_2d, axis=0, ddof=0)
    s2 = np.tile(s2_hour, n_days)
    dp = np.empty_like(load)
    dp[0] = 0.0
    dp[1:] = np.diff(load)
    cf0 = zscore(load) + zscore(s2) + zscore(dp)
    span = float(cf0.max() - cf0.min())
    if span <= 0:
        raise ValueError("floating price cannot be min-max scaled: degenerate signal")
    cf = (cf0 - cf0.min()) / span
    c0 = tou_price(hourly.index)
    ct = 0.5 * c0 + 0.5 * cf
    full = pd.DataFrame({
        "timestamp": hourly.index.strftime("%Y-%m-%d %H:%M:%S"),
        "load_mw": load,
        "load_z": zscore(load),
        "s2_same_hour": s2,
        "dp": dp,
        "C0_tou_yuan_per_kwh": c0,
        "Cf_float_price": cf,
        "Ct_realtime_price": ct,
    })
    price_out.parent.mkdir(parents=True, exist_ok=True)
    full_out.parent.mkdir(parents=True, exist_ok=True)
    full[["timestamp", "Ct_realtime_price"]].rename(
        columns={"Ct_realtime_price": "price_cny_per_kwh"}
    ).to_csv(price_out, index=False, float_format="%.6f")
    full.to_csv(full_out, index=False, float_format="%.6f")
    return dict(n_days=n_days, n_hours=len(hourly), price_min=float(ct.min()),
                price_max=float(ct.max()), price_mean=float(ct.mean()),
                local_full_output=str(full_out))


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild the paper's hourly price series from local 5-minute Gridwatch data.")
    parser.add_argument("--input", required=True, help="local CSV containing timestamp,demand")
    parser.add_argument("--price-out", default="data/price_series.csv", help="sanitized timestamp and price CSV")
    parser.add_argument("--full-out", default="local_data/realtime_price_full.csv",
                        help="local processed file including load-derived fields; do not publish")
    args = parser.parse_args()
    info = build(Path(args.input), Path(args.price_out), Path(args.full_out))
    print(info)


if __name__ == "__main__":
    main()
