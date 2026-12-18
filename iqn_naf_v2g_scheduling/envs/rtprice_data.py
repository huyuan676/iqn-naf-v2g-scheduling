"""Real-time-price data (reproduction of Xiao et al. 2024, Energy Reports 12).

Source artefacts live in `experiment_change/ev_realtime_price/`:

    realtime_price_1h.csv    the 1-h series built by `ev_realtime_price.py`
    gridwatch_demand_5min.csv   raw GRIDWATCH UK demand (MW, 5 min)
    hourly_load_1h.csv          the 1-h load the price model consumes

The CSV columns are

    timestamp, load_mw, load_z, s2_same_hour, dp,
    C0_tou_yuan_per_kwh, Cf_float_price, Ct_realtime_price

Units: load in MW, all prices in **CNY/kWh** (元/kWh). This is a deliberate
change from the German day-ahead series used in `alsac_ev_reproduction`
(EUR/kWh, 413 negative-price hours): the price here is *constructed from the
load*, which is the whole point -- the signal carries grid-stress information.
`Ct = 0.5*C0 + 0.5*Cf` with `C0 >= 0.4*0.5224` and `Cf in [0,1]`, so
**Ct is provably positive** (>= 0.1045 CNY/kWh): the "get paid to charge"
mechanism of the German data does not exist here.

The emitted matrices are all (n_days, 24), so downstream code (env, agents)
sees the same shape as before.
"""
from __future__ import annotations

import json
import os

import numpy as np

PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#: package sits at experiment_change/fleet_realtime_price/
DATA_DIR = os.path.join(PKG_ROOT, "data")


def _default_csv() -> str:
    """Locate the source CSV, preferring the copy INSIDE the package.

    `inputs/realtime_price_1h.csv` wins so the package is self-contained and can
    be shipped to a compute host on its own, without the sibling
    `ev_realtime_price/` directory. The sibling path stays as a fallback for
    working in place.
    """
    cands = [os.path.join(PKG_ROOT, "inputs", "realtime_price_1h.csv"),
             os.path.abspath(os.path.join(PKG_ROOT, "..", "ev_realtime_price",
                                          "realtime_price_1h.csv"))]
    for c in cands:
        if os.path.exists(c):
            return c
    return cands[0]


DEFAULT_CSV = _default_csv()

PRICE_COL = "Ct_realtime_price"
LOAD_COL = "load_mw"
C0_COL = "C0_tou_yuan_per_kwh"
CF_COL = "Cf_float_price"

#: original protocol ratio: 175 test days out of 579 total (30.22 %)
TEST_FRACTION = 175.0 / 579.0
#: the original protocol's test HORIZON, in days
N_TEST_PROTOCOL = 175


def n_test_days(n_days: int, mode: str = "protocol",
                fraction: float = TEST_FRACTION) -> int:
    """Test-day count for the new series.

    mode="protocol" (default) keeps the original 175-day test horizon so the
    two studies are evaluated over the same horizon and stay comparable. The
    new series has 577 complete days, where the raw ratio 175/579 would give
    174.4 -> 174; the one-day difference is a rounding artefact, and holding the
    horizon fixed is the more useful choice.

    mode="ratio" applies the ratio literally and rounds.
    """
    if mode == "ratio":
        return int(round(n_days * fraction))
    if mode == "protocol":
        return min(N_TEST_PROTOCOL, n_days - 1)
    raise ValueError(f"unknown mode {mode!r}")


def load_rtprice_csv(path: str = DEFAULT_CSV) -> dict:
    """Read the CSV -> per-day matrices, each (n_days, 24).

    Returns keys: load_mw, c0, cf, price, dates, hours, stats.
    Days with fewer than 24 hourly rows are dropped (the file starts/ends
    mid-day).
    """
    import pandas as pd

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path}\n(regenerate it with experiment_change/ev_realtime_price/"
            f"ev_realtime_price.py)")
    df = pd.read_csv(path)
    for col in (PRICE_COL, LOAD_COL, C0_COL, CF_COL):
        if col not in df.columns:
            raise ValueError(f"column {col!r} missing; got {list(df.columns)}")

    ts = pd.to_datetime(df["timestamp"])
    if ts.dt.tz is not None:
        ts = ts.dt.tz_localize(None)
    work = pd.DataFrame({
        "date": ts.dt.normalize(),
        "hour": ts.dt.hour,
        LOAD_COL: pd.to_numeric(df[LOAD_COL], errors="coerce").to_numpy(),
        C0_COL: pd.to_numeric(df[C0_COL], errors="coerce").to_numpy(),
        CF_COL: pd.to_numeric(df[CF_COL], errors="coerce").to_numpy(),
        PRICE_COL: pd.to_numeric(df[PRICE_COL], errors="coerce").to_numpy(),
    })

    # require complete days so the matrices line up with the 24-step episode
    counts = work.groupby("date")["hour"].nunique()
    full = counts[counts == 24].index
    dropped = sorted(set(counts.index) - set(full))
    work = work[work["date"].isin(full)]

    def _pivot(col):
        p = work.pivot_table(index="date", columns="hour", values=col,
                             aggfunc="mean").sort_index()
        return p.reindex(columns=range(24)).to_numpy(dtype=np.float64)

    out = {
        "load_mw": _pivot(LOAD_COL),
        "c0": _pivot(C0_COL),
        "cf": _pivot(CF_COL),
        "price": _pivot(PRICE_COL),
        "dates": [d.strftime("%Y-%m-%d") for d in full],
        "hours": np.arange(24),
    }
    n = out["price"].shape[0]
    n_test = n_test_days(n)
    out["stats"] = dict(
        csv=os.path.abspath(path), n_days=n, n_dropped_days=len(dropped),
        dropped_days=[d.strftime("%Y-%m-%d") for d in dropped][:5],
        n_test=n_test, n_train=n - n_test,
        price_min=float(out["price"].min()), price_max=float(out["price"].max()),
        price_mean=float(out["price"].mean()),
        load_min_mw=float(out["load_mw"].min()),
        load_max_mw=float(out["load_mw"].max()),
        load_mean_mw=float(out["load_mw"].mean()),
        n_negative_price_hours=int((out["price"] <= 0).sum()),
        unit="CNY/kWh",
    )
    for k in ("load_mw", "c0", "cf", "price"):
        assert out[k].shape == (n, 24), (k, out[k].shape)
        assert np.isfinite(out[k]).all(), f"non-finite values in {k}"
    return out


def save_arrays(dic: dict, data_dir: str = DATA_DIR) -> dict:
    """Cache the matrices as .npy so the pipeline does not parse CSV every run."""
    os.makedirs(data_dir, exist_ok=True)
    paths = {}
    for key in ("load_mw", "c0", "cf", "price"):
        p = os.path.join(data_dir, f"rtprice_{key}.npy")
        np.save(p, dic[key].astype(np.float64))
        paths[key] = p
    meta = dict(dic["stats"], dates=dic["dates"],
                dates_head=dic["dates"][:3], dates_tail=dic["dates"][-3:])
    mp = os.path.join(data_dir, "rtprice_meta.json")
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    paths["meta"] = mp
    return paths


def load_arrays(data_dir: str = DATA_DIR, require_load: bool = False) -> dict:
    """Load the sanitized release price series or a user-local full input.

    The repository contains timestamp and price only. Fleet feedback scripts
    additionally need load-derived columns; provide a locally generated full
    CSV via V2G_GRIDWATCH_PROCESSED_CSV, which is intentionally git-ignored.
    """
    local_full = os.environ.get("V2G_GRIDWATCH_PROCESSED_CSV", "").strip()
    if local_full:
        if not os.path.isfile(local_full):
            raise FileNotFoundError(f"V2G_GRIDWATCH_PROCESSED_CSV not found: {local_full}")
        dic = load_rtprice_csv(local_full)
        if require_load and "load_mw" not in dic:
            raise ValueError("full fleet input must contain load_mw")
        return dic

    price_path = os.path.join(PKG_ROOT, "data", "price_series.csv")
    if not os.path.isfile(price_path):
        raise FileNotFoundError(f"release price series is missing: {price_path}")
    import pandas as pd
    frame = pd.read_csv(price_path)
    if not {"timestamp", "price_cny_per_kwh"}.issubset(frame.columns):
        raise ValueError("price_series.csv must contain timestamp,price_cny_per_kwh")
    ts = pd.to_datetime(frame["timestamp"], errors="raise")
    work = pd.DataFrame({"date": ts.dt.normalize(), "hour": ts.dt.hour,
                         "price": pd.to_numeric(frame["price_cny_per_kwh"], errors="raise")})
    complete = work.groupby("date")["hour"].nunique()
    dates = sorted(complete[complete == 24].index)
    work = work[work["date"].isin(dates)]
    pivot = work.pivot_table(index="date", columns="hour", values="price", aggfunc="mean")
    pivot = pivot.sort_index().reindex(columns=range(24))
    prices = pivot.to_numpy(dtype=np.float64)
    if prices.ndim != 2 or prices.shape[1] != 24 or not np.isfinite(prices).all():
        raise ValueError(f"bad released price matrix: {prices.shape}")
    if require_load:
        raise FileNotFoundError(
            "This fleet-feedback run requires the local full processed load file. "
            "Use scripts/build_price_series.py and set V2G_GRIDWATCH_PROCESSED_CSV; "
            "Gridwatch source data are not bundled.")
    return dict(price=prices, dates=[d.strftime("%Y-%m-%d") for d in pivot.index],
                hours=np.arange(24), stats=dict(n_days=len(prices),
                    n_test=n_test_days(len(prices)), n_train=len(prices)-n_test_days(len(prices)),
                    price_min=float(prices.min()), price_max=float(prices.max()),
                    price_mean=float(prices.mean()), unit="CNY/kWh"))

def train_test_split(arr: np.ndarray, n_test: int | None = None):
    """First (n - n_test) days train, last n_test days test -- the original order.

    Expects a (n_days, 24) matrix. To split a bare list of day INDICES use
    `split_days` instead -- passing a 1-D index array here trips the assert.
    """
    assert arr.ndim == 2 and arr.shape[1] == 24, arr.shape
    if n_test is None:
        n_test = n_test_days(arr.shape[0])
    assert arr.shape[0] > n_test, "not enough days"
    return arr[:-n_test], arr[-n_test:]


def split_days(n_days: int, n_test: int | None = None,
               mode: str = "protocol"):
    """(train_idx, test_idx) for the day axis alone.

    Kept separate from `train_test_split` because the driver needs the day
    INDICES (to index several matrices consistently), not a sliced matrix.
    """
    if n_test is None:
        n_test = n_test_days(n_days, mode=mode)
    assert 0 < n_test < n_days, (n_days, n_test)
    idx = np.arange(n_days)
    return idx[:-n_test], idx[-n_test:]


def suggest_price_scale(price: np.ndarray, target_hi: float = 1.0) -> float:
    """`EnvConfig.price_scale` that maps the 99th percentile to `target_hi`.

    The German series ran 0.02-0.13 EUR/kWh, so the original scale of 10 put
    the observation at ~0.2-1.3. This series is ~0.34-0.77 CNY/kWh, whose 99th
    percentile is ~0.77 -- multiplying by 10 would give ~7.7, an order of
    magnitude away from the design target. Hence ~1.3, not 10.
    """
    hi = float(np.percentile(price, 99))
    return float(target_hi / hi) if hi > 0 else 1.0
