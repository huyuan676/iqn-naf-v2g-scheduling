"""Stage-2 driver: measure the load impact of a policy on the fleet.

    # reference policies need no training
    python scripts/run_load_impact.py --policy plug_and_play
    python scripts/run_load_impact.py --policy idle
    python scripts/run_load_impact.py --policy plug_and_play --closed-loop

    # a trained policy (stage 1 checkpoint)
    python scripts/run_load_impact.py --policy agent \
        --ckpt results_rtprice/seed42/iqnnaf_cpw06/last.pt --run-key iqnnaf_cpw06

Stage 1 trains on the single-vehicle MDP; here the frozen policy is deployed on
`--n-evs` vehicles. `--closed-loop` recomputes the price from the load the fleet
creates and iterates to a fixed point.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG = os.path.dirname(_HERE)
for _p in (_PKG, _HERE, os.path.join(_PKG, "envs")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import load_impact as LI                                        # noqa: E402
import pricing as P                                             # noqa: E402
from config import (EnvConfig, FleetEnvConfig, PriceModelConfig,  # noqa: E402
                    RTDataConfig)
from envs import rtprice_data as RD                             # noqa: E402
from envs.fleet_ev_charging_env import scale_base_load          # noqa: E402


def build_policy(args, dic):
    if args.policy in ("plug_and_play", "idle", "price_greedy"):
        return LI.reference_policy(args.policy)
    # a trained agent
    import common as C
    agent = C.build_agent(args.run_key, seed=args.seed)
    if not os.path.exists(args.ckpt):
        raise FileNotFoundError(args.ckpt)
    agent.load(args.ckpt)
    return LI.policy_from_agent(agent)


def figure(sim, out_path, closed=None, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    h = np.arange(24)
    base = sim["base_kw"].mean(axis=0)
    tot = sim["total_kw"].mean(axis=0)
    ev = sim["ev_kw"].mean(axis=0)
    ax.plot(h, base, color="#444444", lw=2.0, marker="o", ms=3,
            label="base load (no EV)")
    ax.plot(h, tot, color="#d62728", lw=2.0, marker="s", ms=3,
            label=f"with EV ({sim['n_evs']} vehicles)")
    ax.fill_between(h, base, tot, color="#d62728", alpha=0.15)
    ax.set_xlabel("hour of day")
    ax.set_ylabel("community load (kW)")
    ax.set_xticks(range(0, 24, 2))
    ax.grid(alpha=0.25, ls="--")
    ax2 = ax.twinx()
    ax2.plot(h, sim.get("_price_mean", np.zeros(24)), color="#1f77b4",
             lw=1.2, ls="--", alpha=0.8, label="price")
    ax2.set_ylabel("price (CNY/kWh)", color="#1f77b4")
    ax2.tick_params(axis="y", colors="#1f77b4")
    leg1 = ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax.add_artist(leg1)
    if closed is not None:
        ax2.plot(h, closed, color="#17becf", lw=1.2, ls=":",
                 label="price, closed loop")
        ax2.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax.set_title((title + "\n" if title else "") +
                 f"mean diurnal profile over {sim['ev_kw'].shape[0]} test days"
                 f"   (EV sum {ev.sum() / 24:,.0f} kW avg, peak {ev.max():,.0f} kW)",
                 fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    fig.savefig(out_path.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="plug_and_play",
                    choices=["plug_and_play", "idle", "price_greedy", "agent"])
    ap.add_argument("--run-key", default="iqnnaf_none")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--n-evs", type=int, default=1000)
    ap.add_argument("--penetration", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--price-scale", type=float, default=None)
    ap.add_argument("--closed-loop", action="store_true")
    ap.add_argument("--damping", type=float, default=0.5,
                    help="relaxation for the price<->load fixed point; the "
                         "undamped map oscillates, so 1.0 will not settle")
    ap.add_argument("--train-days", action="store_true",
                    help="use the training split instead of the test split")
    ap.add_argument("--out-dir", default="results_rtprice")
    args = ap.parse_args()

    dic = RD.load_arrays(require_load=True)
    dcfg, fcfg, pcfg = RTDataConfig(), FleetEnvConfig(), PriceModelConfig()
    fcfg.n_evs, fcfg.penetration = args.n_evs, args.penetration
    ps = args.price_scale if args.price_scale is not None \
        else RD.suggest_price_scale(dic["price"])
    tr_days, te_days = RD.split_days(dic["price"].shape[0], dcfg.n_test,
                                     mode=dcfg.split_mode)
    days = tr_days if args.train_days else te_days

    base = scale_base_load(dic["load_mw"], fcfg.base_peak_kw)[days]
    price = dic["price"][days]
    cfg = EnvConfig()

    print(f"policy={args.policy}  N={fcfg.n_evs}  penetration="
          f"{fcfg.penetration * 100:.1f}%  (base peak "
          f"{fcfg.base_peak_kw:,.0f} kW)  price_scale={ps:.3f}")
    print(f"days={len(days)} ({'train' if args.train_days else 'test'} split)  "
          f"closed_loop={args.closed_loop}", flush=True)

    pol = build_policy(args, dic)
    t0 = __import__("time").time()
    if args.closed_loop:
        res = LI.closed_loop(pol, dict(price=price, c0=dic["c0"][days],
                                       load_mw=dic["load_mw"][days]),
                             fcfg=fcfg, cfg=cfg, price_scale=ps, seed=args.seed,
                             days=None, pcfg=pcfg, damping=args.damping)
        sim, closed_price = res["sim"], res["price"].mean(axis=0)
        m = res["metrics"]
        m_open = res["metrics_open_loop"]
        conv = (f"closed loop: converged={res['converged']}  damping="
                f"{res['damping']}  |  damped iterate vs re-simulated load gap "
                f"{res['loop_load_gap_kw']:,.1f} kW")
    else:
        sim = LI.simulate(pol, price, base, n_evs=fcfg.n_evs, cfg=cfg,
                          price_scale=ps, seed=args.seed, days=None)
        closed_price = None
        m = LI.metrics(sim["base_kw"], sim["total_kw"], sim["ev_kw"])
        m_open = None
        conv = ""
    dt = __import__("time").time() - t0

    sim["_price_mean"] = price.mean(axis=0)
    out_dir = os.path.join(_PKG, args.out_dir)
    os.makedirs(os.path.join(out_dir, "figures"), exist_ok=True)
    tag = f"{args.policy}" + ("_closed" if args.closed_loop else "_open")
    png = figure(sim, os.path.join(out_dir, "figures",
                                   f"fig_load_profile_{tag}.png"),
                 closed=closed_price,
                 title=f"{args.policy}, {fcfg.n_evs} EVs, "
                       f"{fcfg.penetration * 100:.0f}% penetration")

    lines = [f"policy={args.policy}  N={fcfg.n_evs}  "
             f"penetration={fcfg.penetration * 100:.1f}%  "
             f"price_scale={ps:.3f}",
             f"wall {dt:.1f}s"]
    if conv:
        lines.append(conv)
    lines += ["",
              LI.format_metrics(m, f"stage 2, "
                               f"{'CLOSED loop' if args.closed_loop else 'open loop'}")]
    if m_open is not None:
        lines += ["", LI.format_metrics(m_open, "stage 2, open loop (reference)")]
    txt = "\n".join(lines)
    print("\n" + txt)
    with io.open(os.path.join(out_dir, f"load_impact_{tag}.txt"), "w",
                 encoding="utf-8") as f:
        f.write(txt + "\n")
    with io.open(os.path.join(out_dir, f"load_impact_{tag}.json"), "w",
                 encoding="utf-8") as f:
        json.dump(dict(config=dict(policy=args.policy, n_evs=fcfg.n_evs,
                                   penetration=fcfg.penetration,
                                   price_scale=ps, closed_loop=args.closed_loop,
                                   n_days=int(len(days))),
                       metrics=m, metrics_open_loop=m_open), f,
                  ensure_ascii=False, indent=2)
    print(f"\nwrote {png}\nwrote {out_dir}/load_impact_{tag}.txt/.json")


if __name__ == "__main__":
    main()
