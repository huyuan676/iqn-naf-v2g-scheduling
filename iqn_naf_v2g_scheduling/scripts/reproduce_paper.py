from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "results"
OUT = ROOT / "derived"
FIGS = OUT / "figures"
OUT.mkdir(exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"no rows to write: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean(values: list[float]) -> float:
    return float(np.mean(values))


def sd(values: list[float]) -> float:
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def aggregate_table2() -> list[dict]:
    points = read_csv(DATA / "single_vehicle_seed_results.csv")
    by_method: dict[str, list[dict]] = defaultdict(list)
    for r in points:
        by_method[r["method"]].append(r)
    oracle_cost = 1.3266655421390965
    unmanaged_cost = 8.73389972005604
    order = ["DDPG", "SAC", "AL-SAC", "TQC", "IQN-SAC", "NAF", "IQN-NAF (xi=0.8)"]
    rows = []
    for method in order:
        group = by_method[method]
        costs = [float(r["mean_cost_cny"]) for r in group]
        violations = [float(r["mean_shortfall_kwh"]) for r in group]
        gaps = [float(r["mean_departure_gap_kwh"]) for r in group]
        rates = [float(r["sessions_with_gap_pct"]) for r in group]
        compliant = sum(bool(r["compliant"] == "True") for r in group)
        saving = "--" if method == "IQN-SAC" else 100.0 * (unmanaged_cost - mean(costs)) / (unmanaged_cost - oracle_cost)
        rows.append(dict(method=method, n_seeds=len(group),
            cost_cny_mean=mean(costs), cost_cny_sd=sd(costs),
            saving_pct=saving,
            shortfall_kwh_mean=mean(violations), shortfall_kwh_sd=sd(violations),
            departure_gap_kwh_mean=mean(gaps), sessions_with_gap_pct=mean(rates),
            seeds_without_gap=f"{len(group)-sum(float(r['sessions_with_gap_pct'])>0 for r in group)}/{len(group)}",
            compliant_seeds=f"{compliant}/{len(group)}"))
    refs = [
        dict(method="Unmanaged charging", n_seeds=0, cost_cny_mean=8.73389972005604, cost_cny_sd=0.0,
             saving_pct=0.0, shortfall_kwh_mean=0.0, shortfall_kwh_sd=0.0,
             departure_gap_kwh_mean=0.0, sessions_with_gap_pct=0.0, seeds_without_gap="--", compliant_seeds="--"),
        dict(method="Rule A", n_seeds=0, cost_cny_mean=4.267, cost_cny_sd=0.0,
             saving_pct=60.3, shortfall_kwh_mean=0.0, shortfall_kwh_sd=0.0,
             departure_gap_kwh_mean=0.0, sessions_with_gap_pct=0.0, seeds_without_gap="--", compliant_seeds="--"),
        dict(method="Rule B", n_seeds=0, cost_cny_mean=1.592, cost_cny_sd=0.0,
             saving_pct=96.4, shortfall_kwh_mean=0.0, shortfall_kwh_sd=0.0,
             departure_gap_kwh_mean=0.0, sessions_with_gap_pct=0.0, seeds_without_gap="--", compliant_seeds="--"),
        dict(method="MPC, 10% error", n_seeds=10, cost_cny_mean=1.644, cost_cny_sd=0.013,
             saving_pct=95.7, shortfall_kwh_mean=0.0, shortfall_kwh_sd=0.0,
             departure_gap_kwh_mean=0.0, sessions_with_gap_pct=0.0, seeds_without_gap="--", compliant_seeds="--"),
        dict(method="Perfect foresight", n_seeds=0, cost_cny_mean=oracle_cost, cost_cny_sd=0.0,
             saving_pct=100.0, shortfall_kwh_mean=0.0, shortfall_kwh_sd=0.0,
             departure_gap_kwh_mean=0.0, sessions_with_gap_pct=0.0, seeds_without_gap="--", compliant_seeds="--"),
    ]
    fixed_order = {r["method"]: i for i, r in enumerate(refs)}
    learned = {r["method"]: r for r in rows}
    final = [refs[0], refs[1], refs[2], refs[3], refs[4]] + [learned[m] for m in order]
    write_csv(OUT / "table2_single_vehicle.csv", final)
    return final


def aggregate_table3() -> list[dict]:
    raw = read_csv(DATA / "fig6_fleet_seed_results.csv")
    order = ["Rule B", "DDPG", "SAC", "TQC", "IQN-SAC", "NAF", "IQN-NAF"]
    rows = []
    for n in (1000, 2500, 5000):
        for method in order:
            group = [r for r in raw if int(r["n_vehicles"]) == n and r["method"] == method]
            if len(group) != 10:
                raise RuntimeError(f"expected 10 rows for fleet M={n}, {method}; got {len(group)}")
            c = [float(r["mean_vehicle_cost_cny"]) for r in group]
            v = [float(r["mean_vehicle_shortfall_kwh"]) for r in group]
            gap = [float(r["departure_gap_rate_pct"]) for r in group]
            peak = [float(r["peak_change_vs_no_ev_pct"]) for r in group]
            rows.append(dict(n_vehicles=n, method=method, n_seeds=len(group),
                cost_cny_mean=mean(c), cost_cny_sd=sd(c),
                shortfall_kwh_mean=mean(v), shortfall_kwh_sd=sd(v),
                sessions_with_departure_gap_gt_0p1_pct=mean(gap),
                daily_peak_change_pct_mean=mean(peak), daily_peak_change_pct_sd=sd(peak)))
    write_csv(OUT / "table3_fleet.csv", rows)
    return rows


def save_figure(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIGS / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def fig4() -> None:
    rows = read_csv(DATA / "single_vehicle_seed_results.csv")
    color = {"DDPG":"#e69f00", "SAC":"#0072b2", "AL-SAC":"#cc79a7", "TQC":"#56b4e9",
             "IQN-SAC":"#009e73", "NAF":"#a6761d", "IQN-NAF (xi=0.8)":"#d55e00", "IQN-NAF (xi=1.0)":"#d55e00"}
    marker = {"DDPG":"v", "SAC":"s", "AL-SAC":"P", "TQC":"D", "IQN-SAC":"^", "NAF":"X",
              "IQN-NAF (xi=0.8)":"o", "IQN-NAF (xi=1.0)":"o"}
    fig, ax = plt.subplots(figsize=(9.4, 5.8))
    ax.axhspan(0.1, 1.5, color="#eeeeee", zorder=0)
    ax.axhline(0.1, color="#888888", lw=1.2, label="0.1 kWh tolerance")
    ax.axvline(1.3266655, color="black", lw=1.2, label="Perfect foresight")
    ax.axvline(1.592, color="black", ls="--", lw=1.2, label="Rule B")
    ax.axvline(1.644, color="black", ls=":", lw=1.4, label="MPC")
    for method in color:
        group = [r for r in rows if r["method"] == method]
        if not group:
            continue
        xx = [float(r["mean_cost_cny"]) for r in group]
        yy = [float(r["mean_shortfall_kwh"]) for r in group]
        face = "none" if "xi=1.0" in method else color[method]
        ax.scatter(xx, yy, s=42, marker=marker[method], edgecolor=color[method],
                   facecolor=face, alpha=.8, label=method)
    ax.set_yscale("symlog", linthresh=0.002)
    ax.set_xlim(1.25, 2.15)
    ax.set_ylim(-0.0003, 1.6)
    ax.set_xlabel("Mean electricity cost (CNY/session)")
    ax.set_ylabel("Mean shortfall (kWh/session)")
    ax.grid(alpha=.22, which="both")
    ax.legend(ncol=2, fontsize=8, loc="upper right")
    save_figure(fig, "fig4_cost_shortfall")


def fig5() -> None:
    rows = read_csv(DATA / "fig5_representative_sessions.csv")
    def elapsed(r: dict[str, str]) -> float:
        from datetime import datetime
        dt = datetime.strptime(r["date"][:10], "%Y-%m-%d")
        first = datetime.strptime(rows[0]["date"][:10], "%Y-%m-%d")
        return (dt-first).days*24 + int(r["hour"])
    x = [elapsed(r) for r in rows]
    p = [float(r["price"]) for r in rows]
    a = [float(r["action_applied"]) for r in rows]
    e = [float(r["soc_end"]) for r in rows]
    fig, axes = plt.subplots(3, 1, figsize=(9.2, 6.4), sharex=True)
    axes[0].plot(x, p, color="#0072b2", lw=1.4)
    axes[0].set_ylabel("Price\n(CNY/kWh)")
    axes[1].bar(x, a, width=.85, color="#d55e00")
    axes[1].axhline(0, color="black", lw=.7)
    axes[1].set_ylabel("Applied power\n(kW; + charge)")
    axes[2].plot(x, e, color="#009e73", marker="o", ms=2.7, lw=1.1)
    axes[2].axhline(4.8, color="black", ls="--", lw=.9, label="Energy floor")
    axes[2].axhline(24, color="black", ls=":", lw=.9, label="Departure target")
    axes[2].set_ylabel("Battery energy\n(kWh)")
    axes[2].set_xlabel("Hour from first test day")
    axes[2].legend(fontsize=8, ncol=2)
    for ax in axes:
        ax.grid(alpha=.2)
    save_figure(fig, "fig5_representative_sessions")


def fig6() -> None:
    rows = read_csv(DATA / "fig6_fleet_seed_results.csv")
    methods = ["Rule B", "DDPG", "SAC", "TQC", "IQN-SAC", "NAF", "IQN-NAF"]
    colors = dict(zip(methods, ["#222222", "#e69f00", "#0072b2", "#56b4e9", "#009e73", "#a6761d", "#d55e00"]))
    metrics = [("mean_vehicle_cost_cny", "Cost (CNY/vehicle)"),
               ("mean_vehicle_shortfall_kwh", "Shortfall (kWh/vehicle)"),
               ("peak_change_vs_no_ev_pct", "Daily peak change (%)")]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))
    sizes = (250, 500, 1000, 2500, 5000)
    for ax, (field, ylabel) in zip(axes, metrics):
        for method in methods:
            xm=[]; ym=[]; ye=[]
            for n in sizes:
                vals=[float(r[field]) for r in rows if r["method"]==method and int(r["n_vehicles"])==n]
                xm.append(100*n/5000)
                ym.append(mean(vals)); ye.append(sd(vals))
            ax.errorbar(xm, ym, yerr=ye, marker="o", ms=3.5, capsize=2,
                        lw=1.1, label=method, color=colors[method])
        if field == "mean_vehicle_shortfall_kwh":
            ax.axhline(.1, color="#777777", ls="--", lw=1)
        ax.set_xlabel("Fleet penetration (%)")
        ax.set_ylabel(ylabel)
        ax.set_xticks([5,10,20,50,100])
        ax.grid(alpha=.22)
    axes[0].legend(fontsize=7, ncol=2, loc="best")
    save_figure(fig, "fig6_fleet")


def fig7() -> None:
    rows = read_csv(DATA / "fig7_penalty_seed_results.csv")
    methods = ["DDPG", "SAC", "IQN-SAC", "TQC", "NAF", "IQN-NAF (xi=1)"]
    colors = ["#e69f00", "#0072b2", "#009e73", "#56b4e9", "#a6761d", "#d55e00"]
    fig, axes = plt.subplots(2, 6, figsize=(14.0, 5.8), sharex="col")
    omegas = [0.8, 1.6, 3.2]
    for j, (method, color) in enumerate(zip(methods, colors)):
        for i, omega in enumerate(omegas):
            group = [r for r in rows if r["method"]==method and float(r["omega"])==omega]
            x = np.linspace(-.07,.07,len(group)) + i
            costs = [float(r["mean_cost_cny"]) for r in group]
            viol = [float(r["mean_shortfall_kwh"]) for r in group]
            axes[0,j].scatter(x,costs,s=17,color=color,alpha=.75)
            axes[0,j].hlines(np.median(costs),i-.22,i+.22,color="black",lw=2)
            axes[1,j].scatter(x,[max(v,1e-5) for v in viol],s=17,color=color,alpha=.75)
            axes[1,j].hlines(max(np.median(viol),1e-5),i-.22,i+.22,color="black",lw=2)
        axes[0,j].axhline(1.3266655,color="black",lw=.8)
        axes[0,j].axhline(1.592,color="#555555",ls="--",lw=.8)
        axes[1,j].axhline(.1,color="#888888",lw=.9)
        axes[0,j].set_title(method,fontsize=9)
        axes[1,j].set_xticks(range(3),["0.8","1.6","3.2"])
        axes[1,j].set_xlabel(r"Penalty coefficient $\omega$")
        axes[0,j].grid(alpha=.18,axis="y"); axes[1,j].grid(alpha=.18,axis="y")
    axes[0,0].set_ylabel("Cost (CNY/session)")
    axes[1,0].set_ylabel("Shortfall (kWh/session; log scale)")
    for ax in axes[1,:]: ax.set_yscale("symlog",linthresh=.001)
    save_figure(fig, "fig7_penalty")


def fig8() -> None:
    rows = read_csv(DATA / "fig8_risk_seed_results.csv")
    methods = ["CPW", "Mirrored CPW"]
    colors = {"CPW":"#d55e00", "Mirrored CPW":"#0072b2"}
    markers = {"CPW":"o", "Mirrored CPW":"s"}
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9))
    for ax, field, label in ((axes[0],"mean_cost_cny","Cost (CNY/session)"),
                             (axes[1],"mean_shortfall_kwh","Shortfall (kWh/session)")):
        neutral=[float(r[field]) for r in rows if r["method"]=="No distortion"]
        ax.axhspan(mean(neutral)-sd(neutral),mean(neutral)+sd(neutral),color="#dddddd",zorder=0)
        ax.axhline(mean(neutral),color="black",lw=1,label="No distortion (xi=1)")
        for method in methods:
            for xi in (.4,.5,.6,.8):
                vals=[float(r[field]) for r in rows if r["method"]==method and float(r["xi"])==xi]
                jitter=np.linspace(-.025,.025,len(vals))
                offset=-.035 if method=="CPW" else .035
                ax.scatter(np.asarray([xi+offset]*len(vals))+jitter,vals,s=22,color=colors[method],
                           marker=markers[method],alpha=.65,label=method if xi==.4 else None)
                ax.errorbar(xi+offset,mean(vals),yerr=sd(vals),fmt=markers[method],ms=7,
                            color=colors[method],mec=colors[method],mfc="white",capsize=3,lw=1.5)
        ax.set_xlabel(r"Distortion coefficient $\xi$")
        ax.set_ylabel(label)
        ax.set_xticks([.4,.5,.6,.8])
        ax.grid(alpha=.2)
    axes[1].set_yscale("symlog",linthresh=.001)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles,labels,fontsize=8)
    save_figure(fig, "fig8_risk")


def main() -> None:
    table2 = aggregate_table2()
    aggregate_table3()
    fig4(); fig5(); fig6(); fig7(); fig8()
    print(f"Wrote {OUT / 'table2_single_vehicle.csv'} ({len(table2)} rows)")
    print(f"Wrote Table 3 and Figures 4–8 to {OUT}")


if __name__ == "__main__":
    main()
