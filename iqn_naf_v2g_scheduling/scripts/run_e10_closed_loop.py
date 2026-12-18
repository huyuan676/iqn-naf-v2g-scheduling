"""E10 frozen-training price calibration and causal fleet feedback evaluation.

No training. Scenario sampling/checkpoints match E9; E1 post-step violation
accounting is used explicitly rather than the legacy calendar-day fleet env.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict, dataclass
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import common as C
from config import EnvConfig
from envs import rtprice_data as RTD
from run_e9_fleet import (_daily_scenarios, KAPPA_MW_PER_GW, NIGHT_HOURS,
                         EVENING_HOURS, TABLE4_METHODS, SCAN_SIZES)

METHODS = ("Unmanaged", "Rule B", "IQN-NAF (proposed)", "SAC")
MODES = ("Open", "A-lagged", "B-iterated")


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else [])
        w.writeheader()
        w.writerows(rows)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class Calibration:
    load_mu_kw: float
    load_sd_kw: float
    dp_mu_kw: float
    dp_sd_kw: float
    variance_mu_kw2: float
    variance_sd_kw2: float
    floating_min: float
    floating_max: float
    alpha: float = .5
    clip_cf: bool = False

    def price(self, load, previous_load, variance, c0):
        raw = ((load-self.load_mu_kw)/self.load_sd_kw
               + (variance-self.variance_mu_kw2)/self.variance_sd_kw2
               + (load-previous_load-self.dp_mu_kw)/self.dp_sd_kw)
        cf = (raw-self.floating_min)/(self.floating_max-self.floating_min)
        # Frozen min/max is an affine extrapolation, as in existing pricing.py.
        # No unrequested clipping; outside-range and negative prices are reported.
        if self.clip_cf:
            cf=np.clip(cf,0.,1.)
        return self.alpha*c0 + (1-self.alpha)*cf


def load_inputs(clip_cf=False):
    dic = RTD.load_arrays(require_load=True)
    dates = list(dic["dates"])
    idx = pd.DatetimeIndex(np.concatenate([
        pd.date_range(d, periods=24, freq="h").to_numpy() for d in dates]))
    base = np.asarray(dic["load_mw"], dtype=np.float64).ravel()*KAPPA_MW_PER_GW
    raw_path = ROOT.parent / "ev_realtime_price" / "gridwatch_demand_5min.csv"
    raw = pd.read_csv(raw_path, parse_dates=["timestamp"])
    raw = raw.drop_duplicates("timestamp").sort_values("timestamp")
    series = raw.set_index("timestamp")["demand"].astype(float)*KAPPA_MW_PER_GW
    within = series.resample("h").var(ddof=0).reindex(idx)
    counts = series.resample("h").count().reindex(idx, fill_value=0)
    # An entirely missing hour has no within-hour variability observation.
    # Keep it at zero; the hourly mean is already interpolated in E9 source.
    missing = int(within.isna().sum())
    variance = within.fillna(0.0).to_numpy(dtype=np.float64)
    splits = C.load_splits()
    ntrain = len(splits["train"][0])
    cutoff = ntrain*24
    dp = np.r_[0., np.diff(base)]
    train = slice(0, cutoff)
    mu = [float(a[train].mean()) for a in (base, dp, variance)]
    sd = [float(a[train].std()) for a in (base, dp, variance)]
    if min(sd) <= 0:
        raise ValueError("degenerate training calibration")
    zsum = sum((a[train]-m)/s for a,m,s in zip((base,dp,variance),mu,sd))
    cal = Calibration(mu[0],sd[0],mu[1],sd[1],mu[2],sd[2],float(zsum.min()),float(zsum.max()),clip_cf=clip_cf)
    c0 = np.asarray(dic["c0"],dtype=np.float64).ravel()
    previous = np.r_[base[0],base[:-1]]
    price = cal.price(base,previous,variance,c0)
    ntest = int(dic["stats"]["n_test"])
    start = len(dates)-ntest
    days = np.arange(start,len(dates)-1,dtype=int)
    meta = dict(train_days=ntrain,training_start=dates[0],training_end=dates[ntrain-1],
                training_hours=cutoff,total_days=len(dates),test_start=dates[start],
                test_last_window=dates[-2],n_windows=len(days),
                variance_source=str(raw_path),variance_source_sha256=sha256(raw_path),
                empty_hour_variance_zero_fill=missing,
                hours_with_fewer_than_2_samples=int((counts<2).sum()),
                min_samples_per_hour=int(counts.min()),median_samples_per_hour=float(counts.median()),
                original_e9_price_max_abs_diff=float(np.max(np.abs(price-np.asarray(dic['price']).ravel()))))
    return dict(base=base,variance=variance,c0=c0,price=price,dates=dates,
                days=days,cal=cal,meta=meta)


class Policy:
    def __init__(self,method,seed,results_dir):
        self.method=method
        self.agent=None
        self.checkpoint=None
        if method in TABLE4_METHODS:
            key, self.kind=TABLE4_METHODS[method]
            self.checkpoint=Path(results_dir)/f"seed{seed}"/key/"last.pt"
            self.agent=C.build_agent(key,seed=seed,overrides={"device":"cpu"})
            self.agent.load(str(self.checkpoint))
            (self.agent.net if self.kind=="iqn_naf" else self.agent.actor).eval()

    def action(self,soc,history,hour,home,cfg):
        action=np.zeros(len(soc),dtype=np.float64)
        if self.method=="Unmanaged":
            action[home]=cfg.p_max_kw
        elif self.method=="Rule B":
            if hour>=23 or hour<7:
                action[home & (soc<cfg.battery_capacity_kwh)]=cfg.p_max_kw
            elif 17<=hour<21:
                action[home]=-np.minimum(cfg.p_max_kw,np.maximum(0.,soc[home]-cfg.soc_min_kwh))
        elif home.any():
            # With shared history, identical float32 SOC means identical state.
            # Collapse duplicates exactly, without a grid or interpolation.
            normalized=(soc[home]/cfg.battery_capacity_kwh).astype(np.float32)
            values,inv=np.unique(normalized,return_inverse=True)
            states=np.empty((len(values),25),dtype=np.float32)
            states[:,0]=values
            states[:,1:]=np.asarray(history,dtype=np.float64)*cfg.price_scale
            x=torch.as_tensor(states,device=self.agent.device)
            with torch.inference_mode():
                if self.kind=="iqn_naf":
                    a=torch.tanh(self.agent.net.mu_head(self.agent.net.trunk(x)))[:,0]*self.agent.cfg.action_bound
                else:
                    mu,_=self.agent.actor(x)
                    a=torch.tanh(mu)[:,0]*self.agent.cfg.action_bound
            action[home]=a.cpu().numpy().astype(np.float64)[inv]
        return np.clip(action,np.maximum(-cfg.p_max_kw,-soc),
                       np.minimum(cfg.p_max_kw,cfg.battery_capacity_kwh-soc))


def solve_hour(mode,policy,soc,past,clock,home,cfg,cal,base,previous_base,
               variance,c0,open_price,ev_prev,ev_prev2,tol,max_iter,damping):
    def respond(p):
        return policy.action(soc,np.r_[past,p],clock,home,cfg)
    if mode=="Open":
        p=float(open_price); a=respond(p)
        return p,a,dict(iterations=0,residual=0.,converged=True,oscillating=False,two_cycle=False),[]
    if mode=="A-lagged":
        p=float(cal.price(base+ev_prev,previous_base+ev_prev2,variance,c0))
        return p,respond(p),dict(iterations=0,residual=0.,converged=True,oscillating=False,two_cycle=False),[]
    p=float(open_price)
    trace=[]
    for k in range(max_iter):
        a=respond(p)
        implied=float(cal.price(base+float(a.sum()),previous_base+ev_prev,variance,c0))
        residual=implied-p
        trace.append((p,implied,residual))
        if abs(residual)<tol:
            break
        # If max_iter is reached, retain the evaluated (p, action(p)) pair.
        # Never report a newly updated p with the previous action.
        if k<max_iter-1:
            p+=damping*residual
    rr=np.asarray([r[2] for r in trace])
    flips=int(np.count_nonzero(rr[1:]*rr[:-1]<0)) if len(rr)>1 else 0
    tail=np.asarray([r[0] for r in trace[-8:]])
    two_cycle=bool(len(tail)>=6 and np.max(np.abs(tail[2:]-tail[:-2]))<tol
                   and np.max(np.abs(np.diff(tail)))>=tol)
    diag=dict(iterations=len(trace),residual=abs(residual),converged=abs(residual)<tol,
              oscillating=flips>=3,two_cycle=two_cycle)
    return p,a,diag,trace


def simulate(inp,policy,method,mode,n,seed,tol=1e-4,max_iter=50,damping=.5,day_limit=0):
    cfg=EnvConfig()
    days=inp["days"][:day_limit] if day_limit else inp["days"]
    first=int(days[0])-1
    warmup=np.r_[first,days]
    start=first*24+12
    # One complete uns cored noon-to-noon warmup; committed prices thereafter
    # persist across every daily boundary. No history reset between test days.
    history=list(inp["price"][start-23:start])
    ev_prev=ev_prev2=0.
    daily=[]; hourly=[]; traces=[]
    max_energy=0.; max_step=0.; max_power=0.; min_soc=cfg.battery_capacity_kwh; max_soc=0.
    for day in warmup:
        _,_,arr,dep,soc0=_daily_scenarios(cfg,n,seed,int(day))
        soc=soc0.copy()
        cost=np.zeros(n); running=np.zeros(n); gap=np.zeros(n)
        evs=[]; prices=[]; ds=[]; changes=[]
        base_day=inp["base"][day*24+12:day*24+36]
        for h in range(24):
            t=int(day)*24+12+h; clock=t%24
            home=(h>=arr)&(h<dep)
            p,a,diag,trace=solve_hour(mode,policy,soc,history[-23:],clock,home,cfg,
                inp["cal"],inp["base"][t],inp["base"][t-1],inp["variance"][t],inp["c0"][t],
                inp["price"][t],ev_prev,ev_prev2,tol,max_iter,damping)
            before=soc.copy()
            soc=soc+a
            max_step=max(max_step,float(np.max(np.abs(soc-before-a))))
            max_power=max(max_power,float(np.max(np.abs(a))))
            min_soc=min(min_soc,float(soc.min())); max_soc=max(max_soc,float(soc.max()))
            is_last=home&(h==dep-1)
            running+=np.where(home&~is_last,np.maximum(cfg.soc_min_kwh-soc,0.),0.)
            gap+=np.where(is_last,np.maximum(cfg.soc_target_kwh-soc,0.),0.)
            cost+=p*a
            ev=float(a.sum()); total=inp["base"][t]+ev
            evs.append(ev); prices.append(p); ds.append(diag)
            changes.append(p-history[-1])
            history.append(p)
            if len(history)>48:
                history=history[-24:]
            ev_prev2,ev_prev=ev_prev,ev
            if day!=first:
                hourly.append(dict(day=int(day),hour=clock,price=p,open_price=float(inp["price"][t]),
                                   base_kw=float(inp["base"][t]),ev_kw=ev,total_kw=total,**diag))
                # Retain diagnostic traces for first nonconvergence and largest residual.
                if trace and (not diag["converged"] or diag["oscillating"]):
                    traces.append(dict(day=int(day),hour=clock,trace=trace,**diag))
                    traces=sorted(traces,key=lambda r:r["residual"],reverse=True)[:3]
        residual=abs(sum(evs)-float(np.sum(cfg.soc_target_kwh-soc0-gap)))
        max_energy=max(max_energy,residual)
        if day==first:
            continue
        evs=np.asarray(evs); prices=np.asarray(prices); total=base_day+evs
        night=np.isin((np.arange(24)+12)%24,list(NIGHT_HOURS))
        evening=np.isin((np.arange(24)+12)%24,list(EVENING_HOURS))
        peak=float(total.max()); lf=float(total.mean()/peak)
        daily.append(dict(mode=mode,method=method,n_evs=n,penetration=n/5000.,seed=seed,
            window_index=int(day),window_start_date=inp["dates"][day],
            price_mean=float(prices.mean()),price_std=float(prices.std()),
            price_peak_valley=float(np.ptp(prices)),price_min=float(prices.min()),price_max=float(prices.max()),
            negative_price_fraction=float(np.mean(prices<0)),
            outside_training_cf_fraction=float(np.mean((prices<.5*inp["c0"][day*24+12:day*24+36]) |
                (prices>.5*inp["c0"][day*24+12:day*24+36]+.5))),
            mean_vehicle_cost_cny=float(cost.mean()),mean_vehicle_violation_kwh=float((running+gap).mean()),
            mean_run_violation_kwh=float(running.mean()),mean_departure_gap_kwh=float(gap.mean()),
            mean_arrival_soc_kwh=float(soc0.mean()),peak_kw=peak,
            peak_hour=int((np.argmax(total)+12)%24),
            peak_change_vs_no_ev_pct=100*(peak/base_day.max()-1),
            load_factor=lf,load_factor_change_vs_no_ev_pct=100*(lf/(base_day.mean()/base_day.max())-1),
            daily_std_kw=float(total.std()),std_change_vs_no_ev_pct=100*(total.std()/base_day.std()-1),
            night_peak_kw=float(total[night].max()),base_evening_peak_kw=float(base_day[evening].max()),
            night_peak_over_no_ev_evening=float(total[night].max()/base_day[evening].max()),
            net_purchase_mwh=float(evs.sum()/1000),simultaneity=float(np.max(np.abs(evs))/(n*cfg.p_max_kw)),
            nonconverged_fraction=float(np.mean([not d["converged"] for d in ds])),
            oscillating_iteration_fraction=float(np.mean([d["oscillating"] for d in ds])),
            nonconverged_oscillation_fraction=float(np.mean([d["oscillating"] and not d["converged"] for d in ds])),
            two_cycle_fraction=float(np.mean([d["two_cycle"] for d in ds])),
            mean_iterations=float(np.mean([d["iterations"] for d in ds])),
            max_fixed_point_residual=max(d["residual"] for d in ds),
            temporal_alternation_fraction=float(np.mean(np.asarray(changes)[1:]*np.asarray(changes)[:-1]<0))))
    audit=dict(max_energy_identity_residual_kwh=max_energy,max_step_residual_kwh=max_step,
               max_abs_power_kw=max_power,min_soc_kwh=min_soc,max_soc_kwh=max_soc)
    if max_energy>1e-6 or max_step>1e-6 or min_soc < -1e-9 or max_soc>cfg.battery_capacity_kwh+1e-9:
        raise AssertionError(audit)
    return daily,hourly,traces,audit


def worker(job):
    method,seed,n,opts=job
    torch.set_num_threads(1)
    inp=load_inputs(opts.get("clip_cf",False))
    policy=Policy(method,seed,opts["results_dir"])
    outputs=[]
    for mode in MODES:
        folder=Path(opts["out_dir"])/"shards"/f"{method.replace(' ','_').replace('(','').replace(')','')}__M{n}__s{seed}__{mode}"
        done=folder/"completed.json"
        if done.exists() and opts["resume"]:
            outputs.append(str(folder)); continue
        folder.mkdir(parents=True,exist_ok=True)
        t0=time.time()
        daily,hourly,traces,audit=simulate(inp,policy,method,mode,n,seed,
             opts["tol"],opts["max_iter"],opts["damping"],opts["day_limit"])
        write_csv(folder/"daily.csv",daily)
        with gzip.open(folder/"hourly.csv.gz","wt",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(hourly[0])); w.writeheader(); w.writerows(hourly)
        (folder/"iteration_traces.json").write_text(json.dumps(traces,indent=2),encoding="utf-8")
        meta=dict(method=method,seed=seed,n_evs=n,mode=mode,n_windows=len(daily),runtime_seconds=time.time()-t0,
                  settings={k:opts[k] for k in ("tol","max_iter","damping","day_limit")},audit=audit,
                  checkpoint=str(policy.checkpoint),checkpoint_sha256=sha256(policy.checkpoint) if policy.checkpoint else None)
        done.write_text(json.dumps(meta,indent=2),encoding="utf-8")
        print(f"done {method} M={n} seed={seed} {mode}: {len(daily)} windows, {time.time()-t0:.1f}s",flush=True)
        outputs.append(str(folder))
    return outputs


def aggregate(out_dir):
    folders=sorted((out_dir/"shards").glob("*/completed.json"))
    all_days=[]; metas=[]
    for p in folders:
        metas.append(json.loads(p.read_text(encoding="utf-8")))
        all_days.append(pd.read_csv(p.parent/"daily.csv"))
    df=pd.concat(all_days,ignore_index=True)
    # Reference unmanaged charging under the same price-feedback mode/seed/day.
    ref=df[df.method=="Unmanaged"][["mode","seed","n_evs","window_index","peak_kw","load_factor","daily_std_kw"]]
    ref=ref.rename(columns={k:k+"_unmanaged" for k in ("peak_kw","load_factor","daily_std_kw")})
    df=df.merge(ref,on=["mode","seed","n_evs","window_index"],how="left",validate="many_to_one")
    for source,target in (("peak_kw","peak_change_vs_unmanaged_pct"),("load_factor","load_factor_change_vs_unmanaged_pct"),
                          ("daily_std_kw","std_change_vs_unmanaged_pct")):
        df[target]=100*(df[source]/df[source+"_unmanaged"]-1)
    df["peak_hour_night_fraction"]=df.peak_hour.isin(NIGHT_HOURS).astype(float)
    keys=["mode","method","n_evs","penetration","seed"]
    excluded=set(keys+["window_index","window_start_date","peak_hour"]+[k+"_unmanaged" for k in ("peak_kw","load_factor","daily_std_kw")])
    metrics=[c for c in df.select_dtypes(include="number").columns if c not in excluded]
    seed=df.groupby(keys,sort=True)[metrics].mean().reset_index()
    mode_hours=df.groupby(keys,sort=True).peak_hour.agg(lambda x:int(x.mode().iloc[0])).reset_index(name="peak_hour_mode")
    seed=seed.merge(mode_hours,on=keys)
    series_stats=df.groupby(keys).apply(lambda g:pd.Series(dict(
        price_all_hours_std=float(np.sqrt(max(0.,np.mean(g.price_std**2+g.price_mean**2)-g.price_mean.mean()**2))),
        price_all_hours_range=float(g.price_max.max()-g.price_min.min()),
        worst_fixed_point_residual=float(g.max_fixed_point_residual.max()),
        n_windows=len(g))),include_groups=False).reset_index()
    seed=seed.merge(series_stats,on=keys)
    metrics+=['price_all_hours_std','price_all_hours_range','worst_fixed_point_residual']
    group=["mode","method","n_evs","penetration"]
    summary=seed.groupby(group)[metrics].agg(["mean","std"])
    summary.columns=[f"{c}_{agg}" for c,agg in summary.columns]
    summary=summary.reset_index()
    counts=seed.groupby(group).agg(n_seeds=('seed','nunique'),n_windows=('n_windows','first'),
                                  peak_hour_modes=('peak_hour_mode',lambda x:';'.join(map(str,x))))
    summary=summary.merge(counts.reset_index(),on=group)
    df.to_csv(out_dir/"e10_daily_windows.csv.gz",index=False,compression="gzip")
    seed.to_csv(out_dir/"e10_seed_results.csv",index=False,encoding="utf-8-sig")
    summary.to_csv(out_dir/"table14_e10_closed_loop.csv",index=False,encoding="utf-8-sig")
    audit={k:max(m["audit"][k] for m in metas) for k in ("max_energy_identity_residual_kwh","max_step_residual_kwh","max_abs_power_kw","max_soc_kwh")}
    audit["min_soc_kwh"]=min(m["audit"]["min_soc_kwh"] for m in metas)
    audit.update(completed_shards=len(metas),daily_rows=len(df),total_shard_runtime_seconds=sum(m["runtime_seconds"] for m in metas))
    (out_dir/"e10_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    return audit


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir",default=str(ROOT.parents[1]/"_transfer"/"results_e10"))
    ap.add_argument("--results-dir",default=str(ROOT.parents[1]/"_transfer"/"results_sessions_e1_for_test"/"results_sessions_e1"))
    ap.add_argument("--seeds",default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--sizes",default=",".join(map(str,SCAN_SIZES)))
    ap.add_argument("--methods",default="|".join(METHODS))
    ap.add_argument("--workers",type=int,default=3)
    ap.add_argument("--tol",type=float,default=1e-4)
    ap.add_argument("--max-iter",type=int,default=50)
    ap.add_argument("--damping",type=float,default=.5)
    ap.add_argument("--day-limit",type=int,default=0)
    ap.add_argument("--resume",action="store_true")
    ap.add_argument("--aggregate-only",action="store_true")
    ap.add_argument("--clip-cf",action="store_true",help="clip floating-price component to [0,1]; primary E10 protocol")
    args=ap.parse_args()
    if not (args.tol>0 and args.max_iter>0 and 0<args.damping<=1 and args.workers>0):
        ap.error("invalid solver settings")
    out=Path(args.out_dir).resolve(); out.mkdir(parents=True,exist_ok=True)
    if args.aggregate_only:
        print(json.dumps(aggregate(out),indent=2)); return
    previous_protocol=out/"e10_protocol.json"
    if args.resume and previous_protocol.exists():
        saved=json.loads(previous_protocol.read_text(encoding="utf-8"))["settings"]
        for field in ("tol","max_iter","damping","day_limit","clip_cf"):
            if saved.get(field,False if field=="clip_cf" else None)!=getattr(args,field):
                ap.error(f"cannot resume with changed {field}; use a new --out-dir")
    inp=load_inputs(args.clip_cf)
    # Zero-EV acceptance: both causal feedback schemes reduce exactly to open.
    cal=inp["cal"]; base=inp["base"]
    p0=cal.price(base[1:],base[:-1],inp["variance"][1:],inp["c0"][1:])
    m0_error=float(np.max(np.abs(p0-inp["price"][1:])))
    assert m0_error<1e-12
    stats=dict(study="E10 price feedback",calibration=asdict(cal),data=inp["meta"],settings=vars(args),
        kappa_MW_per_GW=KAPPA_MW_PER_GW,N=5000,N_source="scenario parameter, no external reference",
        alpha=.5,variance="population variance of base-load 5-min samples within each hour; unchanged by hourly EV load",
        normalization="training-only frozen z-score statistics and floating-term min/max; "+("Cf clipped to [0,1] (primary)" if args.clip_cf else "affine extrapolation, no clipping (sensitivity)"),
        scheme_A="pricing proxy L_t=B_t+EV_(t-1), delta uses L_(t-1)=B_(t-1)+EV_(t-2)",
        scheme_B="within-hour fixed point on price and action, damped price updates; SOC and past history fixed during iterations",
        m0_max_abs_error=m0_error,m0_assertion_passed=True,code_sha256=sha256(__file__),
        warmup="one noon-to-noon day prior to first scored window, initialized with exogenous open history; closed prices persist thereafter",
        violation="E1: post-step running shortfall on nonfinal connected steps; final connected step departure gap",
        e9_caution="E9 prices use all-series statistics and cross-day variance. E10 recomputes a matched open comparator and does not overwrite E9.")
    (out/"e10_protocol.json").write_text(json.dumps(stats,indent=2,ensure_ascii=False),encoding="utf-8")
    seeds=[int(x) for x in args.seeds.split(",")]; sizes=[int(x) for x in args.sizes.split(",")]
    methods=args.methods.split("|")
    opts=dict(results_dir=args.results_dir,out_dir=str(out),resume=args.resume,tol=args.tol,
              max_iter=args.max_iter,damping=args.damping,day_limit=args.day_limit,clip_cf=args.clip_cf)
    jobs=[(m,s,n,opts) for s in seeds for m in methods for n in sizes]
    t0=time.time()
    if args.workers==1:
        for job in jobs: worker(job)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures={pool.submit(worker,j):j[:3] for j in jobs}
            for f in as_completed(futures):
                f.result()
    audit=aggregate(out)
    audit["wall_seconds"]=time.time()-t0
    (out/"e10_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    print(json.dumps(audit,indent=2),flush=True)


if __name__=="__main__":
    main()
