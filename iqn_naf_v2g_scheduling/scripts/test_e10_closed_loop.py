"""Physical, causal, fixed-point, and original-policy equivalence tests for E10."""
import numpy as np
import torch
from run_e10_closed_loop import (load_inputs,Policy,solve_hour,simulate,ROOT)
from config import EnvConfig
from run_e9_fleet import _agent_action
from run_e9_fleet import _daily_scenarios
from envs.session_ev_charging_env import SessionEVChargingEnv


def main():
    torch.set_num_threads(1)
    inp=load_inputs(); cfg=EnvConfig()
    results=ROOT.parents[1]/'_transfer/results_sessions_e1_for_test/results_sessions_e1'
    checks={}
    p=Policy('Unmanaged',0,results)
    # Exercise actual mode dispatch, including within-hour response and lagged
    # formula. No EV is represented by no connected vehicles / zero action.
    errors=[]
    for clipped in (False,True):
        data=load_inputs(clipped)
        for mode in ('A-lagged','B-iterated'):
            err=0.
            for t in range(24,len(data['price'])):
                out=solve_hour(mode,p,np.array([12.]),data['price'][t-23:t],t%24,
                    np.array([False]),cfg,data['cal'],data['base'][t],data['base'][t-1],
                    data['variance'][t],data['c0'][t],data['price'][t],0.,0.,1e-4,50,.5)
                err=max(err,abs(out[0]-data['price'][t]))
            assert err<1e-12
            checks[mode+('_clipped' if clipped else '_extrapolated')+'_zero_ev_max_price_error']=err
    for method in ('IQN-NAF (proposed)','SAC'):
        policy=Policy(method,0,results)
        soc=np.linspace(0,24,101); hist=inp['price'][100:124]
        st=np.column_stack((soc/24,np.tile(hist*cfg.price_scale,(len(soc),1)))).astype(np.float32)
        old=_agent_action(policy.agent,policy.kind,st)
        new=policy.action(soc,hist,18,np.ones(len(soc),bool),cfg)
        expected=np.clip(old,np.maximum(-6.,-soc),np.minimum(6.,24-soc))
        error=float(np.max(np.abs(new-expected)))
        assert error<1e-5,error
        checks[method+'_action_head_max_error']=error
    # Full fleet simulation must enforce E1 energy conservation and zero
    # unmanaged violations under both closed-loop price paths.
    for mode in ('Open','A-lagged','B-iterated'):
        daily,hourly,traces,audit=simulate(inp,p,'Unmanaged',mode,1000,0,day_limit=2)
        assert all(r['mean_vehicle_violation_kwh']==0 for r in daily)
        assert all(r['mean_departure_gap_kwh']==0 for r in daily)
        assert audit['max_energy_identity_residual_kwh']<1e-6
        checks[mode+'_unmanaged_energy_residual']=audit['max_energy_identity_residual_kwh']
    class Discharger:
        def __init__(self):self.actions=[]
        def action(self,soc,history,hour,home,cfg):
            a=np.where(home,-np.minimum(6.,soc),0.)
            self.actions.append(a.copy())
            return a
    discharge=Discharger()
    daily,_,_,_=simulate(inp,discharge,'Discharger','Open',1,0,day_limit=1)
    assert daily[0]['mean_departure_gap_kwh']==24.
    assert daily[0]['mean_run_violation_kwh']>0.
    day=int(inp['days'][0]); ac,dc,_,_,soc0=_daily_scenarios(cfg,1,0,day)
    scalar=SessionEVChargingEnv(inp['price'].reshape(-1,24),cfg,start_days=np.array([day]),dates=inp['dates'])
    scalar.reset(day_index=0,scenario=(ac[0],dc[0],soc0[0]))
    for h in range(int(ac[0]-12),int(dc[0]+12)):
        _,_,_,done,info=scalar.step(discharge.actions[24+h][0])
    assert done
    assert abs(info['episode']['violation_kwh']-daily[0]['mean_vehicle_violation_kwh'])<1e-12
    assert abs(info['episode']['charging_cost_cny']-daily[0]['mean_vehicle_cost_cny'])<1e-12
    checks['discharge_departure_gap_kwh']=daily[0]['mean_departure_gap_kwh']
    checks['E1_scalar_vs_fleet_violation_error']=abs(info['episode']['violation_kwh']-daily[0]['mean_vehicle_violation_kwh'])
    # Iterations must leave the pre-hour SOC unchanged and report residual
    # at exactly the committed price/action pair, including nonconvergence.
    policy=Policy('SAC',0,results); t=10000
    soc=np.array([6.,12.,18.]); saved=soc.copy()
    for cap in (1,50):
        pr,a,d,tr=solve_hour('B-iterated',policy,soc,inp['price'][t-23:t],t%24,
            np.ones(3,bool),cfg,inp['cal'],inp['base'][t],inp['base'][t-1],
            inp['variance'][t],inp['c0'][t],inp['price'][t],1000.,-500.,1e-4,cap,.5)
        residual=abs(float(inp['cal'].price(inp['base'][t]+a.sum(),inp['base'][t-1]+1000.,
            inp['variance'][t],inp['c0'][t]))-pr)
        assert np.array_equal(soc,saved)
        assert abs(residual-d['residual'])<1e-12
        assert d['converged']==(residual<1e-4)
        checks['B_cap'+str(cap)+'_committed_residual']=residual
    print(checks,flush=True)


if __name__=='__main__':main()
