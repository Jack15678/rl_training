"""Runnable CPU check: anchored hold, full-window failures, cross-axis tracking and A/B/C isolation."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import torch
from s10_flat_acceptance import acceptance_cases, score_hold, summarize


def main():
    t = np.arange(1001)*.02
    v = np.zeros((len(t),3)); p = np.zeros((len(t),2)); yaw = np.zeros(len(t)); alive = np.ones(len(t),bool)
    assert score_hold(t,v,p,yaw,alive,15,20)["passed"]
    v[:,0] = .01; p[:,0] = t*.01
    result = score_hold(t,v,p,yaw,alive,15,20)
    assert result["p95_xy_m_s"] < .02 and not result["passed"] and abs(result["max_displacement_m"]-.05) < 1e-7
    p[:] = 0; v[:] = 0; v[t>19,0] = .04
    assert not score_hold(t,v,p,yaw,alive,15,20)["passed"]  # Initial quiet is not sustained holding.
    v[:] = 0; yaw[:] = np.deg2rad(179)+t*.02
    yaw[:] = np.arctan2(np.sin(yaw),np.cos(yaw))
    assert not score_hold(t,v,p,yaw,alive,15,20)["passed"]
    alive[-1] = False
    assert not score_hold(t,v,p,yaw,alive,15,20)["complete"]
    cases = acceptance_cases(); n = len(cases)*10
    vel = np.zeros((len(t),n,3)); pos = np.zeros((len(t),n,2)); headings = np.zeros((len(t),n))
    valid = np.ones((len(t),n),bool); flags = np.zeros(n,bool)
    for j,c in enumerate(cases):
        vel[(t>=3)&(t<8),j*10:(j+1)*10] = c["first"]
        vel[(t>=8)&(t<13),j*10:(j+1)*10] = c["second"] or c["first"]
    report = summarize(t,vel,pos,headings,valid,flags,flags,flags,10)
    assert report["core_qualified"] and len([c for c in cases if c["kind"]=="core"]) == 16
    i = next(j for j,c in enumerate(cases) if c["name"]=="vx_+0.25")*10
    vel[(t>=5)&(t<13),i:i+2,1] = .1
    report = summarize(t,vel,pos,headings,valid,flags,flags,flags,10)
    assert report["episodes"][i]["tracking"][0]["target_pass"]
    assert not report["episodes"][i]["tracking_pass"] and not report["core_qualified"]
    valid[:,0] = False; vel[:,0] = 999
    report = summarize(t,vel,pos,headings,valid,flags,flags,flags,10)
    assert report["episodes"][0]["tracking"][0]["rmse"] is None

    source = Path(__file__).with_name("s10_flat_ablation.py")
    nodes = [x for x in ast.parse(source.read_text()).body if isinstance(x,(ast.FunctionDef,ast.ClassDef))]
    class Parent:
        def __init__(self,cfg,env):
            self.device="cpu"; self.vel_command_b=torch.zeros(128,3)
            self.command_counter=torch.zeros(128,dtype=torch.long)
            self.is_standing_env=torch.zeros(128,dtype=torch.bool); self.is_heading_env=self.is_standing_env.clone()
    ns = dict(torch=torch, UniformThresholdVelocityCommand=Parent, acceptance_cases=acceptance_cases,
              RewardTermCfg=lambda **kw:NS(**kw))
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(source),"exec"),ns)
    samples=[]
    for name in ("TransitionCommands","MoreStopCommands"):
        c=ns[name](None,None); torch.manual_seed(42)
        for phase in range(4):
            c.command_counter[:]=phase; c._resample_command(torch.arange(128))
            if phase==0:
                assert set(c.vel_command_b[:,0].sign().tolist()) == {-1.,0.,1.}
                assert set(c.vel_command_b[:,1].sign().tolist()) == {-1.,0.,1.}
                assert set(c.vel_command_b[:,2].sign().tolist()) == {-1.,0.,1.}
        samples.append(c.stop_from_counts[1:].sum())
    assert samples[1]>samples[0]
    cmd=torch.tensor([[0.,0,0],[.25,0,0],[0,0,.25]])
    data=NS(root_lin_vel_b=torch.tensor([[.05,0,0],[.05,0,0],[0.,0,0]]),root_ang_vel_b=torch.zeros(3,3))
    env=NS(scene={"robot":NS(data=data)},command_manager=NS(get_command=lambda _:cmd))
    cost=ns["zero_velocity_cost"](env)
    torch.testing.assert_close(cost,torch.tensor([1.,0,0]))
    score=ns["precise_tracking"](env,"base_velocity",.5**.5,[0,1])
    assert score[1] < .1 and abs(float(score[0])-np.exp(-.05**2/.5)) < 1e-6
    print("FLAT_ACCEPTANCE_CPU_CHECK_PASSED")


if __name__ == "__main__":
    main()
