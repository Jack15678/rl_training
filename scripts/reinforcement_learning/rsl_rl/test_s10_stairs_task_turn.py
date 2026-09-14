"""Minimal CPU checks for valid wheel-event gating, dedup and unchanged geometry."""
import torch
from s10_stairs_task import WheelCrossingEvents, check


def test():
    check(); e=WheelCrossingEvents(1,'cpu');pos=torch.zeros(1,4,3);pos[...,2]=.081
    f=torch.zeros_like(pos);f[...,2]=40;lv=torch.zeros(1,4,dtype=torch.long);t=0.
    def step():
        nonlocal t
        t+=.02
        return e.step(pos,f,lv,lv,torch.tensor([.16]),torch.tensor([t]),torch.tensor([True]))
    for _ in range(3): assert step()==0
    # FL leaves support, clears the next edge, then loads the next tread for 60ms.
    f[:,0]=0;pos[:,0,2]=.26;lv[:,0]=1
    for _ in range(2): assert step()==0
    f[:,0,2]=40;pos[:,0,2]=.241
    assert step()==0;assert step()==0
    assert abs(float(step())-.00625)<1e-7
    for _ in range(10): assert step()==0
    # FR follows with a valid nonzero lag: one event and one pair bonus.
    f[:,1]=0;pos[:,1,2]=.26;lv[:,1]=1
    for _ in range(2): assert step()==0
    f[:,1,2]=40;pos[:,1,2]=.241
    assert step()==0;assert step()==0
    assert abs(float(step())-.01875)<1e-7
    for _ in range(10): assert step()==0
    # Empty lift followed by loading the old tread must not arm a later rolling climb.
    e.reset(torch.tensor([0]));lv.zero_();pos[...,2]=.081;f[...,2]=40
    for _ in range(3):assert step()==0
    f[:,0]=0;pos[:,0,2]=.13
    for _ in range(2):assert step()==0
    assert e.armed[0,0]
    f[:,0,2]=40;pos[:,0,2]=.081
    for _ in range(3):assert step()==0
    assert not e.armed[0,0]
    lv[:,0]=1;pos[:,0,2]=.26
    for _ in range(2):assert step()==0
    pos[:,0,2]=.241
    for _ in range(3):assert step()==0
    # Whole-body flight cannot acquire clearance credit (no supporting other wheels).
    e.reset(torch.tensor([0]));f.zero_();pos[...,2]=.5;lv.fill_(1)
    for _ in range(10): assert step()==0
    assert not e.clear.any()
    assert 4*.00625+2*.0125==.05
    print('TURN_WHEEL_EVENT_CHECK_PASSED')


if __name__=='__main__':test()
