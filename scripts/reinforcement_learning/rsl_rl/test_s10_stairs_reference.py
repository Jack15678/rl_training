"""CPU checks and an explicit kinematic data/terrain audit (not a physics success test)."""
import argparse
import ast
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import torch

from s10_stairs_reference import (StairReference, SOURCE_JOINT_NAMES, POLICY_JOINT_NAMES,
    WHEEL_RADIUS, joint_mapping, normalized_scores, valid_intervals, handoff_ready)


def rotation(axis, angle):
    x, y, z = axis
    cross = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+np.sin(angle)*cross+(1-np.cos(angle))*(cross@cross)


def quat_matrix(q):
    w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                     [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                     [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])


def wheel_fk(urdf, q):
    joints = {j.get("name"): j for j in ET.parse(urdf).findall("joint")}
    points = []
    for leg in ("fl", "fr", "hl", "hr"):
        transform = np.eye(4)
        for joint in ("hipx", "hipy", "knee", "wheel"):
            name = f"{leg}_{joint}_joint"
            node = joints[name]
            xyz = np.fromstring(node.find("origin").get("xyz"), sep=" ")
            rpy = np.fromstring(node.find("origin").get("rpy"), sep=" ")
            axis = np.fromstring(node.find("axis").get("xyz"), sep=" ")
            local = np.eye(4)
            local[:3, 3] = xyz
            local[:3, :3] = (rotation([0,0,1],rpy[2]) @ rotation([0,1,0],rpy[1]) @
                rotation([1,0,0],rpy[0]) @ rotation(axis,q[POLICY_JOINT_NAMES.index(name)]))
            transform = transform @ local
        points.append(transform[:3, 3])
    return np.array(points)


def selfcheck():
    from types import SimpleNamespace
    from s10_stairs_reference import longitudinal_speed_cost, student_storage_view
    speeds=torch.tensor([0.,.35,.44,.6,.8,1.2])
    costs=longitudinal_speed_cost(speeds,torch.full_like(speeds,.35))
    assert costs[1]==costs[2]==0 and costs[0]>0 and 0<costs[3]<costs[4]<costs[5]
    # Discarded prefix returns cannot enter either the PPO batch or advantage normalization.
    st=SimpleNamespace(**{k:torch.arange(6.).reshape(3,2,1) for k in
        ('observations','actions','values','returns','actions_log_prob','rewards','dones')})
    st.values=torch.zeros_like(st.values);st.returns=st.returns.clone();st.returns[:2,0]=1e6
    st.distribution_params=(torch.ones(3,2,16),torch.ones(3,2,16))
    mask=torch.tensor([[False,True],[False,True],[True,True]])
    view=student_storage_view(st,mask)
    assert view.num_envs==4 and view.actions.flatten().tolist()==[1,3,4,5]
    assert view.returns.max()==5 and abs(float(view.advantages.mean()))<1e-6
    assert st.actions.shape==(3,2,1)
    assert joint_mapping(list(SOURCE_JOINT_NAMES), list(POLICY_JOINT_NAMES)) == [0,1,2,4,5,6,8,9,10,12,13,14,3,7,11,15]
    assert valid_intervals(np.array([1.,1.01,1.02,1.03,1.04,2.,2.01]),
                           np.array([1,1,0,1,1,1,1], bool)) == [(0,1),(3,4),(5,6)]
    q, quat, wheel, xy = torch.zeros(2,12), torch.tensor([[1.,0,0,0]]*2), torch.zeros(2,4), torch.zeros(2,2)
    score = normalized_scores(q,q,quat,-quat,wheel,wheel,xy,xy)
    assert torch.equal(score, torch.ones_like(score))
    score2 = normalized_scores(q+0.45,q,quat,quat,wheel,wheel,xy,xy)
    assert abs(float(score2[0,0])-np.exp(-1)) < 1e-6
    assert torch.equal(score2[:,1:], score[:,1:])
    route_xy=torch.tensor([[100.,0.],[100.,.8]])
    lateral=normalized_scores(q,q,quat,quat,wheel,wheel,route_xy,xy,xy_lateral_only=True)
    torch.testing.assert_close(lateral[:,3],torch.tensor([1.,np.exp(-.5)],dtype=torch.float32))
    assert torch.equal(lateral[:,:3],torch.ones_like(lateral[:,:3]))
    assert torch.equal(score*torch.zeros_like(score), torch.zeros_like(score))
    over=torch.ones(4,4,dtype=torch.bool); supported=over.clone()
    over[0,2]=False; supported[1,3]=False; supported[2,:2]=False
    ready=handoff_ready(over,supported,-torch.ones(4),torch.zeros(4,3),torch.zeros(4,2))
    assert ready.tolist()==[False,False,False,True]
    from s10_stairs_reference import handoff_support_score
    score=handoff_support_score(over,supported,-torch.ones(4))
    assert score.tolist()==[0.,3.,3.,4.]
    from s10_stairs_reference import extend_top_platform, rollout_metrics, physical_wheel_over, forward_progress_score
    torch.testing.assert_close(forward_progress_score(torch.tensor([.8,.2,-1.,.8]),torch.tensor([.35,.35,.35,-.1])),
                               torch.tensor([.35,.2,-.5,0.]))
    boxes=[dict(name="Flight_Step1_Strip0",pos=[1.,0.,.1],size=[.6,.2,.2]),
           dict(name="Flight_Step2_Strip0",pos=[2.,0.,.2],size=[1.4,.2,.4])]
    extended=extend_top_platform(boxes,2,10.)
    assert extended[0]==boxes[0] and boxes[1]["size"][0]==1.4
    assert abs(extended[1]["pos"][0]-extended[1]["size"][0]/2-1.3)<1e-12
    top=[dict(name="Flight_Step2_Strip0",pos=[2.,0.,.2],size=[1.4,3.4,.4])]
    points=torch.tensor([[1.6,1.65,.481],[1.6,1.71,.481],[1.6,0.,.1]])
    assert physical_wheel_over(points,top,2,.4).tolist()==[True,False,False]
    a={"time_s":np.arange(100)*.02,"wheel_over":np.zeros((100,3,4),bool),
       "wheel_supported":np.ones((100,3,4),bool),"support_steps":np.zeros((100,3),int),
       "gravity_z":-np.ones((100,3)),"root_velocity":np.ones((100,3,3))*.35,
       "root_velocity_b":np.ones((100,3,3))*.35,"platform_exit":np.zeros((100,3,4),bool),
       "fall":np.zeros((100,3),bool)}
    a["wheel_over"][10:]=True
    a["platform_exit"][30:,0]=True; a["fall"][40:,0]=True
    a["fall"][5:,2]=True; a["support_steps"][25:,1]=15
    m=rollout_metrics(a,.35,.5)
    assert m["geometric_complete"]==2 and m["fall_before_geometry"]==1
    assert m["rows"][0]["fall_after_platform_exit"] and not m["rows"][0]["top_window_fall"]
    assert m["continuous_support_0p3"]==1 and m["rows"][1]["ascent"]["speed_mae_m_s"]<1e-12
    a["alive"]=np.ones((100,3),bool); a["alive"][36:,0]=False
    censored=rollout_metrics(a,.35,.5)
    assert censored["rows"][0]["fall_time_s"] is None and not censored["rows"][0]["top_window_fall"]
    boundary={k:v[:16].copy() for k,v in a.items()}
    boundary['wheel_over'][:]=False;boundary['wheel_over'][5:]=True
    boundary['fall'][:]=False;boundary['alive'][:]=True
    assert boundary['time_s'][15]<boundary['time_s'][5]+.2  # .3 versus .30000000000000004
    assert rollout_metrics(boundary,.35,.2)['top_window_complete']==3
    boundary['alive'][-1,1]=False
    assert rollout_metrics(boundary,.35,.2)['top_window_complete']==2
    a["fall"][10:,1]=True
    assert not rollout_metrics(a,.35,.5)["rows"][1]["geometric_complete"]
    from s10_stairs_reference import extend_lateral_support, entry_case_jitter, wheel_lateral_extent
    wide=extend_lateral_support(boxes,8)
    assert wide[:len(boxes)]==boxes and len(wide)==len(boxes)*17
    for original in boxes:
        extras=[b for b in wide[len(boxes):] if b["name"].startswith(original["name"])]
        for extra in extras:
            assert extra["pos"][0]==original["pos"][0] and extra["size"]==original["size"]
            assert abs(extra["pos"][1])-extra["size"][1]/2>=original["size"][1]/2-1e-12
    subset=torch.tensor([0,6,13])
    torch.testing.assert_close(entry_case_jitter(subset),entry_case_jitter(torch.arange(32))[subset])
    torch.testing.assert_close(wheel_lateral_extent(torch.tensor([[1.,0,0,0]])),torch.tensor([.0185]))
    torch.testing.assert_close(wheel_lateral_extent(torch.tensor([[2**-.5,0,0,2**-.5]])),torch.tensor([.081]))


def audit(folder, urdf, sdk):
    ref = StairReference(folder)
    a = np.load(Path(folder)/"training_reference.npz")
    constants = {}
    for node in ast.walk(ast.parse(Path(sdk).read_text(encoding="utf-8"))):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ("JOINT_DIR", "POS_OFFSET_DEG"):
            constants[node.targets[0].id] = np.array(ast.literal_eval(node.value.args[0]))
    converted = a["raw_joint_position_rad"]*constants["JOINT_DIR"]+np.deg2rad(constants["POS_OFFSET_DEG"])
    assert np.max(abs(converted-a["joint_position_rad"])) < 1e-10
    starts = ref.sample_start(2., 100, ref.fit["start_s"], ref.fit["end_s"], np.random.default_rng(42))
    for start in starts:
        assert ref.query(torch.linspace(start,start+2.,101,dtype=torch.float64))["valid"].all()
    for (lo, hi), (next_lo, _) in zip(ref.intervals, ref.intervals[1:]):
        assert not ref.query(torch.tensor([(hi+next_lo)/2],dtype=torch.float64))["valid"].item()
    result = ref.manifest()
    result["sdk_conversion_max_error"] = float(abs(converted-a["joint_position_rad"]).max())
    limits = {j.get("name"): j.find("limit") for j in ET.parse(urdf).findall("joint")}
    qq = ref.values["q"].numpy()
    result["leg_joint_limit_violations"] = {name: int(((qq[:,i]<float(limits[name].get("lower"))) |
        (qq[:,i]>float(limits[name].get("upper")))).sum()) for i,name in enumerate(POLICY_JOINT_NAMES[:12])}
    assert not any(result["leg_joint_limit_violations"].values())
    result["boundary_checks"] = []
    for time in (ref.fit["start_s"], ref.fit["start_s"]+2, ref.fit["start_s"]+4,
                 ref.fit["end_s"], min(ref.fit["end_s"]+1,float(ref.time[-1]))):
        frame = ref.query(torch.tensor([time],dtype=torch.float64))
        if not frame["valid"].item():
            result["boundary_checks"].append({"source_time":time,"valid":False})
            continue
        quat = frame["quat"][0].numpy()
        wheels = wheel_fk(urdf, frame["q"][0].numpy()) @ quat_matrix(quat).T+frame["pos"][0].numpy()
        gaps, rear_clearance = [], []
        for wheel in wheels:
            supports = [b for b in ref.boxes if np.all(abs(wheel[:2]-np.array(b["pos"][:2])) <= np.array(b["size"][:2])/2+1e-8)]
            top = max((b["pos"][2]+b["size"][2]/2 for b in supports), default=float("nan"))
            gaps.append(float(wheel[2]-WHEEL_RADIUS-top))
            top_boxes = [b for b in ref.boxes if b["name"].split("_")[1] == f"Step{ref.count}"]
            box = min(top_boxes,key=lambda b:abs(wheel[1]-b["pos"][1]))
            rear_clearance.append(float(wheel[0]-WHEEL_RADIUS-(box["pos"][0]-box["size"][0]/2)))
        result["boundary_checks"].append({"source_time":time,"valid":True,"wheel_bottom_gap_m":gaps,
            "wheel_rear_edge_clearance_m":rear_clearance,"root":frame["pos"][0].tolist()})
    result["kinematics_only_not_contact_truth"] = True
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--batch")
    parser.add_argument("--sdk")
    parser.add_argument("--urdf",default="source/rl_training/rl_training/assets/data/S10/urdf/S10.urdf")
    parser.add_argument("--output")
    args=parser.parse_args()
    selfcheck()
    if args.batch:
        results=[audit(Path(args.batch)/name,args.urdf,args.sdk) for name in
                 ("145331_flight2","145331_flight3","154654_up")]
        Path(args.output).parent.mkdir(parents=True,exist_ok=True)
        Path(args.output).write_text(json.dumps(results,indent=2),encoding="utf-8")
        for result in results:
            print(result["package"], result["boundary_checks"])
    print("S10 stair reference checks passed")
