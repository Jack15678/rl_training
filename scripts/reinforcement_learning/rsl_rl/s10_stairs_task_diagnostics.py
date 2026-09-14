"""Offline geometry-path and conservative tread-contact diagnostics (no policy feedback)."""
import json
from pathlib import Path
import numpy as np
import xml.etree.ElementTree as ET
from s10_stairs_task import geometry_table, point_levels, WheelCrossingEvents, WHEEL_RADIUS


def analyze(d, geometry, output, recompute_events=False):
    import torch
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    t=d['time_s']; dt=float(t[1]-t[0]); n=d['root'].shape[1]; tb=geometry_table(geometry)
    w,x,y,z=np.moveaxis(d['root_quat'],-1,0)
    yaw=np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)),axis=0)
    roll=np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y))
    pitch=np.arcsin(np.clip(2*(w*y-z*x),-1,1))
    # Euler heading derivative, as distinct from the commanded body angular z.
    heading_rate=(np.sin(roll)*d['root_ang_vel_b'][...,1]+np.cos(roll)*d['root_ang_vel_b'][...,2])/np.cos(pitch)
    root=d['root']; displacement=root-root[:1]
    initial_line_error=-displacement[...,0]*np.sin(yaw[:1])+displacement[...,1]*np.cos(yaw[:1])
    # Independent feasible corridor path: y=(ymin+ymax)/2, heading=0. No fit to rollout.
    path_error=root[...,1]-(tb['ymin']+tb['ymax'])/2
    margin=np.minimum(d['wheel_pos'][...,1]-d['wheel_lateral_extent']-tb['ymin'],tb['ymax']-d['wheel_pos'][...,1]-d['wheel_lateral_extent'])
    tensors={k:torch.tensor([v]*n) for k,v in tb.items()}
    if 'wheel_level' in d and not recompute_events:
        levels=d['wheel_level']; events=d['wheel_event']; alternate=d['alternate_event']; support=d['wheel_tread_support']
    else:
        tracker=WheelCrossingEvents(n,'cpu'); levels=[];events=[];alternate=[];support=[]
        for j,now in enumerate(t):
            p=torch.tensor(d['wheel_pos'][j]);f=torch.tensor(d['wheel_force'][j])
            lv,_=point_levels(p,tensors['edges'],tensors['ymin'],tensors['ymax'],tensors['strip_width'],WHEEL_RADIUS)
            center,_=point_levels(p,tensors['edges'],tensors['ymin'],tensors['ymax'],tensors['strip_width'])
            tracker.step(p,f,lv,center,tensors['height'],torch.full((n,),float(now)),torch.tensor(d['alive'][j]&~d['base_policy'][j]))
            levels.append(lv.numpy());events.append(tracker.pulse.numpy().copy());alternate.append(tracker.alternate.numpy().copy());support.append(tracker.support.numpy().copy())
        levels=np.asarray(levels);events=np.asarray(events);alternate=np.asarray(alternate);support=np.asarray(support)
    local_height=d['wheel_pos'][...,2]-WHEEL_RADIUS-levels*tb['height']
    force=d['wheel_force']; force_norm=np.linalg.norm(force,axis=-1)
    # Riser proximity + primarily horizontal net load is a proxy, not a contact-pair label.
    strip=np.clip(np.floor((d['wheel_pos'][...,1]-tb['ymin'])/tb['strip_width']).astype(int),0,len(tb['far'])-1)
    edges=np.asarray(tb['edges'])[:tb['count']]
    nearest=np.min(np.abs(d['wheel_pos'][...,0,None]-edges[:,strip].transpose(1,2,3,0)),axis=-1)
    horizontal=np.linalg.norm(force[...,:2],axis=-1)
    riser=(nearest<WHEEL_RADIUS+.025)&(horizontal>10)&(horizontal>np.abs(force[...,2]))
    tread_contact=support&(nearest>WHEEL_RADIUS+.03)&(horizontal<.5*np.maximum(force[...,2],0))
    slip=None
    if 'wheel_velocity' in d:
        qw,qx,qy,qz=np.moveaxis(d['wheel_quat'],-1,0)
        axle=np.stack((2*(qx*qy-qw*qz),1-2*(qx*qx+qz*qz),2*(qy*qz+qw*qx)),-1)
        normal=np.zeros_like(axle);normal[...,2]=1
        radial=normal-axle*axle[...,2,None]
        radial/=np.maximum(np.linalg.norm(radial,axis=-1,keepdims=True),1e-6)
        offset=-WHEEL_RADIUS*radial-.0185*np.sign(axle[...,2,None])*axle
        # IsaacLab body_lin_vel_w is COM velocity; the cylinder center is the link origin.
        urdf=ET.parse(Path(__file__).resolve().parents[3]/'source/rl_training/rl_training/assets/data/S10/urdf/S10.urdf').getroot()
        com=np.array([[float(x) for x in urdf.find(f"link[@name='{leg}_wheel']/inertial/origin").get('xyz').split()] for leg in ('fl','fr','hl','hr')])
        qvec=np.stack((qx,qy,qz),-1)
        com_world=com+2*np.cross(qvec,np.cross(qvec,com)+qw[...,None]*com)
        offset-=com_world
        vel=d['wheel_velocity']+np.cross(d['wheel_angular_velocity'],offset)
        slip=np.linalg.norm(vel[...,:2],axis=-1)
    rows=[]
    first=lambda a: int(np.flatnonzero(a)[0]) if np.any(a) else None
    for i in range(n):
        alive=d['alive'][:,i]; gi=first(d['wheel_over'][:,i].all(-1)&alive);hi=first(d['base_policy'][:,i]&alive)
        firststep=first((levels[:,i].max(-1)>0)&alive)
        end=gi if gi is not None else int(np.flatnonzero(alive)[-1])
        masks={'entry_to_geometry':alive&(np.arange(len(t))<=end),
            'actual_stairs':alive&(np.arange(len(t))>=(firststep or 0))&(np.arange(len(t))<=end),
            'base_handoff_2s':alive&d['base_policy'][:,i]}
        row={'case':i,'windows':{},'per_level':[]}
        edge=first((margin[:,i]<=0).any(-1)&alive)
        side=first(((d['wheel_pos'][:,i,:,1]<tb['ymin'])|(d['wheel_pos'][:,i,:,1]>tb['ymax'])).any(-1)&alive)
        tilt=first((np.abs(roll[:,i])>np.radians(30))&alive)
        fall=first(d['fall'][:,i]&alive)
        row['failure_chain']=dict(tire_envelope_touch_s=float(t[edge]) if edge is not None else None,
            wheel_center_side_exit_s=float(t[side]) if side is not None else None,
            roll_over_30deg_s=float(t[tilt]) if tilt is not None else None,
            fall_s=float(t[fall]) if fall is not None else None,
            geometry_s=float(t[gi]) if gi is not None else None,handoff_s=float(t[hi]) if hi is not None else None,
            force_at_first_center_exit_N=d['wheel_force'][side,i].tolist() if side is not None else None,
            boundary_class=('side_exit_without_fall' if side is not None and fall is None else
                'side_exit_then_fall' if side is not None and fall is not None and side<fall else
                'fall_inside_boundary' if fall is not None else 'no_side_exit_or_fall'),
            fall_stage=('before_geometry' if gi is None or (fall is not None and fall<gi) else
                'base_handoff' if hi is not None and fall is not None and fall>=hi else 'top_observation') if fall is not None else None)
        for name,mask in masks.items():
            ix=np.flatnonzero(mask)
            if not len(ix): row['windows'][name]=None;continue
            lo,up=ix[0],ix[-1];active=mask[:,None]
            row['windows'][name]=dict(start_s=float(t[lo]),end_s=float(t[up]),
                stair_lateral_displacement_m=float(root[up,i,1]-root[lo,i,1]),
                initial_heading_line_end_error_m=float(initial_line_error[up,i]),
                path_rmse_m=float(np.sqrt(np.mean(path_error[mask,i]**2))),path_max_abs_m=float(np.max(np.abs(path_error[mask,i]))),
                yaw_change_deg=float(np.degrees(yaw[up,i]-yaw[lo,i])),target_yaw_end_error_deg=float(np.degrees(yaw[up,i])),
                target_yaw_rmse_deg=float(np.degrees(np.sqrt(np.mean(yaw[mask,i]**2)))),
                mean_body_vy=float(d['root_velocity_b'][mask,i,1].mean()),mean_body_wz=float(d['root_ang_vel_b'][mask,i,2].mean()),
                mean_world_heading_rate=float(heading_rate[mask,i].mean()),minimum_tire_margin_m=float(margin[mask,i].min()),
                valid_wheel_events=(events[:,i]&active).sum(0).tolist(),alternate_events=(alternate[:,i]&active).sum(0).tolist(),
                eligible_tread_support_count_mean=float(support[mask,i].sum(-1).mean()),no_eligible_tread_support_fraction=float((support[mask,i].sum(-1)==0).mean()),
                loaded_wheel_count_mean=float((force_norm[mask,i]>10).sum(-1).mean()),all_wheels_unloaded_fraction=float((force_norm[mask,i]<3).all(-1).mean()),
                support_overlap_front=float(support[mask,i,:2].all(-1).mean()),support_overlap_rear=float(support[mask,i,2:].all(-1).mean()),
                force_p99_N=float(np.quantile(force_norm[mask,i],.99)),force_max_N=float(force_norm[mask,i].max()),
                riser_proxy_fraction=float(riser[mask,i].mean()),saturation_fraction=float(d['saturated'][mask,i].mean()),
                tread_slip_rms_m_s=float(np.sqrt(np.mean(slip[:,i][tread_contact[:,i]&active]**2))) if slip is not None and (tread_contact[:,i]&active).any() else None,
                tread_slip_samples=int((tread_contact[:,i]&active).sum()),
                joint_range_rad=np.ptp(d['joint_pos'][mask,i,:12],axis=0).tolist(),
                torque_p99_abs_Nm=np.quantile(np.abs(d['applied_torque'][mask,i]),.99,axis=0).tolist(),
                action_change_mean_square=float(np.mean(np.diff(d['raw_action'][mask,i],axis=0)**2)) if len(ix)>1 else 0.)
        for k in range(1,tb['count']+1):
            j=first((d['rear_level'][:,i]>=k)&alive)
            if j is not None:row['per_level'].append(dict(level=k,time_s=float(t[j]),path_error_m=float(path_error[j,i]),yaw_error_deg=float(np.degrees(yaw[j,i])),minimum_tire_margin_m=float(margin[:j+1,i].min())))
        pulse=(np.abs(d['command'][:,i,2])>1e-5)&alive&~d['base_policy'][:,i]
        row['valid_event_times']=[dict(wheel=int(wh),level=int(levels[j,i,wh]),time_s=float(t[j])) for j,wh in zip(*np.nonzero(events[:,i]&masks['entry_to_geometry'][:,None]))]
        row['turn']={}
        if 'physics_force' in d:
            mask=masks['entry_to_geometry'];pf=np.linalg.norm(d['physics_force'][mask,i],axis=-1);tau=np.abs(d['physics_torque'][mask,i]);limits=np.array([50.]*12+[14.]*4)
            row['physics_substeps']=dict(dt_s=dt/d['physics_force'].shape[2],force_p99_N=float(np.quantile(pf,.99)),force_max_N=float(pf.max()),
                saturated_fraction=float((tau>=.98*limits).any(-1).mean()),torque_p99_Nm=np.quantile(tau,.99,axis=(0,1)).tolist())
        for sign in (-1,1):
            mask=pulse&(d['command'][:,i,2]*sign>0)
            if mask.any():
                j=first(mask); last=np.flatnonzero(mask)[-1]
                response=first(mask&(d['root_ang_vel_b'][:,i,2]*sign>=.02))
                after=alive&(t>t[last])&(t<=t[last]+.5)&~pulse
                row['turn'][str(sign)]=dict(start_s=float(t[j]),end_s=float(t[last]),mean_command=float(d['command'][mask,i,2].mean()),
                    mean_body_wz=float(d['root_ang_vel_b'][mask,i,2].mean()),rmse_body_wz=float(np.sqrt(np.mean((d['root_ang_vel_b'][mask,i,2]-d['command'][mask,i,2])**2))),
                    response_delay_s=float(t[response]-t[j]) if response is not None else None,
                    turn_deg=float(np.degrees(yaw[last,i]-yaw[j,i])),residual_wz_05s=float(d['root_ang_vel_b'][after,i,2].mean()) if after.any() else None)
        rows.append(row)
    report=dict(event_rule_version=2,old_tread_reload_cancels_lift=True,event_recomputed_from_raw=bool(recompute_events),
        path_definition='geometry corridor center y=(ymin+ymax)/2, heading=0; independent of robot trajectory',
        command_wz='body angular velocity z',heading_rate='(sin(roll)*body_q+cos(roll)*body_r)/cos(pitch)',
        width_m=tb['ymax']-tb['ymin'],width_is_measured=False,
        slip_definition='COM velocity corrected using S10 URDF inertial offsets, then cylinder tangent velocity only on interior horizontal-tread contacts; riser contacts excluded; net-force contact-point approximation',
        event_thresholds=dict(airborne_force_norm_below_N=3,airborne_s=.04,load_force_z_above_N=10,load_s=.06,clearance_m=.008,other_supports=2,stagger_s=[.08,1.5],per_level_reward_cap=.05),rows=rows)
    (output/'direction_wheel_metrics.json').write_text(json.dumps(report,indent=2))
    np.savez_compressed(output/'direction_wheel_series.npz',time_s=t,yaw=yaw,heading_rate=heading_rate,path_error=path_error,
        initial_line_error=initial_line_error,margin=margin,levels=levels,local_wheel_bottom_height=local_height,
        tread_support=support,events=events,alternate=alternate,riser_proxy=riser,tread_slip=slip if slip is not None else np.array([]),tread_slip_valid=tread_contact)
    return report
