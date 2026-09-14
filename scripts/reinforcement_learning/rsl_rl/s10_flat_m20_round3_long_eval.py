"""Supplemental continuous 30-second hold and restart, using the existing play loader."""
import runpy,sys,json
from pathlib import Path
import numpy as np
import s10_flat_acceptance as acceptance
from s10_flat_eval import actuator_effort_limits
cases=[dict(name='stop',first=[0.,0.,0.],second=None,kind='static')]
for axis,name in enumerate(('vx','vy','yaw')):
 for sign in (-1,1):
  cmd=[0.,0.,0.];cmd[axis]=sign*.5
  cases.append(dict(name=f'{name}_{sign*.5:+g}',first=cmd,second=None,kind='diagnostic'))
acceptance.acceptance_cases=lambda:cases
original_config=acceptance.configure_evaluation
def configure(cfg,repeats):
 original_config(cfg,repeats);cfg.episode_length_s=60.;cfg.scene.env_spacing=64.
acceptance.configure_evaluation=configure

def evaluate(env,policy,output_path,repeats=10,**unused):
 import torch
 from isaaclab.utils.io import dump_yaml
 base=env.unwrapped;path=Path(output_path);path.parent.mkdir(parents=True,exist_ok=True)
 dump_yaml(str(path.with_suffix('.env.yaml')),base.cfg)
 torch.manual_seed(base.cfg.seed);env.reset()
 robot=base.scene['robot'];contact=base.scene['contact_forces'];term=base.command_manager.get_term('base_velocity')
 limits=actuator_effort_limits(robot);non_wheels=[j for j,n in enumerate(contact.body_names) if 'wheel' not in n]
 target=torch.tensor([c['first'] for c in cases for _ in range(repeats)],device=base.device)
 np.savez_compressed(path.with_suffix('.initial.npz'),root=robot.data.root_state_w.cpu(),q=robot.data.joint_pos.cpu(),dq=robot.data.joint_vel.cpu())
 alive=torch.ones(base.num_envs,dtype=torch.bool,device=base.device);failed=torch.zeros_like(alive);fallen=torch.zeros_like(alive);collision=torch.zeros_like(alive)
 history=[];physical=[];weighted=[];commands=[];obs_samples=[];actions=[];old_reset=base._reset_idx
 def safety():
  tilt=torch.acos((-robot.data.projected_gravity_b[:,2]).clamp(-1,1))
  force=contact.data.net_forces_w_history[:,:,non_wheels].norm(dim=-1).amax(dim=(1,2))
  fallen.logical_or_(alive&(tilt>np.pi/3));collision.logical_or_(alive&(force>1.))
  return tilt,force
 def capture(ids):
  safety();failed[ids]|=alive[ids];alive[ids]=False;return old_reset(ids)
 base._reset_idx=capture
 try:
  with torch.inference_mode():
   for step in range(round(55/base.step_dt)+1):
    t=step*base.step_dt;cmd=target if 3<=t<13 or 45<=t<55 else torch.zeros_like(target)
    term.vel_command_b.copy_(cmd);term.is_standing_env[:]=False;term.is_heading_env[:]=False
    obs=base.observation_manager.compute(update_history=False);torch.testing.assert_close(obs['policy'][:,6:9],cmd,rtol=0,atol=0)
    action=policy(obs);vel=torch.cat((robot.data.root_lin_vel_b[:,:2],robot.data.root_ang_vel_b[:,2:3]),-1)
    q=robot.data.root_quat_w;yaw=torch.atan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1-2*(q[:,2]**2+q[:,3]**2))
    tilt,force=safety();assert all(torch.isfinite(v).all() for v in (action,obs['policy'],vel,force))
    history.append(torch.cat((vel,robot.data.root_pos_w[:,:2],yaw[:,None],alive[:,None],tilt[:,None],force[:,None]),-1).cpu().numpy())
    if step%25==0:
     obs_samples.append(obs['policy'].cpu().numpy());actions.append(action.cpu().numpy())
    physical.append(torch.stack((robot.data.joint_pos,robot.data.joint_vel,robot.data.joint_pos_target,
     robot.data.joint_vel_target,robot.data.computed_torque,robot.data.applied_torque),dim=1).cpu().numpy())
    commands.append(cmd.cpu().numpy())
    if step==round(55/base.step_dt):break
    _,_,done,_=env.step(action);weighted.append(base.reward_manager._step_reward.cpu().numpy().copy())
    failed|=alive&done.bool();alive&=~done.bool()
 finally:base._reset_idx=old_reset
 trace=np.stack(history);time=np.arange(len(trace))*base.step_dt;rows=[];physical=np.stack(physical)
 for i in range(base.num_envs):
  case=cases[i//repeats];valid=trace[:,i,6].astype(bool);safe=not bool(failed[i] or fallen[i] or collision[i])
  holds={}
  for label,start,end in [('first5',15.,20.),('long30',15.,45.)]:
   h=acceptance.score_hold(time,trace[:,i,:3],trace[:,i,3:5],trace[:,i,5],valid,start,end)
   h['passed']=bool(h['passed'] and safe);mask=(time>=start)&(time<=end)
   h['cumulative_path_length_m']=float(np.linalg.norm(np.diff(trace[mask,i,3:5],axis=0),axis=1).sum()) if valid[mask].all() else None
   holds[label]=h
  tracking={}
  for label,start,end in [('before_stop',5.,13.),('restart',47.,55.)]:
   mask=(time>=start)&(time<end);v=trace[mask,i,:3];command=np.asarray(case['first']);complete=bool(valid[mask].all())
   tracking[label]=dict(complete=complete,actual_velocity=v.mean(0).tolist() if complete else None,
    rmse=np.sqrt(((v-command)**2).mean(0)).tolist() if complete else None,
    direction_correct=[float((v[:,j]*command[j]>0).mean()) if complete and command[j] else None for j in range(3)])
  rows.append(dict(case=case['name'],repeat=i%repeats,hold=holds,tracking=tracking,failed=bool(failed[i]),fallen=bool(fallen[i]),collision=bool(collision[i]),
   torque_saturation_fraction_by_joint=(np.abs(physical[valid,i,5])>=.99*limits[i].cpu().numpy()).mean(0).tolist()))
 np.savez_compressed(path.with_suffix('.npz'),time_s=time,trace=trace,command=np.stack(commands),physical=physical,
  weighted_reward_rate=np.stack(weighted),observations=np.concatenate(obs_samples),actions=np.concatenate(actions))
 report=dict(status='diagnostic_complete',ppo_updates=0,seed=base.cfg.seed,repeats=repeats,episodes=rows,
  protocol='settle0-3; move3-13; zero13-45, fixed hold15-45; restart45-55; continuous episode, no intentional reset between phases',
  reward_names=list(base.reward_manager.active_terms),joint_names=robot.joint_names,
  physical_columns=['joint_pos','joint_vel','position_target','velocity_target','computed_torque','applied_torque'],
  trace_columns=['vx','vy','wz','x','y','yaw','valid','tilt','non_wheel_force'],
  limitations=['Supplemental diagnostics, not a replacement for frozen 30x10 acceptance.','Safety resets invalidate the remaining trajectory; no resetting action or velocity for stopping.'])
 path.write_text(json.dumps(report,indent=2,allow_nan=False));print('ROUND3_LONG_DIAGNOSTIC_COMPLETE',flush=True);return 0
acceptance.evaluate=evaluate
runpy.run_path(str(Path(__file__).with_name('play.py')),run_name='__main__')
