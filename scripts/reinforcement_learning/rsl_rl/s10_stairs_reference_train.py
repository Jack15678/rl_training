"""Run state-reference PPO or fixed-entry evaluation using the existing S10/PPO stack."""
import argparse
import copy
import json
import os
from pathlib import Path
import signal
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--reference", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--mode", choices=("smoke", "train", "eval"), required=True)
parser.add_argument("--actor_onnx", default="pretrained/s10/policy.onnx")
parser.add_argument("--checkpoint")
parser.add_argument("--diagnostic_checkpoint")
parser.add_argument("--diagnostic_switch_s",type=float)
parser.add_argument("--retention_dataset")
parser.add_argument("--retention_coef",type=float,default=1.)
parser.add_argument("--retention_batch_size",type=int,default=256)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--iterations", type=int, default=10)
parser.add_argument("--duration", type=float, default=4.)
parser.add_argument("--reference_start", type=float)
parser.add_argument("--progress_weight",type=float,default=3.)
parser.add_argument("--save_every", type=int, default=100)
parser.add_argument("--max_train_seconds", type=float, default=3000.)
parser.add_argument("--video", action="store_true")
parser.add_argument("--video_env_index",type=int,default=0)
parser.add_argument("--entry_case_offset",type=int,default=0)
parser.add_argument("--entry_warmup_s",type=float,default=0.)
parser.add_argument("--platform_extension",type=float,default=0.)
parser.add_argument("--terrain_length",type=float,default=16.)
parser.add_argument("--post_seconds",type=float,default=0.)
parser.add_argument("--takeover_delay",type=float)
parser.add_argument("--command_vx",type=float,default=.35)
parser.add_argument("--command_speeds",type=float,nargs="+")
parser.add_argument("--speed_weight",type=float,default=0.)
parser.add_argument("--speed_cost_weight",type=float,default=0.)
parser.add_argument("--train_warmup_s",type=float,default=0.)
parser.add_argument("--reference_scale",type=float,default=1.)
parser.add_argument("--reference_xy_weight",type=float,default=0.)
parser.add_argument("--reference_lateral_only",action="store_true")
parser.add_argument("--learning_rate",type=float)
parser.add_argument("--command_limited_progress",action="store_true")
parser.add_argument("--lateral_strips",type=int,default=0)
parser.add_argument("--entry_cases",type=int,nargs="+")
parser.add_argument("--entry_alignment",choices=("reference","edge_normal"),default="reference")
parser.add_argument("--command_yaw_rate",type=float,default=0.)
parser.add_argument("--yaw_pulse_start",type=float,default=1.)
parser.add_argument("--yaw_pulse_end",type=float)
parser.add_argument("--support_at_s",type=float)
parser.add_argument("--seed", type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.iterations < 1 or args.iterations > 1000:
    parser.error("New iteration count must be 1..1000; cumulative cap is enforced by the stage runner")
if args.video:
    args.enable_cameras = True
if args.entry_warmup_s < 0 or (args.entry_warmup_s and args.mode != "eval"):
    parser.error("Fixed base-gait warmup is an evaluation-only transition check")
if not 0<=args.train_warmup_s<=1 or (args.train_warmup_s and (args.mode=="eval" or args.command_speeds)):
    parser.error("Training prefix supports one fixed speed and at most 1 second")
if not 0<=args.speed_cost_weight<=10 or not 0<=args.reference_scale<=1:
    parser.error("Speed cost weight must be 0..10; reference scale 0..1")
if not 0<=args.video_env_index<args.num_envs:
    parser.error("Video environment index must be in range")
if args.platform_extension<0 or args.post_seconds<0 or (args.takeover_delay is not None and args.takeover_delay<0):
    parser.error("Extension and observation/switch durations must be nonnegative")
if args.takeover_delay is not None and (args.mode!="eval" or args.post_seconds<=args.takeover_delay):
    parser.error("Takeover is evaluation-only and must fit inside the post-ascent window")
if args.command_speeds and args.mode=="eval":
    parser.error("Evaluate one fixed command per cohort; command_speeds is for training")
if not 0<args.command_vx<=1 or (args.command_speeds and not all(0<v<=1 for v in args.command_speeds)):
    parser.error("Stair commands must be in (0,1] m/s")
if not 0<=args.lateral_strips<=8 or abs(args.command_yaw_rate)>.15:
    parser.error("Diagnostic support is bounded to 8 strips per side; yaw rate to .15 rad/s")
if args.entry_cases is not None and (args.mode!="eval" or len(args.entry_cases)!=args.num_envs or min(args.entry_cases)<0):
    parser.error("entry_cases requires one nonnegative evaluation case ID per environment")
if args.yaw_pulse_end is not None and (args.mode!="eval" or not 0<=args.yaw_pulse_start<args.yaw_pulse_end):
    parser.error("Yaw pulse must be an ordered, evaluation-only command window")
if args.support_at_s is not None and (args.mode!="eval" or args.lateral_strips==0 or not 0<=args.support_at_s<args.duration):
    parser.error("Delayed diagnostic support requires evaluation, extra strips and an in-window time")
if bool(args.diagnostic_checkpoint)!=(args.diagnostic_switch_s is not None) or (args.diagnostic_checkpoint and
        (args.mode!="eval" or not 0<args.diagnostic_switch_s<args.duration)):
    parser.error("Diagnostic actor switch requires an evaluation checkpoint and an in-window positive time")
if args.retention_dataset and (args.mode=="eval" or not args.checkpoint or args.retention_coef<=0 or args.retention_batch_size<1):
    parser.error("Retention requires checkpoint continuation, positive coefficient/batch size, and training or smoke")
app = AppLauncher(args).app

import numpy as np
import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.agents.rsl_rl_ppo_cfg import (
    DeeproboticsS10Stairs57DPPORunnerCfg,
)
from cli_args import convert_rsl_rl_cfg_dict
from onnx_actor_warmstart import warmstart_actor_mlp
from s10_flat_eval import actuator_effort_limits
from s10_stairs_reference_env import (configure, tracking_terms, wheel_state, complete, fallen, platform_exit,
    StairVelocityCommand, ascent_velocity_tracking, add_lateral_support, ascent_speed_cost, ascent_time_out)
from s10_stairs_reference import rollout_metrics, physical_wheel_over, wheel_lateral_extent, extend_top_platform, student_storage_view


from s10_policy_prefix import install_training_prefix


def draw_side_edges(base, widened):
    """Rendering-only lines on actual outer edges; amber marks the old cutoff after widening."""
    from pxr import UsdGeom, UsdPhysics
    origin=base.scene.env_origins[args.video_env_index].cpu().numpy()
    original=extend_top_platform(base.stairs_ref.boxes,base.stairs_ref.count,args.platform_extension)
    for name,boxes,color in [("ActualSide",base.stairs_collision_boxes if widened else original,(1.,.08,.05)),
                             ("FormerCutoff",original,(1.,.65,.05))]:
        if name=="FormerCutoff" and not widened: continue
        points=[]
        for level in sorted({b["name"].split("_")[1] for b in boxes}):
            row=[b for b in boxes if b["name"].split("_")[1]==level]
            for sign in (-1,1):
                b=max(row,key=lambda b:sign*b["pos"][1]);p=np.array(b["pos"]);s=np.array(b["size"])
                for end in (-1,1):
                    points.append(tuple(map(float,origin+p+np.array([end*s[0]/2,sign*s[1]/2,s[2]/2+.012]))))
        curve=UsdGeom.BasisCurves.Define(base.scene.stage,"/World/Stair"+name)
        curve.CreateTypeAttr("linear");curve.CreateCurveVertexCountsAttr([2]*(len(points)//2))
        curve.CreatePointsAttr(points);curve.CreateWidthsAttr([.014]);curve.SetWidthsInterpolation("constant")
        curve.CreateDisplayColorAttr([color])
        assert not curve.GetPrim().HasAPI(UsdPhysics.CollisionAPI)


def evaluate(env, runner, output):
    base, robot = env.unwrapped, env.unwrapped.scene["robot"]
    policy = runner.get_inference_policy(device=base.device)
    obs = env.get_observations()
    n, dt = base.num_envs, base.step_dt
    alternate=None
    if args.diagnostic_checkpoint:
        alternate=copy.deepcopy(runner.alg.actor).eval()
        alternate.load_state_dict(torch.load(args.diagnostic_checkpoint,map_location=base.device,weights_only=False)["actor_state_dict"])
    if args.entry_warmup_s or args.takeover_delay is not None:
        official = copy.deepcopy(runner.alg.actor.mlp)
        warmstart_actor_mlp(args.actor_onnx, official)
    if args.entry_warmup_s:
        for _ in range(round(args.entry_warmup_s/dt)):
            with torch.inference_mode():
                obs, _, done, _ = env.step(official(obs["policy"]))
            assert not done.any(), "Base-gait entry warmup reset unexpectedly"
        # Only restart the scoring clock. Preserve physical state, real previous action,
        # actuator targets and caches across this explicit, fixed-time policy handoff.
        base.episode_length_buf.zero_()
        obs = env.get_observations()
        torch.testing.assert_close(obs["policy"][:,41:57],base.action_manager.action)
    np.savez_compressed(output/"entry_state.npz",root_state=robot.data.root_state_w.cpu().numpy(),
        joint_pos=robot.data.joint_pos.cpu().numpy(),joint_vel=robot.data.joint_vel.cpu().numpy(),
        previous_action=base.action_manager.action.cpu().numpy())
    alive = torch.ones(n,dtype=torch.bool,device=base.device)
    success, falls = ~alive, ~alive
    passage = torch.full((n,),float("nan"),device=base.device)
    geometry_time = torch.full((n,),float("inf"),device=base.device)
    counters = torch.zeros(n,8,device=base.device)
    peak = torch.zeros(n,4,device=base.device)
    tracking = torch.zeros(n,4,device=base.device)
    valid_count = torch.zeros(n,device=base.device)
    progress = torch.zeros(n,device=base.device)
    progress_window = torch.zeros(round(2./dt),n,device=base.device)
    rear_stuck = torch.zeros_like(alive)
    records = {k:[] for k in ("time_s","root","joint_pos","wheel_pos","raw_action","tracking","alive",
        "root_velocity","gravity_z","tilt_rate","wheel_over","wheel_supported","support_steps","policy_obs",
        "root_velocity_b","root_quat","platform_exit","fall","base_policy","saturated","slip_sq_sum","contact_count",
        "wheel_physical_over","wheel_quat","wheel_force","wheel_force_history","root_ang_vel_b",
        "wheel_lateral_extent","command","joint_vel","cached_joint_pos_target","cached_joint_vel_target",
        "applied_torque","diagnostic_policy")}
    limits = actuator_effort_limits(robot)
    writer = None
    if args.video:
        import imageio.v2 as imageio
        from pxr import UsdGeom
        # Rendering-only visibility: keep the evaluation batch and its physics intact.
        for i,path in enumerate(base.scene.env_prim_paths):
            if i != args.video_env_index:
                UsdGeom.Imageable(base.scene.stage.GetPrimAtPath(path+"/Robot")).MakeInvisible()
        selected=UsdGeom.Imageable(base.scene.stage.GetPrimAtPath(
            base.scene.env_prim_paths[args.video_env_index]+"/Robot"))
        selected.MakeVisible()
        assert selected.ComputeVisibility() != UsdGeom.Tokens.invisible
        writer = imageio.get_writer(str(output/"entry_realtime.mp4"), fps=25, codec="libx264", quality=7)
        draw_side_edges(base,args.lateral_strips>0 and args.support_at_s is None)
        origin=base.scene.env_origins[args.video_env_index].cpu().numpy()
        length=base.stairs_ref.fit["length_m"];height=base.stairs_ref.count*base.stairs_ref.height
        camera_eye=origin+np.array([length/2+3.,-max(7.,length*.8),max(4.5,height+3.)])
        camera_target=origin+np.array([length/2,0.,height*.55])
        if base.stairs_ref.count>10:
            # Recorded long flight needs the entire entry-to-handoff path in the fixed view.
            camera_eye[1]=origin[1]-length*1.6
            camera_target[0]+=.5
        base.sim.set_camera_view(camera_eye,camera_target)
        (output/"video_camera.json").write_text(json.dumps({"mode":"fixed world camera for entire flight",
            "eye_relative_to_stair":(camera_eye-origin).tolist(),"target_relative_to_stair":(camera_target-origin).tolist(),
            "fps":25,"physics_changes":False},indent=2))
    for step in range(round((args.duration+args.post_seconds)/dt)):
        if args.support_at_s is not None and step==round(args.support_at_s/dt):
            state_before=robot.data.root_state_w.clone()
            previous_action=base.action_manager.action.clone()
            add_lateral_support(base)
            if writer is not None: draw_side_edges(base,True)
            torch.testing.assert_close(robot.data.root_state_w,state_before,rtol=0,atol=0)
            torch.testing.assert_close(base.action_manager.action,previous_action,rtol=0,atol=0)
            print("STAIRS_SUPPORT_ADDED",step*dt,flush=True)
        pos, force, over, supported = wheel_state(base)
        ref=base.stairs_ref
        physical_over=physical_wheel_over(pos,base.stairs_collision_boxes,ref.count,ref.height*ref.count)
        new_geometry=alive & physical_over.all(-1) & torch.isinf(geometry_time) & ~fallen(base)
        geometry_time[new_geometry]=step*dt
        if step and step%250==0:
            print("STAIRS_EVAL_PROGRESS",json.dumps({"time_s":step*dt,"geometric":int(torch.isfinite(geometry_time).sum()),
                "active":int(alive.sum()),"mean_body_vx":float(robot.data.root_lin_vel_b[alive,0].mean())}),flush=True)
        base_policy=torch.zeros(n,dtype=torch.bool,device=base.device)
        if args.takeover_delay is not None:
            base_policy=(step*dt >= geometry_time+args.takeover_delay)
        if args.yaw_pulse_end is not None:
            rate=args.command_yaw_rate if args.yaw_pulse_start<=step*dt<args.yaw_pulse_end else 0.
            base.command_manager.get_term("base_velocity").vel_command_b[:,2]=rate
        if base_policy.any():
            base.command_manager.get_term("base_velocity").vel_command_b[base_policy,2]=0.
        obs=env.get_observations()
        torch.testing.assert_close(obs["policy"][:,6:9],base.command_manager.get_command("base_velocity"))
        switched=alternate is not None and step>=round(args.diagnostic_switch_s/dt)
        if alternate is not None and step==round(args.diagnostic_switch_s/dt):
            # Change only the actor used below; no writes to physics or actuator state.
            torch.testing.assert_close(obs["policy"][:,41:57],base.action_manager.action,rtol=0,atol=0)
            print("STAIRS_DIAGNOSTIC_SWITCH",step*dt,args.diagnostic_checkpoint,flush=True)
        with torch.inference_mode():
            action = alternate(obs) if switched else policy(obs)
            if base_policy.any():
                # One explicit evaluation switch; no reset/state reconstruction or output scaling.
                action=torch.where(base_policy[:,None],official(obs["policy"]),action)
        if not torch.isfinite(obs["policy"]).all() or not torch.isfinite(action).all():
            raise FloatingPointError("Nonfinite policy observation/action")
        scores, target = tracking_terms(base)
        root = robot.data.root_pos_w-base.scene.env_origins
        velocity = robot.data.root_lin_vel_w
        tilt = torch.acos((-robot.data.projected_gravity_b[:,2]).clamp(-1,1))
        new_success = alive & ~success & complete(base)
        new_fall = alive & fallen(base)
        success |= new_success
        falls |= new_fall
        passage[new_success] = step*dt
        progress = torch.maximum(progress, torch.where(alive,root[:,0],progress))
        # Rear-wheel stall: front pair ahead on the stairs, rear pair not following,
        # and <6 cm net body progress over 2 s (oscillations do not hide a stall).
        rear_lag = pos[:,:2,2].mean(-1)-pos[:,2:,2].mean(-1) > 0.08
        previous_x=progress_window[step%len(progress_window)].clone()
        progress_window[step%len(progress_window)]=root[:,0]
        stalled = alive & rear_lag & ((root[:,0]-previous_x).abs()<0.06) & (root[:,0]>0.4)
        if step>=len(progress_window):
            rear_stuck |= stalled
        ids = base.stairs_wheel_ids
        omega = robot.data.body_ang_vel_w[:,ids]
        radius = torch.zeros_like(omega); radius[...,2] = -0.081
        contact_vel = robot.data.body_lin_vel_w[:,ids] + torch.cross(omega,radius,dim=-1)
        contact = force[...,2]>5
        slip = contact_vel[...,:2].norm(dim=-1)
        sat = (robot.data.applied_torque.abs() >= 0.98*limits)
        counters[:,0] += alive
        counters[:,1] += alive & sat.any(-1)
        counters[:,2] += alive & sat[:,base.stairs_joint_ids[12:]].any(-1)
        counters[:,3] += torch.where(alive,(slip.square()*contact).sum(-1),0)
        counters[:,4] += torch.where(alive,contact.sum(-1),0)
        counters[:,5] += alive & ((slip>0.3)&contact).any(-1)
        nonwheel = [i for i,name in enumerate(base.scene["contact_forces"].body_names) if "wheel" not in name]
        collision = base.scene["contact_forces"].data.net_forces_w[:,nonwheel].norm(dim=-1).amax(-1)>10
        counters[:,6] += alive & collision
        counters[:,7] += alive & (force.norm(dim=-1).amax(-1)>500)
        now_peak = torch.stack((tilt,robot.data.applied_torque.abs().amax(-1),
                               force.norm(dim=-1).amax(-1),velocity[:,2].abs()),-1)
        peak = torch.maximum(peak,torch.where(alive[:,None],now_peak,0.))
        mask = alive & target["valid"]
        tracking += scores*mask[:,None]
        valid_count += mask
        for key,value in {"time_s":np.array(step*dt),"root":root,"joint_pos":robot.data.joint_pos[:,base.stairs_joint_ids],
            "wheel_pos":pos,"raw_action":action,"tracking":scores,"alive":alive,
            "root_velocity":velocity,"gravity_z":robot.data.projected_gravity_b[:,2],
            "tilt_rate":robot.data.root_ang_vel_b[:,:2],"wheel_over":over,"wheel_supported":supported,
            "support_steps":base.stairs_support_steps,"policy_obs":obs["policy"],
            "root_velocity_b":robot.data.root_lin_vel_b,"root_quat":robot.data.root_quat_w,
            "platform_exit":platform_exit(base,pos),"fall":fallen(base),"base_policy":base_policy,
            "saturated":sat.any(-1),"slip_sq_sum":(slip.square()*contact).sum(-1),"contact_count":contact.sum(-1),
            "wheel_physical_over":physical_over,"wheel_quat":robot.data.body_quat_w[:,ids],
            "wheel_force":force,"wheel_force_history":base.scene["contact_forces"].data.net_forces_w_history[:,:,base.stairs_contact_ids],
            "root_ang_vel_b":robot.data.root_ang_vel_b,"wheel_lateral_extent":wheel_lateral_extent(robot.data.body_quat_w[:,ids]),
            "command":base.command_manager.get_command("base_velocity"),
            "joint_vel":robot.data.joint_vel[:,base.stairs_joint_ids],
            "cached_joint_pos_target":robot.data.joint_pos_target[:,base.stairs_joint_ids],
            "cached_joint_vel_target":robot.data.joint_vel_target[:,base.stairs_joint_ids],
            "applied_torque":robot.data.applied_torque[:,base.stairs_joint_ids],
            "diagnostic_policy":torch.full((n,),switched,dtype=torch.bool,device=base.device)&~base_policy}.items():
            records[key].append(value.detach().cpu().numpy().copy() if isinstance(value,torch.Tensor) else value)
        if writer is not None and step%2 == 0:
            writer.append_data(base.render())
        if args.post_seconds:
            alive &= ~new_fall & (step*dt < geometry_time+args.post_seconds)
            alive &= ~(torch.isinf(geometry_time) & (step*dt>=args.duration))
        else:
            alive &= ~(new_success|new_fall)
        if not alive.any():
            break
        with torch.inference_mode():
            obs,reward,done,extras = env.step(action)
        executed=action.clamp(-100,100)
        torch.testing.assert_close(obs["policy"][:,41:57],executed)
        if step==0:
            scale=action.new_tensor([0.125,0.25,0.25]*4)
            torch.testing.assert_close(base.action_manager.get_term("joint_pos").processed_actions,
                robot.data.default_joint_pos[:,base.stairs_joint_ids[:12]]+executed[:,:12]*scale)
            torch.testing.assert_close(base.action_manager.get_term("joint_vel").processed_actions,executed[:,12:]*5.)
        if not torch.isfinite(reward).all() or not torch.isfinite(robot.data.root_state_w).all():
            raise FloatingPointError("Nonfinite reward/state")
        if done.any():
            raise AssertionError("Fixed-entry evaluation must not autoreset")
    if writer is not None:
        writer.close()
    records={k:np.asarray(v) for k,v in records.items()}
    np.savez_compressed(output/"rollout.npz",**records)
    phases=rollout_metrics(records,args.command_vx,args.post_seconds or args.duration)
    phases.update(checkpoint=args.checkpoint,reference=args.reference,platform_extension=args.platform_extension,
        command_vx=args.command_vx,takeover_delay=args.takeover_delay,entry_warmup_s=args.entry_warmup_s,
        entry_alignment=args.entry_alignment,lateral_strips=args.lateral_strips,command_yaw_rate=args.command_yaw_rate,
        mixed_stair_policies=bool(args.diagnostic_checkpoint),diagnostic_checkpoint=args.diagnostic_checkpoint,
        diagnostic_switch_s=args.diagnostic_switch_s)
    (output/"phase_metrics.json").write_text(json.dumps(phases,indent=2),encoding="utf-8")
    print("STAIRS_PHASES",json.dumps({k:v for k,v in phases.items() if k!="rows"}),flush=True)
    rows=[]
    for i in range(n):
        count=max(1,float(counters[i,0]))
        rows.append({"env":i,"success":bool(success[i]),"fall":bool(falls[i]),"rear_stuck":bool(rear_stuck[i]),
            "passage_time_s":float(passage[i]) if success[i] else None,"max_root_x_m":float(progress[i]),
            "torque_saturation_fraction":float(counters[i,1]/count),"wheel_saturation_fraction":float(counters[i,2]/count),
            "contact_point_slip_rms_m_s":float(torch.sqrt(counters[i,3]/counters[i,4].clamp_min(1))),
            "slip_over_0p3_fraction":float(counters[i,5]/count),"nonwheel_contact_fraction":float(counters[i,6]/count),
            "impact_over_500N_fraction":float(counters[i,7]/count),"peak_tilt_rad":float(peak[i,0]),
            "peak_torque_nm":float(peak[i,1]),"peak_contact_N":float(peak[i,2]),
            "tracking_scores":(tracking[i]/valid_count[i].clamp_min(1)).tolist()})
    report={"mode":"normal_entry_no_mid_reset","duration_s":args.duration,"episodes":n,
        "base_gait_warmup_s":args.entry_warmup_s,"entry_case_offset":args.entry_case_offset,
        "successes":int(success.sum()),"falls":int(falls.sum()),"rear_stuck":int(rear_stuck.sum()),
        "checkpoint":args.checkpoint or args.actor_onnx,"reference":str(args.reference),
        "slip_definition":"horizontal velocity at wheel bottom, v + omega cross [0,0,-radius], Fz>5N; edge contact is approximate",
        "rows":rows}
    (output/"evaluation.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("STAIRS_EVALUATION",json.dumps({k:v for k,v in report.items() if k!="rows"}),flush=True)


def main():
    output=Path(args.output).resolve(); output.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(args.seed)
    cfg=configure(str(Path(args.reference).resolve()),args.num_envs,args.duration,args.mode=="eval",args.reference_start,
                  args.platform_extension,args.terrain_length,args.lateral_strips)
    cfg.rewards.progress.weight=args.progress_weight
    cfg.command_limited_progress=args.command_limited_progress
    cfg.reference_scale=args.reference_scale
    cfg.train_warmup_s=args.train_warmup_s
    if args.train_warmup_s:
        cfg.ascent_duration_s=args.duration
        cfg.episode_length_s=args.duration+args.train_warmup_s
        cfg.terminations.time_out.func=ascent_time_out
    cfg.reference_lateral_only=args.reference_lateral_only
    cfg.entry_case_offset=args.entry_case_offset
    cfg.entry_cases=args.entry_cases
    cfg.entry_alignment=args.entry_alignment
    if args.support_at_s is not None:
        cfg.scene.terrain.terrain_generator.sub_terrains["matched"].lateral_strips=0
    cfg.entry_x -= args.command_vx*args.entry_warmup_s
    cfg.commands.base_velocity.ranges.lin_vel_x=(args.command_vx,args.command_vx)
    cfg.commands.base_velocity.class_type=StairVelocityCommand
    cfg.commands.base_velocity.stair_speeds=args.command_speeds or [args.command_vx]
    cfg.commands.base_velocity.stair_yaw_rate=args.command_yaw_rate
    if args.speed_weight:
        from isaaclab.managers import RewardTermCfg
        cfg.rewards.velocity_tracking=RewardTermCfg(func=ascent_velocity_tracking,weight=args.speed_weight)
        # Keep wheel timing disabled; compare removal versus the original weak XY guidance.
        cfg.reference_reward_weights=[4.,2.,0.,args.reference_xy_weight]
    if args.speed_cost_weight:
        from isaaclab.managers import RewardTermCfg
        cfg.rewards.speed_cost=RewardTermCfg(func=ascent_speed_cost,weight=-args.speed_cost_weight)
    cfg.seed=args.seed
    if args.mode=="eval":
        cfg.episode_length_s=args.duration+args.entry_warmup_s+args.post_seconds+1
        cfg.terminations.complete=cfg.terminations.fallen=None
    raw=ManagerBasedRLEnv(cfg=cfg,render_mode="rgb_array" if args.video else None)
    env=RslRlVecEnvWrapper(raw,clip_actions=100.)
    agent=DeeproboticsS10Stairs57DPPORunnerCfg()
    agent.seed=args.seed; agent.save_interval=1
    agent.algorithm.learning_rate=1e-4
    if args.learning_rate is not None:
        agent.algorithm.schedule="fixed"
        agent.algorithm.learning_rate=args.learning_rate
    train_cfg=convert_rsl_rl_cfg_dict(agent.to_dict())
    train_cfg["check_for_nan"]=True
    if args.retention_dataset:
        train_cfg["algorithm"].update(class_name="behavior_retention_ppo:BehaviorRetentionPPO",
            retention_dataset=args.retention_dataset,retention_coef=args.retention_coef,
            retention_batch_size=args.retention_batch_size)
    runner=OnPolicyRunner(env,copy.deepcopy(train_cfg),log_dir=str(output) if args.mode!="eval" else None,device=raw.device)
    obs=env.get_observations()
    assert obs["policy"].shape==(args.num_envs,57) and raw.action_manager.total_action_dim==16
    assert torch.equal(obs["policy"][:,41:57],torch.zeros(args.num_envs,16,device=raw.device))
    robot=raw.scene["robot"]
    ids=raw.stairs_joint_ids
    expected_q=(robot.data.joint_pos-robot.data.default_joint_pos)[:,ids].clone()
    expected_q[:,12:]=0
    torch.testing.assert_close(obs["policy"][:,9:25],expected_q)
    torch.testing.assert_close(obs["policy"][:,25:41],robot.data.joint_vel[:,ids]*0.05)
    torch.testing.assert_close(obs["policy"][:,:3],robot.data.root_ang_vel_b*0.25)
    torch.testing.assert_close(obs["policy"][:,3:6],robot.data.projected_gravity_b)
    speeds=obs["policy"].new_tensor(args.command_speeds or [args.command_vx])
    assert torch.isclose(obs["policy"][:,6,None],speeds).any(-1).all()
    torch.testing.assert_close(obs["policy"][:,7],torch.zeros_like(obs["policy"][:,7]))
    torch.testing.assert_close(obs["policy"][:,8],torch.full_like(obs["policy"][:,8],args.command_yaw_rate))
    manifest=raw.stairs_ref.manifest()
    manifest.update(actor_dim=57,action_dim=16,observation_terms=raw.observation_manager.active_terms["policy"],
        dt=raw.step_dt,physics_dt=cfg.sim.dt,entry_x=cfg.entry_x,reference_start=cfg.reference_start,
        episode_duration_s=args.duration,mid_reference_resets=False,self_collision=True,
        entry_alignment=args.entry_alignment,lateral_strips=args.lateral_strips,
        diagnostic_support_activation_s=args.support_at_s,
        commands="body vx/vy in m/s; body angular z in rad/s; no absolute heading/position in actor",
        initial_last_action="zeros at episode entry; no measured joint feedback converted to actions")
    (output/"collision_boxes.json").write_text(json.dumps(raw.stairs_collision_boxes),encoding="utf-8")
    if args.mode=="eval":
        from pxr import Usd, UsdGeom, UsdPhysics, Gf
        collider_rows=[]
        for prim in Usd.PrimRange(raw.scene.stage.GetPrimAtPath(raw.scene.env_prim_paths[0]+"/Robot"),Usd.TraverseInstanceProxies()):
            if "wheel" in str(prim.GetPath()) and prim.HasAPI(UsdPhysics.CollisionAPI):
                row={"path":str(prim.GetPath()),"type":prim.GetTypeName(),"attributes":{}}
                cache=UsdGeom.XformCache()
                body=raw.scene.stage.GetPrimAtPath(str(prim.GetPath()).split("/collisions")[0])
                relative=cache.GetLocalToWorldTransform(prim)*cache.GetLocalToWorldTransform(body).GetInverse()
                axis=np.array(relative.TransformDir(Gf.Vec3d(0,0,1)))
                row["cylinder_axis_in_wheel_body"]=axis.tolist()
                np.testing.assert_allclose(abs(axis),[0,1,0],atol=1e-5)
                for attribute in prim.GetAttributes():
                    name=attribute.GetName()
                    if name in ("points","extent","radius","height","axis") or "collision" in name.lower() or "offset" in name.lower():
                        value=attribute.Get()
                        row["attributes"][name]=str(value)
                        if name=="points" and value is not None:
                            points=np.asarray(value)
                            row["attributes"][name]={"count":len(points),"min":points.min(0).tolist(),"max":points.max(0).tolist()}
                collider_rows.append(row)
        (output/"wheel_collider_audit.json").write_text(json.dumps(collider_rows,indent=2),encoding="utf-8")
        terrain_rows=[]
        origin=raw.scene.env_origins[0].cpu().numpy()
        for path in raw.scene.terrain.terrain_prim_paths:
            for prim in Usd.PrimRange(raw.scene.stage.GetPrimAtPath(path)):
                if prim.IsA(UsdGeom.Mesh):
                    points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
                    matrix=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim))
                    points=(np.c_[points,np.ones(len(points))]@matrix)[:,:3]-origin
                    local=points[(points[:,0]>-2.81)&(points[:,0]<20)&(abs(points[:,1])<3.9)]
                    terrain_rows.append(dict(path=str(prim.GetPath()),collision=prim.HasAPI(UsdPhysics.CollisionAPI),
                        nearby_vertex_bounds_m=[local.min(0).tolist(),local.max(0).tolist()]))
        (output/"terrain_collider_audit.json").write_text(json.dumps(terrain_rows,indent=2),encoding="utf-8")
    if args.checkpoint:
        runner.load(args.checkpoint)
        runner.alg.learning_rate=runner.alg.optimizer.param_groups[0]["lr"]
        saved=torch.load(args.checkpoint,map_location=raw.device,weights_only=False)
        restored=runner.alg.save()
        def compare(a,b):
            if isinstance(a,torch.Tensor):
                # Optimizer step scalars may legitimately live on CPU after load.
                torch.testing.assert_close(a.detach().cpu(),b.detach().cpu(),rtol=0,atol=0)
            elif isinstance(a,dict):
                assert a.keys()==b.keys()
                for k in a: compare(a[k],b[k])
            elif isinstance(a,(list,tuple)):
                assert len(a)==len(b)
                for x,y in zip(a,b): compare(x,y)
            else: assert a==b,(a,b)
        for key in restored:
            if key=="retention_state" and key not in saved:
                assert restored[key]=={"cursor":0}
            else:
                compare(saved[key],restored[key])
        manifest["restoration"]={"verified_exact_keys":[k for k in restored if k in saved],"loaded_iteration":runner.current_learning_iteration,
            "optimizer_entries":len(runner.alg.optimizer.state),"optimizer_lr":runner.alg.learning_rate,
            "new_updates_requested":args.iterations if args.mode!="eval" else 0}
        if args.retention_dataset:
            manifest["retention"]={"dataset":args.retention_dataset,"coefficient":args.retention_coef,
                "samples":len(runner.alg.retention_actions),"cursor":runner.alg.retention_cursor,
                "metadata":runner.alg.retention_metadata,"prefix_rows_excluded_by_existing_storage_filter":bool(args.train_warmup_s)}
        if args.mode!="eval":
            runner.current_learning_iteration+=1
        manifest["resume"]=str(Path(args.checkpoint).resolve())
    else:
        warmstart_actor_mlp(args.actor_onnx,runner.alg.actor.mlp)
        from onnx.reference import ReferenceEvaluator
        sample=obs["policy"][:1].detach().cpu().numpy()
        official=ReferenceEvaluator(args.actor_onnx).run(None,{"obs":sample})[0]
        with torch.inference_mode():
            warm=runner.alg.actor.mlp(obs["policy"][:1]).cpu().numpy()
        np.testing.assert_allclose(warm,official,atol=1e-5,rtol=1e-5)
        manifest["warmstart_onnx_max_abs_error"]=float(abs(warm-official).max())
        assert len(runner.alg.optimizer.state)==0 and runner.current_learning_iteration==0
        checkpoint=runner.alg.save(); checkpoint.update(iter=0,infos=None)
        torch.save(checkpoint,output/"model_0_actor_warmstart.pt")
        manifest.update(actor_source=args.actor_onnx,critic_reinitialized=True,optimizer_reinitialized=True,
            initial_iteration=0,initial_noise_std=0.2,actor_only=True)
    if args.learning_rate is not None:
        runner.alg.learning_rate=args.learning_rate
        for group in runner.alg.optimizer.param_groups: group["lr"]=args.learning_rate
        manifest["explicit_finetune_lr_override"]=args.learning_rate
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    (output/"command.json").write_text(json.dumps(vars(args),indent=2),encoding="utf-8")
    dump_yaml(str(output/"env.yaml"),cfg); dump_yaml(str(output/"agent.yaml"),train_cfg)
    print("STAIRS_INTERFACE",json.dumps(manifest),flush=True)
    if args.mode=="eval":
        evaluate(env,runner,output)
    else:
        if args.train_warmup_s:
            install_training_prefix(runner,raw,output,args.actor_onnx)
        start=time.monotonic(); stop_requested=False
        def request_stop(signum,frame):
            nonlocal stop_requested
            stop_requested=True
        signal.signal(signal.SIGTERM,request_stop)
        signal.signal(signal.SIGINT,request_stop)
        original_save=runner.save
        initial_iteration=runner.current_learning_iteration
        final_iteration=runner.current_learning_iteration+args.iterations-1
        class BudgetStop(Exception):
            pass
        def save(path,infos=None):
            iteration=runner.current_learning_iteration
            stopping=stop_requested or time.monotonic()-start>=args.max_train_seconds
            if (iteration+1)%args.save_every==0 or iteration==final_iteration or stopping:
                original_save(path,infos)
                (output/"training_status.json").write_text(json.dumps({"iteration":iteration,
                    "completed_iterations":iteration+1,"elapsed_train_s":time.monotonic()-start,
                    "completed_this_stage":iteration-initial_iteration+1,
                    "checkpoint":path,"stop_reason":"time_budget_or_signal" if stopping else "iteration_boundary"},indent=2))
            if stopping:
                raise BudgetStop()
        runner.save=save
        try:
            # Random episode lengths would misalign time-conditioned state references at entry.
            runner.learn(num_learning_iterations=args.iterations,init_at_random_ep_len=False)
        except BudgetStop:
            runner.logger.stop_logging_writer()
        if args.mode=="smoke":
            assert all(torch.isfinite(p).all() for p in runner.alg.actor.parameters())
            assert all(torch.isfinite(p).all() for p in runner.alg.critic.parameters())
            print("STAIRS_SMOKE_PASSED",flush=True)
        print("STAIRS_TRAIN_FINISHED",runner.current_learning_iteration,flush=True)
    env.close()


if __name__=="__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        import sys
        sys.stderr.flush(); sys.stdout.flush()
        # Failed startup must not spend the remaining GPU budget hanging in app.close().
        os._exit(1)
    finally:
        app.close()
