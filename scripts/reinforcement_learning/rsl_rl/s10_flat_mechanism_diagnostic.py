"""Paired actor/noise/exploration/delay diagnostics, never a qualification evaluator."""
import argparse
import json
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--output", required=True)
parser.add_argument("--b_checkpoint", required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import numpy as np
import torch
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab.utils.io import dump_yaml
import rl_training.tasks  # noqa: F401
from onnx_actor_warmstart import warmstart_actor_mlp
from s10_flat_acceptance import acceptance_cases, configure_evaluation, score_hold
from s10_flat_ablation import configure_ablation

cases = [c for c in acceptance_cases() if c["kind"] != "switch"]
modes = ("nominal", "observation_noise", "exploration_0.1", "exploration_0.03", "delay_2_substeps", "diagnostic_zero_wheels")
rows = [dict(model=model, mode=mode, case=c["name"], command=c["first"], repeat=rep)
        for model in ("official", "B50") for mode in modes for c in cases for rep in range(2)]
cfg = parse_env_cfg("Flat-57D-Deeprobotics-S10-v0", device="cuda:0")
configure_ablation(cfg, "B")
configure_evaluation(cfg, 10)
cfg.scene.num_envs = len(rows)
cfg.seed = 12345
cfg.scene.sky_light.spawn.texture_file = None
for actuator in cfg.scene.robot.actuators.values():
    actuator.min_delay, actuator.max_delay = 0, 2
env = gym.make("Flat-57D-Deeprobotics-S10-v0", cfg=cfg)
base = env.unwrapped
env.reset()
robot = base.scene["robot"]
device, dt, n = base.device, base.step_dt, base.num_envs
assert dt == .02 and cfg.sim.dt == .0025
path = Path(args.output)
path.parent.mkdir(parents=True, exist_ok=True)
dump_yaml(str(path.with_suffix(".env.yaml")), cfg)
wheel_ids, wheel_names = robot.find_joints(cfg.wheel_joint_names, preserve_order=True)
wheel_action = base.action_manager.get_term("joint_vel")
command = base.command_manager.get_term("base_velocity")
actor = lambda: torch.nn.Sequential(torch.nn.Linear(57,512),torch.nn.ELU(),torch.nn.Linear(512,256),
    torch.nn.ELU(),torch.nn.Linear(256,128),torch.nn.ELU(),torch.nn.Linear(128,16)).to(device).eval()
official, b50 = actor(), actor()
warmstart_actor_mlp("pretrained/s10/policy.onnx", official)
state = torch.load(args.b_checkpoint, map_location=device, weights_only=True)["actor_state_dict"]
b50.load_state_dict({k.removeprefix("mlp."):v for k,v in state.items() if k.startswith("mlp.")})
targets = torch.tensor([r["command"] for r in rows], device=device)
mode_id = torch.tensor([modes.index(r["mode"]) for r in rows], device=device)
model_id = torch.tensor([r["model"] == "B50" for r in rows], device=device)
delay = torch.where(mode_id == 4, 2, 0).int()
for actuator in robot.actuators.values():
    for buffer in (actuator.positions_delay_buffer, actuator.velocities_delay_buffer, actuator.efforts_delay_buffer):
        buffer.set_time_lag(delay)
noise_scale = torch.zeros(57, device=device)
noise_scale[:3], noise_scale[3:6], noise_scale[9:25], noise_scale[25:41] = .05, .05, .01, .075
# Pair the exact exogenous draws across both actors and intervention magnitudes.
generator = torch.Generator(device=device).manual_seed(9001)
group_size = len(cases)*2
alive = torch.ones(n, dtype=torch.bool, device=device)
failed = torch.zeros_like(alive)
reward_names = list(base.reward_manager.active_terms)
extra_names = ["original_xy", "original_yaw", "wheel_stop_cost_at_weight1", "hipx_scale1"]
reward_sum = torch.zeros(4, n, len(reward_names)+len(extra_names), device=device)
reward_count = torch.zeros(4,n,device=device)
history, obs_samples, action_samples = [], [], []
substeps = 0
wheel_error2 = torch.zeros(n,4,device=device)
wheel_peak = torch.zeros_like(wheel_error2)
wheel_saturated = torch.zeros_like(wheel_error2)
old_update = base.scene.update
def update(dt):
    global substeps
    old_update(dt)
    torque = robot.data.applied_torque[:,wheel_ids]
    wheel_error2.add_((robot.data.joint_vel[:,wheel_ids]-wheel_action.processed_actions).square())
    wheel_peak.copy_(torch.maximum(wheel_peak, torque.abs()))
    wheel_saturated.add_(torque.abs() >= .98*14)
    substeps += 1
base.scene.update = update
initial = dict(root=robot.data.root_state_w.cpu().numpy().copy(), q=robot.data.joint_pos.cpu().numpy().copy(),
    dq=robot.data.joint_vel.cpu().numpy().copy(), origins=base.scene.env_origins.cpu().numpy().copy())
np.savez_compressed(path.with_suffix(".initial.npz"), **initial)
try:
    with torch.inference_mode():
        for step in range(1001):
            t = step*dt
            target = targets if 3 <= t < 13 else torch.zeros_like(targets)
            command.vel_command_b.copy_(target)
            command.is_standing_env[:] = False
            command.is_heading_env[:] = False
            obs = base.observation_manager.compute(update_history=False)["policy"]
            assert obs.shape == (n,57)
            torch.testing.assert_close(obs[:,6:9], target, rtol=0, atol=0)
            noise = (2*torch.rand((group_size,57),generator=generator,device=device)-1).repeat(12,1)*noise_scale
            obs = obs + noise*(mode_id == 1)[:,None]
            actions = torch.empty(n,16,device=device)
            actions[~model_id] = official(obs[~model_id])
            actions[model_id] = b50(obs[model_id])
            epsilon = torch.randn((group_size,16),generator=generator,device=device).repeat(12,1)
            std = torch.where(mode_id == 2, .1, torch.where(mode_id == 3,.03,0))
            actions += epsilon*std[:,None]
            override = (mode_id == 5) & (target.abs().amax(-1) == 0)
            actions[override,12:] = 0  # DIAGNOSTIC ONLY. Never used by train/play acceptance.
            assert torch.isfinite(actions).all()
            velocity = torch.cat((robot.data.root_lin_vel_b[:,:2],robot.data.root_ang_vel_b[:,2:3]),-1)
            q = robot.data.root_quat_w
            yaw = torch.atan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1-2*(q[:,2]**2+q[:,3]**2))
            history.append(torch.cat((velocity, robot.data.root_pos_w[:,:2], yaw[:,None], alive[:,None],
                actions[:,12:], wheel_action.processed_actions, robot.data.joint_vel[:,wheel_ids]),-1).cpu().numpy())
            if step%25 == 0:
                obs_samples.append(obs.cpu().numpy()); action_samples.append(actions.cpu().numpy())
            if step == 1000: break
            _, _, terminated, truncated, _ = env.step(actions)
            torch.testing.assert_close(wheel_action.processed_actions, actions[:,12:]*5,rtol=0,atol=1e-6)
            phase = 0 if t < 3 else 1 if t < 13 else 2 if t < 15 else 3
            v = torch.cat((robot.data.root_lin_vel_b[:,:2],robot.data.root_ang_vel_b[:,2:3]),-1)
            extra = torch.stack((5*torch.exp(-(v[:,:2]-target[:,:2]).square().sum(-1)/.5),
                2*torch.exp(-(v[:,2]-target[:,2]).square()/.5),
                -(target.abs().amax(-1)==0).float()*robot.data.joint_vel[:,wheel_ids].abs().mean(-1),
                base.reward_manager._step_reward[:,reward_names.index("hipx_joint_pos_penalty")]/
                    torch.where((target.norm(dim=-1)<=.1)&(v[:,:2].norm(dim=-1)<=.5),5.,1.)),dim=-1)
            reward_sum[phase] += torch.cat((base.reward_manager._step_reward,extra),-1)*alive[:,None]
            reward_count[phase] += alive
            done = terminated|truncated
            failed |= alive & done
            alive &= ~done
finally:
    base.scene.update = old_update
trace = np.stack(history)
time = np.arange(len(trace))*dt
np.savez_compressed(path.with_suffix(".npz"), time_s=time, trace=trace,
    observations=np.stack(obs_samples),actions=np.stack(action_samples),
    columns=np.array(["vx","vy","wz","x","y","yaw","valid","action_fl","action_fr","action_hl","action_hr",
        "previous_target_fl","previous_target_fr","previous_target_hl","previous_target_hr","dq_fl","dq_fr","dq_hl","dq_hr"]))
rates=(reward_sum/reward_count[:,:,None].clamp_min(1)).cpu().numpy()
for i,row in enumerate(rows):
    row.update(failed=bool(failed[i]), hold=score_hold(time,trace[:,i,:3],trace[:,i,3:5],trace[:,i,5],trace[:,i,6].astype(bool),15,20),
        tracking_rmse=np.sqrt(np.mean((trace[250:650,i,:3]-row["command"])**2,axis=0)).tolist(),
        actual_velocity=trace[250:650,i,:3].mean(0).tolist(),
        weighted_reward_rate={phase:dict(zip(reward_names+extra_names,rates[j,i].tolist()))
            for j,phase in enumerate(("initial_0_3","motion_3_13","brake_13_15","hold_15_20"))},
        wheel_target_error_rms_rad_s=(wheel_error2[i]/substeps).sqrt().tolist(),
        wheel_peak_torque_nm=wheel_peak[i].tolist(),wheel_saturation_fraction=(wheel_saturated[i]/substeps).tolist())
path.write_text(json.dumps(dict(status="diagnostic_complete",episodes=rows,modes=modes,substeps=substeps,
    joint_names=robot.joint_names,wheel_names=wheel_names,policy_terms=base.observation_manager.active_terms["policy"],
    observation_noise_halfwidth_after_scaling=noise_scale.tolist(),physics_dt=cfg.sim.dt,control_dt=dt,
    wheel_target_check="processed target equals raw wheel action * 5 at every step",seed=12345,
    note="Paired nominal initial states at different clone origins; only named intervention differs. No PPO updates. Zero-wheel intervention is diagnostic only."),indent=2,allow_nan=False))
print("MECHANISM_DIAGNOSTIC_COMPLETE", len(rows), flush=True)
env.close()
app.close()
