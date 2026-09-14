"""Two-second causal check: official stop actor versus zero wheel targets."""
import argparse
import csv
import json
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--physics_dt", type=float, default=0.005)
parser.add_argument("--output", required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import torch
from isaaclab_tasks.utils import parse_env_cfg
import rl_training.tasks  # noqa: F401
from onnx_actor_warmstart import warmstart_actor_mlp
from s10_flat_eval import configure_evaluation

cfg = parse_env_cfg("Flat-57D-Deeprobotics-S10-v0", device="cuda:0", num_envs=2)
configure_evaluation(cfg, 10)
cfg.scene.num_envs = 2
cfg.seed = 12345
cfg.sim.dt = args.physics_dt
cfg.decimation = round(0.02 / args.physics_dt)
assert abs(cfg.decimation * cfg.sim.dt - 0.02) < 1e-9
cfg.sim.render_interval = cfg.decimation
env = gym.make("Flat-57D-Deeprobotics-S10-v0", cfg=cfg)
base = env.unwrapped
env.reset()
robot = base.scene["robot"]
wheel_ids, wheel_names = robot.find_joints(cfg.wheel_joint_names, preserve_order=True)
body_ids, body_names = robot.find_bodies(".*wheel")
wheel_action = base.action_manager.get_term("joint_vel")
actor = torch.nn.Sequential(torch.nn.Linear(57,512),torch.nn.ELU(),torch.nn.Linear(512,256),
    torch.nn.ELU(),torch.nn.Linear(256,128),torch.nn.ELU(),torch.nn.Linear(128,16)).to(base.device).eval()
warmstart_actor_mlp("pretrained/s10/policy.onnx", actor)
path = Path(args.output)
path.parent.mkdir(parents=True, exist_ok=True)
metadata = {
    "physics_dt": cfg.sim.dt, "policy_dt": base.step_dt,
    "envs": ["official_actor_stop", "same_actor_legs_zero_wheel_targets"],
    "joint_ids": wheel_ids, "joint_names": wheel_names, "body_names": body_names,
    "body_inertias": robot.root_physx_view.get_inertias()[0, body_ids].tolist(),
    "body_masses": robot.root_physx_view.get_masses()[0, body_ids].tolist(),
    "all_joint_names": robot.joint_names,
    "default_joint_pos": robot.data.default_joint_pos[0].tolist(),
    "observation_terms": base.observation_manager.active_terms["policy"],
    "observation_shapes": base.observation_manager.group_obs_term_dim["policy"],
    "action_config": str(cfg.actions),
    "phase": "velocity is after each physics integration; torque is the request used for that substep",
}
command = base.command_manager.get_term("base_velocity")
original_update = base.scene.update
substep = 0
with path.with_suffix(".csv").open("w", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(("substep", "time_s", "env", "wheel", "action", "target_rad_s", "velocity_rad_s", "computed_nm", "applied_nm"))
    def update(dt):
        global substep
        original_update(dt)
        values = torch.stack((base.action_manager.action[:, -4:], wheel_action.processed_actions,
            robot.data.joint_vel[:, wheel_ids], robot.data.computed_torque[:, wheel_ids],
            robot.data.applied_torque[:, wheel_ids]), dim=-1).cpu().tolist()
        substep += 1
        for i in range(2):
            for j, name in enumerate(wheel_names):
                writer.writerow((substep, substep * dt, i, name, *values[i][j]))
    base.scene.update = update
    with torch.inference_mode():
        for step in range(100):
            command.vel_command_b.zero_()
            command.is_standing_env[:] = False
            command.is_heading_env[:] = False
            obs = base.observation_manager.compute(update_history=False)
            actions = actor(obs["policy"]).clamp(-100, 100)
            actions[1, -4:] = 0
            _, _, terminated, truncated, _ = env.step(actions)
            if (terminated | truncated).any():
                metadata["early_termination_step"] = step
                break
    base.scene.update = original_update
metadata["substeps"] = substep
path.write_text(json.dumps(metadata, indent=2))
env.close()
app.close()
