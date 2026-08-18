# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2024-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

# local imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import cli_args

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument("--keyboard", action="store_true", default=False, help="Whether to use keyboard.")
parser.add_argument(
    "--eval_episodes",
    type=int,
    default=None,
    help="Run the fixed S10 40 cm evaluation and exit 0 only at >=90%% success.",
)
parser.add_argument(
    "--eval_s10_matrix",
    type=int,
    default=None,
    metavar="EPISODES_PER_CELL",
    help="Evaluate S10 at 15/20/25/30/40 cm and 0.15/0.30/0.45/0.60 m/s.",
)
parser.add_argument("--s10_snapshot", type=str, default=None, help="Save one real S10 success trajectory as JSON.")
parser.add_argument(
    "--s10_stairs_matrix",
    type=str,
    default=None,
    metavar="OUTPUT_JSON",
    help="Capture all 11-height x 4-count x 3-depth S10 stairs cells.",
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
if args_cli.eval_episodes is not None and args_cli.eval_episodes <= 0:
    parser.error("--eval_episodes must be positive.")
if args_cli.eval_s10_matrix is not None and args_cli.eval_s10_matrix <= 0:
    parser.error("--eval_s10_matrix must be positive.")
if args_cli.eval_episodes is not None and args_cli.eval_s10_matrix is not None:
    parser.error("--eval_episodes and --eval_s10_matrix are mutually exclusive.")
if args_cli.s10_snapshot is not None and args_cli.eval_s10_matrix is None:
    parser.error("--s10_snapshot requires --eval_s10_matrix.")
if args_cli.s10_stairs_matrix is not None and (
    args_cli.eval_episodes is not None or args_cli.eval_s10_matrix is not None
):
    parser.error("--s10_stairs_matrix cannot be combined with another evaluation mode.")
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# import after SimulationApp is created to avoid early Omniverse/pxr imports
from rl_utils import camera_follow

"""Check for minimum supported RSL-RL version."""

import importlib.metadata as metadata
import platform
from packaging import version

# check minimum supported rsl-rl version
RSL_RL_VERSION = "5.0.1"
installed_version = metadata.version("rsl-rl-lib")
if version.parse(installed_version) < version.parse(RSL_RL_VERSION):
    if platform.system() == "Windows":
        cmd = [r".\isaaclab.bat", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    else:
        cmd = ["./isaaclab.sh", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    print(
        f"Please install the correct version of RSL-RL.\nExisting version is: '{installed_version}'"
        f" and required version is: '{RSL_RL_VERSION}'.\nTo install the correct version, run:"
        f"\n\n\t{' '.join(cmd)}\n"
    )
    exit(1)

"""Rest everything follows."""

import gymnasium as gym
import math
import time
from collections import deque

import torch

import isaaclab.utils.math as math_utils

from rsl_rl.runners import OnPolicyRunner
from rsl_rl.utils import resolve_callable

from isaaclab.devices import Se2Keyboard, Se2KeyboardCfg
from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlVecEnvWrapper,
    export_policy_as_jit,
    export_policy_as_onnx,
)
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import rl_training.tasks  # noqa: F401
from rl_training.envs.amp_locomotion_env import AmpLocomotionEnv, AmpRslRlVecEnvWrapper
from rl_training.tasks.manager_based.locomotion.velocity.mdp.curriculums import s10_stairs_success, s10_step_success


def evaluate_s10_step(env, policy, num_episodes: int) -> int:
    """Evaluate deterministic S10 crossings on the fixed 40 cm task."""
    obs, _ = env.reset()
    base_env = env.unwrapped
    episode_success = torch.zeros(base_env.num_envs, dtype=torch.bool, device=base_env.device)
    success_time = torch.full((base_env.num_envs,), -1.0, device=base_env.device)
    completed = successes = falls = 0
    crossing_times = []

    while completed < num_episodes and simulation_app.is_running():
        success_now = s10_step_success(base_env, fixed_step_height=0.40)
        first_success = success_now & ~episode_success
        success_time[first_success] = base_env.episode_length_buf[first_success] * base_env.step_dt
        episode_success |= success_now
        with torch.inference_mode():
            obs, _, dones, extras = env.step(policy(obs))

        done_ids = torch.nonzero(dones, as_tuple=False).flatten()
        if done_ids.numel() == 0:
            continue
        selected = done_ids[: num_episodes - completed]
        selected_success = episode_success[selected]
        fallen = base_env.termination_manager.get_term("bad_orientation_2")[selected]
        successes += int(selected_success.sum().item())
        falls += int(fallen.sum().item())
        crossing_times.extend(success_time[selected][selected_success].tolist())
        completed += selected.numel()
        episode_success[done_ids] = False
        success_time[done_ids] = -1.0

    success_rate = successes / num_episodes
    mean_time = sum(crossing_times) / len(crossing_times) if crossing_times else float("nan")
    print(
        f"[S10 EVAL] episodes={completed} successes={successes} falls={falls} "
        f"success_rate={success_rate:.1%} mean_crossing_time_s={mean_time:.3f}",
        flush=True,
    )
    return 0 if completed == num_episodes and success_rate >= 0.90 else 1


def evaluate_s10_matrix(env, policy, episodes_per_cell: int, snapshot_path: str | None = None) -> int:
    """Evaluate one deterministic episode per environment across the S10 height-speed matrix."""
    heights = (0.15, 0.20, 0.25, 0.30, 0.40)
    speeds = (0.15, 0.30, 0.45, 0.60)
    cells = [(height, speed) for height in heights for speed in speeds]
    base_env = env.unwrapped
    expected_envs = len(cells) * episodes_per_cell
    if base_env.num_envs != expected_envs:
        raise ValueError(f"S10 matrix requires {expected_envs} envs, got {base_env.num_envs}.")

    cell_heights = torch.tensor(
        [height for height, _ in cells], device=base_env.device
    ).repeat_interleave(episodes_per_cell)
    cell_speeds = torch.tensor(
        [speed for _, speed in cells], device=base_env.device
    ).repeat_interleave(episodes_per_cell)
    terrain = base_env.scene.terrain
    terrain.terrain_levels[:] = torch.round((cell_heights - 0.15) / 0.025).long()
    terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    env.reset()

    command = base_env.command_manager.get_term("base_velocity")
    active = torch.ones(base_env.num_envs, dtype=torch.bool, device=base_env.device)
    episode_success = torch.zeros_like(active)
    geometric_success = torch.zeros_like(active)
    legacy_success = torch.zeros_like(active)
    contact_success = torch.zeros_like(active)
    success_time = torch.full((base_env.num_envs,), -1.0, device=base_env.device)
    fell = torch.zeros_like(active)
    out_of_bounds = torch.zeros_like(active)
    robot = base_env.scene["robot"]
    wheel_ids = robot.find_bodies(".*_wheel")[0]
    contact_sensor = base_env.scene["contact_forces"]
    contact_ids = contact_sensor.find_bodies(".*_wheel")[0]
    snapshot = None
    snapshot_cell_mask = (
        torch.isclose(cell_heights, torch.tensor(0.15, device=base_env.device))
        & torch.isclose(cell_speeds, torch.tensor(0.45, device=base_env.device))
    )
    snapshot_env_ids = torch.nonzero(snapshot_cell_mask, as_tuple=False).flatten()
    trajectory_samples = []
    matrix_step = 0

    while active.any() and simulation_app.is_running():
        command.vel_command_b.zero_()
        command.vel_command_b[:, 0] = cell_speeds
        command.is_standing_env[:] = False
        command.is_heading_env[:] = False
        obs = env.get_observations()

        success_now = active & s10_step_success(base_env)
        contact_now = success_now & (
            contact_sensor.data.current_contact_time[:, contact_ids] > 0.0
        ).all(dim=1)
        contact_success |= contact_now
        if snapshot is None and snapshot_path is not None:
            if matrix_step % 2 == 0:
                target_body_pos = (
                    robot.data.body_pos_w[snapshot_env_ids]
                    - base_env.scene.env_origins[snapshot_env_ids, None, :]
                )
                trajectory_samples.append(
                    (matrix_step * base_env.step_dt, target_body_pos.detach().cpu())
                )
            target = contact_now & snapshot_cell_mask
            target_ids = torch.nonzero(target, as_tuple=False).flatten()
            if target_ids.numel():
                env_id = int(target_ids[0].item())
                target_index = int(torch.nonzero(snapshot_env_ids == env_id, as_tuple=False)[0].item())
                body_pos = robot.data.body_pos_w[env_id] - base_env.scene.env_origins[env_id]
                success_time_s = float(base_env.episode_length_buf[env_id].item() * base_env.step_dt)
                if not trajectory_samples or abs(trajectory_samples[-1][0] - success_time_s) > 1e-9:
                    target_body_pos = (
                        robot.data.body_pos_w[snapshot_env_ids]
                        - base_env.scene.env_origins[snapshot_env_ids, None, :]
                    )
                    trajectory_samples.append((success_time_s, target_body_pos.detach().cpu()))
                snapshot = {
                    "height_m": 0.15,
                    "speed_mps": 0.45,
                    "time_s": success_time_s,
                    "env_id": env_id,
                    "condition": "four_wheel_geometry_upright_and_four_contacts",
                    "trajectory_fps": round(1.0 / (2.0 * base_env.step_dt)),
                    "trajectory": [
                        {
                            "time_s": round(float(time_s), 6),
                            "body_positions_xyz": {
                                name: [round(float(value), 6) for value in position]
                                for name, position in zip(
                                    robot.body_names, frame_positions[target_index].tolist()
                                )
                            },
                        }
                        for time_s, frame_positions in trajectory_samples
                    ],
                    "body_positions_xyz": {
                        name: [round(float(value), 6) for value in position]
                        for name, position in zip(robot.body_names, body_pos.tolist())
                    },
                    "wheel_contacts": {
                        name: bool(value)
                        for name, value in zip(
                            contact_sensor.body_names,
                            (contact_sensor.data.current_contact_time[env_id] > 0.0).tolist(),
                        )
                        if "wheel" in name
                    },
                }
        wheel_pos = robot.data.body_pos_w[:, wheel_ids] - base_env.scene.env_origins[:, None, :]
        geometric_success |= active & (
            (wheel_pos[:, :, 0] > 1.0) & (wheel_pos[:, :, 2] > cell_heights[:, None])
        ).all(dim=1)
        root_pos = robot.data.root_pos_w - base_env.scene.env_origins
        legacy_success |= (
            active
            & (root_pos[:, 0] > 1.0)
            & (root_pos[:, 2] > 0.5 + 0.5 * cell_heights)
            & (robot.data.projected_gravity_b[:, 2] < -0.5)
        )
        first_success = success_now & ~episode_success
        success_time[first_success] = base_env.episode_length_buf[first_success] * base_env.step_dt
        episode_success |= success_now
        with torch.inference_mode():
            _, _, dones, _ = env.step(policy(obs))
        matrix_step += 1

        finished = active & dones.bool()
        if finished.any():
            fell[finished] = base_env.termination_manager.get_term("bad_orientation_2")[finished]
            out_of_bounds[finished] = base_env.termination_manager.get_term("terrain_out_of_bounds")[finished]
            active[finished] = False

    for cell_index, (height, speed) in enumerate(cells):
        start = cell_index * episodes_per_cell
        stop = start + episodes_per_cell
        successes = int(episode_success[start:stop].sum().item())
        geometric = int(geometric_success[start:stop].sum().item())
        legacy = int(legacy_success[start:stop].sum().item())
        contact = int(contact_success[start:stop].sum().item())
        falls = int(fell[start:stop].sum().item())
        bounds = int(out_of_bounds[start:stop].sum().item())
        times = success_time[start:stop]
        times = times[times >= 0.0]
        mean_time = times.mean().item() if times.numel() else float("nan")
        print(
            f"[S10 MATRIX] height_cm={height * 100:.0f} speed={speed:.2f} "
            f"episodes={episodes_per_cell} successes={successes} success_rate={successes / episodes_per_cell:.1%} "
            f"contact_rate={contact / episodes_per_cell:.1%} raw_geometric_rate={geometric / episodes_per_cell:.1%} "
            f"legacy_rate={legacy / episodes_per_cell:.1%} "
            f"falls={falls} out_of_bounds={bounds} mean_crossing_time_s={mean_time:.3f}",
            flush=True,
        )
    if snapshot_path is not None:
        if snapshot is None:
            raise RuntimeError("No 15 cm, 0.45 m/s four-wheel-contact success was captured.")
        snapshot_dir = os.path.dirname(snapshot_path)
        if snapshot_dir:
            os.makedirs(snapshot_dir, exist_ok=True)
        with open(snapshot_path, "w", encoding="utf-8") as snapshot_file:
            json.dump(snapshot, snapshot_file, indent=2)
        print(f"[S10 SNAPSHOT] saved={snapshot_path}", flush=True)
    return 0 if not active.any() else 1


def capture_s10_stairs_matrix(env, policy, output_path: str) -> int:
    """Capture all 11 heights, four step counts, and three tread depths."""
    base_env = env.unwrapped
    matrix_size = 11 * 4 * 3
    if base_env.num_envs != matrix_size:
        raise ValueError(f"S10 stairs matrix requires {matrix_size} envs, got {base_env.num_envs}.")

    levels = torch.arange(11, device=base_env.device).repeat(12)
    types = torch.arange(12, device=base_env.device).repeat_interleave(11)
    heights = 0.08 + 0.01 * levels.float()
    depths = torch.tensor((0.25, 0.30, 0.40) * 4, device=base_env.device).repeat_interleave(11)
    step_counts = torch.tensor((6, 10, 14, 18), device=base_env.device).repeat_interleave(33)
    terrain = base_env.scene.terrain
    terrain.terrain_levels[:] = levels
    terrain.terrain_types[:] = types
    terrain.env_origins[:] = terrain.terrain_origins[levels, types]
    env.reset()
    # Refresh rigid-body and termination buffers after moving every environment
    # to its fixed matrix cell, then start all rollouts from the same clean state.
    env.step(torch.zeros((matrix_size, 16), device=base_env.device))
    env.reset()

    command = base_env.command_manager.get_term("base_velocity")
    robot = base_env.scene["robot"]
    active = torch.ones(matrix_size, dtype=torch.bool, device=base_env.device)
    succeeded = torch.zeros_like(active)
    success_time = torch.full((matrix_size,), -1.0, device=base_env.device)
    reasons = ["incomplete"] * matrix_size
    trajectories = [[] for _ in range(matrix_size)]
    matrix_step = 0

    while active.any() and simulation_app.is_running():
        command.vel_command_b.zero_()
        command.vel_command_b[:, 0] = 0.35
        command.is_standing_env[:] = False
        command.is_heading_env[:] = False
        obs = env.get_observations()

        positions = (robot.data.body_pos_w - base_env.scene.env_origins[:, None, :]).detach().cpu()
        for env_id in torch.nonzero(active, as_tuple=False).flatten().tolist():
            trajectories[env_id].append(positions[env_id].tolist())

        success_now = active & s10_stairs_success(base_env, top_x=8.0) if matrix_step else torch.zeros_like(active)
        first_success = success_now & ~succeeded
        success_time[first_success] = matrix_step * base_env.step_dt
        succeeded |= success_now

        with torch.inference_mode():
            _, _, dones, _ = env.step(policy(obs))
        matrix_step += 1

        finished = active & dones.bool()
        if finished.any():
            success_term = base_env.termination_manager.get_term("stairs_success")
            late_success = finished & success_term & ~succeeded
            success_time[late_success] = matrix_step * base_env.step_dt
            succeeded |= finished & success_term
            fell = base_env.termination_manager.get_term("bad_orientation_2")
            bounds = base_env.termination_manager.get_term("terrain_out_of_bounds")
            for env_id in torch.nonzero(finished, as_tuple=False).flatten().tolist():
                reasons[env_id] = (
                    "success"
                    if succeeded[env_id]
                    else "fall"
                    if fell[env_id]
                    else "out_of_bounds"
                    if bounds[env_id]
                    else "timeout"
                )
            active[finished] = False

    capture = {
        "command_mps": 0.35,
        "sample_dt": base_env.step_dt,
        "body_names": robot.body_names,
        "cells": [
            {
                "height_m": round(float(heights[i].item()), 3),
                "depth_m": round(float(depths[i].item()), 3),
                "step_count": int(step_counts[i].item()),
                "success": bool(succeeded[i].item()),
                "success_time_s": round(float(success_time[i].item()), 3),
                "termination": reasons[i],
                "trajectory": trajectories[i],
            }
            for i in range(matrix_size)
        ],
    }
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as output_file:
        json.dump(capture, output_file)
    print(
        f"[S10 STAIRS MATRIX] saved={output_path} successes={int(succeeded.sum().item())}/{matrix_size}",
        flush=True,
    )
    return 0 if not active.any() else 1


def _phase_traj_body(
    phase_s: torch.Tensor,
    cycle_time: float,
    gait_span: float,
    gait_psi: float,
    gait_delta: float,
    x_offset: float,
    stance_span: float,
) -> torch.Tensor:
    """MuJoCo-style local body-frame foot offsets, shape [N, 3].

    Mirrors `phase_foot_trajectory_exp` reward in rl_training rewards.py.
    `phase_s` is per-foot phase in [0, 2). Returns (q + x_offset, 0, z) in body frame.
    """
    tau = float(gait_span)
    psi = float(gait_psi)
    delta = float(gait_delta)
    stance_span = min(max(float(stance_span), 1e-6), 2.0 - 1e-6)

    S = phase_s
    q = torch.zeros_like(S)
    z = torch.zeros_like(S)

    stance_mask = S < stance_span
    if stance_mask.any():
        s_stance = S / stance_span
        q = torch.where(stance_mask, tau * (1.0 - 2.0 * s_stance), q)
        z = torch.where(stance_mask, torch.full_like(S, delta), z)

    swing_mask = ~stance_mask
    if swing_mask.any():
        t_b = torch.clamp((S - stance_span) / (2.0 - stance_span), 0.0, 1.0)
        ctrl = torch.tensor(
            [
                [-tau, 0.0],
                [-0.95 * tau, 0.80 * psi],
                [-0.55 * tau, 1.00 * psi],
                [0.55 * tau, 1.00 * psi],
                [0.95 * tau, 0.80 * psi],
                [tau, 0.0],
            ],
            device=S.device,
            dtype=S.dtype,
        )
        n = ctrl.shape[0] - 1
        out = torch.zeros(*t_b.shape, 2, device=S.device, dtype=S.dtype)
        for k in range(n + 1):
            coeff = float(math.comb(n, k))
            basis = coeff * (1.0 - t_b) ** (n - k) * t_b ** k
            out = out + basis.unsqueeze(-1) * ctrl[k]
        q = torch.where(swing_mask, out[..., 0], q)
        z = torch.where(swing_mask, out[..., 1] + delta, z)

    return torch.stack([q + float(x_offset), torch.zeros_like(q), z], dim=-1)


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Play with RSL-RL agent."""
    task_name = args_cli.task.split(":")[-1]
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    if args_cli.s10_stairs_matrix is not None:
        default_num_envs = 132
    elif args_cli.eval_s10_matrix is not None:
        default_num_envs = 20 * args_cli.eval_s10_matrix
    else:
        default_num_envs = min(args_cli.eval_episodes, 100) if args_cli.eval_episodes is not None else 50
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else default_num_envs

    runner_class_name = getattr(agent_cfg, "class_name", "OnPolicyRunner")
    is_custom_runner = runner_class_name not in ("OnPolicyRunner", "DistillationRunner")
    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    if args_cli.eval_s10_matrix is not None:
        terrain = env_cfg.scene.terrain.terrain_generator
        terrain.num_rows = 11
        terrain.num_cols = 1
        terrain.curriculum = True
        terrain.difficulty_range = (0.0, 1.0)
        env_cfg.scene.terrain.max_init_terrain_level = 0

    if args_cli.s10_stairs_matrix is not None:
        terrain = env_cfg.scene.terrain.terrain_generator
        terrain.num_rows = 11
        terrain.num_cols = 12
        terrain.curriculum = True
        terrain.difficulty_range = (0.0, 1.0)
        env_cfg.scene.terrain.max_init_terrain_level = 0
        for event_name in (
            "randomize_rigid_body_material",
            "randomize_rigid_body_mass",
            "randomize_rigid_body_mass_base",
            "randomize_rigid_body_inertia",
            "randomize_com_positions",
            "randomize_actuator_gains",
        ):
            if hasattr(env_cfg.events, event_name):
                setattr(env_cfg.events, event_name, None)
        env_cfg.events.randomize_reset_base.params = {
            "pose_range": {axis: (0.0, 0.0) for axis in ("x", "y", "z", "roll", "pitch", "yaw")},
            "velocity_range": {axis: (0.0, 0.0) for axis in ("x", "y", "z", "roll", "pitch", "yaw")},
        }

    # spawn the robot randomly in the grid (instead of their terrain levels)
    # reduce the number of terrains to save memory
    if (
        env_cfg.scene.terrain.terrain_generator is not None
        and args_cli.eval_episodes is None
        and args_cli.eval_s10_matrix is None
        and args_cli.s10_stairs_matrix is None
    ):
        env_cfg.scene.terrain.terrain_generator.num_rows = 5
        env_cfg.scene.terrain.terrain_generator.num_cols = 5
        env_cfg.scene.terrain.terrain_generator.curriculum = False
        env_cfg.scene.terrain.max_init_terrain_level = None

    # disable randomization for play
    env_cfg.observations.policy.enable_corruption = False
    # remove random pushing if present
    for attr in ("randomize_apply_external_force_torque", "push_robot"):
        if hasattr(env_cfg.events, attr):
            setattr(env_cfg.events, attr, None)
    if hasattr(env_cfg.curriculum, "command_levels"):
        env_cfg.curriculum.command_levels = None

    if args_cli.keyboard:
        env_cfg.scene.num_envs = 1
        env_cfg.terminations.time_out = None
        env_cfg.commands.base_velocity.debug_vis = False
        config = Se2KeyboardCfg(
            v_x_sensitivity=env_cfg.commands.base_velocity.ranges.lin_vel_x[1]/2,
            v_y_sensitivity=env_cfg.commands.base_velocity.ranges.lin_vel_y[1],
            omega_z_sensitivity=env_cfg.commands.base_velocity.ranges.ang_vel_z[1],
        )
        controller = Se2Keyboard(config)
        env_cfg.observations.policy.velocity_commands = ObsTerm(
            func=lambda env: torch.tensor(controller.advance(), dtype=torch.float32).unsqueeze(0).to(env.device),
        )

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during playback.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    # Use custom wrapper for AMP env to preserve obs_history in get_observations()
    if isinstance(env.unwrapped, AmpLocomotionEnv):
        env = AmpRslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    else:
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    # convert config to dict and create runner
    train_cfg = cli_args.convert_rsl_rl_cfg_dict(agent_cfg.to_dict())
    runner_class = resolve_callable(runner_class_name) if is_custom_runner else OnPolicyRunner
    ppo_runner = runner_class(env, train_cfg, log_dir=None, device=agent_cfg.device)
    ppo_runner.load(resume_path)

    # obtain the trained policy for inference
    policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)

    if args_cli.s10_stairs_matrix is not None:
        if task_name != "Stairs-57D-Deeprobotics-S10-v0":
            raise ValueError("--s10_stairs_matrix requires --task=Stairs-57D-Deeprobotics-S10-v0")
        exit_code = capture_s10_stairs_matrix(env, policy, args_cli.s10_stairs_matrix)
        env.close()
        os._exit(exit_code)

    if args_cli.eval_s10_matrix is not None:
        if task_name != "Step-Eval-Perceptive-Deeprobotics-S10-v0":
            raise ValueError("--eval_s10_matrix requires --task=Step-Eval-Perceptive-Deeprobotics-S10-v0")
        exit_code = evaluate_s10_matrix(env, policy, args_cli.eval_s10_matrix, args_cli.s10_snapshot)
        env.close()
        os._exit(exit_code)

    if args_cli.eval_episodes is not None:
        if task_name != "Step-Eval-Perceptive-Deeprobotics-S10-v0":
            raise ValueError("--eval_episodes requires --task=Step-Eval-Perceptive-Deeprobotics-S10-v0")
        exit_code = evaluate_s10_step(env, policy, args_cli.eval_episodes)
        env.close()
        # Hydra/Kit swallow SystemExit during teardown, so terminate only after
        # the flushed summary and env cleanup to preserve the threshold code.
        os._exit(exit_code)

    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")

    if version.parse(installed_version) >= version.parse("4.0.0"):
        # Use runner-native exporters for rsl-rl >= 4.0.0
        ppo_runner.export_policy_to_jit(path=export_model_dir, filename="policy.pt")
        ppo_runner.export_policy_to_onnx(path=export_model_dir, filename="policy.onnx")
        policy_nn = None
    else:
        # Fallback for rsl-rl < 4.0.0
        if version.parse(installed_version) >= version.parse("2.3.0"):
            policy_nn = ppo_runner.alg.policy
        else:
            policy_nn = ppo_runner.alg.actor_critic

        if hasattr(policy_nn, "actor_obs_normalizer"):
            normalizer = policy_nn.actor_obs_normalizer
        else:
            normalizer = None

        export_policy_as_onnx(
            policy=policy_nn,
            normalizer=normalizer,
            path=export_model_dir,
            filename="policy.onnx",
        )
        export_policy_as_jit(
            policy=policy_nn,
            normalizer=normalizer,
            path=export_model_dir,
            filename="policy.pt",
        )

    # ====== Visualization init ======
    VIS_ENABLED = True
    draw_interface = None
    foot_ids = None
    act_hist = None
    cmd_hist = None
    stand_ref_body = None

    # Pull gait reference parameters from env config (matches training reward).
    gait_params = {
        "cycle_time": 0.425,
        "phase_offsets": (0.0, 1.0, 1.0, 0.0),
        "gait_span": 0.0,
        "gait_psi": 0.05,
        "gait_delta": 0.02,
        "x_offset": 0.0,
        "stance_span": 0.0,
        "stand_ref_z_offset": 0.0,
        "command_threshold": 0.1,
    }
    has_ref_trajectory = False
    try:
        cfg_params = env_cfg.rewards.phase_foot_trajectory_exp.params
        for key in gait_params:
            if key in cfg_params:
                gait_params[key] = cfg_params[key]
        has_ref_trajectory = True
    except Exception:
        pass

    # Per-foot reference trail color [r, g, b, a].
    color_palette = [
        [1.0, 0.2, 0.2, 1.0],   # foot 0: red
        [0.2, 1.0, 0.2, 1.0],   # foot 1: green
        [0.2, 0.4, 1.0, 1.0],   # foot 2: blue
        [1.0, 0.85, 0.0, 1.0],  # foot 3: yellow
    ]

    try:
        import isaacsim.util.debug_draw._debug_draw as omni_debug_draw
        draw_interface = omni_debug_draw.acquire_debug_draw_interface()
        if draw_interface is None:
            VIS_ENABLED = False
    except Exception:
        VIS_ENABLED = False

    if VIS_ENABLED:
        robot = env.unwrapped.scene["robot"]
        # Resolve foot/wheel bodies. Prefer the env_cfg.foot_link_name regex
        # (Lite3: ".*_FOOT", M20: ".*_wheel"); otherwise fall back to a
        # name-substring heuristic so this script works on robots that don't
        # expose foot_link_name.
        foot_pattern = getattr(env_cfg, "foot_link_name", None)
        if foot_pattern:
            ids, names = robot.find_bodies(foot_pattern)
        else:
            names = sorted(
                [n for n in robot.body_names if "foot" in n.lower() or "wheel" in n.lower()]
            )
            ids = [robot.find_bodies(n)[0][0] for n in names] if names else []

        if len(ids) >= 4:
            foot_ids = list(ids[:4])
            foot_names = list(names[:4])
            act_hist = [deque(maxlen=100) for _ in range(4)]
            cmd_hist = [deque(maxlen=100) for _ in range(4)]
            print(f"[INFO] Using foot bodies: {foot_names}")
            print(f"[INFO] Gait reference params: {gait_params}")
        else:
            print(
                f"[WARN] Found {len(ids)} foot/wheel bodies (need >= 4). "
                "Disabling foot trajectory visualization."
            )
            VIS_ENABLED = False

    dt = env.unwrapped.step_dt
    # reset environment
    obs, _ = env.reset()

    timestep = 0
    # simulate environment
    while simulation_app.is_running():
        start_time = time.time()
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            actions = policy(obs)

            # env stepping
            obs, _, _, _ = env.step(actions)

        # ----- Draw foot trajectories -----
        if VIS_ENABLED and draw_interface and foot_ids and act_hist and cmd_hist:
            robot = env.unwrapped.scene["robot"]
            root_pos = robot.data.root_pos_w[0]
            root_quat = robot.data.root_quat_w[0].unsqueeze(0)
            actual_world = robot.data.body_pos_w[0, foot_ids, :]

            # Initialize body-fixed stand reference once from current posture.
            if has_ref_trajectory and stand_ref_body is None:
                rel_init = actual_world - root_pos.unsqueeze(0)
                stand_ref_body = math_utils.quat_apply_inverse(
                    root_quat.expand(len(foot_ids), -1), rel_init
                )
                stand_ref_body[:, 2] += float(gait_params["stand_ref_z_offset"])

            # Phase-driven local foot trajectory in body frame (only if reward exists).
            if has_ref_trajectory:
                elapsed_t = float(env.unwrapped.common_step_counter) * dt
                phase_offsets_t = torch.tensor(
                    list(gait_params["phase_offsets"]),
                    device=root_pos.device,
                    dtype=torch.float32,
                )
                phase_s = torch.remainder(
                    (2.0 * elapsed_t / max(float(gait_params["cycle_time"]), 1e-6)) + phase_offsets_t,
                    2.0,
                )
                cmd_local = _phase_traj_body(
                    phase_s,
                    cycle_time=gait_params["cycle_time"],
                    gait_span=gait_params["gait_span"],
                    gait_psi=gait_params["gait_psi"],
                    gait_delta=gait_params["gait_delta"],
                    x_offset=gait_params["x_offset"],
                    stance_span=gait_params["stance_span"],
                )
                ref_body = stand_ref_body + cmd_local
                ref_world = root_pos.unsqueeze(0) + math_utils.quat_apply(
                    root_quat.expand(len(foot_ids), -1), ref_body
                )

            # Gate the reference trail on commanded velocity magnitude.
            try:
                cmd_vec = env.unwrapped.command_manager.get_command("base_velocity")[0, :3]
                gate_on = torch.linalg.norm(cmd_vec).item() > float(gait_params["command_threshold"])
            except Exception:
                gate_on = True

            for i in range(4):
                act_hist[i].append(actual_world[i].detach().cpu().tolist())
            if has_ref_trajectory:
                for i in range(4):
                    cmd_hist[i].append(ref_world[i].detach().cpu().tolist())

            draw_interface.clear_lines()
            starts, ends, colors, widths = [], [], [], []

            # Actual foot trail (black)
            for i in range(4):
                pts = list(act_hist[i])
                for j in range(1, len(pts)):
                    starts.append(pts[j - 1])
                    ends.append(pts[j])
                    colors.append([0.0, 0.0, 0.0, 0.6])
                    widths.append(1.5)

            # Reference trail (per-foot color), only when commanded and trajectory exists
            if has_ref_trajectory and gate_on:
                for i in range(4):
                    pts = list(cmd_hist[i])
                    for j in range(1, len(pts)):
                        starts.append(pts[j - 1])
                        ends.append(pts[j])
                        colors.append(color_palette[i])
                        widths.append(2.8)

            if starts:
                draw_interface.draw_lines(starts, ends, colors, widths)
        if args_cli.video:
            timestep += 1
            # Exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break

        if args_cli.keyboard:
            camera_follow(env)

        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
