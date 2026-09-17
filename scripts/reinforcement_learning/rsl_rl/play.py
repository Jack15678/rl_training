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
parser.add_argument(
    "--s10_collision_eval",
    type=str,
    default=None,
    metavar="OUTPUT_JSON",
    help="Evaluate the six held-out S10 collision-ablation profiles.",
)
parser.add_argument(
    "--s10_general_eval",
    type=str,
    default=None,
    metavar="OUTPUT_JSON",
    help="Evaluate the 20-column General-Perceptive held-out matrix.",
)
parser.add_argument(
    "--s10_domain_randomization_stage",
    type=int,
    choices=(0, 1, 2),
    default=0,
    help="Domain-randomization stage used by --s10_general_eval.",
)
parser.add_argument("--s10_flat_eval", type=str, default=None, metavar="OUTPUT_JSON")
parser.add_argument("--s10_retention_dataset", type=str, default=None, metavar="OUTPUT_PT")
parser.add_argument("--flat_repeats", type=int, default=10)
parser.add_argument("--flat_acceptance", action="store_true", help="Frozen 5 s hold and per-axis September 11 acceptance.")
parser.add_argument("--flat_perturbed", action="store_true", help="Separate flat test with changed initial root/joint states.")
parser.add_argument("--flat_video_env", type=int, default=20, help="Flat matrix environment to follow in failure video.")
parser.add_argument("--actor_onnx", type=str, default=None, help="Evaluate the official deterministic actor.")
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
    args_cli.eval_episodes is not None or args_cli.eval_s10_matrix is not None or args_cli.s10_collision_eval is not None
):
    parser.error("--s10_stairs_matrix cannot be combined with another evaluation mode.")
if args_cli.s10_collision_eval is not None and (
    args_cli.eval_episodes is not None or args_cli.eval_s10_matrix is not None
):
    parser.error("--s10_collision_eval cannot be combined with another evaluation mode.")
if args_cli.s10_general_eval is not None and any(
    value is not None
    for value in (
        args_cli.eval_episodes,
        args_cli.eval_s10_matrix,
        args_cli.s10_stairs_matrix,
        args_cli.s10_collision_eval,
    )
):
    parser.error("--s10_general_eval cannot be combined with another evaluation mode.")
if args_cli.s10_flat_eval:
    if args_cli.flat_repeats < 10 or args_cli.keyboard or any(value is not None for value in (
        args_cli.eval_episodes, args_cli.eval_s10_matrix, args_cli.s10_stairs_matrix,
        args_cli.s10_collision_eval, args_cli.s10_general_eval,
    )):
        parser.error("Flat evaluation needs >=10 repeats and no other evaluation or keyboard mode.")
if args_cli.actor_onnx and (not args_cli.s10_flat_eval or args_cli.checkpoint):
    parser.error("--actor_onnx requires --s10_flat_eval and cannot be combined with --checkpoint.")
if args_cli.flat_perturbed and not (args_cli.s10_flat_eval and args_cli.flat_acceptance):
    parser.error("--flat_perturbed requires --s10_flat_eval and --flat_acceptance.")
if args_cli.s10_retention_dataset and not args_cli.actor_onnx:
    parser.error("--s10_retention_dataset requires the official --actor_onnx reference.")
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
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.collision_profiles import (
    held_out_profiles,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.collision_reflex_env_cfg import (
    S10_HELD_OUT_TERRAINS_CFG,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.general_env_cfg import (
    S10_AUDIT_CURB_HEIGHT,
    S10_AUDIT_CURB_PLATFORM_WIDTH,
    S10_AUDIT_OBSTACLE_BACK_X,
    S10_AUDIT_OBSTACLE_FRONT_X,
    S10_GENERAL_PERCEPTIVE_TERRAIN_CATEGORIES,
    S10_GENERAL_PERCEPTIVE_TERRAINS_CFG,
    configure_s10_domain_randomization,
)


def _policy_observation_term_slice(base_env, policy_obs, term_name: str, expected_dim: int | None = None) -> slice:
    """Resolve one concatenated policy observation term from the live manager contract."""
    manager = base_env.observation_manager
    term_names = list(manager.active_terms.get("policy", ()))
    term_shapes = list(manager.group_obs_term_dim.get("policy", ()))
    terms = ", ".join(f"{name}:{tuple(shape)}" for name, shape in zip(term_names, term_shapes))
    if not manager.group_obs_concatenate.get("policy", False):
        raise RuntimeError(f"Policy observations are not concatenated; actual terms=[{terms}]")
    if len(term_names) != len(term_shapes) or any(len(shape) != 1 for shape in term_shapes):
        raise RuntimeError(f"Policy term dimensions cannot form a flat slice; actual terms=[{terms}]")
    term_dims = [int(shape[0]) for shape in term_shapes]
    actual_width = int(policy_obs.shape[-1])
    if sum(term_dims) != actual_width:
        raise RuntimeError(
            f"Policy term dimensions sum to {sum(term_dims)}, but observation width is {actual_width}; "
            f"actual terms=[{terms}]"
        )
    if term_name not in term_names:
        raise RuntimeError(f"Policy observation term '{term_name}' was not found; actual terms=[{terms}]")
    index = term_names.index(term_name)
    start = sum(term_dims[:index])
    term_dim = term_dims[index]
    if expected_dim is not None and term_dim != expected_dim:
        raise RuntimeError(
            f"Policy observation term '{term_name}' is {term_dim}D, expected {expected_dim}D; "
            f"actual terms=[{terms}]"
        )
    return slice(start, start + term_dim)


def _configure_s10_evaluation(env_cfg, domain_randomization_stage: int = 0) -> None:
    """Use one deterministic initial state for every General-Perceptive evaluator."""
    configure_s10_domain_randomization(env_cfg, domain_randomization_stage)
    env_cfg.episode_length_s = 20.0
    env_cfg.events.randomize_push_robot = None
    env_cfg.events.randomize_reset_joints.params = {
        "position_range": (1.0, 1.0),
        "velocity_range": (0.0, 0.0),
    }
    env_cfg.events.randomize_reset_base.params = {
        "pose_range": {axis: (0.0, 0.0) for axis in ("x", "y", "z", "roll", "pitch", "yaw")},
        "velocity_range": {axis: (0.0, 0.0) for axis in ("x", "y", "z", "roll", "pitch", "yaw")},
    }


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
    success_params = base_env.cfg.terminations.stairs_success.params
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

        success_now = (
            active & s10_stairs_success(base_env, **success_params) if matrix_step else torch.zeros_like(active)
        )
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
            edge_failure = (
                base_env.termination_manager.get_term("stairs_edge_failure")
                if "stairs_edge_failure" in base_env.termination_manager.active_terms
                else torch.zeros_like(active)
            )
            for env_id in torch.nonzero(finished, as_tuple=False).flatten().tolist():
                reasons[env_id] = (
                    "success"
                    if succeeded[env_id]
                    else "edge_failure"
                    if edge_failure[env_id]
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


def evaluate_s10_collision(env, policy, output_path: str) -> int:
    """Evaluate one deterministic rollout on each held-out stair profile."""
    base_env = env.unwrapped
    profile_names = [profile.name for profile in held_out_profiles()]
    count = len(profile_names)
    if base_env.num_envs != count:
        raise ValueError(f"S10 collision evaluation requires {count} envs, got {base_env.num_envs}.")

    terrain = base_env.scene.terrain
    levels = torch.zeros(count, dtype=torch.long, device=base_env.device)
    types = torch.arange(count, device=base_env.device)
    terrain.terrain_levels[:] = levels
    terrain.terrain_types[:] = types
    terrain.env_origins[:] = terrain.terrain_origins[levels, types]
    env.reset()
    env.step(torch.zeros((count, 16), device=base_env.device))
    env.reset()

    command = base_env.command_manager.get_term("base_velocity")
    robot = base_env.scene["robot"]
    contact = base_env.scene["contact_forces"]
    non_wheel_ids = [index for index, name in enumerate(contact.body_names) if "wheel" not in name]
    active = torch.ones(count, dtype=torch.bool, device=base_env.device)
    succeeded = torch.zeros_like(active)
    success_time = torch.full((count,), -1.0, device=base_env.device)
    reasons = ["incomplete"] * count
    sample_count = torch.zeros(count, device=base_env.device)
    stall_count = torch.zeros_like(sample_count)
    non_wheel_collision_count = torch.zeros_like(sample_count)
    nonfinite_count = torch.zeros_like(sample_count)
    metric_names = (
        "lateral_error_m",
        "yaw_error_rad",
        "roll_rad",
        "pitch_rad",
        "base_vertical_velocity_mps",
        "roll_angular_velocity_rps",
        "pitch_angular_velocity_rps",
        "contact_force_n",
        "action_rate_per_s",
        "action_smoothness_per_s2",
        "joint_acceleration_rps2",
        "command_vx_mps",
        "command_vy_mps",
        "command_wz_rps",
    )
    sum_sq = {name: torch.zeros(count, device=base_env.device) for name in metric_names}
    peak = {name: torch.zeros(count, device=base_env.device) for name in metric_names}
    previous_action = torch.zeros((count, 16), device=base_env.device)
    previous_rate = torch.zeros_like(previous_action)
    trace = []
    step = 0

    def accumulate(name: str, value: torch.Tensor) -> None:
        value = value.abs()
        sum_sq[name][active] += value[active].square()
        peak[name][active] = torch.maximum(peak[name][active], value[active])

    while active.any() and simulation_app.is_running():
        if hasattr(command.cfg, "centerline_k_y"):
            command._update_command()
        command.vel_command_b[:, 0] = 0.35
        command.is_standing_env[:] = False
        command.is_heading_env[:] = False
        obs = env.get_observations()
        with torch.inference_mode():
            action = policy(obs)
        policy_obs = obs["policy"] if hasattr(obs, "keys") else obs

        local_pos = robot.data.root_pos_w - base_env.scene.env_origins
        quat = robot.data.root_quat_w
        roll, pitch, yaw = math_utils.euler_xyz_from_quat(quat)
        yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
        forces = torch.linalg.vector_norm(contact.data.net_forces_w, dim=-1)
        max_force = forces.amax(dim=1)
        non_wheel_force = forces[:, non_wheel_ids].amax(dim=1)
        action_rate = (action - previous_action) / base_env.step_dt
        action_smooth = (action_rate - previous_rate) / base_env.step_dt
        values = {
            "lateral_error_m": local_pos[:, 1],
            "yaw_error_rad": yaw,
            "roll_rad": roll,
            "pitch_rad": pitch,
            "base_vertical_velocity_mps": robot.data.root_lin_vel_w[:, 2],
            "roll_angular_velocity_rps": robot.data.root_ang_vel_b[:, 0],
            "pitch_angular_velocity_rps": robot.data.root_ang_vel_b[:, 1],
            "contact_force_n": max_force,
            "action_rate_per_s": torch.sqrt(torch.mean(action_rate.square(), dim=1)),
            "action_smoothness_per_s2": torch.sqrt(torch.mean(action_smooth.square(), dim=1)),
            "joint_acceleration_rps2": torch.sqrt(torch.mean(robot.data.joint_acc.square(), dim=1)),
            "command_vx_mps": command.vel_command_b[:, 0],
            "command_vy_mps": command.vel_command_b[:, 1],
            "command_wz_rps": command.vel_command_b[:, 2],
        }
        for name, value in values.items():
            accumulate(name, value)
        sample_count[active] += 1
        stall_count[active] += (
            (local_pos[:, 0] > 0.8) & (local_pos[:, 0] < 8.0) & (robot.data.root_lin_vel_w[:, 0] < 0.05)
        )[active]
        non_wheel_collision_count[active] += (non_wheel_force > 1.0)[active]
        finite_inputs = torch.cat(
            (policy_obs, action, robot.data.root_state_w, robot.data.joint_pos, robot.data.joint_vel), dim=1
        )
        nonfinite_count[active] += (~torch.isfinite(finite_inputs)).sum(dim=1)[active]
        if step % 5 == 0:
            for env_id in torch.nonzero(active, as_tuple=False).flatten().tolist():
                trace.append(
                    {
                        "time_s": round(step * base_env.step_dt, 3),
                        "profile": profile_names[env_id],
                        "max_contact_force_n": round(float(max_force[env_id].item()), 3),
                        "non_wheel_contact_force_n": round(float(non_wheel_force[env_id].item()), 3),
                    }
                )

        success_now = active & s10_stairs_success(base_env, **base_env.cfg.terminations.stairs_success.params)
        first_success = success_now & ~succeeded
        success_time[first_success] = step * base_env.step_dt
        succeeded |= success_now
        previous_action.copy_(action)
        previous_rate.copy_(action_rate)
        with torch.inference_mode():
            _, _, dones, _ = env.step(action)
        step += 1

        finished = active & dones.bool()
        if finished.any():
            success_term = base_env.termination_manager.get_term("stairs_success")
            late_success = finished & success_term & ~succeeded
            success_time[late_success] = step * base_env.step_dt
            succeeded |= finished & success_term
            fall = base_env.termination_manager.get_term("bad_orientation_2")
            bounds = base_env.termination_manager.get_term("terrain_out_of_bounds")
            illegal = base_env.termination_manager.get_term("illegal_contact")
            for env_id in torch.nonzero(finished, as_tuple=False).flatten().tolist():
                reasons[env_id] = (
                    "success"
                    if succeeded[env_id]
                    else "illegal_contact"
                    if illegal[env_id]
                    else "fall"
                    if fall[env_id]
                    else "out_of_bounds"
                    if bounds[env_id]
                    else "timeout"
                )
            active[finished] = False

    profile_results = []
    for index, name in enumerate(profile_names):
        samples = max(float(sample_count[index].item()), 1.0)
        metrics = {
            metric: {
                "rms": (float(sum_sq[metric][index].item()) / samples) ** 0.5,
                "peak": float(peak[metric][index].item()),
            }
            for metric in metric_names
        }
        metrics["stall"] = {"time_s": float(stall_count[index].item() * base_env.step_dt), "ratio": float(stall_count[index].item() / samples)}
        metrics["non_wheel_collision"] = {"steps": int(non_wheel_collision_count[index].item()), "ratio": float(non_wheel_collision_count[index].item() / samples)}
        profile_results.append(
            {
                "profile": name,
                "success": bool(succeeded[index].item()),
                "success_time_s": float(success_time[index].item()),
                "termination": reasons[index],
                "nan_inf_count": int(nonfinite_count[index].item()),
                "metrics": metrics,
            }
        )

    total_samples = max(float(sample_count.sum().item()), 1.0)
    summary = {
        "total_success_rate": float(succeeded.float().mean().item()),
        "last_riser_27cm_success_rate": float(succeeded[1].item()),
        "regular_7cm_success_rate": float(succeeded[0].item()),
        "mean_success_time_s": float(success_time[success_time >= 0].mean().item()) if succeeded.any() else None,
        "stall_ratio": float(stall_count.sum().item() / total_samples),
        "nan_inf_count": int(nonfinite_count.sum().item()),
        "metrics": {
            metric: {
                "rms": (float(sum_sq[metric].sum().item()) / total_samples) ** 0.5,
                "peak": float(peak[metric].max().item()),
            }
            for metric in metric_names
        },
    }
    payload = {"profiles": profile_results, "summary": summary, "contact_trace": trace}
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, indent=2)
    print(f"[S10 COLLISION EVAL] saved={output_path} successes={int(succeeded.sum().item())}/{count}", flush=True)
    return 0 if not active.any() else 1


def evaluate_s10_general(env, policy, output_path: str) -> int:
    """Evaluate one deterministic held-out episode for each mixed-terrain column."""
    base_env = env.unwrapped
    count = sum(S10_GENERAL_PERCEPTIVE_TERRAIN_CATEGORIES.values())
    if base_env.num_envs != count:
        raise ValueError(f"S10 general evaluation requires {count} envs, got {base_env.num_envs}.")

    profile_names = [
        f"{name}_{index}"
        for name, columns in S10_GENERAL_PERCEPTIVE_TERRAIN_CATEGORIES.items()
        for index in range(columns)
    ]
    levels = torch.tensor(
        [0, 3, 6, 9, 2, 4, 7, 9, 0, 5, 9, 0, 5, 9, 0, 5, 9, 5, 9, 9],
        dtype=torch.long,
        device=base_env.device,
    )
    terrain = base_env.scene.terrain
    terrain.terrain_levels[:] = levels
    terrain.terrain_types[:] = torch.arange(count, device=base_env.device)
    terrain.env_origins[:] = terrain.terrain_origins[levels, terrain.terrain_types]
    env.reset()

    command = base_env.command_manager.get_term("base_velocity")
    commands = torch.zeros((count, 3), device=base_env.device)
    commands[:, 0] = 0.35
    commands[0, 0] = 0.30
    commands[1, 0] = 0.60
    commands[2] = torch.tensor((0.0, 0.0, 0.5), device=base_env.device)
    commands[3] = torch.tensor((0.0, 0.0, -0.5), device=base_env.device)
    turning = torch.zeros(count, dtype=torch.bool, device=base_env.device)
    turning[2:4] = True
    corruption = ["clean"] * count
    corruption[5:8] = ["height_noise", "height_dropout", "height_delay_200ms"]
    corruption[18] = "height_delay_200ms"
    corruption[19] = "height_dropout"
    curb_start = sum(tuple(S10_GENERAL_PERCEPTIVE_TERRAIN_CATEGORIES.values())[:4])
    curb_stop = curb_start + S10_GENERAL_PERCEPTIVE_TERRAIN_CATEGORIES["single_curbs"]
    success_target_x = torch.full((count,), 3.0, device=base_env.device)
    success_target_x[curb_start:curb_stop] = S10_AUDIT_OBSTACLE_BACK_X

    robot = base_env.scene["robot"]
    wheel_ids, wheel_names = robot.find_bodies(".*_wheel")
    contact = base_env.scene["contact_forces"]
    non_wheel_ids = [index for index, name in enumerate(contact.body_names) if "wheel" not in name]
    active = torch.ones(count, dtype=torch.bool, device=base_env.device)
    succeeded = torch.zeros_like(active)
    fell = torch.zeros_like(active)
    timed_out = torch.zeros_like(active)
    illegal = torch.zeros_like(active)
    nonfinite = torch.zeros(count, dtype=torch.long, device=base_env.device)
    sample_count = torch.zeros(count, device=base_env.device)
    velocity_error_sq = torch.zeros(count, device=base_env.device)
    non_wheel_contact_steps = torch.zeros(count, device=base_env.device)
    max_tilt = torch.zeros(count, device=base_env.device)
    completion_time = torch.full((count,), -1.0, device=base_env.device)
    reasons = ["incomplete"] * count
    spawn_local_x = robot.data.root_pos_w[:, 0] - base_env.scene.env_origins[:, 0]
    initial_forward_height_max = torch.full((count,), float("nan"), device=base_env.device)
    final_base_local_x = spawn_local_x.clone()
    final_wheel_local = (
        robot.data.body_pos_w[:, wheel_ids] - base_env.scene.env_origins[:, None, :]
    ).clone()
    height_history = []
    contract_obs = env.get_observations()
    contract_policy_obs = contract_obs["policy"] if hasattr(contract_obs, "keys") else contract_obs
    height_slice = _policy_observation_term_slice(base_env, contract_policy_obs, "height_scan", 117)
    forward_height_slice = slice(height_slice.start + 7 * 9, height_slice.stop)
    sparse_height_slice = slice(height_slice.start, height_slice.stop, 4)
    step = 0

    while active.any() and simulation_app.is_running():
        command.vel_command_b.copy_(commands)
        command.is_standing_env[:] = False
        command.is_heading_env[:] = False
        obs = env.get_observations()
        policy_obs = obs["policy"] if hasattr(obs, "keys") else obs
        policy_obs = policy_obs.clone()
        if step == 0:
            initial_forward_height_max.copy_(policy_obs[:, forward_height_slice].amax(dim=1))
        height_history.append(policy_obs[:, height_slice].clone())
        if len(height_history) > 11:
            height_history.pop(0)
        policy_obs[5, height_slice] += torch.empty(117, device=base_env.device).uniform_(-0.03, 0.03)
        policy_obs[6, sparse_height_slice] = 0.0
        policy_obs[19, sparse_height_slice] = 0.0
        if len(height_history) == 11:
            policy_obs[7, height_slice] = height_history[0][7]
            policy_obs[18, height_slice] = height_history[0][18]
        policy_input = {**obs, "policy": policy_obs} if hasattr(obs, "keys") else policy_obs

        with torch.inference_mode():
            action = policy(policy_input)
        velocity_error = torch.linalg.vector_norm(
            torch.stack(
                (
                    robot.data.root_lin_vel_b[:, 0] - commands[:, 0],
                    robot.data.root_lin_vel_b[:, 1] - commands[:, 1],
                    robot.data.root_ang_vel_b[:, 2] - commands[:, 2],
                ),
                dim=1,
            ),
            dim=1,
        )
        roll, pitch, _ = math_utils.euler_xyz_from_quat(robot.data.root_quat_w)
        tilt = torch.maximum(roll.abs(), pitch.abs())
        forces = torch.linalg.vector_norm(contact.data.net_forces_w[:, non_wheel_ids], dim=-1).amax(dim=1)
        local_x = robot.data.root_pos_w[:, 0] - base_env.scene.env_origins[:, 0]
        wheel_local = robot.data.body_pos_w[:, wheel_ids] - base_env.scene.env_origins[:, None, :]
        final_base_local_x[active] = local_x[active]
        final_wheel_local[active] = wheel_local[active]
        reached = active & ~turning & s10_stairs_success(base_env, top_x=success_target_x)
        succeeded |= reached
        completion_time[reached] = step * base_env.step_dt
        for env_id in torch.nonzero(reached, as_tuple=False).flatten().tolist():
            reasons[env_id] = "success"
        active[reached] = False

        sample_count[active] += 1
        velocity_error_sq[active] += velocity_error[active].square()
        non_wheel_contact_steps[active] += (forces[active] > 1.0)
        max_tilt[active] = torch.maximum(max_tilt[active], tilt[active])
        nonfinite[active] += (~torch.isfinite(torch.cat((policy_obs, action), dim=1))).sum(dim=1)[active]
        with torch.inference_mode():
            _, _, dones, _ = env.step(action)
        step += 1

        finished = active & dones.bool()
        if not finished.any():
            continue
        fall_now = base_env.termination_manager.get_term("bad_orientation_2")
        timeout_now = base_env.termination_manager.get_term("time_out")
        illegal_now = base_env.termination_manager.get_term("illegal_contact")
        fell |= finished & fall_now
        timed_out |= finished & timeout_now
        illegal |= finished & illegal_now
        turn_success = finished & turning & timeout_now & ~fall_now & ~illegal_now
        turn_rms = torch.sqrt(velocity_error_sq / sample_count.clamp_min(1))
        turn_success &= turn_rms < 0.35
        succeeded |= turn_success
        completion_time[turn_success] = step * base_env.step_dt
        for env_id in torch.nonzero(finished, as_tuple=False).flatten().tolist():
            reasons[env_id] = (
                "success"
                if succeeded[env_id]
                else "illegal_contact"
                if illegal_now[env_id]
                else "fall"
                if fall_now[env_id]
                else "timeout"
            )
        active[finished] = False

    rms_error = torch.sqrt(velocity_error_sq / sample_count.clamp_min(1))
    material = getattr(base_env, "s10_material_properties", torch.ones((count, 2), device=base_env.device))
    results = [
        {
            "profile": profile_names[index],
            "terrain_level": int(levels[index].item()),
            "corruption": corruption[index],
            "spawn_local_x": float(spawn_local_x[index].item()),
            "obstacle_front_x": S10_AUDIT_OBSTACLE_FRONT_X if curb_start <= index < curb_stop else None,
            "obstacle_back_x": S10_AUDIT_OBSTACLE_BACK_X if curb_start <= index < curb_stop else None,
            "success_target_x": float(success_target_x[index].item()),
            "initial_forward_height_max": float(initial_forward_height_max[index].item()),
            "final_base_local_x": float(final_base_local_x[index].item()),
            "final_wheels_local": {
                name: {
                    "x": float(final_wheel_local[index, wheel_index, 0].item()),
                    "z": float(final_wheel_local[index, wheel_index, 2].item()),
                }
                for wheel_index, name in enumerate(wheel_names)
            },
            "success": bool(succeeded[index].item()),
            "fall": bool(fell[index].item()),
            "timeout": bool(timed_out[index].item()),
            "illegal_contact": bool(illegal[index].item()),
            "termination": reasons[index],
            "completion_time_s": float(completion_time[index].item()),
            "velocity_error_rms": float(rms_error[index].item()),
            "non_wheel_contact_ratio": float(non_wheel_contact_steps[index].item() / sample_count[index].clamp_min(1).item()),
            "max_tilt_rad": float(max_tilt[index].item()),
            "nan_inf_count": int(nonfinite[index].item()),
            "static_friction": float(material[index, 0].item()),
            "dynamic_friction": float(material[index, 1].item()),
        }
        for index in range(count)
    ]
    payload = {
        "seed": int(base_env.cfg.seed),
        "domain_randomization_stage": int(getattr(base_env.cfg, "domain_randomization_stage", 0)),
        "episode_length_s": float(base_env.cfg.episode_length_s),
        "audit_curb": {
            "height_m": S10_AUDIT_CURB_HEIGHT,
            "platform_width_m": S10_AUDIT_CURB_PLATFORM_WIDTH,
            "front_local_x": S10_AUDIT_OBSTACLE_FRONT_X,
            "back_local_x": S10_AUDIT_OBSTACLE_BACK_X,
        },
        "success_rate": float(succeeded.float().mean().item()),
        "fall_rate": float(fell.float().mean().item()),
        "timeout_rate": float(timed_out.float().mean().item()),
        "profiles": results,
    }
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, indent=2)
    print(f"[S10 GENERAL EVAL] saved={output_path} successes={int(succeeded.sum().item())}/{count}", flush=True)
    return 0 if not active.any() and not nonfinite.any() else 1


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
    elif args_cli.s10_collision_eval is not None:
        default_num_envs = 6
    elif args_cli.s10_general_eval is not None:
        default_num_envs = sum(S10_GENERAL_PERCEPTIVE_TERRAIN_CATEGORIES.values())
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

    if args_cli.s10_collision_eval is not None:
        env_cfg.scene.terrain.terrain_generator = S10_HELD_OUT_TERRAINS_CFG.copy()
        env_cfg.scene.terrain.max_init_terrain_level = 0
        env_cfg.curriculum.terrain_levels = None
        if args_cli.video:
            env_cfg.commands.base_velocity.debug_vis = False
            env_cfg.viewer.origin_type = "asset_root"
            env_cfg.viewer.asset_name = "robot"
            env_cfg.viewer.env_index = 1
            env_cfg.viewer.eye = (-1.8, 2.8, 1.5)
            env_cfg.viewer.lookat = (0.0, 0.0, 0.0)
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

    if args_cli.s10_general_eval is not None:
        if task_name not in (
            "General-Perceptive-Deeprobotics-S10-v0",
        ):
            raise ValueError("--s10_general_eval requires a General-Perceptive S10 task")
        env_cfg.scene.terrain.terrain_generator = S10_GENERAL_PERCEPTIVE_TERRAINS_CFG.copy()
        env_cfg.scene.terrain.terrain_generator.seed = agent_cfg.seed
        env_cfg.scene.terrain.terrain_generator.sub_terrains["single_curbs"].box_height_range = (0.15, 0.25)
        env_cfg.scene.terrain.max_init_terrain_level = 0
        env_cfg.curriculum.terrain_levels = None
        _configure_s10_evaluation(env_cfg, args_cli.s10_domain_randomization_stage)


    if args_cli.s10_flat_eval:
        from s10_flat_eval import configure_evaluation
        if args_cli.flat_acceptance:
            from s10_flat_acceptance import configure_evaluation
        if task_name not in ("Flat-57D-Deeprobotics-S10-v0", "Flat-M20-57D-Deeprobotics-S10-v0", "Flat-M20-Native-57D-Deeprobotics-S10-v0", "Flat-TurnStop-57D-Deeprobotics-S10-v0", "Flat-TurnStop-R2-57D-Deeprobotics-S10-v0", "Flat-M20-R2A-57D-Deeprobotics-S10-v0", "Flat-M20-R2B-57D-Deeprobotics-S10-v0", "Flat-M20-R3C-57D-Deeprobotics-S10-v0", "Flat-M20-R3R-57D-Deeprobotics-S10-v0"):
            raise ValueError("Flat evaluation requires an S10 Flat57D or Flat-M20-57D task")
        configure_evaluation(env_cfg, args_cli.flat_repeats)
        if task_name in ("Flat-M20-Native-57D-Deeprobotics-S10-v0", "Flat-TurnStop-57D-Deeprobotics-S10-v0", "Flat-TurnStop-R2-57D-Deeprobotics-S10-v0"):
            # Fixed nominal acceptance is separate from the randomized training recipe.
            for event_name in (
                "randomize_rigid_body_material", "randomize_rigid_body_mass",
                "randomize_rigid_body_mass_base", "randomize_rigid_body_inertia",
                "randomize_com_positions", "randomize_actuator_gains",
                "randomize_apply_external_force_torque", "randomize_push_robot",
            ):
                setattr(env_cfg.events, event_name, None)
        if args_cli.flat_perturbed:
            from s10_flat_acceptance import perturb_initial_state
            perturb_initial_state(env_cfg)
        env_cfg.viewer.origin_type = "asset_root"
        env_cfg.viewer.asset_name = "robot"
        if not 0 <= args_cli.flat_video_env < env_cfg.scene.num_envs:
            raise ValueError("--flat_video_env must index the fixed evaluation matrix")
        env_cfg.viewer.env_index = args_cli.flat_video_env

    # spawn the robot randomly in the grid (instead of their terrain levels)
    # reduce the number of terrains to save memory
    if (
        env_cfg.scene.terrain.terrain_generator is not None
        and args_cli.eval_episodes is None
        and args_cli.eval_s10_matrix is None
        and args_cli.s10_stairs_matrix is None
        and args_cli.s10_collision_eval is None
        and args_cli.s10_general_eval is None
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
    if args_cli.actor_onnx:
        resume_path = os.path.abspath(args_cli.actor_onnx)
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(os.path.abspath(args_cli.s10_flat_eval)) if args_cli.s10_flat_eval else os.path.dirname(resume_path)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    if args_cli.video:
        # Headless camera rendering does not create the GUI's default camera.
        from pxr import UsdGeom
        import isaaclab.sim as sim_utils
        from isaaclab.envs.ui import ViewportCameraController
        stage = sim_utils.get_current_stage()
        if not stage.GetPrimAtPath(env_cfg.viewer.cam_prim_path).IsValid():
            camera = UsdGeom.Camera.Define(stage, env_cfg.viewer.cam_prim_path)
            camera.CreateFocalLengthAttr(24.0)
            camera.CreateHorizontalApertureAttr(20.955)
            sim_utils.standardize_xform_ops(camera.GetPrim())
        camera_controller = env.unwrapped.viewport_camera_controller
        if camera_controller is None:
            camera_controller = ViewportCameraController(env.unwrapped, env_cfg.viewer)
            env.unwrapped.viewport_camera_controller = camera_controller
        close_env = env.unwrapped.close

        def close_video_env():
            # Unsubscribe before close destroys scene; Kit still emits update events while encoding.
            if camera_controller._viewport_camera_update_handle is not None:
                camera_controller._viewport_camera_update_handle.unsubscribe()
                camera_controller._viewport_camera_update_handle = None
            close_env()

        env.unwrapped.close = close_video_env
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

    if args_cli.actor_onnx:
        from onnx_actor_warmstart import warmstart_actor_mlp
        actor = torch.nn.Sequential(
            torch.nn.Linear(57, 512), torch.nn.ELU(), torch.nn.Linear(512, 256),
            torch.nn.ELU(), torch.nn.Linear(256, 128), torch.nn.ELU(), torch.nn.Linear(128, 16),
        ).to(env.unwrapped.device).eval()
        warmstart_actor_mlp(resume_path, actor)
        policy = lambda obs: actor(obs["policy"])
    else:
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        # convert config to dict and create runner
        train_cfg = cli_args.convert_rsl_rl_cfg_dict(agent_cfg.to_dict())
        runner_class = resolve_callable(runner_class_name) if is_custom_runner else OnPolicyRunner
        ppo_runner = runner_class(env, train_cfg, log_dir=None, device=agent_cfg.device)
        ppo_runner.load(resume_path)
        if getattr(env.unwrapped.cfg, "turn_stop_round2", False):
            state = torch.load(resume_path, map_location="cpu", weights_only=True)
            level = int((state.get("infos") or {}).get("s10_turn_stop_round2", {}).get("lift_level", 0))
            env.unwrapped.s10_lift_level = env.unwrapped.cfg.lift_level = level

        # obtain the trained policy for inference
        policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)

    if args_cli.s10_flat_eval:
        from s10_flat_eval import evaluate
        if args_cli.flat_acceptance:
            from s10_flat_acceptance import evaluate
        exit_code = evaluate(
            env,
            policy,
            args_cli.s10_flat_eval,
            args_cli.flat_repeats,
            reference_output_path=args_cli.s10_retention_dataset,
            reference_source=resume_path if args_cli.s10_retention_dataset else None,
        )
        env.close()
        simulation_app.close()
        raise SystemExit(exit_code)

    if args_cli.s10_stairs_matrix is not None:
        if getattr(env.unwrapped.cfg.terminations, "stairs_success", None) is None:
            raise ValueError("--s10_stairs_matrix requires a continuous-stairs task")
        exit_code = capture_s10_stairs_matrix(env, policy, args_cli.s10_stairs_matrix)
        env.close()
        os._exit(exit_code)

    if args_cli.s10_collision_eval is not None:
        exit_code = evaluate_s10_collision(env, policy, args_cli.s10_collision_eval)
        env.close()
        os._exit(exit_code)

    if args_cli.s10_general_eval is not None:
        exit_code = evaluate_s10_general(env, policy, args_cli.s10_general_eval)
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
