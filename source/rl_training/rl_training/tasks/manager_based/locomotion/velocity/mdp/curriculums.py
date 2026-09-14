# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause
# 
# # Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""Common functions that can be used to create curriculum for the learning environment.

The functions can be passed to the :class:`isaaclab.managers.CurriculumTermCfg` object to enable
the curriculum introduced by the function.
"""

from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains import TerrainImporter

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def terrain_levels_vel(
    env: ManagerBasedRLEnv, env_ids: Sequence[int], asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Terrain curriculum with synchronized global gait_level update."""
    asset: Articulation = env.scene[asset_cfg.name]
    terrain: TerrainImporter = env.scene.terrain
    command = env.command_manager.get_command("base_velocity")

    distance = torch.norm(asset.data.root_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1)
    move_up = distance > terrain.cfg.terrain_generator.size[0] / 2
    move_down = distance < torch.norm(command[env_ids, :2], dim=1) * env.max_episode_length_s * 0.5
    move_down *= ~move_up

    terrain.update_env_origins(env_ids, move_up, move_down)

    mean_level = torch.mean(terrain.terrain_levels.float())
    # Local import avoids module-load circular dependency.
    from .rewards import update_gait_level_from_terrain_mean

    update_gait_level_from_terrain_mean(mean_level)
    return mean_level


def _s10_mixed_terrain_category_ids(
    terrain_types: torch.Tensor, terrain_type_column_counts: Sequence[int]
) -> torch.Tensor:
    """Map Isaac Lab terrain columns to contiguous S10 terrain categories."""
    boundaries = torch.tensor(terrain_type_column_counts, device=terrain_types.device).cumsum(0)
    return torch.bucketize(terrain_types.contiguous(), boundaries[:-1], right=True)


def s10_mixed_terrain_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    terrain_type_names: Sequence[str],
    terrain_type_column_counts: Sequence[int],
    success_threshold: float = 0.8,
    failure_threshold: float = 0.2,
    min_command_speed: float = 0.1,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> dict[str, torch.Tensor]:
    """Raise or lower each mixed-terrain category from its own episode success rate."""
    if len(terrain_type_names) != len(terrain_type_column_counts):
        raise ValueError("Terrain type names and column counts must have the same length.")
    if not 0.0 <= failure_threshold < success_threshold <= 1.0:
        raise ValueError("Terrain curriculum thresholds must satisfy 0 <= failure < success <= 1.")

    asset: Articulation = env.scene[asset_cfg.name]
    terrain: TerrainImporter = env.scene.terrain
    ids = torch.as_tensor(env_ids, device=terrain.terrain_levels.device)
    categories = _s10_mixed_terrain_category_ids(terrain.terrain_types[ids], terrain_type_column_counts)
    command = env.command_manager.get_command("base_velocity")[ids]
    eligible = (env.episode_length_buf[ids] > 0) & (torch.linalg.vector_norm(command[:, :2], dim=1) >= min_command_speed)
    distance = torch.linalg.vector_norm(
        asset.data.root_pos_w[ids, :2] - env.scene.env_origins[ids, :2], dim=1
    )
    success = eligible & (distance > terrain.cfg.terrain_generator.size[0] / 2)
    move_up = torch.zeros_like(eligible)
    move_down = torch.zeros_like(eligible)
    result = {}

    for category, name in enumerate(terrain_type_names):
        mask = eligible & (categories == category)
        count = mask.sum()
        success_rate = (success & mask).sum() / count.clamp_min(1)
        move_up |= mask & (success_rate > success_threshold) & (
            terrain.terrain_levels[ids] < terrain.max_terrain_level - 1
        )
        move_down |= mask & (success_rate < failure_threshold)
        result[f"{name}_success_rate"] = success_rate

    terrain.update_env_origins(ids, move_up, move_down)
    all_categories = _s10_mixed_terrain_category_ids(terrain.terrain_types, terrain_type_column_counts)
    for category, name in enumerate(terrain_type_names):
        mask = all_categories == category
        result[f"{name}_mean_level"] = (terrain.terrain_levels.float() * mask).sum() / mask.sum().clamp_min(1)

    eligible_count = eligible.sum().clamp_min(1)
    result.update(
        mean_level=terrain.terrain_levels.float().mean(),
        eligible_fraction=eligible.float().mean(),
        success_rate=success.sum() / eligible_count,
        move_up_rate=move_up.sum() / eligible_count,
        move_down_rate=move_down.sum() / eligible_count,
    )
    if hasattr(env, "s10_material_properties"):
        result["static_friction_mean"] = env.s10_material_properties[:, 0].mean()
        result["dynamic_friction_mean"] = env.s10_material_properties[:, 1].mean()
    if hasattr(asset, "root_physx_view"):
        result["body_mass_mean"] = asset.root_physx_view.get_masses().mean().to(terrain.terrain_levels.device)
        result["com_offset_abs_mean"] = (
            asset.root_physx_view.get_coms()[..., :3].abs().mean().to(terrain.terrain_levels.device)
        )
    if hasattr(asset, "actuators") and "leg" in asset.actuators:
        leg = asset.actuators["leg"]
        result["leg_stiffness_mean"] = leg.stiffness.mean()
        result["leg_damping_mean"] = leg.damping.mean()
        result["action_delay_mean"] = leg.positions_delay_buffer.time_lags.float().mean()
    return result


def s10_step_success(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int] | None = None,
    front_edge_x: float = 1.0,
    min_step_height: float = 0.15,
    level_height_step: float = 0.025,
    fixed_step_height: float | None = None,
    wheel_body_pattern: str = ".*_wheel",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Return true once all four wheel centers are on top of the platform."""
    asset: Articulation = env.scene[asset_cfg.name]
    terrain: TerrainImporter = env.scene.terrain
    ids = slice(None) if env_ids is None else env_ids
    wheel_ids = asset.find_bodies(wheel_body_pattern)[0]
    wheel_pos = asset.data.body_pos_w[ids][:, wheel_ids] - env.scene.env_origins[ids, None, :]
    if fixed_step_height is None:
        step_height = min_step_height + level_height_step * terrain.terrain_levels[ids]
    else:
        step_height = torch.full_like(wheel_pos[:, 0, 2], fixed_step_height)
    on_platform = ((wheel_pos[:, :, 0] > front_edge_x) & (wheel_pos[:, :, 2] > step_height[:, None])).all(dim=1)
    upright = asset.data.projected_gravity_b[ids, 2] < -0.5
    return on_platform & upright


def s10_step_command_eligible(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int] | None = None,
    command_name: str = "base_velocity",
    min_forward_speed: float = 0.15,
    max_forward_speed: float = 0.6,
    lateral_threshold: float = 0.05,
    yaw_threshold: float = 0.05,
) -> torch.Tensor:
    """Return the forward-only command mask used by the S10 step curriculum."""
    ids = slice(None) if env_ids is None else env_ids
    command = env.command_manager.get_command(command_name)[ids]
    return (
        (command[:, 0] >= min_forward_speed)
        & (command[:, 0] <= max_forward_speed)
        & (command[:, 1].abs() <= lateral_threshold)
        & (command[:, 2].abs() <= yaw_threshold)
    )


def eligible_step_success_bonus(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int] | None = None,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward a completed step only when the sampled command is eligible."""
    return s10_step_command_eligible(env, env_ids, command_name=command_name) & s10_step_success(
        env, env_ids, asset_cfg=asset_cfg
    )


def s10_step_terrain_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    command_name: str = "base_velocity",
    lateral_threshold: float = 0.05,
    yaw_threshold: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> dict[str, torch.Tensor]:
    """Advance only eligible low-speed forward S10 step-climbing episodes."""
    terrain: TerrainImporter = env.scene.terrain
    eligible = s10_step_command_eligible(
        env,
        env_ids,
        command_name=command_name,
        lateral_threshold=lateral_threshold,
        yaw_threshold=yaw_threshold,
    )
    success = s10_step_success(env, env_ids, asset_cfg=asset_cfg)
    eligible_success = eligible & success
    move_up = eligible_success & (terrain.terrain_levels[env_ids] < terrain.max_terrain_level - 1)
    move_down = eligible & ~success
    eligible_count = eligible.sum().clamp_min(1)
    terrain.update_env_origins(env_ids, move_up, move_down)
    return {
        "mean_level": terrain.terrain_levels.float().mean(),
        "eligible_fraction": eligible.float().mean(),
        "eligible_success_rate": eligible_success.sum() / eligible_count,
        "move_up_rate": move_up.sum() / eligible_count,
        "move_down_rate": move_down.sum() / eligible_count,
    }


def s10_stairs_success(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int] | None = None,
    top_x: float | torch.Tensor = 1.8,
    max_lateral_speed: float | None = None,
    max_vertical_speed: float | None = None,
    max_tilt_rate: float | None = None,
    wheel_body_pattern: str = ".*_wheel",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Return true once all wheels have reached the staircase top platform."""
    asset: Articulation = env.scene[asset_cfg.name]
    ids = slice(None) if env_ids is None else env_ids
    wheel_ids = asset.find_bodies(wheel_body_pattern)[0]
    wheel_pos = asset.data.body_pos_w[ids][:, wheel_ids] - env.scene.env_origins[ids, None, :]
    target_x = torch.as_tensor(top_x, device=wheel_pos.device, dtype=wheel_pos.dtype)
    if target_x.ndim:
        if env_ids is not None:
            target_x = target_x[env_ids]
        target_x = target_x[:, None]
    on_top = (wheel_pos[:, :, 0] > target_x).all(dim=1)
    upright = asset.data.projected_gravity_b[ids, 2] < -0.5
    success = on_top & upright
    if max_lateral_speed is not None:
        success &= asset.data.root_lin_vel_b[ids, 1].abs() < max_lateral_speed
    if max_vertical_speed is not None:
        success &= asset.data.root_lin_vel_b[ids, 2].abs() < max_vertical_speed
    if max_tilt_rate is not None:
        success &= torch.linalg.vector_norm(asset.data.root_ang_vel_b[ids, :2], dim=1) < max_tilt_rate
    return success


def s10_stairs_success_bonus(
    env: ManagerBasedRLEnv,
    top_x: float = 1.8,
    max_lateral_speed: float | None = None,
    max_vertical_speed: float | None = None,
    max_tilt_rate: float | None = None,
) -> torch.Tensor:
    """Reward completion of a continuous staircase."""
    return s10_stairs_success(
        env,
        top_x=top_x,
        max_lateral_speed=max_lateral_speed,
        max_vertical_speed=max_vertical_speed,
        max_tilt_rate=max_tilt_rate,
    )


def s10_stairs_terrain_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    top_x: float = 1.8,
    max_lateral_speed: float | None = None,
    max_vertical_speed: float | None = None,
    max_tilt_rate: float | None = None,
) -> dict[str, torch.Tensor]:
    """Advance stair height after success and lower it after failure."""
    terrain: TerrainImporter = env.scene.terrain
    # On the very first reset, rigid-body positions may still contain stale
    # values. Ignore those environments until they have simulated one step.
    eligible = env.episode_length_buf[env_ids] > 0
    success = eligible & s10_stairs_success(
        env,
        env_ids,
        top_x=top_x,
        max_lateral_speed=max_lateral_speed,
        max_vertical_speed=max_vertical_speed,
        max_tilt_rate=max_tilt_rate,
    )
    move_up = success & (terrain.terrain_levels[env_ids] < terrain.max_terrain_level - 1)
    move_down = eligible & ~success
    eligible_count = eligible.sum().clamp_min(1)
    terrain.update_env_origins(env_ids, move_up, move_down)
    mean_level = terrain.terrain_levels.float().mean()
    from .rewards import update_gait_level_from_terrain_mean

    update_gait_level_from_terrain_mean(mean_level)
    return {
        "mean_level": mean_level,
        "eligible_fraction": eligible.float().mean(),
        "success_rate": success.sum() / eligible_count,
        "move_up_rate": move_up.sum() / eligible_count,
        "move_down_rate": move_down.sum() / eligible_count,
    }


def gait_level_curve(env: ManagerBasedRLEnv, env_ids: Sequence[int]) -> torch.Tensor:
    """Return current global gait_level for logging in curriculum curves."""
    from .rewards import gait_level

    return torch.tensor(gait_level, device=env.device)


def command_levels_vel(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    reward_term_name: str,
    range_multiplier: Sequence[float] = (0.1, 1.0),
) -> None:
    """command_levels_vel"""
    base_velocity_ranges = env.command_manager.get_term("base_velocity").cfg.ranges
    # Get original velocity ranges (ONLY ON FIRST EPISODE)
    if env.common_step_counter == 0:
        env._original_vel_x = torch.tensor(base_velocity_ranges.lin_vel_x, device=env.device)
        env._original_vel_y = torch.tensor(base_velocity_ranges.lin_vel_y, device=env.device)
        env._initial_vel_x = env._original_vel_x * range_multiplier[0]
        env._final_vel_x = env._original_vel_x * range_multiplier[1]
        env._initial_vel_y = env._original_vel_y * range_multiplier[0]
        env._final_vel_y = env._original_vel_y * range_multiplier[1]

        # Initialize command ranges to initial values
        base_velocity_ranges.lin_vel_x = env._initial_vel_x.tolist()
        base_velocity_ranges.lin_vel_y = env._initial_vel_y.tolist()

    # avoid updating command curriculum at each step since the maximum command is common to all envs
    if env.common_step_counter % env.max_episode_length == 0:
        episode_sums = env.reward_manager._episode_sums[reward_term_name]
        reward_term_cfg = env.reward_manager.get_term_cfg(reward_term_name)
        delta_command = torch.tensor([-0.1, 0.1], device=env.device)

        # If the tracking reward is above 80% of the maximum, increase the range of commands
        if torch.mean(episode_sums[env_ids]) / env.max_episode_length_s > 0.8 * reward_term_cfg.weight:
            new_vel_x = torch.tensor(base_velocity_ranges.lin_vel_x, device=env.device) + delta_command
            new_vel_y = torch.tensor(base_velocity_ranges.lin_vel_y, device=env.device) + delta_command

            # Clamp to ensure we don't exceed final ranges
            new_vel_x = torch.clamp(new_vel_x, min=env._final_vel_x[0], max=env._final_vel_x[1])
            new_vel_y = torch.clamp(new_vel_y, min=env._final_vel_y[0], max=env._final_vel_y[1])

            # Update ranges
            base_velocity_ranges.lin_vel_x = new_vel_x.tolist()
            base_velocity_ranges.lin_vel_y = new_vel_y.tolist()

    return torch.tensor(base_velocity_ranges.lin_vel_x[1], device=env.device)
