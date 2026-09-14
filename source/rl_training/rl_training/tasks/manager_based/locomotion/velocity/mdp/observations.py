# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause
# 
# # Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor, RayCaster

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv


def joint_pos_rel_without_wheel(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    wheel_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """The joint positions of the asset w.r.t. the default joint positions.(Without the wheel joints)"""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    joint_pos_rel = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    joint_pos_rel[:, wheel_asset_cfg.joint_ids] = 0
    return joint_pos_rel


def s10_joint_pos_rel(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    wheel_count: int = 4,
) -> torch.Tensor:
    """S10 joint positions in policy order, with the final wheel entries zeroed."""
    asset: Articulation = env.scene[asset_cfg.name]
    joint_pos_rel = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    joint_pos_rel[:, -wheel_count:] = 0.0
    return joint_pos_rel


def s10_height_scan(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terrain hit height relative to the S10 base, matching the deployment sign convention."""
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]
    return sensor.data.ray_hits_w[..., 2] - asset.data.root_pos_w[:, 2].unsqueeze(1)


def s10_wheel_contact_state(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
) -> torch.Tensor:
    """Binary wheel contact state in the body order resolved by ``sensor_cfg``."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    return (sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0.0).float()


def s10_wheel_contact_force(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
) -> torch.Tensor:
    """Wheel net contact-force magnitude in the body order resolved by ``sensor_cfg``."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    return torch.linalg.vector_norm(sensor.data.net_forces_w[:, sensor_cfg.body_ids], dim=-1)


def s10_material_friction(env: ManagerBasedEnv) -> torch.Tensor:
    """Return per-environment static and dynamic friction recorded by the S10 reset event."""
    if not hasattr(env, "s10_material_properties"):
        # Isaac probes term shapes before constructing the reset EventManager.  A NaN sentinel
        # supplies only the shape; any missing runtime value below still fails explicitly.
        if hasattr(env, "scene") and getattr(env, "observation_manager", None) is None:
            return torch.full((env.scene.num_envs, 2), torch.nan, device=env.device)
        raise RuntimeError("s10_material_properties is required by the privileged teacher observation.")
    return env.s10_material_properties


def phase(env: ManagerBasedRLEnv, cycle_time: float) -> torch.Tensor:
    if not hasattr(env, "episode_length_buf") or env.episode_length_buf is None:
        env.episode_length_buf = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
    phase = env.episode_length_buf[:, None] * env.step_dt / cycle_time
    phase_tensor = torch.cat([torch.sin(2 * torch.pi * phase), torch.cos(2 * torch.pi * phase)], dim=-1)
    return phase_tensor
