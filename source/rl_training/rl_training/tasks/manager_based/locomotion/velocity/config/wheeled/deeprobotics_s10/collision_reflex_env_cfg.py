"""S10 blind collision-reflex ablation tasks."""

import math

import numpy as np
import trimesh

from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.terrains.sub_terrain_cfg import SubTerrainBaseCfg
from isaaclab.utils import configclass

import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.collision_profiles import (
    StairProfile,
    generate_obstacle_profile,
    generate_stair_profile,
    held_out_profiles,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.stairs_env_cfg import (
    DeeproboticsS10StairsStable57DEnvCfg,
)


S10_ABLATION_TERRAIN_SEED = 42
CENTERLINE_COMMAND = {
    "centerline_k_y": 0.35,
    "centerline_k_heading": 0.55,
    "centerline_k_cross": 0.20,
    "centerline_vy_clip": 0.12,
    "centerline_wz_clip": 0.25,
}


def _rng(cfg: SubTerrainBaseCfg, difficulty: float, variant: int) -> np.random.Generator:
    seed = 0 if getattr(cfg, "seed", None) is None else int(cfg.seed)
    return np.random.default_rng(np.random.SeedSequence((seed, variant, int(round(difficulty * 1.0e9)))))


def _box(dimensions: tuple[float, float, float], center: tuple[float, float, float]) -> trimesh.Trimesh:
    return trimesh.creation.box(dimensions, trimesh.transformations.translation_matrix(center))


def _stair_mesh(profile: StairProfile, size: tuple[float, float]):
    floor = 0.10
    meshes = [_box((profile.first_step_distance, size[1], floor), (profile.first_step_distance / 2, size[1] / 2, -floor / 2))]
    x = profile.first_step_distance
    z = 0.0
    for riser, tread in zip(profile.risers, profile.treads):
        z += riser
        meshes.append(_box((tread, size[1], z + floor), (x + tread / 2, size[1] / 2, (z - floor) / 2)))
        x += tread
    if x >= size[0]:
        raise ValueError(f"S10 profile length {x:.3f} exceeds terrain length {size[0]:.3f}")
    meshes.append(_box((size[0] - x, size[1], z + floor), ((x + size[0]) / 2, size[1] / 2, (z - floor) / 2)))
    return meshes, np.array((0.5, size[1] / 2, 0.0))


def s10_uneven_stairs_terrain(difficulty: float, cfg: "S10UnevenStairsTerrainCfg"):
    profile = generate_stair_profile(
        _rng(cfg, difficulty, cfg.variant), difficulty, cfg.step_count, regular=cfg.regular
    )
    return _stair_mesh(profile, cfg.size)


def s10_fixed_stairs_terrain(difficulty: float, cfg: "S10FixedStairsTerrainCfg"):
    del difficulty
    return _stair_mesh(
        StairProfile(cfg.risers, cfg.treads, cfg.first_step_distance, cfg.outlier_index, cfg.profile_name), cfg.size
    )


def s10_discrete_obstacle_terrain(difficulty: float, cfg: "S10DiscreteObstacleTerrainCfg"):
    profile = generate_obstacle_profile(_rng(cfg, difficulty, cfg.variant), difficulty)
    floor = 0.10
    meshes = [_box((cfg.size[0], cfg.size[1], floor), (cfg.size[0] / 2, cfg.size[1] / 2, -floor / 2))]
    meshes.extend(
        _box((depth, cfg.size[1], height), (start + depth / 2, cfg.size[1] / 2, height / 2))
        for start, height, depth in zip(profile.starts, profile.heights, profile.depths)
    )
    return meshes, np.array((0.5, cfg.size[1] / 2, 0.0))


@configclass
class S10UnevenStairsTerrainCfg(SubTerrainBaseCfg):
    function = s10_uneven_stairs_terrain
    step_count: int = 10
    regular: bool = False
    variant: int = 0


@configclass
class S10DiscreteObstacleTerrainCfg(SubTerrainBaseCfg):
    function = s10_discrete_obstacle_terrain
    variant: int = 0


@configclass
class S10FixedStairsTerrainCfg(SubTerrainBaseCfg):
    function = s10_fixed_stairs_terrain
    risers: tuple[float, ...] = ()
    treads: tuple[float, ...] = ()
    first_step_distance: float = 1.0
    outlier_index: int | None = None
    profile_name: str = "fixed"


S10_UNEVEN_STAIRS_TERRAINS_CFG = TerrainGeneratorCfg(
    seed=S10_ABLATION_TERRAIN_SEED,
    curriculum=True,
    size=(18.0, 8.0),
    border_width=0.0,
    num_rows=11,
    num_cols=12,
    difficulty_range=(0.0, 1.0),
    sub_terrains={
        f"stairs_{count}_{kind}_{variant}": S10UnevenStairsTerrainCfg(
            proportion=1.0, step_count=count, regular=kind == "regular", variant=count * 10 + variant
        )
        for count in (6, 10, 14, 18)
        for kind, variant in (("uneven", 0), ("uneven", 1), ("regular", 2))
    },
)

S10_DISCRETE_OBSTACLE_TERRAINS_CFG = TerrainGeneratorCfg(
    seed=S10_ABLATION_TERRAIN_SEED,
    curriculum=True,
    size=(10.0, 8.0),
    border_width=0.0,
    num_rows=11,
    num_cols=6,
    difficulty_range=(0.0, 1.0),
    sub_terrains={f"obstacles_{variant}": S10DiscreteObstacleTerrainCfg(variant=variant) for variant in range(6)},
)

S10_HELD_OUT_TERRAINS_CFG = TerrainGeneratorCfg(
    seed=10042,
    curriculum=True,
    size=(18.0, 8.0),
    border_width=0.0,
    num_rows=1,
    num_cols=6,
    difficulty_range=(0.0, 0.0),
    sub_terrains={
        profile.name: S10FixedStairsTerrainCfg(
            risers=profile.risers,
            treads=profile.treads,
            first_step_distance=profile.first_step_distance,
            outlier_index=profile.outlier_index,
            profile_name=profile.name,
        )
        for profile in held_out_profiles()
    },
)


@configclass
class DeeproboticsS10CollisionAblationBaseEnvCfg(DeeproboticsS10StairsStable57DEnvCfg):
    """Common 57-D contract, reward, reset, and command sampling for every branch."""

    def __post_init__(self):
        super().__post_init__()
        self.events.randomize_reset_base.params["pose_range"]["y"] = (-0.08, 0.08)
        self.events.randomize_reset_base.params["pose_range"]["yaw"] = (
            -math.radians(3.0),
            math.radians(3.0),
        )
        command = self.commands.base_velocity
        command.heading_command = False
        command.rel_heading_envs = 0.0
        command.ranges.lin_vel_x = (0.20, 0.40)
        command.ranges.lin_vel_y = (0.0, 0.0)
        command.ranges.ang_vel_z = (0.0, 0.0)
        command.rel_positive_lin_x_envs = 0.0
        command.rel_zero_vel_envs = 0.0
        command.rel_only_lin_y_envs = 0.0
        command.rel_only_lin_x_envs = 0.0
        command.rel_only_ang_z_envs = 0.0


@configclass
class DeeproboticsS10UnevenStairsOpenEnvCfg(DeeproboticsS10CollisionAblationBaseEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = S10_UNEVEN_STAIRS_TERRAINS_CFG.copy()


@configclass
class DeeproboticsS10DiscreteObstacleOpenEnvCfg(DeeproboticsS10CollisionAblationBaseEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = S10_DISCRETE_OBSTACLE_TERRAINS_CFG.copy()


def _enable_centerline_command(cfg: DeeproboticsS10CollisionAblationBaseEnvCfg) -> None:
    command = cfg.commands.base_velocity
    command.class_type = mdp.S10CenterlineVelocityCommand
    for name, value in CENTERLINE_COMMAND.items():
        setattr(command, name, value)


@configclass
class DeeproboticsS10UnevenStairsClosedEnvCfg(DeeproboticsS10UnevenStairsOpenEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _enable_centerline_command(self)


@configclass
class DeeproboticsS10DiscreteObstacleClosedEnvCfg(DeeproboticsS10DiscreteObstacleOpenEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _enable_centerline_command(self)
