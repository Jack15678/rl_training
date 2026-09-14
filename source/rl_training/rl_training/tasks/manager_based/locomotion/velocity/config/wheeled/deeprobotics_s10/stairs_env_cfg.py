import math

import numpy as np

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.terrains.trimesh import mesh_terrains
from isaaclab.terrains.trimesh.mesh_terrains_cfg import MeshPyramidStairsTerrainCfg
from isaaclab.utils import configclass

import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.step_env_cfg import (
    DeeproboticsS10StepEnvCfg,
)


def s10_upstairs_terrain(difficulty: float, cfg: MeshPyramidStairsTerrainCfg):
    """Reuse Isaac Lab stairs but place the environment origin before the left ascent."""
    meshes, _ = mesh_terrains.pyramid_stairs_terrain(difficulty, cfg)
    return meshes, np.array((0.5, cfg.size[1] / 2.0, 0.0))


def s10_downstairs_terrain(difficulty: float, cfg: MeshPyramidStairsTerrainCfg):
    """Start on the top platform and face the right-hand descent."""
    meshes, _ = mesh_terrains.pyramid_stairs_terrain(difficulty, cfg)
    step_height = cfg.step_height_range[0] + difficulty * (cfg.step_height_range[1] - cfg.step_height_range[0])
    num_steps = int(
        min(
            (cfg.size[0] - 2 * cfg.border_width - cfg.platform_width) // (2 * cfg.step_width) + 1,
            (cfg.size[1] - 2 * cfg.border_width - cfg.platform_width) // (2 * cfg.step_width) + 1,
        )
    )
    return meshes, np.array((cfg.size[0] / 2.0 + 0.3, cfg.size[1] / 2.0, (num_steps + 1) * step_height))


@configclass
class S10UpstairsTerrainCfg(MeshPyramidStairsTerrainCfg):
    function = s10_upstairs_terrain


@configclass
class S10DownstairsTerrainCfg(MeshPyramidStairsTerrainCfg):
    function = s10_downstairs_terrain


def _stairs(step_count: int, step_width: float, downstairs: bool = False) -> MeshPyramidStairsTerrainCfg:
    terrain_type = S10DownstairsTerrainCfg if downstairs else S10UpstairsTerrainCfg
    return terrain_type(
        proportion=1.0,
        border_width=1.0,
        step_height_range=(0.08, 0.18),
        step_width=step_width,
        # Isaac Lab adds one after flooring; this produces exactly step_count.
        platform_width=18.0 - 2.0 - 2.0 * step_width * (step_count - 1) - 1.0e-4,
        holes=False,
    )


def _terrain_generator(downstairs: bool = False) -> TerrainGeneratorCfg:
    return TerrainGeneratorCfg(
        seed=0,
        curriculum=True,
        size=(18.0, 18.0),
        border_width=0.0,
        num_rows=11,
        num_cols=12,
        difficulty_range=(0.0, 1.0),
        sub_terrains={
            f"stairs_{step_count}_{int(step_width * 100)}cm": _stairs(step_count, step_width, downstairs)
            for step_count in (6, 10, 14, 18)
            for step_width in (0.25, 0.30, 0.40)
        },
    )


S10_STAIRS_TERRAINS_CFG = _terrain_generator()
S10_DOWNSTAIRS_TERRAINS_CFG = _terrain_generator(downstairs=True)


@configclass
class DeeproboticsS10Stairs57DEnvCfg(DeeproboticsS10StepEnvCfg):
    """Official-observation S10 policy specialized for continuous upstairs travel."""

    def __post_init__(self):
        super().__post_init__()

        self.scene.terrain.terrain_generator = S10_STAIRS_TERRAINS_CFG.copy()
        self.scene.terrain.max_init_terrain_level = 0

        # Keep the official actor contract exactly 57-D. The critic may retain
        # the simulator-only height scan for asymmetric training.
        self.observations.policy.height_scan = None

        self.episode_length_s = 30.0
        self.events.randomize_reset_base.params["pose_range"] = {
            "x": (0.0, 0.0),
            "y": (-0.10, 0.10),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (-math.radians(3.0), math.radians(3.0)),
        }

        self.rewards.eligible_step_success_bonus = None
        self.rewards.stairs_progress = RewTerm(func=mdp.s10_stairs_forward_progress, weight=2.0)
        self.rewards.stairs_stall = RewTerm(func=mdp.s10_stairs_stall, weight=-1.0)
        # RewardManager multiplies a one-step term by dt=0.02: 250 gives +5 return.
        self.rewards.stairs_success_bonus = RewTerm(
            func=mdp.s10_stairs_success_bonus, weight=250.0, params={"top_x": 8.0}
        )
        self.rewards.track_lin_vel_xy_exp.weight = 3.0
        self.rewards.track_ang_vel_z_exp.weight = 0.5
        self.rewards.flat_orientation_l2.weight = -1.0
        self.rewards.lin_vel_z_l2.weight = -0.5

        self.terminations.step_success = None
        self.terminations.stairs_success = DoneTerm(func=mdp.s10_stairs_success, time_out=True, params={"top_x": 8.0})
        self.terminations.terrain_out_of_bounds.params["distance_buffer"] = 0.25
        self.curriculum.terrain_levels = CurrTerm(func=mdp.s10_stairs_terrain_levels, params={"top_x": 8.0})

        command = self.commands.base_velocity
        command.ranges.lin_vel_x = (0.25, 0.45)
        command.ranges.lin_vel_y = (0.0, 0.0)
        command.ranges.ang_vel_z = (0.0, 0.0)
        command.rel_positive_lin_x_envs = 0.0
        command.rel_zero_vel_envs = 0.0
        command.rel_only_lin_y_envs = 0.0
        command.rel_only_lin_x_envs = 0.0
        command.rel_only_ang_z_envs = 0.0


@configclass
class DeeproboticsS10StairsDown57DEnvCfg(DeeproboticsS10Stairs57DEnvCfg):
    """Separate 57-D policy for blind continuous stair descent."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = S10_DOWNSTAIRS_TERRAINS_CFG.copy()
        self.rewards.stairs_success_bonus.params["top_x"] = 7.9
        self.terminations.stairs_success.params["top_x"] = 7.9
        self.curriculum.terrain_levels.params["top_x"] = 7.9
        self.commands.base_velocity.ranges.lin_vel_x = (0.15, 0.35)


@configclass
class DeeproboticsS10StairsStable57DEnvCfg(DeeproboticsS10Stairs57DEnvCfg):
    """Low-bounce, correction-capable upstairs fine-tuning task."""

    def __post_init__(self):
        super().__post_init__()
        stable_success = {
            "top_x": 8.0,
            "max_lateral_speed": 0.12,
            "max_vertical_speed": 0.20,
            "max_tilt_rate": 0.70,
        }
        self.rewards.stairs_progress.weight = 0.5
        self.rewards.stairs_stall.params["top_x"] = 8.0
        self.rewards.stairs_success_bonus.params = stable_success.copy()
        self.rewards.lin_vel_z_l2.weight = -2.0
        self.rewards.ang_vel_xy_l2.weight = -0.1
        self.rewards.action_rate_l2.weight = -0.03
        self.rewards.action_smooth_l2.weight = -0.05
        self.rewards.contact_forces.weight = -3.0e-4
        self.terminations.stairs_success.params = stable_success.copy()
        self.curriculum.terrain_levels.params = stable_success.copy()

        command = self.commands.base_velocity
        command.ranges.lin_vel_x = (0.15, 0.40)
        command.ranges.lin_vel_y = (-0.12, 0.12)
        command.ranges.ang_vel_z = (-0.25, 0.25)


@configclass
class DeeproboticsS10StairsStraightStable57DEnvCfg(DeeproboticsS10StairsStable57DEnvCfg):
    """Straight-first upstairs refinement with recoverable edge excursions."""

    def __post_init__(self):
        super().__post_init__()
        # S10 nominal outer wheel span is 0.408 m. The ten-entry pattern gives
        # a 30/30/30/10% mix of 1.8x/1.5x/1.3x/1.2x logical stair widths.
        corridor_widths = (0.735, 0.735, 0.735, 0.612, 0.612, 0.612, 0.531, 0.531, 0.531, 0.490)
        corridor_schedule = {
            "corridor_widths": corridor_widths,
            "start_width": 1.20,
            "curriculum_steps": 9600,
        }
        self.events.randomize_reset_base.params["pose_range"]["y"] = (-0.03, 0.03)
        self.rewards.stairs_lateral_overflow = RewTerm(
            func=mdp.s10_stairs_lateral_overflow,
            weight=-10.0,
            params={"corridor_widths": corridor_widths, "max_overflow": 0.20},
        )
        # RewardManager multiplies this one-step terminal event by dt=0.02.
        self.rewards.is_terminated = RewTerm(func=mdp.is_terminated, weight=-250.0)
        self.terminations.stairs_edge_failure = DoneTerm(
            func=mdp.s10_stairs_edge_failure,
            params={**corridor_schedule, "termination_start_step": 3600, "grace_period_s": 0.20},
        )

        command = self.commands.base_velocity
        command.heading_command = False
        command.rel_heading_envs = 0.0
        command.rel_only_lin_x_envs = 0.80


@configclass
class DeeproboticsS10StairsDownStable57DEnvCfg(DeeproboticsS10StairsStable57DEnvCfg):
    """Low-impact, correction-capable downstairs fine-tuning task."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = S10_DOWNSTAIRS_TERRAINS_CFG.copy()
        for term in (
            self.rewards.stairs_stall,
            self.rewards.stairs_success_bonus,
            self.terminations.stairs_success,
            self.curriculum.terrain_levels,
        ):
            term.params["top_x"] = 7.9
        self.commands.base_velocity.ranges.lin_vel_x = (0.20, 0.40)
