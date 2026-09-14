import math

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.terrains.height_field import hf_terrains
from isaaclab.terrains.height_field.hf_terrains_cfg import (
    HfDiscreteObstaclesTerrainCfg,
    HfPyramidSlopedTerrainCfg,
    HfRandomUniformTerrainCfg,
)
from isaaclab.terrains.trimesh.mesh_terrains_cfg import (
    MeshBoxTerrainCfg,
    MeshGapTerrainCfg,
    MeshPlaneTerrainCfg,
)
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.stairs_env_cfg import (
    S10DownstairsTerrainCfg,
    DeeproboticsS10StairsStable57DEnvCfg,
    S10UpstairsTerrainCfg,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.step_env_cfg import (
    s10_single_step_terrain,
)


S10_GENERAL_TERRAINS_CFG = TerrainGeneratorCfg(
    seed=0,
    curriculum=True,
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    sub_terrains={
        "flat": MeshPlaneTerrainCfg(proportion=0.55),
        "random_rough": HfRandomUniformTerrainCfg(
            proportion=0.20,
            noise_range=(0.0, 0.04),
            noise_step=0.01,
            border_width=0.25,
        ),
        "small_obstacles": HfDiscreteObstaclesTerrainCfg(
            proportion=0.20,
            obstacle_height_mode="fixed",
            obstacle_width_range=(0.2, 0.9),
            obstacle_height_range=(0.02, 0.08),
            num_obstacles=12,
            platform_width=2.0,
            border_width=0.25,
        ),
        "small_slopes": HfPyramidSlopedTerrainCfg(
            proportion=0.05,
            slope_range=(0.0, 0.14),
            platform_width=2.0,
            border_width=0.25,
        ),
    },
)


def s10_curriculum_random_rough_terrain(difficulty: float, cfg: HfRandomUniformTerrainCfg):
    """Scale the otherwise difficulty-independent random height field from flat to 8 cm peak-to-peak."""
    scaled_cfg = cfg.copy()
    scaled_cfg.noise_range = tuple(height * difficulty for height in cfg.noise_range)
    return hf_terrains.random_uniform_terrain(difficulty, scaled_cfg)


S10_GENERAL_PERCEPTIVE_TERRAIN_CATEGORIES = {
    "flat_mild_slopes": 4,
    "random_rough": 4,
    "continuous_ramps": 3,
    "continuous_stairs": 3,
    "single_curbs": 3,
    "slippery_patches": 2,
    "narrow_platform_edges": 1,
}


# Shared by the retained General evaluator; local x is relative to the spawn.
S10_AUDIT_CURB_HEIGHT = 0.15
S10_AUDIT_CURB_PLATFORM_WIDTH = 4.0
S10_AUDIT_OBSTACLE_FRONT_X = 1.0
S10_AUDIT_OBSTACLE_BACK_X = 5.0


S10_GENERAL_PERCEPTIVE_TERRAINS_CFG = TerrainGeneratorCfg(
    seed=0,
    curriculum=True,
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=sum(S10_GENERAL_PERCEPTIVE_TERRAIN_CATEGORIES.values()),
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    sub_terrains={
        "flat_mild_slopes": HfPyramidSlopedTerrainCfg(
            proportion=0.20,
            slope_range=(0.0, math.tan(math.radians(12.0))),
            platform_width=2.0,
            border_width=0.25,
        ),
        "random_rough": HfRandomUniformTerrainCfg(
            proportion=0.20,
            function=s10_curriculum_random_rough_terrain,
            noise_range=(-0.04, 0.04),
            noise_step=0.01,
            border_width=0.25,
        ),
        "continuous_ramps": HfPyramidSlopedTerrainCfg(
            proportion=0.15,
            slope_range=(math.tan(math.radians(8.0)), math.tan(math.radians(20.0))),
            platform_width=2.0,
            border_width=0.25,
        ),
        "continuous_upstairs": S10UpstairsTerrainCfg(
            proportion=0.10,
            border_width=0.5,
            step_height_range=(0.08, 0.15),
            step_width=0.30,
            platform_width=2.0,
            holes=False,
        ),
        "continuous_downstairs": S10DownstairsTerrainCfg(
            proportion=0.05,
            border_width=0.5,
            step_height_range=(0.08, 0.15),
            step_width=0.30,
            platform_width=2.0,
            holes=False,
        ),
        "single_curbs": MeshBoxTerrainCfg(
            proportion=0.15,
            function=s10_single_step_terrain,
            box_height_range=(0.08, 0.20),
            platform_width=S10_AUDIT_CURB_PLATFORM_WIDTH,
            double_box=False,
        ),
        "slippery_patches": MeshPlaneTerrainCfg(proportion=0.10),
        "narrow_platform_edges": MeshGapTerrainCfg(
            proportion=0.05,
            gap_width_range=(0.05, 0.20),
            platform_width=2.0,
        ),
    },
)


def configure_s10_domain_randomization(env_cfg, stage: int) -> None:
    """Apply one of the three configured randomization stages to the general perceptive task."""
    if stage not in (0, 1, 2):
        raise ValueError(f"Domain randomization stage must be 0, 1, or 2; got {stage}.")
    env_cfg.domain_randomization_stage = stage
    event_names = (
        "randomize_rigid_body_material",
        "randomize_rigid_body_mass",
        "randomize_rigid_body_mass_base",
        "randomize_rigid_body_inertia",
        "randomize_com_positions",
        "randomize_actuator_gains",
        "randomize_apply_external_force_torque",
        "randomize_push_robot",
    )
    if not hasattr(env_cfg, "_domain_randomization_event_templates"):
        env_cfg._domain_randomization_event_templates = {
            name: event.copy() if event is not None else None
            for name in event_names
            for event in (getattr(env_cfg.events, name),)
        }
    else:
        for name, event in env_cfg._domain_randomization_event_templates.items():
            setattr(env_cfg.events, name, event.copy() if event is not None else None)
    env_cfg.events.randomize_rigid_body_material = None

    friction_ranges = (
        {
            "normal_static_range": (1.0, 1.0),
            "normal_dynamic_range": (1.0, 1.0),
            "slippery_static_range": (0.5, 0.5),
            "slippery_dynamic_range": (0.4, 0.4),
        },
        {
            "normal_static_range": (0.7, 1.2),
            "normal_dynamic_range": (0.5, 1.1),
            "slippery_static_range": (0.3, 0.7),
            "slippery_dynamic_range": (0.2, 0.6),
        },
        {
            "normal_static_range": (0.4, 1.2),
            "normal_dynamic_range": (0.3, 1.1),
            "slippery_static_range": (0.3, 0.7),
            "slippery_dynamic_range": (0.2, 0.6),
        },
    )[stage]
    env_cfg.events.terrain_friction.params.update(friction_ranges)

    max_delay = (0, 1, 2)[stage]
    for actuator in env_cfg.scene.robot.actuators.values():
        actuator.min_delay = 0
        actuator.max_delay = max_delay

    if stage == 0:
        for name in event_names[1:]:
            setattr(env_cfg.events, name, None)
        env_cfg.observations.policy.height_scan.noise = None
        return

    if stage == 1:
        env_cfg.events.randomize_rigid_body_mass_base = None
        env_cfg.events.randomize_rigid_body_inertia = None
        env_cfg.events.randomize_apply_external_force_torque = None
        env_cfg.events.randomize_push_robot = None
        env_cfg.events.randomize_rigid_body_mass.params["mass_distribution_params"] = (0.95, 1.05)
        env_cfg.events.randomize_com_positions.params["com_range"] = {
            axis: (-0.01, 0.01) for axis in ("x", "y", "z")
        }
        env_cfg.events.randomize_actuator_gains.params.update(
            stiffness_distribution_params=(0.95, 1.05),
            damping_distribution_params=(0.95, 1.05),
        )
        env_cfg.observations.policy.height_scan.noise = Unoise(n_min=-0.02, n_max=0.02)
        return

    env_cfg.events.randomize_push_robot.params["velocity_range"] = {
        "x": (-0.2, 0.2),
        "y": (-0.2, 0.2),
    }
    env_cfg.observations.policy.height_scan.noise = Unoise(n_min=-0.03, n_max=0.03)


@configclass
class DeeproboticsS10General57DEnvCfg(DeeproboticsS10StairsStable57DEnvCfg):
    """Blind general-purpose S10 policy for flat ground and small obstacles."""

    def __post_init__(self):
        super().__post_init__()

        self.scene.terrain.terrain_generator = S10_GENERAL_TERRAINS_CFG.copy()
        self.scene.terrain.max_init_terrain_level = 0
        self.episode_length_s = 20.0

        self.events.randomize_reset_base.params = {
            "pose_range": {
                "x": (-0.25, 0.25),
                "y": (-0.25, 0.25),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (-math.pi, math.pi),
            },
            "velocity_range": {
                "x": (-0.1, 0.1),
                "y": (-0.1, 0.1),
                "z": (-0.05, 0.05),
                "roll": (-0.1, 0.1),
                "pitch": (-0.1, 0.1),
                "yaw": (-0.1, 0.1),
            },
        }
        self.events.randomize_push_robot = EventTerm(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(10.0, 15.0),
            params={"velocity_range": {"x": (-0.2, 0.2), "y": (-0.2, 0.2)}},
        )

        for name in ("stairs_progress", "stairs_stall", "stairs_success_bonus"):
            setattr(self.rewards, name, None)
        self.rewards.track_lin_vel_xy_exp.weight = 5.0
        self.rewards.track_ang_vel_z_exp.weight = 2.0

        self.terminations.stairs_success = None
        self.curriculum.terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)
        self.curriculum.command_levels = CurrTerm(
            func=mdp.command_levels_vel,
            params={"reward_term_name": "track_lin_vel_xy_exp", "range_multiplier": (0.3, 1.0)},
        )

        command = self.commands.base_velocity
        command.ranges.lin_vel_x = (-0.5, 1.5)
        command.ranges.lin_vel_y = (-0.4, 0.4)
        command.ranges.ang_vel_z = (-1.0, 1.0)
        command.rel_zero_vel_envs = 0.10
        command.rel_only_ang_z_envs = 0.10


@configclass
class DeeproboticsS10GeneralPerceptiveEnvCfg(DeeproboticsS10General57DEnvCfg):
    """General S10 task with the existing 117-D local height scan exposed to the actor."""

    domain_randomization_stage: int = 0

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = S10_GENERAL_PERCEPTIVE_TERRAINS_CFG.copy()
        self.observations.policy.height_scan = self.observations.critic.height_scan.copy()
        self.observations.policy.height_scan.noise = Unoise(n_min=-0.02, n_max=0.02)
        slippery_start = sum(tuple(S10_GENERAL_PERCEPTIVE_TERRAIN_CATEGORIES.values())[:5])
        slippery_count = S10_GENERAL_PERCEPTIVE_TERRAIN_CATEGORIES["slippery_patches"]
        self.events.terrain_friction = EventTerm(
            func=mdp.set_s10_terrain_friction,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "slippery_type_range": (slippery_start, slippery_start + slippery_count),
                "normal_static_range": (1.0, 1.0),
                "normal_dynamic_range": (1.0, 1.0),
                "slippery_static_range": (0.5, 0.5),
                "slippery_dynamic_range": (0.4, 0.4),
            },
        )
        self.rewards.lin_vel_z_l2.weight = -0.5
        self.rewards.ang_vel_xy_l2.weight = -0.05
        self.rewards.joint_acc_l2.weight = -1.0e-9
        self.rewards.joint_acc_wheel_l2.weight = -5.0e-10
        self.rewards.action_rate_l2.weight = -0.01
        self.rewards.action_smooth_l2.weight = -0.025
        self.curriculum.terrain_levels = CurrTerm(
            func=mdp.s10_mixed_terrain_levels,
            params={
                "terrain_type_names": tuple(S10_GENERAL_PERCEPTIVE_TERRAIN_CATEGORIES),
                "terrain_type_column_counts": tuple(S10_GENERAL_PERCEPTIVE_TERRAIN_CATEGORIES.values()),
            },
        )
        configure_s10_domain_randomization(self, self.domain_randomization_stage)


@configclass
class DeeproboticsS10GeneralSpeedTurn57DEnvCfg(DeeproboticsS10General57DEnvCfg):
    """Fine-tune the general policy for fast straight motion and in-place turns."""

    def __post_init__(self):
        super().__post_init__()

        self.rewards.track_lin_vel_xy_exp.weight = 6.0
        self.rewards.track_ang_vel_z_exp.weight = 5.0
        self.rewards.pure_yaw_xy_drift = RewTerm(
            func=mdp.lin_vel_xy_l2_with_ang_z_command,
            weight=-1.0,
            params={"command_name": "base_velocity", "command_threshold": 0.05},
        )

        command = self.commands.base_velocity
        command.ranges.ang_vel_z = (-1.5, 1.5)
        command.rel_only_ang_z_envs = 0.30
        command.rel_positive_lin_x_envs = 0.25
        command.positive_lin_x_range = (0.8, 1.5)
