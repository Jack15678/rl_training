import math

import numpy as np

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.terrains.trimesh import mesh_terrains
from isaaclab.terrains.trimesh.mesh_terrains_cfg import MeshBoxTerrainCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp
from rl_training.assets.deeprobotics import DEEPROBOTICS_S10_PRECONVERTED_CFG
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_m20.rough_env_cfg import (
    DeeproboticsM20RoughEnvCfg,
)


def s10_single_step_terrain(difficulty: float, cfg: MeshBoxTerrainCfg):
    """Use Isaac Lab's box terrain, but quantize 11 levels and spawn before the platform."""
    difficulty = min(int(difficulty * 11), 10) / 10
    meshes, _ = mesh_terrains.box_terrain(difficulty, cfg)
    return meshes, np.array((1.0, cfg.size[1] / 2.0, 0.0))


S10_STEP_TERRAINS_CFG = TerrainGeneratorCfg(
    seed=0,
    curriculum=True,
    size=(8.0, 8.0),
    border_width=0.0,
    num_rows=11,
    num_cols=1,
    difficulty_range=(0.0, 1.0),
    sub_terrains={
        "step": MeshBoxTerrainCfg(
            proportion=1.0,
            function=s10_single_step_terrain,
            box_height_range=(0.15, 0.40),
            platform_width=4.0,
            double_box=False,
        )
    },
)


@configclass
class DeeproboticsS10StepEnvCfg(DeeproboticsM20RoughEnvCfg):
    """Perceptive S10 curriculum over one synthetic vertical step."""

    def __post_init__(self):
        super().__post_init__()
        # S10 uses terrain levels only for step height; keep inherited regularizers fully active.
        mdp.update_gait_level_from_terrain_mean(3.0)

        self.scene.robot = DEEPROBOTICS_S10_PRECONVERTED_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.terrain.terrain_generator = S10_STEP_TERRAINS_CFG.copy()
        self.scene.terrain.max_init_terrain_level = 0
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/base_link"
        self.scene.height_scanner.offset = RayCasterCfg.OffsetCfg(pos=(0.3, 0.0, 20.0))
        self.scene.height_scanner.ray_alignment = "yaw"
        self.scene.height_scanner.pattern_cfg = patterns.GridPatternCfg(
            resolution=0.15,
            size=(1.8, 1.2),
            ordering="yx",
        )

        joint_cfg = SceneEntityCfg("robot", joint_names=self.joint_names, preserve_order=True)
        self.observations.policy.joint_pos = ObsTerm(
            func=mdp.s10_joint_pos_rel,
            params={"asset_cfg": joint_cfg, "wheel_count": 4},
            noise=Unoise(n_min=-0.01, n_max=0.01),
            clip=(-100.0, 100.0),
        )
        self.observations.policy.joint_vel.params["asset_cfg"] = joint_cfg
        self.observations.policy.height_scan = ObsTerm(
            func=mdp.s10_height_scan,
            params={
                "sensor_cfg": SceneEntityCfg("height_scanner"),
                "asset_cfg": SceneEntityCfg("robot"),
            },
            noise=Unoise(n_min=-0.02, n_max=0.02),
            clip=(-1.0, 1.0),
        )

        critic_joint_cfg = SceneEntityCfg("robot", joint_names=self.joint_names, preserve_order=True)
        self.observations.critic.base_ang_vel.scale = 0.25
        self.observations.critic.joint_pos = ObsTerm(
            func=mdp.s10_joint_pos_rel,
            params={"asset_cfg": critic_joint_cfg, "wheel_count": 4},
            clip=(-100.0, 100.0),
        )
        self.observations.critic.joint_vel.params["asset_cfg"] = critic_joint_cfg
        self.observations.critic.joint_vel.scale = 0.05
        self.observations.critic.height_scan = ObsTerm(
            func=mdp.s10_height_scan,
            params={
                "sensor_cfg": SceneEntityCfg("height_scanner"),
                "asset_cfg": SceneEntityCfg("robot"),
            },
            clip=(-1.0, 1.0),
        )

        self.episode_length_s = 10.0
        self.events.randomize_reset_base.params = {
            "pose_range": {
                "x": (0.0, 0.0),
                "y": (-0.15, 0.15),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (-math.radians(5.0), math.radians(5.0)),
            },
            "velocity_range": {axis: (0.0, 0.0) for axis in ("x", "y", "z", "roll", "pitch", "yaw")},
        }
        self.events.randomize_apply_external_force_torque = None
        self.events.randomize_push_robot = None
        self.events.randomize_rigid_body_material.params["static_friction_range"] = (0.5, 1.2)
        self.events.randomize_rigid_body_material.params["dynamic_friction_range"] = (0.4, 1.1)
        self.events.randomize_rigid_body_material.params["restitution_range"] = (0.0, 0.2)

        self.rewards.flat_orientation_l2.weight = -5.0
        self.rewards.joint_acc_l2.weight = -1.0e-8
        self.rewards.joint_acc_wheel_l2.weight = -5.0e-9
        self.rewards.hipy_joint_pos_penalty.weight = -0.3
        self.rewards.knee_joint_pos_penalty.weight = -0.15
        self.rewards.joint_pos_limits.weight = -5.0
        self.rewards.bad_orientation_penalty.weight = -1000.0
        self.rewards.undesired_contacts.weight = -1.0
        # RewardManager multiplies each term by dt=0.02, so this one-shot weight is +5 return.
        self.rewards.eligible_step_success_bonus = RewTerm(
            func=mdp.eligible_step_success_bonus,
            weight=250.0,
        )
        for name in (
            "feet_air_time_ang_z_M20",
            "feet_slide_ang_z_cmd",
            "rotation_gait_status",
            "rotation_gait_symmetry",
        ):
            getattr(self.rewards, name).weight = 0.0
        self.disable_zero_weight_rewards()

        self.terminations.illegal_contact = DoneTerm(
            func=mdp.illegal_contact,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["base_link"]), "threshold": 1.0},
        )
        self.terminations.step_success = DoneTerm(func=mdp.s10_step_success, time_out=True)
        # Level 0 starts one metre inside the outer map edge; the inherited
        # three-metre buffer would terminate every episode on its first step.
        self.terminations.terrain_out_of_bounds.params["distance_buffer"] = 0.25
        self.curriculum.terrain_levels = CurrTerm(func=mdp.s10_step_terrain_levels)
        self.curriculum.gait_level = None
        self.curriculum.command_levels = None

        command = self.commands.base_velocity
        command.heading_command = False
        command.rel_heading_envs = 0.0
        command.rel_standing_envs = 0.0
        command.ranges.lin_vel_x = (-2.0, 2.0)
        command.ranges.lin_vel_y = (-1.0, 1.0)
        command.ranges.ang_vel_z = (-2.0, 2.0)
        command.rel_positive_lin_x_envs = 0.60
        command.positive_lin_x_range = (0.15, 0.60)
        command.rel_zero_vel_envs = 0.08
        command.rel_only_lin_y_envs = 0.08
        command.rel_only_lin_x_envs = 0.08
        command.rel_only_ang_z_envs = 0.08


@configclass
class DeeproboticsS10StepEvalEnvCfg(DeeproboticsS10StepEnvCfg):
    """Fixed 40 cm S10 evaluation configuration."""

    def __post_init__(self):
        super().__post_init__()
        terrain = self.scene.terrain.terrain_generator
        terrain.num_rows = 1
        terrain.num_cols = 1
        terrain.curriculum = False
        terrain.difficulty_range = (1.0, 1.0)
        self.scene.terrain.max_init_terrain_level = 0
        self.curriculum.terrain_levels = None
        self.terminations.step_success = None

        command = self.commands.base_velocity
        command.ranges.lin_vel_x = (0.3, 0.3)
        command.ranges.lin_vel_y = (0.0, 0.0)
        command.ranges.ang_vel_z = (0.0, 0.0)
        command.rel_positive_lin_x_envs = 0.0
        command.rel_zero_vel_envs = 0.0
        command.rel_only_lin_y_envs = 0.0
        command.rel_only_lin_x_envs = 0.0
        command.rel_only_ang_z_envs = 0.0

        for name in (
            "randomize_rigid_body_mass",
            "randomize_rigid_body_mass_base",
            "randomize_rigid_body_inertia",
            "randomize_com_positions",
            "randomize_actuator_gains",
        ):
            setattr(self.events, name, None)
