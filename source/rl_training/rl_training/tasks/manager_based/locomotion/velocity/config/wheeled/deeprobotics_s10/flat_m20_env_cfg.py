"""M20 reward/PPO baseline on nominal S10 flat ground, without motion references."""

from isaaclab.managers import SceneEntityCfg, TerminationTermCfg
from isaaclab.utils import configclass

import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp
from rl_training.assets.deeprobotics import DEEPROBOTICS_S10_PRECONVERTED_CFG
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_m20.rough_env_cfg import (
    DeeproboticsM20RoughEnvCfg,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_m20.agents.rsl_rl_ppo_cfg import (
    DeeproboticsM20RoughPPORunnerCfg,
)


@configclass
class DeeproboticsS10FlatM20EnvCfg(DeeproboticsM20RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = DEEPROBOTICS_S10_PRECONVERTED_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.num_envs = 4096
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.terrain.max_init_terrain_level = None
        self.scene.height_scanner = None
        self.observations.critic.height_scan = None
        self.sim.dt = 0.0025
        self.decimation = 8
        self.sim.render_interval = self.decimation
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.contact_forces.history_length = self.decimation
        self.episode_length_s = 20.0

        # Preserve S10 policy order and zero wheel-angle slots in both networks.
        for group in (self.observations.policy, self.observations.critic):
            group.joint_pos.func = mdp.s10_joint_pos_rel
            group.joint_pos.params = {
                "asset_cfg": SceneEntityCfg("robot", joint_names=self.joint_names, preserve_order=True),
                "wheel_count": 4,
            }
            group.joint_vel.params["asset_cfg"] = SceneEntityCfg(
                "robot", joint_names=self.joint_names, preserve_order=True
            )
            group.base_ang_vel.scale = 0.25
            group.joint_vel.scale = 0.05
            group.enable_corruption = False

        # Establish nominal skill first; PPO action exploration remains enabled.
        for actuator in self.scene.robot.actuators.values():
            actuator.min_delay = actuator.max_delay = 0
        for name in (
            "randomize_rigid_body_material", "randomize_rigid_body_mass",
            "randomize_rigid_body_mass_base", "randomize_rigid_body_inertia",
            "randomize_com_positions", "randomize_actuator_gains",
            "randomize_apply_external_force_torque", "randomize_push_robot",
        ):
            setattr(self.events, name, None)
        self.events.randomize_reset_base.params = {
            name: {axis: (0.0, 0.0) for axis in ("x", "y", "z", "roll", "pitch", "yaw")}
            for name in ("pose_range", "velocity_range")
        }
        self.events.randomize_reset_joints.params = {
            "position_range": (1.0, 1.0), "velocity_range": (0.0, 0.0)
        }

        # Flat ground cannot advance a terrain-driven reward multiplier.
        self.curriculum.terrain_levels = None
        self.curriculum.command_levels = None
        self.curriculum.gait_level = None
        mdp.update_gait_level_from_terrain_mean(3.0)  # effective multiplier = 1
        self.terminations.terrain_out_of_bounds = None
        self.terminations.illegal_contact = TerminationTermCfg(
            func=mdp.illegal_contact,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["base_link"]), "threshold": 1.0},
        )

        # Keep verified pure-turn/side gates and all M20 reward weights, including gait terms.
        self.rewards.stand_still.func = mdp.stand_still_without_cmd
        self.rewards.stand_still.params["command_threshold"] = 0.06
        self.rewards.hipx_joint_pos_penalty.func = mdp.joint_pos_penalty_except_turn_side_cmd
        self.disable_zero_weight_rewards()

        # Keep M20 ranges and sampling proportions, but request yaw rate directly.
        self.commands.base_velocity.heading_command = False
        self.commands.base_velocity.rel_heading_envs = 0.0
        self.commands.base_velocity.debug_vis = False


@configclass
class DeeproboticsS10FlatM20PPORunnerCfg(DeeproboticsM20RoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "s10_flat_m20_20260913"
        self.max_iterations = 800
        self.save_interval = 100
        self.seed = 42
        self.resume = False
