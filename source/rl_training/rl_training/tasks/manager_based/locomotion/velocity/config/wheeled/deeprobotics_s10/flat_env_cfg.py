"""Independent 57D flat experiment; retain General rewards and S10 dynamics."""

from isaaclab.utils import configclass

import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp

from .general_env_cfg import DeeproboticsS10General57DEnvCfg
from .agents.rsl_rl_ppo_cfg import DeeproboticsS10General57DPPORunnerCfg


@configclass
class DeeproboticsS10Flat57DEnvCfg(DeeproboticsS10General57DEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # 5 ms produced wheel PD oscillation even with zero wheel targets.
        self.sim.dt = 0.0025
        self.decimation = 8
        self.sim.render_interval = self.decimation
        for actuator in self.scene.robot.actuators.values():
            actuator.max_delay = 2  # DelayedPD counts physics steps: retain 5 ms maximum.
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.terrain.max_init_terrain_level = None
        self.terminations.terrain_out_of_bounds = None
        self.curriculum.terrain_levels = None
        self.curriculum.command_levels = None
        self.episode_length_s = 30.0
        # No useful terrain information on a physical plane; actor remains 57D.
        self.observations.critic.height_scan = None
        self.scene.height_scanner = None
        # The base ray remains for inherited posture rewards, never actor input.
        command = self.commands.base_velocity
        command.ranges.lin_vel_x = (-0.5, 0.5)
        command.ranges.lin_vel_y = (-0.5, 0.5)
        command.ranges.ang_vel_z = (-0.5, 0.5)
        command.rel_zero_vel_envs = 0.15
        command.rel_only_lin_x_envs = 0.15
        command.rel_only_lin_y_envs = 0.25
        command.rel_only_ang_z_envs = 0.20
        command.rel_positive_lin_x_envs = 0.10
        command.positive_lin_x_range = (0.5, 2.0)
        command.resampling_time_range = (5.0, 8.0)
        command.debug_vis = False
        # The inherited term only checks linear command magnitude and penalizes every pure-yaw command.
        self.rewards.stand_still.func = mdp.stand_still_without_cmd
        self.rewards.stand_still.params["command_threshold"] = 0.06
        self.rewards.hipx_joint_pos_penalty.func = mdp.joint_pos_penalty_except_turn_side_cmd
        # B0/B1 start at nominal dynamics; expand randomization in a later experiment.
        for name in (
            "randomize_rigid_body_material", "randomize_rigid_body_mass",
            "randomize_rigid_body_mass_base", "randomize_rigid_body_inertia",
            "randomize_com_positions", "randomize_actuator_gains",
            "randomize_apply_external_force_torque", "randomize_push_robot",
        ):
            setattr(self.events, name, None)


@configclass
class DeeproboticsS10Flat57DPPORunnerCfg(DeeproboticsS10General57DPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "s10_flat_20260906"
        self.max_iterations = 500
        self.save_interval = 100
        self.seed = 42
