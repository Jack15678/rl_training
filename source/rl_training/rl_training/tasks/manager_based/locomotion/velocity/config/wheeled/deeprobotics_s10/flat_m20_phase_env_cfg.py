"""Native M20 Flat with phase and explicit reward variants B/C/D/E."""

from isaaclab.managers import ObservationTermCfg, RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from rl_training.tasks.manager_based.locomotion.velocity import mdp
from rl_training.tasks.manager_based.locomotion.velocity.mdp.s10_turn_stop_round2_rewards import LegActionChange
from .flat_m20_native_env_cfg import DeeproboticsS10FlatM20NativeEnvCfg, DeeproboticsS10FlatM20NativePPORunnerCfg


def phase_turn_side(env, asset_cfg: SceneEntityCfg, cycle_time: float):
    """Existing phase trajectory, enabled for lateral/yaw components including mixtures."""
    reward = mdp.phase_foot_trajectory_exp(
        env, command_name="base_velocity", asset_cfg=asset_cfg, cycle_time=cycle_time,
        std=.05, phase_offsets=(0., 1., 1., 0.), gait_span=0., gait_psi=.06,
        gait_delta=0., stance_span=1., stand_ref_z_offset=0., velocity_weight=0.,
        use_gait_level=False,
    )
    command = env.command_manager.get_command("base_velocity")
    return reward * ((command[:, 1].abs() > .1) | (command[:, 2].abs() > .1))


@configclass
class DeeproboticsS10FlatM20PhaseAEnvCfg(DeeproboticsS10FlatM20NativeEnvCfg):
    phase_cycle_time: float = .6
    phase_group: str = "A"

    def __post_init__(self):
        super().__post_init__()
        self.sim.dt = .0025
        self.decimation = 8  # Approved S10 integration step; policy remains at 50 Hz.
        self.sim.render_interval = self.decimation
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.contact_forces.history_length = self.decimation
        for actuator in self.scene.robot.actuators.values():
            actuator.max_delay = 2  # Preserve the native maximum physical delay of 5 ms.
        for group in (self.observations.policy, self.observations.critic):
            group.phase = ObservationTermCfg(func=mdp.phase, params={"cycle_time": self.phase_cycle_time})


@configclass
class DeeproboticsS10FlatM20PhaseBEnvCfg(DeeproboticsS10FlatM20PhaseAEnvCfg):
    phase_group: str = "B"

    def __post_init__(self):
        super().__post_init__()
        wheels = SceneEntityCfg("robot", body_names=["fl_wheel", "fr_wheel", "hl_wheel", "hr_wheel"], preserve_order=True)
        legs = SceneEntityCfg("robot", joint_names=self.leg_joint_names, preserve_order=True)
        self.rewards.phase_foot_trajectory_exp = RewardTermCfg(
            func=phase_turn_side, weight=2., params={"asset_cfg": wheels, "cycle_time": self.phase_cycle_time})
        self.rewards.joint_pos_limits = RewardTermCfg(func=mdp.joint_pos_limits, weight=-1., params={"asset_cfg": legs})
        self.rewards.action_rate_l2 = RewardTermCfg(func=LegActionChange, weight=-.01,
            params=dict(command_name="base_velocity", action_term_name="joint_pos", order=1, minimum_ratio=.25))


@configclass
class DeeproboticsS10FlatM20PhaseCEnvCfg(DeeproboticsS10FlatM20PhaseBEnvCfg):
    phase_group: str = "C"

    def __post_init__(self):
        super().__post_init__()
        self.rewards.feet_air_time_ang_z_M20.params["use_gait_level"] = False


@configclass
class DeeproboticsS10FlatM20PhaseDEnvCfg(DeeproboticsS10FlatM20PhaseBEnvCfg):
    phase_group: str = "D"

    def __post_init__(self):
        super().__post_init__()
        self.rewards.rotation_gait_status.params["use_gait_level"] = False
        self.rewards.rotation_gait_symmetry.params["use_gait_level"] = False


@configclass
class DeeproboticsS10FlatM20PhaseEEnvCfg(DeeproboticsS10FlatM20PhaseDEnvCfg):
    """D plus lateral/yaw air-time and weak diagonal alignment, without duplicate landing rewards."""
    phase_group: str = "E"

    def __post_init__(self):
        super().__post_init__()
        wheels = ["fl_wheel", "fr_wheel", "hl_wheel", "hr_wheel"]
        self.rewards.rotation_gait_status = RewardTermCfg(
            func=mdp.phase_diagonal_lift, weight=2., params=dict(
                command_name="base_velocity", cycle_time=self.phase_cycle_time,
                gait_psi=.06, height_std=.03, command_threshold=.1,
                asset_cfg=SceneEntityCfg("robot", body_names=wheels, preserve_order=True),
                sensor_cfg=SceneEntityCfg("contact_forces", body_names=wheels, preserve_order=True)))
        self.rewards.rotation_gait_symmetry.weight = 0.
        self.rewards.track_ang_vel_z_exp.params["std"] = .35
        air = self.rewards.feet_air_time_ang_z_M20
        air.weight = 5.
        air.params.update(use_gait_level=False, lateral_cmd_threshold=.1, cmd_threshold=.1,
                          threshold=.15, foot_height_threshold=.01)
        # The native feet_air_time is the same landing-time signal without clearance.
        self.rewards.feet_air_time = None
        self.rewards.joint_mirror.params.update(
            use_gait_level=False, command_name="base_velocity", lateral_cmd_threshold=.1, yaw_cmd_threshold=.1)
        for name in ("hipx_joint_pos_penalty", "hipy_joint_pos_penalty", "knee_joint_pos_penalty"):
            term = getattr(self.rewards, name)
            term.func = mdp.joint_pos_penalty_except_turn_side_cmd
            term.params.update(include_mixed_commands=True, ang_cmd_threshold=.1, y_cmd_threshold=.1)
        legs = SceneEntityCfg("robot", joint_names=self.leg_joint_names, preserve_order=True)
        self.rewards.stand_still = RewardTermCfg(
            func=mdp.stand_still_without_cmd, weight=-1.,
            params=dict(command_name="base_velocity", command_threshold=.06, asset_cfg=legs))


@configclass
class DeeproboticsS10FlatM20PhasePPORunnerCfg(DeeproboticsS10FlatM20NativePPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "s10_flat_phase_20260917"
        self.max_iterations = 500
        self.save_interval = 100
