"""Explicit S10 adaptation of Native1000: diagonal turning and active stopping."""
from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from rl_training.tasks.manager_based.locomotion.velocity import mdp
from rl_training.tasks.manager_based.locomotion.velocity.mdp import s10_turn_stop_rewards as behavior
from .flat_m20_native_env_cfg import DeeproboticsS10FlatM20NativeEnvCfg, DeeproboticsS10FlatM20NativePPORunnerCfg


@configclass
class DeeproboticsS10FlatTurnStopEnvCfg(DeeproboticsS10FlatM20NativeEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.sim.dt = 0.0025
        self.decimation = 8  # S10 numerical integration; policy remains 50 Hz.
        self.sim.render_interval = self.decimation
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.contact_forces.history_length = self.decimation
        # Preserve the Native maximum physical delay (.005 s), now two substeps.
        for actuator in self.scene.robot.actuators.values():
            actuator.max_delay = 2

        stop = dict(command_name="base_velocity", linear_threshold=0.03, yaw_threshold=0.05)
        robot = SceneEntityCfg("robot")
        legs = SceneEntityCfg("robot", joint_names=self.leg_joint_names, preserve_order=True)
        wheels = SceneEntityCfg("robot", joint_names=self.wheel_joint_names, preserve_order=True)
        self.rewards.stand_still = RewardTermCfg(func=behavior.stop_leg_posture, weight=-0.5,
            params={**stop, "asset_cfg": legs, "allowed_deviation": [0.15, 0.30, 0.45] * 4})
        self.rewards.stop_linear_velocity = RewardTermCfg(func=behavior.stop_linear_velocity, weight=-5.0,
            params={**stop, "asset_cfg": robot})
        self.rewards.stop_yaw_velocity = RewardTermCfg(func=behavior.stop_yaw_velocity, weight=-2.0,
            params={**stop, "asset_cfg": robot})
        self.rewards.stop_wheel_velocity = RewardTermCfg(func=behavior.stop_wheel_velocity, weight=-0.02,
            params={**stop, "asset_cfg": wheels})
        self.rewards.stop_pose_motion = RewardTermCfg(func=behavior.StopPoseMotion, weight=-0.25,
            params={**stop, "asset_cfg": robot, "position_scale": 0.1, "heading_scale": 0.2})

        # Remove every old posture pull during stopping, even while still moving.
        # Permit hip-X motion in pure turns/sideways commands, as for hip-Y/knee.
        self.rewards.hipx_joint_pos_penalty.func = mdp.joint_pos_penalty_except_turn_side_cmd
        for name in ("hipx_joint_pos_penalty", "hipy_joint_pos_penalty", "knee_joint_pos_penalty"):
            getattr(self.rewards, name).params.update(stand_still_scale=1.0,
                stop_linear_threshold=0.03, stop_yaw_threshold=0.05, ang_cmd_threshold=0.05)

        # Independent term: do not turn on all gait_level-scaled penalties.
        self.rewards.rotation_gait_status = None
        self.rewards.rotation_gait_symmetry = None
        self.rewards.feet_air_time_ang_z_M20 = None
        diagonal_order = ["fl_wheel", "hr_wheel", "fr_wheel", "hl_wheel"]
        self.rewards.diagonal_turn_gait = RewardTermCfg(func=behavior.DiagonalTurnGait, weight=1.0,
            params=dict(command_name="base_velocity",
                sensor_cfg=SceneEntityCfg("contact_forces", body_names=diagonal_order, preserve_order=True),
                asset_cfg=SceneEntityCfg("robot", body_names=diagonal_order, preserve_order=True),
                wheel_radius=0.081, clearance=0.025, support_force=5.0, air_force=1.0,
                min_phase_seconds=0.08, max_phase_seconds=0.6, max_exchange_seconds=1.2,
                linear_threshold=0.5, yaw_threshold=0.05, exchange_bonus=0.2, support_bonus=0.1))


@configclass
class DeeproboticsS10FlatTurnStopPPORunnerCfg(DeeproboticsS10FlatM20NativePPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "s10_flat_turn_stop_20260914"
        self.max_iterations = 1000  # Additional updates after the explicit Native1000 resume.
