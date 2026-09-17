"""TurnStop R2: graded lifting, leg regularization and explicit long-stop sequences."""
import torch
from isaaclab.envs.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass
from .flat_turn_stop_env_cfg import DeeproboticsS10FlatTurnStopEnvCfg, DeeproboticsS10FlatTurnStopPPORunnerCfg
from rl_training.tasks.manager_based.locomotion.velocity.mdp import s10_turn_stop_round2_rewards as behavior


def sample_motion(n, device):
    """Continuous signed magnitudes, retaining full ranges and low-speed coverage."""
    r = torch.rand(n, 8, device=device)
    sign = torch.where(r[:, :3] < .5, -1., 1.)
    magnitude = r[:, 3:6]*r.new_tensor([2., 1., 2.])
    magnitude[:, 0] = torch.where(r[:, 6] < .25, .15+.35*r[:, 3],
        torch.where(r[:, 6] < .5, 1.5+.5*r[:, 3], magnitude[:, 0]))
    magnitude[:, 1:] = torch.where(r[:, 7:8] < .6, .15+.35*r[:, 4:6], magnitude[:, 1:])
    return sign*magnitude


class TurnStopSequenceCommand(UniformVelocityCommand):
    """Reuse native heading/clock handling; 35% of episodes follow a 60s sequence."""
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.sequence_type = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        self.sequence_step = torch.zeros_like(self.sequence_type)
        self.sequence_phase = torch.zeros_like(self.sequence_type)
        self.skip_reset_step = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.first = torch.zeros(self.num_envs, 3, device=self.device)
        self.second = torch.zeros_like(self.first)

    def reset(self, env_ids=None):
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else torch.as_tensor(env_ids, device=self.device)
        reset_buf = getattr(self._env, "reset_buf", torch.zeros(self.num_envs, dtype=torch.bool, device=self.device))
        from_step = reset_buf[ids] & (self._env.episode_length_buf[ids] > 0)
        self.skip_reset_step[ids] = from_step
        self.sequence_step[ids] = 0
        assigned = torch.rand(len(ids), device=self.device) < self.cfg.sequence_fraction
        self.sequence_type[ids] = torch.where(assigned, torch.randint(0, 4, (len(ids),), device=self.device), -1)
        motion = sample_motion(len(ids), self.device)
        first, second = torch.zeros_like(motion), torch.zeros_like(motion)
        kinds = self.sequence_type[ids]
        # 0: forward/back -> side; 1: side reversal; 2: side -> yaw; 3: yaw -> side.
        first[:, 0] = torch.where(kinds == 0, motion[:, 0], 0.)
        first[:, 1] = torch.where((kinds == 1) | (kinds == 2), motion[:, 1], 0.)
        first[:, 2] = torch.where(kinds == 3, motion[:, 2], 0.)
        second[:, 1] = torch.where(kinds != 2, torch.where(kinds == 1, -motion[:, 1], motion[:, 1]), 0.)
        second[:, 2] = torch.where(kinds == 2, motion[:, 2], 0.)
        self.first[ids], self.second[ids] = first, second
        result = super().reset(ids)
        # CommandManager.compute(dt) follows reset in the same already-completed step.
        self.time_left[ids[from_step]] += self._env.step_dt
        self._write_sequence()
        return result

    def _resample_command(self, env_ids):
        # Keep native heading target/flags for the eligible yaw/mixed branches.
        super()._resample_command(env_ids)
        n = len(env_ids)
        motion = sample_motion(n, self.device)
        category = torch.bucketize(torch.rand(n, device=self.device), motion.new_tensor([.15, .35, .60, .80]))
        result = torch.zeros_like(motion)
        for axis in range(3):
            result[:, axis] = torch.where(category == axis+1, motion[:, axis], 0.)
        # XY, X-yaw, Y-yaw and XYZ mixed samples have equal probability.
        patterns = torch.tensor([[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]], device=self.device)
        mixed = motion*patterns[torch.randint(0, 4, (n,), device=self.device)]
        result = torch.where((category == 4)[:, None], mixed, result)
        self.vel_command_b[env_ids] = result
        self.is_standing_env[env_ids] = category == 0
        has_yaw = result[:, 2] != 0
        self.is_heading_env[env_ids] &= has_yaw
        self._write_sequence()

    def _write_sequence(self):
        # Integer physical-control ticks prevent accumulated float-clock drift.
        edges = torch.tensor([3, 9, 15, 47, 57], device=self.device)/self._env.step_dt
        phase = torch.bucketize(self.sequence_step, edges.round().long(), right=True)
        self.sequence_phase.copy_(phase)
        cmd = torch.where((phase == 1)[:, None], self.first,
              torch.where(((phase == 2) | (phase == 4))[:, None], self.second, 0.))
        selected = self.sequence_type >= 0
        self.vel_command_b[selected] = cmd[selected]
        self.is_heading_env[selected] = False
        self.is_standing_env[selected] = (cmd[selected] == 0).all(dim=1)

    def _update_command(self):
        super()._update_command()
        self._write_sequence()

    def compute(self, dt):
        self.sequence_step.add_((~self.skip_reset_step).long())
        self.skip_reset_step.zero_()
        super().compute(dt)


@configclass
class TurnStopSequenceCommandCfg(UniformVelocityCommandCfg):
    class_type: type = TurnStopSequenceCommand
    sequence_fraction: float = .35


@configclass
class DeeproboticsS10FlatTurnStopRound2EnvCfg(DeeproboticsS10FlatTurnStopEnvCfg):
    turn_stop_round2: bool = True
    lift_level: int = 0

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 60.
        old = self.commands.base_velocity
        self.commands.base_velocity = TurnStopSequenceCommandCfg(
            asset_name="robot", resampling_time_range=(10., 10.),
            heading_command=old.heading_command, heading_control_stiffness=old.heading_control_stiffness,
            rel_heading_envs=old.rel_heading_envs, rel_standing_envs=0., debug_vis=False,
            ranges=UniformVelocityCommandCfg.Ranges(lin_vel_x=(-2., 2.), lin_vel_y=(-1., 1.),
                ang_vel_z=(-2., 2.), heading=(-torch.pi, torch.pi)))
        legs = SceneEntityCfg("robot", joint_names=self.leg_joint_names, preserve_order=True)
        for name in ("hipx_joint_pos_penalty", "hipy_joint_pos_penalty", "knee_joint_pos_penalty", "stand_still"):
            setattr(self.rewards, name, None)
        self.rewards.posture_envelope = RewardTermCfg(func=behavior.posture_envelope, weight=-2.,
            params=dict(asset_cfg=legs, command_name="base_velocity",
                allowed_deviation=[.15, .30, .45]*4, stop_ratio=.25))
        for name, order, weight in (("action_rate_l2", 1, -.01), ("action_smooth_l2", 2, -.025)):
            setattr(self.rewards, name, RewardTermCfg(func=behavior.LegActionChange, weight=weight,
                params=dict(command_name="base_velocity", action_term_name="joint_pos", order=order, minimum_ratio=.25)))
        diagonal = ["fl_wheel", "hr_wheel", "fr_wheel", "hl_wheel"]
        self.rewards.diagonal_turn_gait = None
        self.rewards.dense_lift = RewardTermCfg(func=behavior.DenseDiagonalLift, weight=1., params=dict(
            command_name="base_velocity", sensor_cfg=SceneEntityCfg("contact_forces", body_names=diagonal, preserve_order=True),
            asset_cfg=SceneEntityCfg("robot", body_names=diagonal, preserve_order=True),
            heights=(.01, .015, .02, .025), unload_scale=35., support_scale=30.,
            unload_weight=.2, height_weight=.4, coordination_weight=.4,
            progress_exchange_bonus=.1, strict_exchange_bonus=.2))


@configclass
class DeeproboticsS10FlatTurnStopRound2PPORunnerCfg(DeeproboticsS10FlatTurnStopPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "s10_flat_turn_stop_round2_20260914"
        self.max_iterations = 1000
