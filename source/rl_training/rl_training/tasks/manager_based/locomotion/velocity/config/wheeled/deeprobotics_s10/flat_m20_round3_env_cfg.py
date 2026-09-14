"""Round 3: fixed PPO step size; a single bounded zero-command body cost."""
import torch
from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass
from .flat_m20_round2_env_cfg import DeeproboticsS10FlatM20Round2AEnvCfg, DeeproboticsS10FlatM20Round2PPORunnerCfg


def residual_cost(command, velocity):
    scaled = velocity / velocity.new_tensor([.02, .02, .03])
    absolute = scaled.abs()
    huber = torch.where(absolute <= 1., .5 * scaled.square(), absolute - .5)
    bounded = huber / (1. + huber)
    return (command == 0).all(-1) * (bounded * bounded.new_tensor([1., 1., .5])).sum(-1)


def zero_body_residual(env, command_name="base_velocity"):
    # Same native fields/reference point and body frame as both retained tracking terms.
    data = env.scene["robot"].data
    velocity = torch.cat((data.root_lin_vel_b[:, :2], data.root_ang_vel_b[:, 2:3]), -1)
    return residual_cost(env.command_manager.get_command(command_name), velocity)


@configclass
class DeeproboticsS10FlatM20Round3ControlEnvCfg(DeeproboticsS10FlatM20Round2AEnvCfg):
    pass


@configclass
class DeeproboticsS10FlatM20Round3ResidualEnvCfg(DeeproboticsS10FlatM20Round3ControlEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.zero_body_residual = RewardTermCfg(func=zero_body_residual, weight=-1.)


@configclass
class DeeproboticsS10FlatM20Round3PPORunnerCfg(DeeproboticsS10FlatM20Round2PPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "s10_flat_m20_round3_20260913"
        self.max_iterations = 400
        self.save_interval = 50
        self.algorithm.learning_rate = 3e-5
        self.algorithm.schedule = "fixed"
