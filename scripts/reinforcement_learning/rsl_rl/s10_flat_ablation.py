"""A/B/C/D flat-only reward and command overrides; inherited mechanics stay intact."""
import torch
from isaaclab.managers import RewardTermCfg
from rl_training.tasks.manager_based.locomotion.velocity.mdp.commands import UniformThresholdVelocityCommand
from s10_flat_acceptance import acceptance_cases


def zero_velocity_cost(env, scale=.05):
    data = env.scene["robot"].data
    zero = env.command_manager.get_command("base_velocity").abs().amax(-1) <= 1e-6
    return zero*(data.root_lin_vel_b[:, :2].norm(dim=-1)+data.root_ang_vel_b[:, 2].abs())/scale


def precise_tracking(env, command_name, std, axis):
    command = env.command_manager.get_command(command_name)
    data = env.scene["robot"].data
    velocity = torch.cat((data.root_lin_vel_b[:, :2], data.root_ang_vel_b[:, 2:3]), -1)
    error = velocity[:, axis]-command[:, axis]
    scale = (.4*command[:, axis].abs()).clamp_min(.1)
    narrow = torch.exp(-(error/scale).square().sum(-1))
    original = torch.exp(-error.square().sum(-1)/std**2)
    return torch.where(command.abs().amax(-1) > 1e-6, narrow, original)


class TransitionCommands(UniformThresholdVelocityCommand):
    """7 s slots preserve 2 s braking + 5 s hold; transitions occur from the first rollout."""
    stop_probability = .25

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.targets = torch.tensor([c["first"] for c in acceptance_cases()
                                    if c["kind"] in ("core", "combination", "regression")], device=self.device)
        self.sample_counts = torch.zeros(len(self.targets)+1, dtype=torch.long, device=self.device)
        self.stop_from_counts = torch.zeros_like(self.sample_counts)

    def _resample_command(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device)
        if not len(ids):
            return
        old = self.vel_command_b[ids].clone()
        phase = self.command_counter[ids] % 4
        pick = torch.randint(len(self.targets), (len(ids),), device=self.device)
        # First batch guarantees every direction; subsequent resets retain random coverage.
        pick = torch.where(self.command_counter[ids] == 0, ids % len(self.targets), pick)
        target = self.targets[pick].clone()
        reverse = phase == 1
        target[reverse] = -old[reverse]
        target[:, 0].clamp_(min=-1.)
        # Draw in every group, including A/B/D, so C changes coverage only, not RNG consumption.
        stop_draw = torch.rand(len(ids), device=self.device)
        zero = ((phase == 0) & (ids%5 == 0)) | (phase == 3) | (reverse & (stop_draw < self.stop_probability))
        target[zero] = 0
        self.vel_command_b[ids] = target
        self.is_standing_env[ids] = False
        self.is_heading_env[ids] = False
        for values, counts in ((target, self.sample_counts), (old[zero], self.stop_from_counts)):
            if len(values):
                closest = (values[:,None]-self.targets[None]).square().sum(-1).argmin(-1)+1
                closest[values.abs().amax(-1) <= 1e-6] = 0
                counts.add_(torch.bincount(closest, minlength=len(counts)))


class MoreStopCommands(TransitionCommands):
    stop_probability = .75


def configure_ablation(cfg, variant):
    if variant not in "ABCD" or len(variant) != 1:
        raise ValueError("Expected A, B, C or D")
    cfg.commands.base_velocity.class_type = MoreStopCommands if variant == "C" else TransitionCommands
    cfg.commands.base_velocity.resampling_time_range = (7., 7.)
    cfg.commands.base_velocity.heading_command = False
    cfg.rewards.zero_velocity_cost = RewardTermCfg(func=zero_velocity_cost, weight=-1., params={"scale":.05})
    if variant == "B":
        for name, axis in (("track_lin_vel_xy_exp", [0,1]), ("track_ang_vel_z_exp", [2])):
            term = getattr(cfg.rewards, name)
            term.func = precise_tracking
            term.params["axis"] = axis
