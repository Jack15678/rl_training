"""Round 2: fixed continuous command mixture and one slide-penalty ablation."""
import torch
from isaaclab.envs.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.utils import configclass
from .flat_m20_env_cfg import DeeproboticsS10FlatM20EnvCfg, DeeproboticsS10FlatM20PPORunnerCfg


def sample_commands(n, device, generator):
    """Signs are independent/equiprobable; low-speed samples remain continuous."""
    r = torch.rand((n, 9), device=device, generator=generator)
    category = torch.bucketize(r[:, 0], r.new_tensor([.2, .4, .65, .9]))
    signs = torch.where(r[:, 1:4] < .5, -1., 1.)
    magnitude = r[:, 4:7] * r.new_tensor([2., 1., 2.])
    # Pure forward/back: 25% low, 25% near maximum, 50% full range.
    magnitude[:, 0] = torch.where(r[:, 7] < .25, .15 + .35 * r[:, 4],
        torch.where(r[:, 7] < .5, 1.5 + .5 * r[:, 4], magnitude[:, 0]))
    # At least half low: 60% explicit low interval + 40% full range.
    magnitude[:, 1:] = torch.where(r[:, 7:8] < .6, .15 + .35 * r[:, 5:7], magnitude[:, 1:])
    pure = signs * magnitude
    command = torch.zeros((n, 3), device=device)
    for axis in range(3):
        command[:, axis] = torch.where(category == axis + 1, pure[:, axis], 0.)
    combination = (2 * r[:, 4:7] - 1) * r.new_tensor([2., 1., 2.])
    return torch.where((category == 4)[:, None], combination, command)


class Round2Command(UniformVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.generator = torch.Generator(device=self.device).manual_seed(env.cfg.seed)

    def reset(self, env_ids=None):
        # Post-training correction: the frozen A/B200 archive predates this fix.
        # RLEnv resets command clocks before compute(dt) in the SAME completed step.
        # Compensate only that reset step, so the new episode gets a full 10 s slot.
        ids = torch.arange(self._env.num_envs, device=self.device) if env_ids is None else torch.as_tensor(
            env_ids, dtype=torch.long, device=self.device)
        # reset_buf is first created by step(), after the initial reset.
        reset_buf = getattr(self._env, "reset_buf", torch.zeros(
            self._env.num_envs, dtype=torch.bool, device=self.device))
        from_step = reset_buf[ids] & (self._env.episode_length_buf[ids] > 0)
        extras = super().reset(ids)
        self.time_left[ids[from_step]] += self._env.step_dt
        return extras

    def _resample_command(self, env_ids):
        self.vel_command_b[env_ids] = sample_commands(len(env_ids), self.device, self.generator)
        self.is_standing_env[env_ids] = (self.vel_command_b[env_ids] == 0).all(-1)
        self.is_heading_env[env_ids] = False


@configclass
class Round2CommandCfg(UniformVelocityCommandCfg):
    class_type: type = Round2Command


@configclass
class DeeproboticsS10FlatM20Round2AEnvCfg(DeeproboticsS10FlatM20EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity = Round2CommandCfg(
            asset_name="robot", resampling_time_range=(10., 10.), heading_command=False,
            rel_standing_envs=0., rel_heading_envs=0., debug_vis=False,
            ranges=UniformVelocityCommandCfg.Ranges(lin_vel_x=(-2., 2.), lin_vel_y=(-1., 1.),
                ang_vel_z=(-2., 2.)))
        self.rewards.track_lin_vel_xy_exp.params["std"] = .35
        self.rewards.track_ang_vel_z_exp.params["std"] = .35


@configclass
class DeeproboticsS10FlatM20Round2BEnvCfg(DeeproboticsS10FlatM20Round2AEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.feet_slide_ang_z_cmd.weight = 0.


@configclass
class DeeproboticsS10FlatM20Round2PPORunnerCfg(DeeproboticsS10FlatM20PPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "s10_flat_m20_round2_20260913"
        self.max_iterations = 200
        self.algorithm.learning_rate = 1e-4
