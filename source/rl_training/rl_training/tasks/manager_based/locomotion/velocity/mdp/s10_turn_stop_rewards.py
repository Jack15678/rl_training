"""S10 flat turning and stopping; physical measurements stay on the reward side."""
from __future__ import annotations

import torch
from isaaclab.managers import ManagerTermBase


def stop_requested(command, linear_threshold=0.03, yaw_threshold=0.05):
    """Use physical units and all three commands, independent of actual motion."""
    return (command[:, :2].norm(dim=1) < linear_threshold) & (command[:, 2].abs() < yaw_threshold)


def _record(env, **values):
    if not hasattr(env, "s10_turn_stop_metrics"):
        env.s10_turn_stop_metrics = {}
    env.s10_turn_stop_metrics.update({name: value.detach() for name, value in values.items()})


def stop_linear_velocity(env, command_name, asset_cfg, linear_threshold, yaw_threshold):
    mask = stop_requested(env.command_manager.get_command(command_name), linear_threshold, yaw_threshold)
    speed = env.scene[asset_cfg.name].data.root_lin_vel_b[:, :2].norm(dim=1)
    _record(env, stop_samples=mask, stop_xy_speed_sum=mask * speed)
    return mask * speed.square()


def stop_yaw_velocity(env, command_name, asset_cfg, linear_threshold, yaw_threshold):
    mask = stop_requested(env.command_manager.get_command(command_name), linear_threshold, yaw_threshold)
    speed = env.scene[asset_cfg.name].data.root_ang_vel_b[:, 2]
    _record(env, stop_yaw_speed_sum=mask * speed.abs())
    return mask * speed.square()


def stop_wheel_velocity(env, command_name, asset_cfg, linear_threshold, yaw_threshold):
    mask = stop_requested(env.command_manager.get_command(command_name), linear_threshold, yaw_threshold)
    # Actual measured velocity, never the action or the motor's velocity target.
    velocity = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
    _record(env, stop_wheel_abs_speed_sum=mask * velocity.abs().mean(dim=1))
    return mask * velocity.square().mean(dim=1)


def stop_leg_posture(env, command_name, asset_cfg, allowed_deviation, linear_threshold, yaw_threshold):
    mask = stop_requested(env.command_manager.get_command(command_name), linear_threshold, yaw_threshold)
    data = env.scene[asset_cfg.name].data
    deviation = (data.joint_pos[:, asset_cfg.joint_ids] - data.default_joint_pos[:, asset_cfg.joint_ids]).abs()
    allowance = deviation.new_tensor(allowed_deviation)
    if len(allowed_deviation) != deviation.shape[1] or any(value < 0 for value in allowed_deviation):
        raise ValueError("Posture allowances must be nonnegative and match the ordered leg joints")
    return mask * (deviation - allowance).clamp_min(0).amax(dim=1).square()


class StopPoseMotion(ManagerTermBase):
    """Penalize pose travel from the first stop step, with no return-to-anchor incentive.

    Summed over a stop segment, planar/yaw travel bounds its endpoint drift. A
    fresh pose after reset is not a movement sample. No stillness/grace gate is used.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.previous_xy = torch.zeros(env.num_envs, 2, device=env.device)
        self.previous_yaw = torch.zeros(env.num_envs, device=env.device)
        self.valid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        self.valid[slice(None) if env_ids is None else env_ids] = False

    def __call__(self, env, command_name, asset_cfg, linear_threshold, yaw_threshold,
                 position_scale=0.1, heading_scale=0.2):
        if position_scale <= 0 or heading_scale <= 0:
            raise ValueError("Pose travel scales must be positive")
        data = env.scene[asset_cfg.name].data
        xy, yaw = data.root_pos_w[:, :2], data.heading_w
        mask = stop_requested(env.command_manager.get_command(command_name), linear_threshold, yaw_threshold)
        mask = mask & self.valid
        distance = (xy - self.previous_xy).norm(dim=1) * mask
        angle = torch.atan2(torch.sin(yaw - self.previous_yaw), torch.cos(yaw - self.previous_yaw)).abs() * mask
        self.previous_xy.copy_(xy)
        self.previous_yaw.copy_(yaw)
        self.valid.fill_(True)
        _record(env, stop_path_m=distance, stop_yaw_path_rad=angle)
        # RewardManager multiplies rates by step_dt: the integral is actual travel.
        return (distance / position_scale + angle / heading_scale) / env.step_dt


class DiagonalTurnGait(ManagerTermBase):
    """Credit real FL+HR <-> FR+HL exchanges, coupled to correct yaw tracking.

    Ordered wheel bodies are [FL, HR, FR, HL]. Support must persist across every
    physics sample in the control step; both swing wheels must be unloaded AND
    clear of the flat plane. A permanently raised pair cannot keep earning credit.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.phase = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.last_phase = torch.zeros_like(self.phase)
        self.age = torch.zeros(env.num_envs, device=env.device)
        self.since_exchange = torch.zeros_like(self.age)
        self.command_sign = torch.zeros_like(self.age)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        for value in (self.phase, self.last_phase, self.age, self.since_exchange, self.command_sign):
            value[ids] = 0

    def __call__(self, env, command_name, sensor_cfg, asset_cfg, wheel_radius=0.081,
                 clearance=0.025, support_force=5.0, air_force=1.0,
                 min_phase_seconds=0.08, max_phase_seconds=0.6, max_exchange_seconds=1.2,
                 linear_threshold=0.5, yaw_threshold=0.05, exchange_bonus=0.2, support_bonus=0.1,
                 lateral_threshold=None, full_command_tracking=False):
        command = env.command_manager.get_command(command_name)
        gate = (command[:, :2].norm(dim=1) < linear_threshold) & (command[:, 2].abs() > yaw_threshold)
        sign = command[:, 2].sign()
        if lateral_threshold is not None:
            gate = (command[:, 1].abs() > lateral_threshold) | (command[:, 2].abs() > yaw_threshold)
            sign = command[:, 1].sign()*3+command[:, 2].sign()
        self.reset((~gate | (sign != self.command_sign)).nonzero(as_tuple=False).flatten())
        self.command_sign.copy_(sign)
        data = env.scene[asset_cfg.name].data
        forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
        height = data.body_pos_w[:, asset_cfg.body_ids, 2] - env.scene.env_origins[:, 2:3] - wheel_radius
        if forces.shape[2] != 4 or height.shape[1] != 4:
            raise ValueError("Diagonal gait needs exactly four ordered wheel bodies")
        supported = forces[..., 2].amin(dim=1) > support_force
        airborne = (forces.norm(dim=-1).amax(dim=1) < air_force) & (height >= clearance)
        a = supported[:, :2].all(dim=1) & airborne[:, 2:].all(dim=1)
        b = supported[:, 2:].all(dim=1) & airborne[:, :2].all(dim=1)
        phase = torch.where(gate & a, 1, torch.where(gate & b, 2, 0))
        self.age.copy_(torch.where(phase == self.phase, self.age + env.step_dt, env.step_dt))
        self.phase.copy_(phase)
        self.since_exchange.add_(env.step_dt)
        qualified = (phase != 0) & (self.age >= min_phase_seconds - 1e-6)
        new_phase = qualified & (phase != self.last_phase)
        exchange = new_phase & (self.last_phase != 0) & (self.since_exchange <= max_exchange_seconds)
        self.last_phase.copy_(torch.where(new_phase, phase, self.last_phase))
        self.since_exchange.masked_fill_(new_phase, 0)

        actual_yaw = data.root_ang_vel_b[:, 2]
        target = command[:, 2]
        # Exactly zero/reversed yaw earns no gait reward, even for perfect leg motion.
        response = (actual_yaw * target / target.square().clamp_min(1e-6)).clamp(0, 1)
        yaw_scale = (0.5 * target.abs()).clamp_min(0.1)
        tracking = response * torch.exp(-((actual_yaw - target) / yaw_scale).square())
        tracking *= torch.exp(-(data.root_lin_vel_b[:, :2] - command[:, :2]).square().sum(dim=1) / 0.15**2)
        if full_command_tracking:
            actual = torch.cat((data.root_lin_vel_b[:, :2], data.root_ang_vel_b[:, 2:3]), dim=1)
            active = command.abs() > command.new_tensor([.03, .03, .05])
            response = torch.where(active, (actual*command/command.square().clamp_min(1e-6)).clamp(0, 1), 1.).amin(dim=1)
            tracking = response*torch.exp(-((actual-command)/command.new_tensor([.15, .15, .25])).square().sum(dim=1))
        support = qualified & (self.since_exchange <= max_phase_seconds)
        reward = (exchange_bonus * exchange / env.step_dt + support_bonus * support) * tracking
        _record(env, turn_samples=gate, diagonal_support_samples=qualified,
                diagonal_exchanges=exchange, tracking_diagonal_exchanges=exchange * tracking,
                turn_yaw_error_sq_sum=gate * (actual_yaw - target).square())
        return reward
