"""Dense, state-based lifting and leg-only regularization for S10 TurnStop R2."""
import torch
from isaaclab.managers import ManagerTermBase
from .s10_turn_stop_rewards import _record, DiagonalTurnGait, stop_requested


def component_strength(command, lateral_deadzone=.03, lateral_full=.15,
                       yaw_deadzone=.05, yaw_full=.25):
    """Separate physical-unit ramps; OR composition never double-counts mixed commands."""
    y = ((command[:, 1].abs()-lateral_deadzone)/(lateral_full-lateral_deadzone)).clamp(0, 1)
    w = ((command[:, 2].abs()-yaw_deadzone)/(yaw_full-yaw_deadzone)).clamp(0, 1)
    x = torch.maximum(y, w)
    return x.square()*(3-2*x)


def posture_envelope(env, asset_cfg, allowed_deviation, command_name, stop_ratio=.25):
    data = env.scene[asset_cfg.name].data
    error = (data.joint_pos[:, asset_cfg.joint_ids]-data.default_joint_pos[:, asset_cfg.joint_ids]).abs()
    excess = (error-error.new_tensor(allowed_deviation)).clamp_min(0).amax(dim=1)
    _record(env, posture_excess_sum=excess)
    scale = torch.where(stop_requested(env.command_manager.get_command(command_name)), stop_ratio, 1.)
    return scale*excess.square()


class LegActionChange(ManagerTermBase):
    """Normalized policy-action differences; reuse ActionManager history, mask reset age."""
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        from .rewards import _get_action_term_slice
        self.indices = _get_action_term_slice(env, cfg.params["action_term_name"])
        if self.indices.stop-self.indices.start != 12:
            raise ValueError("S10 smoothing must resolve exactly the 12 leg actions")
        self.previous_previous = torch.zeros(env.num_envs, 12, device=env.device)
        self.age = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.age[ids] = 0
        self.previous_previous[ids] = 0

    def __call__(self, env, command_name, action_term_name, order, minimum_ratio=.25):
        now = env.action_manager.action[:, self.indices]
        previous = env.action_manager.prev_action[:, self.indices]
        delta = now-previous if order == 1 else now-2*previous+self.previous_previous
        valid = self.age >= order
        strength = component_strength(env.command_manager.get_command(command_name))
        scale = 1-(1-minimum_ratio)*strength
        cost = delta.square().sum(dim=1)*valid*scale
        self.previous_previous.copy_(previous)
        self.age.add_(1)
        if order == 1:
            _record(env, lift_gate_samples=strength > 0, lift_strength_sum=strength,
                    leg_smoothing_scale_sum=scale)
        return cost


class DenseDiagonalLift(ManagerTermBase):
    """Physical progress selects a diagonal; no unobserved periodic clock or phase input."""
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.strict = DiagonalTurnGait(cfg, env)
        self.selected = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.age = torch.zeros(env.num_envs, device=env.device)
        self.signature = torch.zeros_like(self.selected)
        self.soft_previous = torch.zeros_like(self.selected)
        self.soft_age = torch.zeros_like(self.age)
        self.soft_last = torch.zeros_like(self.selected)
        self.soft_since = torch.zeros_like(self.age)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.strict.reset(env_ids)
        for x in (self.selected, self.age, self.signature, self.soft_previous,
                  self.soft_age, self.soft_last, self.soft_since):
            x[ids] = 0

    def __call__(self, env, command_name, sensor_cfg, asset_cfg,
                 heights=(.01, .015, .02, .025), unload_scale=35., support_scale=30.,
                 unload_weight=.2, height_weight=.4, coordination_weight=.4,
                 progress_exchange_bonus=.1, strict_exchange_bonus=.2):
        command = env.command_manager.get_command(command_name)
        strength = component_strength(command)
        gate = strength > 0
        signature = command[:, 1].sign().long()*3+command[:, 2].sign().long()
        self.reset((~gate | (signature != self.signature)).nonzero(as_tuple=False).flatten())
        self.signature.copy_(signature)
        data = env.scene[asset_cfg.name].data
        forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w_history[:, :, sensor_cfg.body_ids]
        height = data.body_pos_w[:, asset_cfg.body_ids, 2]-env.scene.env_origins[:, 2:3]-.081
        level = int(getattr(env, "s10_lift_level", getattr(env.cfg, "lift_level", 0)))
        target = heights[level]
        unload = torch.exp(-forces.norm(dim=-1).mean(dim=1)/unload_scale)
        support = (forces[..., 2].mean(dim=1)/support_scale).clamp(0, 1)
        raised = (height/target).clamp(0, 1)
        # For each candidate, require graded support from BOTH opposite wheels.
        u, h, c = [], [], []
        for swing, stance in ((slice(0, 2), slice(2, 4)), (slice(2, 4), slice(0, 2))):
            bearing = support[:, stance].amin(dim=1)
            pair = unload[:, swing]*raised[:, swing]
            u.append(bearing*unload[:, swing].mean(dim=1))
            h.append(bearing*pair.mean(dim=1))
            c.append(bearing*pair.amin(dim=1))
        u, h, c = (torch.stack(x, dim=1) for x in (u, h, c))
        score = unload_weight*u+height_weight*h+coordination_weight*c
        choice = score.argmax(dim=1)
        index = choice[:, None]
        u, h, c = (x.gather(1, index).squeeze(1) for x in (u, h, c))
        # Start the dwell limit once a pair shows physical progress, not at command onset.
        progressed = (h > .1) & gate
        changed = progressed & (choice+1 != self.selected)
        self.age.copy_(torch.where(changed, 0., self.age+env.step_dt))
        self.selected.copy_(torch.where(progressed, choice+1, self.selected))
        dwell = torch.where(self.selected != 0, (1-(self.age-.4)/.2).clamp(0, 1), 1.)
        upright = (-data.projected_gravity_b[:, 2]).clamp(0, 1).square()
        actual = torch.cat((data.root_lin_vel_b[:, :2], data.root_ang_vel_b[:, 2:3]), dim=1)
        active = command.abs() > command.new_tensor([.03, .03, .05])
        response = torch.where(active, (actual*command/command.square().clamp_min(1e-6)).clamp(0, 1), 1.).amin(dim=1)
        tracking = response*torch.exp(-((actual-command)/command.new_tensor([.25, .25, .5])).square().sum(dim=1))
        # Early progress remains learnable at zero response, but moving correctly pays more.
        common = strength*dwell*upright*(.25+.75*tracking)
        overshoot = ((height-1.5*target).clamp_min(0)/target).square().mean(dim=1)
        parts = [common*unload_weight*u, common*height_weight*h,
                 common*coordination_weight*c, -.1*strength*overshoot]

        supported = forces[..., 2].amin(dim=1) > 5.
        air = (forces.norm(dim=-1).amax(dim=1) < 5.) & (height >= target)
        phase = torch.where(gate & supported[:, 2:].all(dim=1) & air[:, :2].all(dim=1), 1,
                 torch.where(gate & supported[:, :2].all(dim=1) & air[:, 2:].all(dim=1), 2, 0))
        self.soft_age.copy_(torch.where(phase == self.soft_previous, self.soft_age+env.step_dt, env.step_dt))
        self.soft_previous.copy_(phase)
        self.soft_since.add_(env.step_dt)
        qualified = (phase != 0) & (self.soft_age >= .08-1e-6)
        accepted = qualified & (phase != self.soft_last)
        exchange = accepted & (self.soft_last != 0) & (self.soft_since <= 1.2)
        self.soft_last.copy_(torch.where(accepted, phase, self.soft_last))
        self.soft_since.masked_fill_(accepted, 0)
        progress_bonus = progress_exchange_bonus*exchange*strength*tracking/env.step_dt
        strict_bonus = self.strict(env, command_name, sensor_cfg, asset_cfg,
            lateral_threshold=.03, yaw_threshold=.05, full_command_tracking=True,
            exchange_bonus=strict_exchange_bonus, support_bonus=0.)
        _record(env, lift_eligible_samples=gate, lift_unload_rate=parts[0], lift_height_rate=parts[1],
                lift_coordination_rate=parts[2], lift_overshoot_rate=parts[3],
                lift_progress_exchange_rate=progress_bonus, lift_strict_exchange_rate=strict_bonus,
                lift_progress_samples=qualified, lift_progress_exchanges=exchange,
                lift_wheel_clearance_sum=height.clamp_min(0).sum(dim=1)*gate,
                lift_height_target_sum=gate*target)
        return sum(parts)+progress_bonus+strict_bonus
