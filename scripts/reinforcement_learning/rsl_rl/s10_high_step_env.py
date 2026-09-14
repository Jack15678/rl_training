"""Matched U2 ascent-and-hold task, using the existing S10 174D/16D interface."""
import numpy as np
import torch
import trimesh

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import EventTermCfg, ObservationTermCfg, RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from isaaclab.terrains import SubTerrainBaseCfg, TerrainGeneratorCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_from_euler_xyz, quat_mul
import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.step_env_cfg import DeeproboticsS10StepEnvCfg
from s10_high_step_reference import LedgeReference, stable_mask, hold_counter, upward_step_command, support_progress, contact_load, progress_phase
from s10_stairs_reference import POLICY_JOINT_NAMES, normalized_scores
from s10_flat_eval import actuator_effort_limits


def ensure_camera(prim_path, cfg, **kwargs):
    """Create the viewer camera alongside an ordinary scene Xform."""
    from pxr import UsdGeom
    import isaaclab.sim as sim_utils
    stage = sim_utils.get_current_stage()
    rig = UsdGeom.Xform.Define(stage, prim_path)
    sim_utils.standardize_xform_ops(rig.GetPrim())
    camera = UsdGeom.Camera.Define(stage, "/OmniverseKit_Persp")
    camera.CreateFocalLengthAttr(cfg.focal_length)
    camera.CreateHorizontalApertureAttr(cfg.horizontal_aperture)
    sim_utils.standardize_xform_ops(camera.GetPrim())
    return rig.GetPrim()


def matched_terrain(difficulty, cfg):
    ref = LedgeReference(cfg.reference_folder)
    shift = np.array([3., cfg.size[1]/2, 0.])
    meshes = []
    for box in ref.boxes:
        transform = trimesh.transformations.rotation_matrix(box["yaw"], [0, 0, 1])
        transform[:3, 3] = box["pos"] + shift
        size = box["size"].copy()
        if box["name"] == "Ground":
            # Same floor plane, trimmed to the tiling cell to avoid overlapping neighbours.
            size[:2] = cfg.size
            transform[:2, 3] = np.array(cfg.size)/2
        meshes.append(trimesh.creation.box(extents=size, transform=transform))
    return meshes, shift


@configclass
class MatchedTerrainCfg(SubTerrainBaseCfg):
    function = matched_terrain
    reference_folder: str = ""


def setup(env):
    if hasattr(env, "ledge_ref"):
        return
    env.ledge_ref = LedgeReference(env.cfg.reference_folder, env.device)
    robot = env.scene["robot"]
    env.ledge_joints = robot.find_joints(list(POLICY_JOINT_NAMES), preserve_order=True)[0]
    names = [f"{leg}_wheel" for leg in ("fl", "fr", "hl", "hr")]
    env.ledge_wheels = robot.find_bodies(names, preserve_order=True)[0]
    env.ledge_contacts = env.scene["contact_forces"].find_bodies(names, preserve_order=True)[0]
    env.ledge_nonwheels = [i for i, n in enumerate(env.scene["contact_forces"].body_names) if "wheel" not in n]
    env.ledge_limits = actuator_effort_limits(robot)
    for name in ("offset", "hold", "max_hold", "support_run", "previous_potential", "previous_tracking"):
        setattr(env, "ledge_"+name, torch.zeros(env.num_envs, device=env.device))
    env.ledge_anchor = torch.zeros(env.num_envs, 2, device=env.device)
    env.ledge_reached = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    env.ledge_braking = torch.zeros_like(env.ledge_reached)
    env.ledge_previous_action = torch.zeros(env.num_envs, 16, device=env.device)
    env.ledge_bank_pick = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
    env.ledge_cache_step = -1
    env.ledge_bank = None
    if env.cfg.state_bank:
        with np.load(env.cfg.state_bank, allow_pickle=False) as bank:
            if not bool(bank["validated"].item()) and not getattr(env.cfg, "validate_landing", False):
                raise ValueError("Unvalidated Isaac state bank")
            env.ledge_bank = {k: torch.tensor(bank[k], device=env.device) for k in
                              ("root", "q", "dq", "action", "elapsed")}
            if "support_transition_time_s" in bank:
                env.ledge_bank["support_transition_time_s"] = torch.tensor(bank["support_transition_time_s"], device=env.device)
            for k in bank.files:
                if k.startswith("cache_") or k in ("previous_action", "contact_history", "train_mask", "observation", "entry_case", "source_env", "source_frame"):
                    env.ledge_bank[k] = torch.tensor(bank[k], device=env.device)


def reset_entry(env, env_ids):
    setup(env)
    n, device = len(env_ids), env.device
    robot, ref = env.scene["robot"], env.ledge_ref
    ids = env.ledge_joints
    root = robot.data.default_root_state[env_ids].clone()
    root[:, :3] = root.new_tensor(ref.alignment["initial_base_position_m"])
    root[:, 3:7] = root.new_tensor(ref.alignment["initial_base_quaternion_wxyz"])
    root[:, 7:] = 0
    root[:, 10:13] = quat_apply(root[:, 3:7], root.new_tensor(ref.initial_gyro).expand(n, -1))
    target = ref.query(torch.zeros(n, device=device))
    q, dq = target["q"].clone(), target["dq"].clone()
    action = torch.zeros(n, 16, device=device)
    offset = torch.zeros(n, device=device)
    bank = env.ledge_bank
    chosen = torch.full((n,), -1, dtype=torch.long, device=device)
    if bank is not None and env.cfg.normal_fraction < 1:
        eligible = torch.where((bank["elapsed"] >= env.cfg.rsi_start) & (bank["elapsed"] <= env.cfg.rsi_end))[0]
        if "train_mask" in bank and not env.cfg.fixed_entry:
            eligible = eligible[bank["train_mask"][eligible]]
        if len(eligible) == 0:
            raise ValueError("No validated states in requested curriculum interval")
        use = torch.rand(n, device=device) >= env.cfg.normal_fraction
        picks = eligible[torch.randint(len(eligible), (n,), device=device)]
        root[use] = bank["root"][picks[use]].float()
        q[use], dq[use] = bank["q"][picks[use]].float(), bank["dq"][picks[use]].float()
        action[use] = bank["action"][picks[use]].float()
        offset[use] = bank["elapsed"][picks[use]].float()
        chosen[use] = picks[use]
    starts = getattr(env.cfg, "eval_starts", None)
    if starts:
        requested = torch.tensor(starts, device=device)[env_ids % len(starts)]
        distance = (requested[:, None]-bank["elapsed"][None, :]).abs()
        picks = distance.argmin(-1)
        use = requested > 0
        if (distance.amin(-1)[use] > .001).any():
            raise ValueError("Exact evaluation start missing from validated state bank")
        root[use] = bank["root"][picks[use]].float()
        q[use], dq[use] = bank["q"][picks[use]].float(), bank["dq"][picks[use]].float()
        action[use], offset[use] = bank["action"][picks[use]].float(), bank["elapsed"][picks[use]].float()
        chosen[use] = picks[use]
    bank_indices = getattr(env.cfg, "eval_bank_indices", None)
    if bank_indices is not None:
        picks = torch.tensor(bank_indices, device=device)[env_ids % len(bank_indices)]
        root, q, dq = bank["root"][picks].float(), bank["q"][picks].float(), bank["dq"][picks].float()
        action, offset, chosen = bank["action"][picks].float(), bank["elapsed"][picks].float(), picks
    jitter = torch.zeros(n, 4, device=device)
    if env.cfg.entry_perturbation:
        jitter.uniform_(-1, 1)
        if env.cfg.fixed_entry:
            jitter.zero_()
            case = env_ids % 9
            for axis in range(4):
                jitter[:, axis] = (case == 2*axis+1).float()-(case == 2*axis+2).float()
        jitter[offset > 0] = 0
        jitter *= getattr(env.cfg, "entry_scale", 1.)
        root[:, 0] += jitter[:, 0]*.04
        root[:, 1] += jitter[:, 1]*.03
        yaw = quat_from_euler_xyz(jitter[:, 0]*0, jitter[:, 0]*0, jitter[:, 2]*.04)
        root[:, 3:7] = quat_mul(yaw, root[:, 3:7])
        root[:, 7] += jitter[:, 3]*.04
    root[:, :3] += env.scene.env_origins[env_ids]
    full_q, full_dq = robot.data.default_joint_pos[env_ids].clone(), robot.data.default_joint_vel[env_ids].clone()
    full_q[:, ids], full_dq[:, ids] = q, dq
    robot.write_root_pose_to_sim(root[:, :7], env_ids=env_ids)
    robot.write_root_velocity_to_sim(root[:, 7:], env_ids=env_ids)
    robot.write_joint_state_to_sim(full_q, full_dq, env_ids=env_ids)
    robot.set_joint_position_target(full_q, env_ids=env_ids)
    robot.set_joint_velocity_target(torch.zeros_like(full_dq), env_ids=env_ids)
    for actuator in robot.actuators.values():
        actuator.reset(env_ids)
    env.ledge_offset[env_ids] = offset
    env.ledge_previous_action[env_ids] = action
    for name in ("hold", "max_hold", "support_run", "previous_potential"):
        getattr(env, "ledge_"+name)[env_ids] = 0
    env.ledge_reached[env_ids] = False
    env.ledge_braking[env_ids] = False
    env.ledge_anchor[env_ids] = root[:, :2]-env.scene.env_origins[env_ids, :2]
    env.ledge_cache_step = -1
    target = ref.query(offset)
    imu = ref.query(offset, delayed=False)
    zeros = torch.zeros(n, 2, device=device)
    scores = normalized_scores(q[:, :12], target["q"][:, :12], root[:, 3:7], imu["quat"],
        dq[:, 12:], target["dq"][:, 12:], zeros, zeros)
    env.ledge_previous_tracking[env_ids] = (scores[:, :3]*scores.new_tensor([40., 3., 3.])).sum(-1)/46.
    env.ledge_bank_pick[env_ids] = chosen
    if bank is not None and "cache_braking" in bank:
        selected = env_ids[chosen >= 0]
        picks = chosen[chosen >= 0]
        for key in bank:
            if key.startswith("cache_"):
                getattr(env, "ledge_"+key.removeprefix("cache_"))[selected] = bank[key][picks]
        # Cache anchor is already in the terrain-local coordinates used by metrics().
        if len(selected):
            env.scene["contact_forces"].data.net_forces_w_history[selected] = bank["contact_history"][picks]


def trace_snapshot(env, index):
    """Copy a physical control-step result before an automatic reset can replace it."""
    robot, m = env.scene["robot"], env.ledge_metrics
    root = robot.data.root_state_w[index].clone()
    root[:3] -= env.scene.env_origins[index]
    entries = dict(root=root, q=robot.data.joint_pos[index, env.ledge_joints],
        dq=robot.data.joint_vel[index, env.ledge_joints], action=env.action_manager.action[index],
        support=m["supported"][index], braking=env.ledge_braking[index],
        contact_force_history=env.scene["contact_forces"].data.net_forces_w_history[index],
        nonwheel_body_forces=env.scene["contact_forces"].data.net_forces_w[index, env.ledge_nonwheels],
        body_positions=robot.data.body_pos_w[index]-env.scene.env_origins[index],
        **{k:m[k][index] for k in ("speed", "angular", "tilt", "margin", "nonwheel_force", "saturation",
                                  "reference_phase", "reference_clock", "reference_match_score")})
    return {k:v.clone() for k,v in entries.items()}


class HighStepEnv(ManagerBasedRLEnv):
    def _reset_idx(self, env_ids):
        recorded = getattr(self, "ledge_trace_env", None)
        if recorded is not None and (env_ids == recorded).any():
            self.ledge_terminal_snapshot = trace_snapshot(self, recorded)
            if getattr(self, "ledge_capture_terminal_video", False):
                if hasattr(self, "ledge_camera_update"):
                    self.ledge_camera_update()
                self.ledge_terminal_image = self.render().copy()
        stats = {}
        if hasattr(self, "ledge_reached"):
            stats["HighStep/braking"] = self.ledge_braking[env_ids].float().mean()
            stats["HighStep/mixed_ascent"] = self.ledge_reached[env_ids].float().mean()
            stats["HighStep/mixed_hold2s"] = (self.ledge_max_hold[env_ids] >= 2.).float().mean()
            normal = env_ids[self.ledge_offset[env_ids] == 0]
            if len(normal):
                stats["HighStep/normal_ascent"] = self.ledge_reached[normal].float().mean()
                stats["HighStep/normal_hold2s"] = (self.ledge_max_hold[normal] >= 2.).float().mean()
        super()._reset_idx(env_ids)
        self.extras.setdefault("log", {}).update(stats)
        # Managers reset after reset events. Restore actual issued-action history for RSI.
        if hasattr(self, "ledge_previous_action"):
            self.action_manager.action[env_ids] = self.ledge_previous_action[env_ids]
            self.action_manager.prev_action[env_ids] = self.ledge_previous_action[env_ids]
            bank = self.ledge_bank
            chosen = self.ledge_bank_pick[env_ids]
            if bank is not None and "previous_action" in bank:
                selected, picks = env_ids[chosen >= 0], chosen[chosen >= 0]
                self.action_manager.prev_action[selected] = bank["previous_action"][picks]


def scan_command(env):
    """Approach/stop command uses the actor's existing ideal scan, never contact or reference phase."""
    scan = mdp.s10_height_scan(env, SceneEntityCfg("height_scanner"), SceneEntityCfg("robot"))
    command = torch.zeros(env.num_envs, 3, device=env.device)
    command[:, 0] = upward_step_command(scan, env.scene["height_scanner"].ray_starts[0, :, 0])
    return command


def metrics(env):
    setup(env)
    if env.ledge_cache_step == env.common_step_counter:
        return env.ledge_metrics
    robot, ref = env.scene["robot"], env.ledge_ref
    pos = robot.data.body_pos_w[:, env.ledge_wheels]-env.scene.env_origins[:, None, :]
    box = ref.box
    delta = pos[..., :2]-pos.new_tensor(box["pos"][:2])
    c, s = np.cos(box["yaw"]), np.sin(box["yaw"])
    local = torch.stack((c*delta[..., 0]+s*delta[..., 1], -s*delta[..., 0]+c*delta[..., 1]), -1)
    margin_each = (pos.new_tensor(box["size"][:2])/2-local.abs()).amin(-1)
    forces = env.scene["contact_forces"].data.net_forces_w[:, env.ledge_contacts]
    force_history = env.scene["contact_forces"].data.net_forces_w_history
    vertical_support = (force_history[:, :env.cfg.decimation, env.ledge_contacts, 2] > 5.).all(1)
    near_top = (pos[..., 2]-(box["pos"][2]+box["size"][2]/2+.081)).abs() < .03
    supported = (margin_each > 0) & near_top & vertical_support
    supported &= forces[..., 2] > .5*forces[..., :2].norm(dim=-1)
    speed = robot.data.root_lin_vel_w[:, :2].norm(dim=-1)
    angular = robot.data.root_ang_vel_b.norm(dim=-1)
    tilt = torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1, 1))
    margin = margin_each.amin(-1)
    full = supported.all(-1) & (tilt < np.deg2rad(25))
    env.ledge_support_run = hold_counter(env.ledge_support_run, full, env.step_dt)
    reached_now = env.ledge_support_run >= .2-1e-6
    xy = robot.data.root_pos_w[:, :2]-env.scene.env_origins[:, :2]
    on_platform = (margin > 0) & near_top.all(-1) & ((forces[..., 2] > 5.).sum(-1) >= 3)
    first = on_platform & ~env.ledge_braking
    env.ledge_anchor[first] = xy[first]
    env.ledge_braking |= on_platform
    env.ledge_reached |= reached_now
    support_count = supported.float().sum(-1)
    env.ledge_previous_potential, added_support = support_progress(env.ledge_previous_potential, support_count)
    good = stable_mask(speed, angular, tilt, supported, margin)
    env.ledge_hold = hold_counter(env.ledge_hold, good, env.step_dt)
    env.ledge_max_hold = torch.maximum(env.ledge_max_hold, env.ledge_hold)
    nonwheel_force, contact_impulse = contact_load(force_history, env.ledge_nonwheels, env.physics_dt, env.cfg.decimation)
    impact_danger = nonwheel_force > 600. if env.cfg.contact_rule == "legacy_peak" else contact_impulse > 30.
    saturation = (robot.data.applied_torque.abs()/env.ledge_limits).amax(-1)
    env.ledge_metrics = dict(pos=pos, supported=supported, margin=margin, speed=speed, angular=angular,
        tilt=tilt, full=full, good=good, drift=(xy-env.ledge_anchor).norm(dim=-1),
        nonwheel_force=nonwheel_force, contact_impulse=contact_impulse, impact_danger=impact_danger, saturation=saturation,
        on_platform=on_platform, support_progress=added_support)
    env.ledge_cache_step = env.common_step_counter
    return env.ledge_metrics


def reference_time(env):
    clock = env.episode_length_buf*env.step_dt+env.ledge_offset
    if not env.cfg.progress_reference or env.ledge_bank is None:
        return clock
    normal = clock.new_tensor(env.ledge_ref.alignment["edge_normal_xy"])
    bank = env.ledge_bank
    progress = ((env.scene["robot"].data.root_pos_w[:, :2]-env.scene.env_origins[:, :2])*normal).sum(-1)
    phase = progress_phase(clock, progress, (bank["root"][:, :2]*normal).sum(-1), bank["elapsed"])
    if "support_transition_time_s" in bank:
        # Horizontal progress alone can skip the front lift while the chassis presses against the edge.
        stage = env.ledge_previous_potential.long().clamp(0, 3)
        phase = torch.minimum(phase, bank["support_transition_time_s"][stage])
    return torch.where(env.ledge_braking, clock, phase)


def task_reward(env):
    m = metrics(env)
    robot, ref = env.scene["robot"], env.ledge_ref
    t = reference_time(env)
    target = ref.query(t)
    imu = ref.query(t, delayed=False)
    ids = env.ledge_joints
    zeros = torch.zeros(env.num_envs, 2, device=env.device)
    scores = normalized_scores(robot.data.joint_pos[:, ids[:12]], target["q"][:, :12],
        robot.data.root_quat_w, imu["quat"], robot.data.joint_vel[:, ids[12:]], target["dq"][:, 12:], zeros, zeros)
    tracking = (scores[:, :3]*scores.new_tensor([40., 3., 3.])).sum(-1)*target["valid"]
    m["reference_phase"] = t
    m["reference_clock"] = env.episode_length_buf*env.step_dt+env.ledge_offset
    m["reference_match_score"] = tracking/46.
    if env.cfg.progress_reference:
        potential = tracking/46.
        # Discounted potential shaping gives no repeat reward for parking in a matching two-wheel pose.
        tracking = 30.*(.99*potential-env.ledge_previous_tracking)/env.step_dt + 12.*(potential-1.)
        env.ledge_previous_tracking[:] = potential
    # Dense braking remains available during small contact unloads; the success gate still requires all four.
    on_top = m["on_platform"]
    normal = robot.data.root_lin_vel_w.new_tensor(ref.alignment["edge_normal_xy"])
    forward = (robot.data.root_lin_vel_w[:, :2]*normal).sum(-1).clamp(-.6, .8)
    rise = robot.data.root_lin_vel_w[:, 2].clamp(-.5, .5)
    ascent = tracking + 5.*forward + 4.*rise + 200.*m["support_progress"]
    stopping = 12./(1.+(m["speed"]/.15).square()) + 4./(1.+(m["angular"]/.2).square())
    stopping += 2./(1.+(m["tilt"]/.17).square()) + 3./(1.+(m["drift"]/.15).square())
    stopping += 8.*m["good"] + 4.*(env.ledge_hold >= 2.)
    stopping += 2.*m["supported"].float().sum(-1)
    # Once landed, unloading a wheel must not reactivate forward-motion/reference rewards.
    # Bounded rewards retain a gradient at higher speed without rewarding early termination.
    stopping = stopping*on_top
    return torch.where(env.ledge_braking, stopping, ascent)


def collision_cost(env):
    return (metrics(env)["nonwheel_force"] > 10.).float()


def saturation_cost(env):
    return (metrics(env)["saturation"]-.9).clamp_min(0).square()


def tilt_failure(env):
    return metrics(env)["tilt"] > np.deg2rad(60)


def impact_failure(env):
    return metrics(env)["impact_danger"] & (not env.cfg.observe_impact)


def task_failed(env):
    return tilt_failure(env) | impact_failure(env)


def critic_reference(env):
    setup(env)
    t = reference_time(env)
    target = env.ledge_ref.query(t)
    return torch.cat((target["q"][:, :12]*target["valid"][:, None],
                      target["quat"]*target["valid"][:, None], t[:, None]/15., env.ledge_hold[:, None]/5.), -1)


def configure(folder, num_envs, duration=15., fixed_entry=False, state_bank=None):
    cfg = DeeproboticsS10StepEnvCfg()
    cfg.reference_folder, cfg.state_bank = str(folder), state_bank
    cfg.observe_impact = False
    cfg.contact_rule = "legacy_peak"
    cfg.progress_reference = False
    cfg.fixed_entry, cfg.entry_perturbation = fixed_entry, False
    cfg.normal_fraction, cfg.rsi_start, cfg.rsi_end = 1., 4.0, 5.5
    cfg.seed = 42
    cfg.scene.num_envs = num_envs
    cfg.sim.dt, cfg.decimation, cfg.sim.render_interval = .0025, 8, 8
    cfg.scene.contact_forces.update_period = cfg.sim.dt
    cfg.scene.contact_forces.history_length = cfg.decimation
    cfg.episode_length_s = duration
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(seed=42, size=(10., 8.),
        num_rows=4, num_cols=4, border_width=0., curriculum=False, use_cache=False,
        sub_terrains={"u2": MatchedTerrainCfg(reference_folder=str(folder), proportion=1.)})
    cfg.scene.terrain.max_init_terrain_level = 0
    cfg.scene.terrain.visual_material = None
    cfg.scene.terrain.physics_material.static_friction = .8
    cfg.scene.terrain.physics_material.dynamic_friction = .8
    cfg.scene.terrain.physics_material.restitution = 0.
    cfg.scene.height_scanner_base = None
    cfg.scene.sky_light.spawn.texture_file = None
    cfg.scene.robot.spawn.articulation_props.enabled_self_collisions = True
    for actuator in cfg.scene.robot.actuators.values():
        actuator.min_delay = actuator.max_delay = 0
    cfg.observations.policy.enable_corruption = False
    cfg.observations.policy.velocity_commands = ObservationTermCfg(func=scan_command)
    cfg.observations.critic.velocity_commands = ObservationTermCfg(func=scan_command)
    cfg.observations.critic.reference = ObservationTermCfg(func=critic_reference)
    for name in list(vars(cfg.rewards)):
        setattr(cfg.rewards, name, None)
    cfg.rewards.task = RewardTermCfg(func=task_reward, weight=1.)
    cfg.rewards.failure = RewardTermCfg(func=task_failed, weight=-10000.)  # -200 at the 50 Hz control rate.
    cfg.rewards.collision = RewardTermCfg(func=collision_cost, weight=-2.)
    cfg.rewards.saturation = RewardTermCfg(func=saturation_cost, weight=-2.)
    cfg.rewards.action_rate_l2 = RewardTermCfg(func=mdp.action_rate_l2, weight=-.003)
    cfg.rewards.joint_pos_limits = RewardTermCfg(func=mdp.joint_pos_limits, weight=-2., params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=list(POLICY_JOINT_NAMES[:12]), preserve_order=True)})
    for name in list(vars(cfg.events)):
        setattr(cfg.events, name, None)
    cfg.events.entry = EventTermCfg(func=reset_entry, mode="reset")
    for name in list(vars(cfg.curriculum)):
        setattr(cfg.curriculum, name, None)
    for name in list(vars(cfg.terminations)):
        setattr(cfg.terminations, name, None)
    cfg.terminations.time_out = TerminationTermCfg(func=mdp.time_out, time_out=True)
    cfg.terminations.tilt_failure = TerminationTermCfg(func=tilt_failure)
    cfg.terminations.impact_failure = TerminationTermCfg(func=impact_failure)
    command = cfg.commands.base_velocity
    command.heading_command, command.debug_vis = False, False
    for name in ("rel_heading_envs", "rel_standing_envs", "rel_positive_lin_x_envs", "rel_zero_vel_envs",
                 "rel_only_lin_y_envs", "rel_only_lin_x_envs", "rel_only_ang_z_envs"):
        setattr(command, name, 0.)
    command.ranges.lin_vel_x = command.ranges.lin_vel_y = command.ranges.ang_vel_z = (0., 0.)
    command.resampling_time_range = (100., 100.)
    cfg.viewer.eye, cfg.viewer.lookat, cfg.viewer.resolution = (3., -4., 2.3), (1., 0., .5), (960, 640)
    return cfg
