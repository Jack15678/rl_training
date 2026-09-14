"""Minimal matched-geometry task layered on the existing S10 57D/16D environment."""
import numpy as np
import torch
import trimesh
import isaaclab.sim as sim_utils

from isaaclab.managers import EventTermCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from isaaclab.terrains import SubTerrainBaseCfg, TerrainGeneratorCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_euler_xyz, quat_apply
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.stairs_env_cfg import (
    DeeproboticsS10Stairs57DEnvCfg,
)
import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp
from s10_stairs_reference import StairReference, POLICY_JOINT_NAMES, WHEEL_RADIUS, normalized_scores, handoff_ready, handoff_support_score, extend_top_platform, physical_wheel_over, forward_progress_score
from s10_stairs_reference import extend_lateral_support, entry_case_jitter, longitudinal_speed_cost


def matched_terrain(difficulty, cfg):
    ref = StairReference(cfg.reference_folder)
    shift = np.array([3.0, cfg.size[1]/2, 0.0])
    meshes = [trimesh.creation.box(extents=b["size"], transform=trimesh.transformations.translation_matrix(
        np.array(b["pos"])+shift)) for b in extend_lateral_support(
            extend_top_platform(ref.boxes,ref.count,cfg.platform_extension),cfg.lateral_strips)]
    return meshes, shift


@configclass
class MatchedTerrainCfg(SubTerrainBaseCfg):
    function = matched_terrain
    reference_folder: str = ""
    platform_extension: float = 0.
    lateral_strips: int = 0


def add_lateral_support(env):
    """One evaluation intervention using the existing terrain importer; no state reset."""
    ref=reference_state(env)
    original=extend_top_platform(ref.boxes,ref.count,env.cfg.platform_extension)
    extra=extend_lateral_support(original,env.cfg.lateral_strips)[len(original):]
    origins=np.unique(env.scene.env_origins.cpu().numpy(),axis=0)
    meshes=[trimesh.creation.box(extents=b["size"],transform=trimesh.transformations.translation_matrix(
        np.asarray(b["pos"])+origin)) for origin in origins for b in extra]
    env.scene.terrain.import_mesh("diagnostic_lateral_support",trimesh.util.concatenate(meshes))


class StairVelocityCommand(mdp.UniformThresholdVelocityCommand):
    """Keep the existing command lifecycle, including exact positive 0.20 m/s commands."""
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        speeds=self.vel_command_b.new_tensor(self.cfg.stair_speeds)
        indices=torch.randint(len(speeds),(len(env_ids),),device=self.device) if len(speeds)>1 else 0
        # The inherited general-purpose sampler zeros commands <=0.2 m/s.
        self.vel_command_b[env_ids,0]=speeds[indices]
        self.vel_command_b[env_ids,1:]=0.
        self.vel_command_b[env_ids,2]=getattr(self.cfg,"stair_yaw_rate",0.)
        self.is_standing_env[env_ids]=False
        self.is_heading_env[env_ids]=False


def reference_state(env):
    if not hasattr(env, "stairs_ref"):
        env.stairs_ref = StairReference(env.cfg.reference_folder, env.device)
        robot = env.scene["robot"]
        env.stairs_joint_ids = robot.find_joints(list(POLICY_JOINT_NAMES), preserve_order=True)[0]
        names = [f"{leg}_wheel" for leg in ("fl", "fr", "hl", "hr")]
        env.stairs_wheel_ids = robot.find_bodies(names, preserve_order=True)[0]
        env.stairs_contact_ids = env.scene["contact_forces"].find_bodies(names, preserve_order=True)[0]
        env.stairs_support_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        env.stairs_geometry_done = torch.zeros(env.num_envs,dtype=torch.bool,device=env.device)
        env.stairs_cached_step = -1
        env.stairs_warmup_steps = torch.zeros(env.num_envs,dtype=torch.long,device=env.device)
        env.stairs_collision_boxes=extend_lateral_support(
            extend_top_platform(env.stairs_ref.boxes,env.stairs_ref.count,env.cfg.platform_extension),
            getattr(env.cfg,"lateral_strips",0))
    return env.stairs_ref


def reset_entry(env, env_ids):
    ref = reference_state(env)
    n = len(env_ids)
    robot = env.scene["robot"]
    state = robot.data.default_root_state[env_ids].clone()
    jitter = torch.rand(n, 6, device=env.device)*2-1
    if env.cfg.fixed_entry:
        # Fixed, reproducible normal-entry cases, including a nominal case.
        cases=getattr(env.cfg,"entry_cases",None)
        case_ids=(torch.tensor(cases,device=env.device)[env_ids] if cases is not None
                  else env_ids+getattr(env.cfg,"entry_case_offset",0))
        jitter = entry_case_jitter(case_ids)
    state[:, :3] = env.scene.env_origins[env_ids]
    state[:, 0] += env.cfg.entry_x + jitter[:, 0]*0.04
    warmup=getattr(env.cfg,"train_warmup_s",0.)
    # Real base-policy motion is executed later, never reconstructed from joint angles.
    moving=(torch.rand(n,device=env.device)<.5) if warmup else torch.zeros(n,dtype=torch.bool,device=env.device)
    env.stairs_warmup_steps[env_ids]=moving.long()*round(warmup/env.step_dt)
    state[:,0]-=moving*warmup*env.cfg.commands.base_velocity.stair_speeds[0] if warmup else 0.
    state[:, 1] += jitter[:, 1]*0.03
    state[:, 2] += 0.426
    roll = jitter[:, 3]*0.02
    pitch = jitter[:, 4]*0.02
    frame = ref.query(torch.tensor([env.cfg.reference_start],device=env.device,dtype=torch.float64))
    w,x,y,z = frame["quat"][0]
    entry_yaw = torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
    yaw = entry_yaw + jitter[:, 2]*0.04
    if getattr(env.cfg,"entry_alignment","reference")=="edge_normal":
        b,c=ref.fit["parameters"][4:6]
        yaw = torch.atan(-(b+2*c*jitter[:,1]*.03)) + jitter[:,2]*.04
    state[:, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)
    state[:, 7:] = 0
    state[:, 7] = jitter[:, 5]*0.04
    robot.write_root_pose_to_sim(state[:, :7], env_ids=env_ids)
    robot.write_root_velocity_to_sim(state[:, 7:], env_ids=env_ids)
    q = robot.data.default_joint_pos[env_ids].clone()
    dq = torch.zeros_like(q)
    dq[:, env.stairs_joint_ids[12:]] = -state[:, 7:8]/WHEEL_RADIUS
    robot.write_joint_state_to_sim(q, dq, env_ids=env_ids)
    robot.set_joint_position_target(q, env_ids=env_ids)
    robot.set_joint_velocity_target(torch.zeros_like(dq), env_ids=env_ids)
    for actuator in robot.actuators.values():
        actuator.reset(env_ids)
    env.stairs_support_steps[env_ids] = 0
    env.stairs_geometry_done[env_ids] = False
    env.stairs_cached_step = -1
    # ActionManager.reset executes after reset events: actual episode-entry raw action = 0.
    # No reconstructed q is ever encoded as an action or previous action.


def reference_target(env):
    ref = reference_state(env)
    elapsed=env.episode_length_buf-env.stairs_warmup_steps
    t = elapsed.clamp_min(0)*env.step_dt + env.cfg.reference_start
    target = ref.query(t)
    target["valid"] &= t <= ref.fit["end_s"]
    target["valid"] &= ascent_active(env)
    target["valid"] &= elapsed>=0
    for key in ("q","dq","pos","quat","weights"):
        target[key] = torch.where(target["valid"][:,None],target[key],0.)
    return target


def tracking_terms(env):
    target = reference_target(env)
    robot = env.scene["robot"]
    ids = env.stairs_joint_ids
    scores = normalized_scores(robot.data.joint_pos[:, ids[:12]], target["q"][:, :12],
        robot.data.root_quat_w, target["quat"], robot.data.joint_vel[:, ids[12:]],
        target["dq"][:, 12:], (robot.data.root_pos_w-env.scene.env_origins)[:, :2], target["pos"][:, :2],
        xy_lateral_only=getattr(env.cfg,"reference_lateral_only",False))
    return scores, target


def soft_reference(env):
    scores, target = tracking_terms(env)
    # Dataset quality weights are applied after normalization. Keep wheel/XY weak.
    weights=getattr(env.cfg,"reference_reward_weights",[4.,2.,.5,.5])
    return (scores * target["weights"] * scores.new_tensor(weights)).sum(-1)*getattr(env.cfg,"reference_scale",1.)


def ascent_velocity_tracking(env):
    # Command and measured linear velocity are both body-frame m/s.
    # A broad kernel permits step-wise accelerations; no platform-driving objective.
    return mdp.track_lin_vel_xy_exp(env,std=.35,command_name="base_velocity") * ascent_active(env)


def ascent_speed_cost(env):
    return longitudinal_speed_cost(env.scene["robot"].data.root_lin_vel_b[:,0],
        env.command_manager.get_command("base_velocity")[:,0])*ascent_active(env)


def ascent_time_out(env):
    return env.episode_length_buf-env.stairs_warmup_steps >= round(env.cfg.ascent_duration_s/env.step_dt)


def ascent_active(env):
    ref=reference_state(env)
    pos=env.scene["robot"].data.body_pos_w[:,env.stairs_wheel_ids]-env.scene.env_origins[:,None,:]
    # Once crossed, unloading or leaving the corridor cannot reactivate ascent rewards.
    # This training bookkeeping never enters the actor observation.
    env.stairs_geometry_done |= physical_wheel_over(pos,env.stairs_collision_boxes,ref.count,ref.height*ref.count).all(-1)
    return ~env.stairs_geometry_done


def critic_reference(env):
    target = reference_target(env)
    return torch.cat((target["q"][:, :12], target["quat"], target["pos"][:, :2],
                      target["valid"].float().unsqueeze(-1)), -1)


def progress(env):
    robot = env.scene["robot"]
    vx=robot.data.root_lin_vel_w[:,0]
    cap=torch.full_like(vx,.8)
    if getattr(env.cfg,"command_limited_progress",False):
        desired_body=env.command_manager.get_command("base_velocity").clone()
        desired_body[:,2]=0. # Command[2] is yaw rate, not a linear z velocity.
        cap=quat_apply(robot.data.root_quat_w,desired_body)[:,0]
    return forward_progress_score(vx,cap) * ascent_active(env)


def handoff_support(env):
    _, _, over, supported = wheel_state(env)
    return handoff_support_score(over, supported, env.scene["robot"].data.projected_gravity_b[:,2])


def saturation(env):
    robot = env.scene["robot"]
    limits = torch.empty_like(robot.data.applied_torque)
    for actuator in robot.actuators.values():
        limits[:, actuator.joint_indices] = actuator.effort_limit
    return (robot.data.applied_torque.abs()/limits-0.9).clamp_min(0).square().mean(-1)


def wheel_state(env):
    ref = reference_state(env)
    robot = env.scene["robot"]
    pos = robot.data.body_pos_w[:, env.stairs_wheel_ids] - env.scene.env_origins[:, None, :]
    force = env.scene["contact_forces"].data.net_forces_w[:, env.stairs_contact_ids]
    # Use the actual strip-box boundary, including fitted curvature, not body x.
    top_boxes = [b for b in ref.boxes if b["name"].split("_")[1] == f"Step{ref.count}"]
    centers = pos.new_tensor([b["pos"] for b in top_boxes])
    sizes = pos.new_tensor([b["size"] for b in top_boxes])
    nearest = (pos[..., 1, None]-centers[:, 1]).abs().argmin(-1)
    edge = (centers[:, 0]-sizes[:, 0]/2)[nearest]
    top = ref.height*ref.count
    over = (pos[..., 0]-WHEEL_RADIUS > edge+0.02) & (pos[..., 1].abs() < 1.60)
    supported = (force[..., 2] > 5) & ((pos[..., 2]-WHEEL_RADIUS-top).abs() < 0.055)
    return pos, force, over, supported


def platform_exit(env, pos):
    ref=reference_state(env)
    boxes=[b for b in env.stairs_collision_boxes if b["name"].split("_")[1]==f"Step{ref.count}"]
    centers=pos.new_tensor([b["pos"] for b in boxes]); sizes=pos.new_tensor([b["size"] for b in boxes])
    nearest=(pos[...,1,None]-centers[:,1]).abs().argmin(-1)
    far=(centers[:,0]+sizes[:,0]/2)[nearest]
    return pos[...,0]>far


def complete(env):
    reference_state(env)
    if env.stairs_cached_step == env.common_step_counter:
        return env.stairs_support_steps >= round(0.3/env.step_dt)
    robot = env.scene["robot"]
    _, _, over, supported = wheel_state(env)
    good = handoff_ready(over,supported,robot.data.projected_gravity_b[:,2],
                        robot.data.root_lin_vel_w,robot.data.root_ang_vel_b[:,:2])
    env.stairs_support_steps = torch.where(good, env.stairs_support_steps+1, 0)
    env.stairs_cached_step = env.common_step_counter
    return env.stairs_support_steps >= round(0.3/env.step_dt)


def success_reward(env):
    return complete(env).float()


def fallen(env):
    robot = env.scene["robot"]
    return (robot.data.projected_gravity_b[:, 2] > -0.5) | (robot.data.projected_gravity_b[:, 1].abs() > 0.75)


def configure(folder, num_envs, duration, fixed_entry=False, reference_start=None, platform_extension=0., terrain_length=16., lateral_strips=0):
    cfg = DeeproboticsS10Stairs57DEnvCfg()
    ref = StairReference(folder)
    cfg.reference_folder = str(folder)
    cfg.platform_extension = platform_extension
    cfg.lateral_strips = lateral_strips
    cfg.reference_start = ref.fit["start_s"] if reference_start is None else reference_start
    cfg.fixed_entry = fixed_entry
    cfg.entry_x = float(ref.query(torch.tensor([cfg.reference_start]))["pos"][0, 0])
    cfg.scene.num_envs = num_envs
    cfg.sim.dt, cfg.decimation = 0.0025, 8
    cfg.sim.render_interval = 8
    cfg.episode_length_s = duration
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(seed=42, size=(terrain_length, 8.),
        num_rows=4, num_cols=4, border_width=0., curriculum=False, use_cache=False,
        sub_terrains={"matched": MatchedTerrainCfg(reference_folder=str(folder), platform_extension=platform_extension,
                                                 lateral_strips=lateral_strips, proportion=1.)})
    cfg.scene.terrain.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.22,0.30,0.34),roughness=0.85)
    cfg.scene.terrain.physics_material.static_friction = 0.8
    cfg.scene.terrain.physics_material.dynamic_friction = 0.8
    cfg.scene.terrain.physics_material.restitution = 0.0
    cfg.scene.height_scanner = cfg.scene.height_scanner_base = None
    cfg.scene.sky_light.spawn.texture_file = None
    cfg.scene.robot.spawn.articulation_props.enabled_self_collisions = True
    for actuator in cfg.scene.robot.actuators.values():
        actuator.min_delay = actuator.max_delay = 0
    cfg.observations.policy.enable_corruption = False
    cfg.observations.critic.height_scan = None
    cfg.observations.critic.stairs_reference = ObservationTermCfg(func=critic_reference)
    # Keep the existing actuator, observation and PPO paths; remove conflicting task rewards.
    for name in list(vars(cfg.rewards)):
        setattr(cfg.rewards, name, None)
    cfg.rewards.soft_reference = RewardTermCfg(func=soft_reference, weight=1.)
    cfg.rewards.progress = RewardTermCfg(func=progress, weight=3.)
    # Preserve the round-one +100 terminal bonus and continuous support criterion.
    cfg.rewards.success = RewardTermCfg(func=success_reward, weight=5000.)
    cfg.rewards.handoff_support = RewardTermCfg(func=handoff_support, weight=0.5)
    cfg.rewards.fall = RewardTermCfg(func=fallen, weight=-250.)
    cfg.rewards.saturation = RewardTermCfg(func=saturation, weight=-2.)
    cfg.rewards.action_rate_l2 = RewardTermCfg(func=mdp.action_rate_l2, weight=-0.005)
    # Physical contacts remain observable; penalize collisions without penalizing wheel rolling.
    from isaaclab.managers import SceneEntityCfg
    cfg.rewards.undesired_contacts = RewardTermCfg(func=mdp.undesired_contacts, weight=-0.5,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="^(?!.*wheel).*$"), "threshold": 10.})
    cfg.rewards.joint_pos_limits = RewardTermCfg(func=mdp.joint_pos_limits, weight=-2.,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(POLICY_JOINT_NAMES[:12]), preserve_order=True)})
    for name in list(vars(cfg.events)):
        setattr(cfg.events, name, None)
    cfg.events.stairs_entry = EventTermCfg(func=reset_entry, mode="reset")
    for name in list(vars(cfg.curriculum)):
        setattr(cfg.curriculum, name, None)
    for name in list(vars(cfg.terminations)):
        setattr(cfg.terminations, name, None)
    cfg.terminations.time_out = TerminationTermCfg(func=mdp.time_out, time_out=True)
    cfg.terminations.complete = TerminationTermCfg(func=complete)
    cfg.terminations.fallen = TerminationTermCfg(func=fallen)
    command = cfg.commands.base_velocity
    command.ranges.lin_vel_x = (0.35, 0.35)
    command.ranges.lin_vel_y = command.ranges.ang_vel_z = (0., 0.)
    command.resampling_time_range = (100., 100.)
    command.debug_vis = False
    cfg.viewer.eye = (6.0, -7.0, 5.0)
    cfg.viewer.lookat = (2.5, 0.0, 0.6)
    cfg.viewer.resolution = (960, 640)
    return cfg
