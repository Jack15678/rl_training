"""S10 task-reward stairs, using the existing M20 asymmetric S10 configuration."""
import json
from pathlib import Path

import numpy as np
import torch
import trimesh
import isaaclab.sim as sim_utils
from isaaclab.managers import EventTermCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg, SceneEntityCfg
from isaaclab.terrains import SubTerrainBaseCfg, TerrainGeneratorCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_euler_xyz, quat_apply, yaw_quat
import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.flat_m20_env_cfg import DeeproboticsS10FlatM20EnvCfg
from s10_stairs_task import STAGES, POLICY_JOINT_NAMES, WHEEL_RADIUS, geometry_table, point_levels, rear_completion, WheelCrossingEvents
from s10_stairs_reference import entry_case_jitter, handoff_ready, wheel_lateral_extent


def terrain(difficulty, cfg):
    stage = min(int(difficulty*len(STAGES)), len(STAGES)-1)
    g = json.loads(Path(cfg.geometry_file).read_text())[stage][cfg.column]
    shift = np.array([3., cfg.size[1]/2, 0.])
    return [trimesh.creation.box(extents=b['size'], transform=trimesh.transformations.translation_matrix(
        np.array(b['pos'])+shift)) for b in g['boxes']], shift


@configclass
class TaskTerrainCfg(SubTerrainBaseCfg):
    function = terrain
    geometry_file: str = ''
    column: int = 0


class TaskCommand(mdp.UniformThresholdVelocityCommand):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        self.vel_command_b[env_ids] = self.vel_command_b.new_tensor([.35, 0., 0.])
        self.is_standing_env[env_ids] = self.is_heading_env[env_ids] = False
        if not hasattr(self, 'stair_yaw_targets'):
            self.stair_yaw_targets=torch.zeros_like(self.vel_command_b[:,0])
        self.stair_yaw_targets[env_ids]=0.
        if getattr(self._env.cfg, 'turn_round', False):
            if not hasattr(self, 'pulse_start'):
                self.pulse_start = torch.full_like(self.stair_yaw_targets, float('inf'))
                self.pulse_level = torch.zeros_like(self.stair_yaw_targets)
                self.pulse_duration = torch.zeros_like(self.stair_yaw_targets)
                self.pulse_pair = torch.zeros_like(self.stair_yaw_targets, dtype=torch.bool)
            n = len(env_ids); env = self._env
            stage = getattr(env, 'turn_stage', 0)
            amplitude = (.08, .08, .12)[stage]
            sign = torch.where(torch.rand(n, device=self.device) < .5, -1., 1.)
            turn = torch.rand(n, device=self.device) < .45
            magnitude = amplitude*torch.where((torch.rand(n, device=self.device) < .5) & (stage == 0), .5, 1.)
            self.stair_yaw_targets[env_ids] = sign*magnitude*turn
            self.pulse_start[env_ids] = float('inf')
            fractions = torch.tensor([.15, .45, .72], device=self.device)
            self.pulse_level[env_ids] = (fractions[torch.randint(3, (n,), device=self.device)]*table(env, 'count')[env_ids]).ceil()
            self.pulse_duration[env_ids] = .6+torch.rand(n, device=self.device)*.6
            self.pulse_pair[env_ids] = torch.rand(n, device=self.device) < .5
            # Conservative straight-line corridor bound, including the remaining flight.
            robot = env.scene['robot']; quat = robot.data.root_quat_w[env_ids]
            w,x,y,z = quat.unbind(-1); yaw = torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
            final = table(env, 'edges')[env_ids].gather(1, (table(env, 'count')[env_ids]-1)[:,None,None].expand(-1,1,table(env,'edges').shape[-1]))[:,0].mean(-1)
            distance = final-table(env, 'entry_x')[env_ids]+1.
            lateral = (robot.data.root_pos_w-env.scene.env_origins)[env_ids,1]
            predicted = lateral+distance*torch.tan(yaw+1.25*self.stair_yaw_targets[env_ids]*self.pulse_duration[env_ids])
            initial_projection=lateral+distance*torch.tan(yaw)
            feasible = (predicted.abs() < 1.15) & (initial_projection.abs() < 1.15)
            self.stair_yaw_targets[env_ids] *= feasible
            return
        if getattr(self._env, 'task_frontier', 0) >= 6 and self._env.cfg.training:
            self.stair_yaw_targets[env_ids] = (torch.rand(len(env_ids), device=self.device)*2-1)*.08

    def _update_command(self):
        super()._update_command()
        if getattr(self._env.cfg, 'turn_round', False) and self._env.cfg.training and hasattr(self, 'pulse_start'):
            env=self._env; elapsed=(env.episode_length_buf-env.stairs_warmup_steps)*env.step_dt
            trigger=(env.task_rear>=self.pulse_level) & (elapsed>=0) & torch.isinf(self.pulse_start)
            self.pulse_start[trigger]=elapsed[trigger]
            phase=elapsed-self.pulse_start
            first=(phase>=0)&(phase<self.pulse_duration)
            second=self.pulse_pair&(phase>=self.pulse_duration+.4)&(phase<2*self.pulse_duration+.4)
            self.vel_command_b[:,2]=self.stair_yaw_targets*(first.float()-second.float())
            return
        if self._env.cfg.training and hasattr(self, 'stair_yaw_targets'):
            elapsed=(self._env.episode_length_buf-self._env.stairs_warmup_steps)*self._env.step_dt
            pulse=(elapsed>=1.) & (elapsed<3.) & (self._env.task_level>=6)
            self.vel_command_b[:,2]=self.stair_yaw_targets*pulse


def state(env):
    if hasattr(env, 'task_tables'):
        return
    device = env.device; n = env.num_envs
    geoms = json.loads(Path(env.cfg.geometry_file).read_text())
    tables = [geometry_table(g) for row in geoms for g in row]
    env.task_geometries = geoms
    env.task_tables = {k: torch.tensor([t[k] for t in tables], device=device) for k in tables[0]}
    robot = env.scene['robot']
    env.stairs_joint_ids = robot.find_joints(list(POLICY_JOINT_NAMES), preserve_order=True)[0]
    names = [f'{leg}_wheel' for leg in ('fl', 'fr', 'hl', 'hr')]
    env.stairs_wheel_ids = robot.find_bodies(names, preserve_order=True)[0]
    env.stairs_contact_ids = env.scene['contact_forces'].find_bodies(names, preserve_order=True)[0]
    for name in ('task_level', 'stairs_warmup_steps', 'task_rear', 'task_pulse', 'stairs_support_steps', 'task_support_total', 'task_no_progress'):
        setattr(env, name, torch.zeros(n, dtype=torch.long, device=device))
    for name in ('task_ready', 'task_geometry', 'task_started'):
        setattr(env, name, torch.zeros(n, dtype=torch.bool, device=device))
    env.task_best_x = torch.zeros(n, device=device)
    env.task_frontier = 0; env.task_last_update = 0; env.task_updates = 0
    env.task_stage_episodes = torch.zeros(len(STAGES), device=device, dtype=torch.long)
    env.task_stage_success = torch.zeros_like(env.task_stage_episodes)
    env.task_lifetime_episodes = torch.zeros_like(env.task_stage_episodes)
    env.task_lifetime_success = torch.zeros_like(env.task_stage_episodes)
    env.task_upgrades = env.task_downgrades = 0
    env.task_cached_step = -1
    if getattr(env.cfg, 'turn_round', False):
        env.task_frontier=8
        env.wheel_events=WheelCrossingEvents(n, device)
        env.wheel_event_reward=torch.zeros(n, device=device)
        env.turn_stage=0; env.turn_changes=[]; env.turn_last_update=0
        env.turn_episode_dot=torch.zeros(n,2,device=device); env.turn_episode_norm=torch.zeros(n,2,device=device)
        env.turn_min_margin=torch.full((n,), 2., device=device)
        env.turn_window=[]; env.turn_event_count=torch.zeros(4, device=device, dtype=torch.long)
        env.turn_alternate_count=torch.zeros(2, device=device, dtype=torch.long)


def table(env, name):
    state(env)
    col = env.scene.terrain.terrain_types
    return env.task_tables[name][env.task_level*2+col]


def wheel_state(env):
    state(env)
    robot = env.scene['robot']
    pos = robot.data.body_pos_w[:, env.stairs_wheel_ids]-env.scene.env_origins[:, None]
    force = env.scene['contact_forces'].data.net_forces_w[:, env.stairs_contact_ids]
    levels, strip = point_levels(pos, table(env, 'edges'), table(env, 'ymin'), table(env, 'ymax'), table(env, 'strip_width'), WHEEL_RADIUS)
    count = table(env, 'count'); height = table(env, 'height')
    top = height*count
    over = (levels >= count[:, None]) & (pos[..., 2]-WHEEL_RADIUS >= top[:, None]-.055)
    supported = (force[..., 2] > 5) & ((pos[..., 2]-WHEEL_RADIUS-top[:, None]).abs() < .055)
    return pos, force, over, supported, levels, strip


def update_events(env):
    state(env)
    if env.task_cached_step == env.common_step_counter:
        return
    pos, force, over, supported, levels, _ = wheel_state(env)
    robot = env.scene['robot']; active = env.episode_length_buf >= env.stairs_warmup_steps
    highest, pulse = rear_completion(levels, pos[..., 2], force[..., 2], table(env, 'height'),
                                    robot.data.projected_gravity_b[:, 2], env.task_rear)
    env.task_rear = torch.where(active, highest, env.task_rear)
    env.task_pulse = pulse*active
    env.task_geometry |= over.all(-1) & active & ~fallen(env)
    good = handoff_ready(over, supported, robot.data.projected_gravity_b[:, 2],
                         robot.data.root_lin_vel_w, robot.data.root_ang_vel_b[:, :2]) & active
    env.stairs_support_steps = torch.where(good, env.stairs_support_steps+1, 0)
    # Dynamic support can change normally. Require the same physical support predicate
    # on 15 actual samples, with no aerial/edge sample credited. Report consecutive .3s separately.
    env.task_support_total += good.long()
    env.task_ready |= good & (env.task_support_total >= round(.3/env.step_dt))
    x = (robot.data.root_pos_w-env.scene.env_origins)[:, 0]
    advanced = (x > env.task_best_x+.04) | (env.task_pulse > 0)
    env.task_best_x = torch.where(advanced, torch.maximum(x, env.task_best_x), env.task_best_x)
    env.task_no_progress = torch.where(advanced | ~active, 0, env.task_no_progress+1)
    if getattr(env.cfg, 'turn_round', False):
        center, _=point_levels(pos, table(env,'edges'), table(env,'ymin'), table(env,'ymax'), table(env,'strip_width'))
        event_active = active & (env.rough_handoff_start < 0) if hasattr(env, 'rough_handoff_start') else active & ~env.task_geometry
        env.wheel_event_reward=env.wheel_events.step(pos, force, levels, center, table(env,'height'),
            (env.episode_length_buf-env.stairs_warmup_steps)*env.step_dt, event_active)
        env.turn_event_count+=env.wheel_events.pulse.sum(0)
        env.turn_alternate_count+=env.wheel_events.alternate.sum(0)
        cmd=env.command_manager.get_command('base_velocity')[:,2]
        signs=torch.stack((cmd<0,cmd>0),-1)
        env.turn_episode_dot+=(cmd*robot.data.root_ang_vel_b[:,2]*active*env.step_dt)[:,None]*signs
        env.turn_episode_norm+=(cmd.square()*active*env.step_dt)[:,None]*signs
        extent=wheel_lateral_extent(robot.data.body_quat_w[:,env.stairs_wheel_ids])
        margin=torch.minimum(pos[...,1]-extent-table(env,'ymin')[:,None],table(env,'ymax')[:,None]-pos[...,1]-extent).amin(-1)
        env.turn_min_margin=torch.minimum(env.turn_min_margin,margin)
    env.task_cached_step = env.common_step_counter


def reset_entry(env, env_ids):
    state(env); n = len(env_ids); device = env.device
    old = env.task_started[env_ids]
    if env.cfg.training and old.any():
        old_levels = env.task_level[env_ids][old]
        won = env.task_ready[env_ids][old] & (env.task_rear[env_ids][old] >= table(env, 'count')[env_ids][old])
        ep = torch.bincount(old_levels, minlength=len(STAGES))
        win = torch.bincount(old_levels[won], minlength=len(STAGES))
        for key, value in (('task_stage_episodes', ep), ('task_lifetime_episodes', ep),
                           ('task_stage_success', win), ('task_lifetime_success', win)):
            getattr(env, key).add_(value)
        f = env.task_frontier
        samples = int(env.task_stage_episodes[f]); rate = float(env.task_stage_success[f]/max(1, samples))
        if getattr(env.cfg,'turn_round',False):
            ids=env_ids[old]; turned=env.turn_episode_norm[ids].sum(-1)>.001
            if turned.any():
                ti=ids[turned]
                env.turn_window.append([int(turned.sum()), int(won[turned].sum()),
                    *env.turn_episode_dot[ti].sum(0).tolist(),*env.turn_episode_norm[ti].sum(0).tolist(),
                    int((env.turn_min_margin[ti]>.2).sum())])
            totals=np.sum(env.turn_window,axis=0) if env.turn_window else np.zeros(7)
            if totals[0]>=512 and env.task_updates-env.turn_last_update>=100:
                gains=totals[2:4]/np.maximum(totals[4:6],1e-6)
                passed=totals[1]/totals[0]>=.95 and min(gains)>=.25 and totals[6]/totals[0]>=.98
                # Shared A/B gate: keep <=.08 through the equal400 comparison.
                # Only a branch admitted by fixed-entry regression may continue past400.
                stage_limit=1 if env.task_updates<400 else 2
                if passed and env.turn_stage<stage_limit:
                    env.turn_stage+=1
                    env.turn_changes.append(dict(update=env.task_updates,stage=env.turn_stage,episodes=int(totals[0]),success=totals[1]/totals[0],response=gains.tolist(),margin_pass=totals[6]/totals[0]))
                    print('STAIRS_TURN_CURRICULUM',json.dumps(env.turn_changes[-1]),flush=True)
                env.turn_last_update=env.task_updates; env.turn_window=[]
        elif samples >= 512 and env.task_updates-env.task_last_update >= 50:
            if rate >= .80 and f < len(STAGES)-1:
                env.task_frontier += 1; env.task_upgrades += 1
            elif rate < .20 and f > 0:
                env.task_frontier -= 1; env.task_downgrades += 1
            if env.task_frontier != f:
                print('STAIRS_CURRICULUM_CHANGE', json.dumps(dict(update=env.task_updates, old=f,
                    new=env.task_frontier, episodes=samples, full_rear_support_rate=rate)), flush=True)
                env.task_last_update = env.task_updates
                env.task_stage_episodes.zero_(); env.task_stage_success.zero_()
    if env.cfg.training:
        level = torch.full((n,), env.task_frontier, device=device, dtype=torch.long)
        easy = torch.rand(n, device=device) < .2
        level[easy] = torch.randint(5 if getattr(env.cfg,'turn_round',False) else env.task_frontier+1, (int(easy.sum()),), device=device)
    else:
        level = torch.full((n,), env.cfg.eval_stage, device=device, dtype=torch.long)
        env.scene.terrain.terrain_types[env_ids] = env.cfg.eval_column
    env.task_level[env_ids] = level
    terrain_obj = env.scene.terrain
    terrain_obj.terrain_levels[env_ids] = level
    terrain_obj.env_origins[env_ids] = terrain_obj.terrain_origins[level, terrain_obj.terrain_types[env_ids]]
    env.scene.env_origins[env_ids] = terrain_obj.env_origins[env_ids]
    jitter = torch.rand(n, 6, device=device)*2-1 if env.cfg.training else entry_case_jitter(env_ids)
    broad = (level >= 6).float() if env.cfg.training else torch.zeros(n, device=device)
    warmup = (level >= 7) & (torch.rand(n, device=device) < .5) if env.cfg.training else torch.full((n,), env.cfg.moving_entry, device=device)
    env.stairs_warmup_steps[env_ids] = warmup.long()*round(1/env.step_dt)
    robot = env.scene['robot']; root = robot.data.default_root_state[env_ids].clone()
    root[:, :3] = env.scene.env_origins[env_ids]
    root[:, 0] += table(env, 'entry_x')[env_ids] + jitter[:, 0]*(.04+.08*broad) - .35*warmup
    root[:, 1] += jitter[:, 1]*(.03+.05*broad)
    if not env.cfg.training:
        root[:,1]+=getattr(env.cfg,'entry_y_offset',0.)
    root[:, 2] += .426
    y = root[:, 1]-env.scene.env_origins[env_ids, 1]
    geoms = env.task_geometries
    slopes = torch.tensor([g['slope'] for row in geoms for g in row], device=device)
    bc = slopes[level*2+terrain_obj.terrain_types[env_ids]]
    yaw = torch.atan(-(bc[:, 0]+2*bc[:, 1]*y)) + jitter[:, 2]*(.04+.10*broad)
    if getattr(env.cfg,'turn_round',False):
        aligned=(torch.rand(n,device=device)<.75) if env.cfg.training else torch.full((n,),env.cfg.channel_aligned,device=device)
        yaw=torch.where(aligned,jitter[:,2]*(.04+.10*broad),yaw)
    if not env.cfg.training:
        yaw += env.cfg.entry_yaw_offset
    root[:, 3:7] = quat_from_euler_xyz(jitter[:, 3]*.02, jitter[:, 4]*.02, yaw)
    root[:, 7:] = 0.; root[:, 7] = jitter[:, 5]*.04
    robot.write_root_pose_to_sim(root[:, :7], env_ids=env_ids)
    robot.write_root_velocity_to_sim(root[:, 7:], env_ids=env_ids)
    q = robot.data.default_joint_pos[env_ids].clone(); dq = torch.zeros_like(q)
    dq[:, env.stairs_joint_ids[12:]] = -root[:, 7:8]/WHEEL_RADIUS
    robot.write_joint_state_to_sim(q, dq, env_ids=env_ids)
    robot.set_joint_position_target(q, env_ids=env_ids); robot.set_joint_velocity_target(torch.zeros_like(dq), env_ids=env_ids)
    for actuator in robot.actuators.values():
        actuator.reset(env_ids)
        lag = torch.zeros(n, device=device, dtype=torch.int)
        if env.cfg.training:
            lag[level >= 8] = torch.randint(0, 3, (int((level >= 8).sum()),), device=device, dtype=torch.int)
        for key in ('positions_delay_buffer', 'velocities_delay_buffer', 'efforts_delay_buffer'):
            getattr(actuator, key).set_time_lag(lag, env_ids)
    if env.cfg.training and (level >= 8).any():
        if not hasattr(env, 'task_material_randomizer'):
            asset_cfg=SceneEntityCfg('robot'); asset_cfg.resolve(env.scene)
            params=dict(static_friction_range=(.7, .9), dynamic_friction_range=(.7, .9),
                restitution_range=(0., 0.), num_buckets=16, asset_cfg=asset_cfg, make_consistent=True)
            material_cfg=EventTermCfg(func=mdp.randomize_rigid_body_material, mode='reset', params=params)
            env.task_material_randomizer=mdp.randomize_rigid_body_material(material_cfg, env)
            env.task_material_params=params
        env.task_material_randomizer(env, env_ids[level >= 8], **env.task_material_params)
    for name in ('task_rear', 'task_pulse', 'stairs_support_steps', 'task_support_total', 'task_no_progress'):
        getattr(env, name)[env_ids] = 0
    for name in ('task_ready', 'task_geometry'):
        getattr(env, name)[env_ids] = False
    env.task_best_x[env_ids] = root[:, 0]-env.scene.env_origins[env_ids, 0]
    env.task_started[env_ids] = True
    if getattr(env.cfg,'turn_round',False):
        env.wheel_events.reset(env_ids)
        env.turn_episode_dot[env_ids]=0.; env.turn_episode_norm[env_ids]=0.; env.turn_min_margin[env_ids]=2.


def fallen(env):
    g = env.scene['robot'].data.projected_gravity_b
    return (g[:, 2] > -.5) | (g[:, 1].abs() > .75)


def complete(env):
    update_events(env)
    return env.task_ready & (env.task_rear >= table(env, 'count'))


def stalled(env):
    update_events(env)
    return (env.task_no_progress >= round(6./env.step_dt)) & ~env.task_geometry


def time_out(env):
    length = (table(env, 'edges').gather(1, (table(env, 'count')-1)[:, None, None].expand(-1, 1, table(env, 'edges').shape[-1]))[:, 0].mean(-1)-table(env, 'entry_x')+1.)
    allowed = length/.35*1.8+6
    return (env.episode_length_buf-env.stairs_warmup_steps)*env.step_dt > allowed


def task_reward(env, term):
    update_events(env)
    r = env.scene['robot']; active = (~env.task_geometry) & (env.episode_length_buf >= env.stairs_warmup_steps)
    if term == 'velocity':
        return mdp.track_lin_vel_xy_exp(env, std=.35, command_name='base_velocity')*active
    if term == 'yaw':
        return mdp.track_ang_vel_z_exp(env, std=.15 if getattr(env.cfg,'turn_round',False) else .25, command_name='base_velocity')*active
    if term == 'wheel_events':
        return env.wheel_event_reward/env.step_dt
    if term == 'progress':
        command = env.command_manager.get_command('base_velocity').clone(); command[:, 2] = 0.
        cap = quat_apply(r.data.root_quat_w, command)[:, 0].clamp_min(0.)
        return torch.minimum(r.data.root_lin_vel_w[:, 0].clamp(-.35, .8), cap)*active
    if term == 'rear':
        return env.task_pulse.float()/env.step_dt
    if term == 'complete':
        return complete(env).float()/env.step_dt
    if term == 'stall':
        return ((env.task_no_progress*env.step_dt-2.).clamp(0., 4.)/4.)*active
    if term == 'failure':
        return (fallen(env) | stalled(env)).float()/env.step_dt
    if term == 'saturation':
        limits = torch.empty_like(r.data.applied_torque)
        for actuator in r.actuators.values(): limits[:, actuator.joint_indices] = actuator.effort_limit
        return (r.data.applied_torque.abs()/limits-.9).clamp_min(0).square().mean(-1)
    raise KeyError(term)


def critic_progress(env):
    update_events(env)
    return torch.stack((env.task_rear/table(env, 'count'), env.task_geometry.float(),
                        table(env, 'height'), table(env, 'count')/14.), -1)


def critic_scan(env):
    state(env); r = env.scene['robot']
    if not hasattr(env, 'task_scan_points'):
        y, x = torch.meshgrid(torch.linspace(-.6, .6, 9, device=env.device), torch.linspace(-.6, 1.2, 13, device=env.device), indexing='ij')
        env.task_scan_points = torch.stack((x.flatten(), y.flatten(), torch.zeros(117, device=env.device)), -1)
    p = quat_apply(yaw_quat(r.data.root_quat_w)[:, None].expand(-1, 117, -1), env.task_scan_points[None].expand(env.num_envs, -1, -1))
    p += (r.data.root_pos_w-env.scene.env_origins)[:, None]
    levels, _ = point_levels(p, table(env, 'edges'), table(env, 'ymin'), table(env, 'ymax'), table(env, 'strip_width'))
    return (levels*table(env, 'height')[:, None]-p[..., 2]).clamp(-1., 1.)


def configure(geometry_file, num_envs=4096, training=True, eval_stage=5, eval_column=0, moving=False, yaw_offset=0., turn_round=False, alternating=False, channel_aligned=False, entry_y_offset=0.):
    cfg = DeeproboticsS10FlatM20EnvCfg()
    cfg.geometry_file = str(geometry_file); cfg.training = training; cfg.eval_stage = eval_stage
    cfg.eval_column = eval_column; cfg.moving_entry = moving; cfg.entry_yaw_offset = yaw_offset
    cfg.turn_round=turn_round; cfg.channel_aligned=channel_aligned; cfg.entry_y_offset=entry_y_offset
    cfg.scene.num_envs = num_envs; cfg.scene.height_scanner_base = None
    cfg.scene.terrain.terrain_type = 'generator'
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(seed=42, size=(32., 8.), num_rows=len(STAGES),
        num_cols=2, curriculum=True, use_cache=False, border_width=0.,
        sub_terrains={f'flight{i}': TaskTerrainCfg(geometry_file=str(geometry_file), column=i, proportion=.5) for i in range(2)})
    cfg.scene.terrain.max_init_terrain_level = 0
    cfg.scene.terrain.physics_material.static_friction = cfg.scene.terrain.physics_material.dynamic_friction = .8
    cfg.scene.terrain.physics_material.restitution = 0.
    cfg.scene.terrain.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(.22, .30, .34), roughness=.85)
    cfg.scene.sky_light.spawn.texture_file = None
    cfg.scene.robot.spawn.articulation_props.enabled_self_collisions = True
    # Allocate the existing small buffer; reset explicitly selects zero until stage 8.
    for actuator in cfg.scene.robot.actuators.values(): actuator.min_delay = 0; actuator.max_delay = 2
    cfg.observations.critic.task_progress = ObservationTermCfg(func=critic_progress)
    cfg.observations.critic.task_scan = ObservationTermCfg(func=critic_scan)
    for group in (cfg.rewards, cfg.events, cfg.curriculum, cfg.terminations):
        for name in list(vars(group)): setattr(group, name, None)
    # Actual return scale: .25 per rear level, +2 final, -2 failure. No +100 race-to-finish bonus.
    for term, weight in dict(velocity=2., yaw=.5, progress=.5, rear=.25, complete=2., stall=-1., failure=-2., saturation=-2.).items():
        setattr(cfg.rewards, term, RewardTermCfg(func=task_reward, weight=weight, params={'term': term}))
    cfg.rewards.action_rate = RewardTermCfg(func=mdp.action_rate_l2, weight=-.005)
    if turn_round:
        cfg.rewards.yaw.weight=1.
        if alternating: cfg.rewards.wheel_events=RewardTermCfg(func=task_reward,weight=1.,params={'term':'wheel_events'})
    cfg.rewards.joint_limits = RewardTermCfg(func=mdp.joint_pos_limits, weight=-2., params={
        'asset_cfg': SceneEntityCfg('robot', joint_names=list(POLICY_JOINT_NAMES[:12]), preserve_order=True)})
    cfg.rewards.collision = RewardTermCfg(func=mdp.undesired_contacts, weight=-.5, params={
        'sensor_cfg': SceneEntityCfg('contact_forces', body_names='^(?!.*wheel).*$'), 'threshold': 10.})
    cfg.events.task_entry = EventTermCfg(func=reset_entry, mode='reset')
    if training:
        cfg.terminations.complete = TerminationTermCfg(func=complete)
        cfg.terminations.fallen = TerminationTermCfg(func=fallen)
        cfg.terminations.stalled = TerminationTermCfg(func=stalled)
        cfg.terminations.time_out = TerminationTermCfg(func=time_out, time_out=True)
    cfg.episode_length_s = 70.
    command = cfg.commands.base_velocity
    command.class_type = TaskCommand; command.resampling_time_range = (100., 100.)
    command.ranges.lin_vel_x = (.35, .35); command.ranges.lin_vel_y = command.ranges.ang_vel_z = (0., 0.)
    command.debug_vis = False
    cfg.viewer.resolution = (960, 640)
    return cfg
