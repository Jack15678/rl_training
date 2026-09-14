"""Native M20 Rough rewards/physics with an independent S10 upstairs task."""
import json
from pathlib import Path

import torch
import isaaclab.sim as sim_utils
from isaaclab.managers import CurriculumTermCfg, EventTermCfg, SceneEntityCfg, TerminationTermCfg
from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_euler_xyz
from rl_training.assets.deeprobotics import DEEPROBOTICS_S10_PRECONVERTED_CFG
from rl_training.tasks.manager_based.locomotion.velocity import mdp
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_m20.rough_env_cfg import DeeproboticsM20RoughEnvCfg
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_m20.agents.rsl_rl_ppo_cfg import DeeproboticsM20RoughPPORunnerCfg
import s10_stairs_task_env as task
from s10_stairs_task_env import table, wheel_state, update_events, fallen, time_out, TaskTerrainCfg
from s10_stairs_reference import entry_case_jitter, handoff_ready, wheel_lateral_extent


def state(env):
    if hasattr(env, 'rough_handoff_start'):
        return
    task.state(env)  # geometry tables and independent event diagnostics only
    env.task_frontier = 0
    env.entry_stage = 0
    env.entry_last_update = 0
    env.entry_window = []
    env.rough_handoff_start = torch.full_like(env.task_level, -1)
    env.rough_boundary_failed = torch.zeros_like(env.task_ready)
    env.rough_success = torch.zeros_like(env.task_ready)
    env.curriculum_changes = []


def sync_gait(env, env_ids=None):
    state(env)
    # The table's rows 6..8 are historical entrance/physics rows, not harder geometry.
    mean = env.task_level.clamp_max(5).float().mean()
    mdp.update_gait_level_from_terrain_mean(mean)
    return mean


def margin(env):
    pos = wheel_state(env)[0]
    extent = wheel_lateral_extent(env.scene['robot'].data.body_quat_w[:, env.stairs_wheel_ids])
    return torch.minimum(pos[..., 1]-extent-table(env, 'ymin')[:, None],
                         table(env, 'ymax')[:, None]-pos[..., 1]-extent).amin(-1)


def complete(env):
    update_events(env)
    _, _, over, support, _, _ = wheel_state(env)
    robot = env.scene['robot']
    good = handoff_ready(over, support, robot.data.projected_gravity_b[:, 2],
                         robot.data.root_lin_vel_w, robot.data.root_ang_vel_b[:, :2])
    return good & env.task_ready & (env.task_rear >= table(env, 'count'))


def finished(env):
    state(env); update_events(env)
    env.rough_boundary_failed |= margin(env) <= 0
    ready = complete(env) & ~env.rough_boundary_failed & ~fallen(env)
    first = ready & (env.rough_handoff_start < 0)
    env.rough_handoff_start[first] = env.episode_length_buf[first]
    observed = (env.rough_handoff_start >= 0) & (env.episode_length_buf-env.rough_handoff_start >= round(2/env.step_dt))
    env.rough_success = observed & ~env.rough_boundary_failed & ~fallen(env) & ~mdp.bad_orientation_2(env)
    return env.rough_success


def boundary_failure(env):
    state(env)
    env.rough_boundary_failed |= margin(env) <= 0
    return env.rough_boundary_failed


def stalled(env):
    update_events(env)
    # Include the geometry-to-support gap; only the actual base-policy phase is exempt.
    return (env.task_no_progress >= round(6/env.step_dt)) & (env.rough_handoff_start < 0)


def evaluation_events(env):
    update_events(env)
    return torch.zeros_like(env.task_ready)


def reset_entry(env, env_ids):
    state(env)
    n = len(env_ids); device = env.device
    old = env.task_started[env_ids]
    if env.cfg.training and old.any():
        ids = env_ids[old]; levels = env.task_level[ids]; won = env.rough_success[ids]
        ep = torch.bincount(levels, minlength=9); win = torch.bincount(levels[won], minlength=9)
        for key, value in (('task_stage_episodes', ep), ('task_lifetime_episodes', ep),
                           ('task_stage_success', win), ('task_lifetime_success', win)):
            getattr(env, key).add_(value)
        f = env.task_frontier; samples = int(env.task_stage_episodes[f])
        rate = float(env.task_stage_success[f]/max(samples, 1))
        if samples >= 512 and env.task_updates-env.task_last_update >= 50:
            new = f+1 if rate >= .8 and f < 5 else f-1 if rate < .2 and f > 0 else f
            if new != f:
                env.task_frontier = new
                env.task_upgrades += int(new > f); env.task_downgrades += int(new < f)
                env.task_last_update = env.task_updates
                env.task_stage_episodes.zero_(); env.task_stage_success.zero_()
                env.curriculum_changes.append(dict(update=env.task_updates, geometry=new, success=rate, samples=samples))
        # Separate entrance/command admission: straight -> .04 -> .08 -> .12 -> wider -> moving.
        if env.task_frontier == 5:
            selected = levels == 5
            if selected.any():
                ii = ids[selected]
                env.entry_window.append([len(ii), int(won[selected].sum()),
                    int((env.turn_min_margin[ii] > .2).sum()),
                    *env.turn_episode_dot[ii].sum(0).tolist(), *env.turn_episode_norm[ii].sum(0).tolist()])
            totals = torch.tensor(env.entry_window).sum(0) if env.entry_window else torch.zeros(7)
            if totals[0] >= 512 and env.task_updates-env.entry_last_update >= 100:
                gains = totals[3:5]/totals[5:7].clamp_min(1e-6)
                passed = totals[1]/totals[0] >= .95 and totals[2]/totals[0] >= .98
                passed = passed and (env.entry_stage == 0 or bool((totals[5:7] > .001).all() & (gains >= .25).all()))
                if passed and env.entry_stage < 5:
                    env.entry_stage += 1
                    env.curriculum_changes.append(dict(update=env.task_updates, entry=env.entry_stage,
                        samples=int(totals[0]), success=float(totals[1]/totals[0]), gains=gains.tolist()))
                env.entry_last_update = env.task_updates; env.entry_window = []
    if env.cfg.training:
        level = torch.full((n,), env.task_frontier, device=device, dtype=torch.long)
        easy = torch.rand(n, device=device) < .2
        level[easy] = torch.randint(env.task_frontier+1, (int(easy.sum()),), device=device)
    else:
        level = torch.full((n,), env.cfg.eval_stage, device=device, dtype=torch.long)
        env.scene.terrain.terrain_types[env_ids] = env.cfg.eval_column
    env.task_level[env_ids] = level
    terrain = env.scene.terrain
    terrain.terrain_levels[env_ids] = level
    terrain.env_origins[env_ids] = terrain.terrain_origins[level, terrain.terrain_types[env_ids]]
    env.scene.env_origins[env_ids] = terrain.env_origins[env_ids]
    sync_gait(env)
    jitter = torch.rand(n, 6, device=device)*2-1 if env.cfg.training else entry_case_jitter(env_ids)
    broad = float(env.entry_stage >= 4) if env.cfg.training else 0.
    warmup = (torch.rand(n, device=device) < .5) & (env.entry_stage >= 5) if env.cfg.training else torch.full((n,), env.cfg.moving_entry, device=device)
    env.stairs_warmup_steps[env_ids] = warmup.long()*round(1/env.step_dt)
    robot = env.scene['robot']; root = robot.data.default_root_state[env_ids].clone()
    root[:, :3] = env.scene.env_origins[env_ids]
    root[:, 0] += table(env, 'entry_x')[env_ids]+jitter[:, 0]*(.04+.08*broad)-.35*warmup
    root[:, 1] += jitter[:, 1]*(.03+.05*broad)+env.cfg.entry_y_offset
    root[:, 2] += .426
    y = root[:, 1]-env.scene.env_origins[env_ids, 1]
    slopes = torch.tensor([g['slope'] for row in env.task_geometries for g in row], device=device)
    bc = slopes[level*2+terrain.terrain_types[env_ids]]
    aligned = torch.rand(n, device=device) < .75 if env.cfg.training else torch.full((n,), env.cfg.channel_aligned, device=device)
    yaw = torch.where(aligned, 0., torch.atan(-(bc[:, 0]+2*bc[:, 1]*y)))
    yaw += jitter[:, 2]*(.04+.10*broad)+env.cfg.entry_yaw_offset
    root[:, 3:7] = quat_from_euler_xyz(jitter[:, 3]*.02, jitter[:, 4]*.02, yaw)
    root[:, 7:] = 0.; root[:, 7] = jitter[:, 5]*.04
    robot.write_root_pose_to_sim(root[:, :7], env_ids=env_ids)
    robot.write_root_velocity_to_sim(root[:, 7:], env_ids=env_ids)
    # Native joint reset, gains, startup randomization, external wrench and actuator-reset lag remain intact.
    for name in ('task_rear', 'task_pulse', 'stairs_support_steps', 'task_support_total', 'task_no_progress'):
        getattr(env, name)[env_ids] = 0
    for name in ('task_ready', 'task_geometry', 'rough_boundary_failed', 'rough_success'):
        getattr(env, name)[env_ids] = False
    env.rough_handoff_start[env_ids] = -1
    env.task_best_x[env_ids] = root[:, 0]-env.scene.env_origins[env_ids, 0]
    env.task_started[env_ids] = True; env.task_cached_step = env.common_step_counter
    env.wheel_events.reset(env_ids)
    env.turn_episode_dot[env_ids] = 0.; env.turn_episode_norm[env_ids] = 0.; env.turn_min_margin[env_ids] = 2.
    if hasattr(env, '_action_smooth_prev_prev_action'):
        env._action_smooth_prev_prev_action[env_ids] = 0.
    if hasattr(env, '_feet_air_time_ang_z_height_state'):
        z = robot.data.body_pos_w[env_ids][:, env.stairs_wheel_ids, 2]-env.scene.env_origins[env_ids, 2:3]
        for value in env._feet_air_time_ang_z_height_state.values(): value[env_ids] = z


class UpstairsCommand(mdp.UniformThresholdVelocityCommand):
    def _resample_command(self, env_ids):
        state(self._env)
        self.vel_command_b[env_ids] = self.vel_command_b.new_tensor([.35, 0., 0.])
        self.is_standing_env[env_ids] = self.is_heading_env[env_ids] = False
        if not hasattr(self, 'stair_yaw_targets'):
            self.stair_yaw_targets = torch.zeros(self.num_envs, device=self.device)
            self.pulse_start = torch.full_like(self.stair_yaw_targets, float('inf'))
            self.pulse_level = torch.ones_like(self.stair_yaw_targets)
            self.pulse_duration = torch.ones_like(self.stair_yaw_targets)
        env = self._env; n = len(env_ids)
        amplitude = (0., .04, .08, .12, .12, .12)[env.entry_stage]
        sign = torch.where(torch.rand(n, device=self.device) < .5, -1., 1.)
        self.stair_yaw_targets[env_ids] = amplitude*sign*(torch.rand(n, device=self.device) < .45)
        self.pulse_start[env_ids] = float('inf')
        fractions = torch.tensor([.15, .45, .72], device=self.device)
        self.pulse_level[env_ids] = (fractions[torch.randint(3, (n,), device=self.device)]*table(env, 'count')[env_ids]).ceil()
        self.pulse_duration[env_ids] = .6+torch.rand(n, device=self.device)*.6

    def _update_command(self):
        if not self._env.cfg.training or not hasattr(self, 'pulse_start'):
            return
        env = self._env; elapsed = (env.episode_length_buf-env.stairs_warmup_steps)*env.step_dt
        trigger = (env.task_rear >= self.pulse_level) & (elapsed >= 0) & torch.isinf(self.pulse_start)
        self.pulse_start[trigger] = elapsed[trigger]
        phase = elapsed-self.pulse_start
        self.vel_command_b[:, 2] = self.stair_yaw_targets*((phase >= 0) & (phase < self.pulse_duration))
        self.vel_command_b[env.rough_handoff_start >= 0, 2] = 0.


@configclass
class S10StairsM20RoughEnvCfg(DeeproboticsM20RoughEnvCfg):
    geometry_file: str = ''
    training: bool = True
    eval_stage: int = 5
    eval_column: int = 0
    moving_entry: bool = False
    entry_yaw_offset: float = 0.
    entry_y_offset: float = 0.
    channel_aligned: bool = True
    turn_round: bool = True  # enable existing wheel diagnostics, never its legacy reward/configuration

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = DEEPROBOTICS_S10_PRECONVERTED_CFG.replace(prim_path='{ENV_REGEX_NS}/Robot')
        self.scene.robot.spawn.articulation_props.enabled_self_collisions = True
        for group in (self.observations.policy, self.observations.critic):
            group.joint_pos.func = mdp.s10_joint_pos_rel
            group.joint_pos.params = dict(asset_cfg=SceneEntityCfg('robot', joint_names=self.joint_names, preserve_order=True), wheel_count=4)
            group.joint_vel.params['asset_cfg'] = SceneEntityCfg('robot', joint_names=self.joint_names, preserve_order=True)
        self.disable_zero_weight_rewards()
        self.events.randomize_reset_base = EventTermCfg(func=reset_entry, mode='reset')
        self.curriculum.terrain_levels = CurriculumTermCfg(func=sync_gait)
        self.terminations.terrain_out_of_bounds = TerminationTermCfg(func=boundary_failure)
        self.terminations.time_out = TerminationTermCfg(func=time_out, time_out=True)
        self.terminations.complete = TerminationTermCfg(func=finished)
        self.terminations.stalled = TerminationTermCfg(func=stalled)
        self.episode_length_s = 90.
        command = self.commands.base_velocity
        command.class_type = UpstairsCommand
        command.heading_command = False; command.rel_heading_envs = 0.
        command.resampling_time_range = (100., 100.)
        command.ranges.lin_vel_x = (.35, .35)
        command.ranges.lin_vel_y = command.ranges.ang_vel_z = (0., 0.)
        for name in ('rel_standing_envs', 'rel_zero_vel_envs', 'rel_only_lin_y_envs', 'rel_only_lin_x_envs', 'rel_only_ang_z_envs'):
            setattr(command, name, 0.)
        command.debug_vis = False


@configclass
class S10StairsM20RoughPPORunnerCfg(DeeproboticsM20RoughPPORunnerCfg):
    experiment_name = 's10_stairs_m20_rough_20260914'
    max_iterations = 1000


def configure(geometry_file, num_envs=4096, training=True, eval_stage=5, eval_column=0,
              moving=False, yaw_offset=0., channel_aligned=True, entry_y_offset=0.):
    cfg = S10StairsM20RoughEnvCfg()
    cfg.geometry_file = str(geometry_file); cfg.training = training
    cfg.eval_stage = eval_stage; cfg.eval_column = eval_column; cfg.moving_entry = moving
    cfg.entry_yaw_offset = yaw_offset; cfg.channel_aligned = channel_aligned; cfg.entry_y_offset = entry_y_offset
    cfg.scene.num_envs = num_envs
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(seed=42, size=(32., 8.), num_rows=9,
        num_cols=2, curriculum=True, use_cache=False, border_width=0.,
        sub_terrains={f'flight{i}': TaskTerrainCfg(geometry_file=str(geometry_file), column=i, proportion=.5) for i in range(2)})
    cfg.scene.terrain.max_init_terrain_level = 0
    cfg.scene.terrain.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(.22, .30, .34), roughness=.85)
    cfg.scene.sky_light.spawn.texture_file = None
    cfg.viewer.resolution = (960, 640)
    if not training:
        for name in vars(cfg.terminations): setattr(cfg.terminations, name, None)
        cfg.terminations.observe_task = TerminationTermCfg(func=evaluation_events)
    return cfg
