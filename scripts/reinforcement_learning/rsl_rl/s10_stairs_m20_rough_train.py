"""One S10 upstairs experiment: native Rough PPO, official actor, explicit stage budget."""
import argparse
import copy
import inspect
import json
import os
from pathlib import Path
import signal
import time
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument('--geometry', required=True)
parser.add_argument('--output', required=True)
parser.add_argument('--mode', choices=('check', 'train', 'eval'), required=True)
parser.add_argument('--num_envs', type=int, default=4096)
parser.add_argument('--iterations', type=int, default=1000)
parser.add_argument('--checkpoint')
parser.add_argument('--resume', action='store_true')
parser.add_argument('--actor_onnx', default='pretrained/s10/policy.onnx')
parser.add_argument('--experiment', default='s10_stairs_m20_rough_20260914')
parser.add_argument('--eval_stage', type=int, default=5)
parser.add_argument('--eval_column', type=int, default=0)
parser.add_argument('--moving', action='store_true')
parser.add_argument('--entry_yaw_offset', type=float, default=0.)
parser.add_argument('--entry_y_offset', type=float, default=0.)
parser.add_argument('--edge_aligned', action='store_true')
parser.add_argument('--yaw_rate', type=float, default=0.)
parser.add_argument('--pulse_fraction', type=float, default=-1.)
parser.add_argument('--pulse_duration', type=float, default=1.)
parser.add_argument('--paired_pulse', action='store_true')
parser.add_argument('--video', action='store_true')
parser.add_argument('--video_case', type=int, default=0)
parser.add_argument('--video_view', choices=('side', 'top'), default='side')
parser.add_argument('--substep_diagnostics', action='store_true')
parser.add_argument('--seed', type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
assert 1 <= args.iterations <= 1000, 'Each launch stops for review by 1000 updates'
assert args.mode != 'train' or args.num_envs == 4096
assert not args.resume or args.checkpoint
args.turn_round = True; args.path_feedback = False
if args.video: args.enable_cameras = True
app = AppLauncher(args).app

import numpy as np
import torch
from onnx.reference import ReferenceEvaluator
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner
from cli_args import convert_rsl_rl_cfg_dict
from onnx_actor_warmstart import warmstart_actor_mlp
from s10_policy_prefix import install_training_prefix
import s10_stairs_m20_rough_env as task
from s10_stairs_task import check as geometry_check


def curriculum(raw):
    return dict(frontier=raw.task_frontier, entry_stage=raw.entry_stage, updates=raw.task_updates,
        last_update=raw.task_last_update, entry_last_update=raw.entry_last_update,
        upgrades=raw.task_upgrades, downgrades=raw.task_downgrades,
        distribution=torch.bincount(raw.task_level, minlength=9).tolist(),
        gait_level=float(task.mdp.get_gait_level_tensor(raw)[0]),
        mean_geometry=float(raw.task_level.clamp_max(5).float().mean()),
        episodes=raw.task_lifetime_episodes.tolist(), successes=raw.task_lifetime_success.tolist(),
        window_episodes=raw.task_stage_episodes.tolist(), window_successes=raw.task_stage_success.tolist(),
        entry_window=raw.entry_window, changes=raw.curriculum_changes)


def check_config(cfg, agent):
    original = task.DeeproboticsM20RoughEnvCfg()
    assert cfg.rewards.to_dict() == original.rewards.to_dict()
    assert cfg.sim.to_dict() == original.sim.to_dict()
    assert cfg.actions.to_dict() == original.actions.to_dict()
    for name in vars(original.events):
        if name != 'randomize_reset_base':
            a, b = getattr(cfg.events, name), getattr(original.events, name)
            assert (a.to_dict() if a else a) == (b.to_dict() if b else b), name
    for name in ('height_scanner', 'height_scanner_base', 'contact_forces'):
        assert getattr(cfg.scene, name).to_dict() == getattr(original.scene, name).to_dict(), name
    assert cfg.scene.terrain.physics_material.to_dict() == original.scene.terrain.physics_material.to_dict()
    for name in ('policy', 'critic'):
        a, b = getattr(cfg.observations, name).to_dict(), getattr(original.observations, name).to_dict()
        for term in ('joint_pos', 'joint_vel'):
            a[term].pop('func'); b[term].pop('func'); a[term].pop('params'); b[term].pop('params')
        assert a == b
    a, b = agent.to_dict(), task.DeeproboticsM20RoughPPORunnerCfg().to_dict()
    for name in ('experiment_name', 'max_iterations'): a.pop(name); b.pop(name)
    assert a == b


def source_audit(raw, output):
    rows = []; sources = []
    for name in raw.reward_manager.active_terms:
        term = raw.reward_manager.get_term_cfg(name)
        fn = term.func if inspect.isfunction(term.func) else type(term.func)
        source = inspect.getsource(fn)
        rows.append(dict(name=name, function=fn.__module__+':'+fn.__name__, file=inspect.getfile(fn),
            weight=term.weight, weight_times_dt=term.weight*raw.step_dt, params=str(term.params),
            gait_multiplier='get_gait_level_tensor' in source))
        sources.append(f'\n# {name}: {inspect.getfile(fn)}\n{source}')
    (output/'reward_sources.py.txt').write_text(''.join(sources))
    (output/'reward_audit.json').write_text(json.dumps(rows, indent=2))
    (output/'loaded_paths.json').write_text(json.dumps(dict(cwd=os.getcwd(), trainer=__file__, env=task.__file__,
        rewards=inspect.getfile(task.mdp.track_lin_vel_xy_exp), robot_usd=raw.cfg.scene.robot.spawn.usd_path,
        onnx=str(Path(args.actor_onnx).resolve())), indent=2))


@torch.inference_mode()
def physical_check(env, runner, output):
    raw = env.unwrapped; robot = raw.scene['robot']
    reference = ReferenceEvaluator(args.actor_onnx)
    obs = env.get_observations(); inputs = obs['policy'][:32]
    with torch.inference_mode(): actual = runner.alg.actor.mlp(inputs).cpu().numpy()
    expected = reference.run(None, {reference.input_names[0]: inputs.cpu().numpy()})[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
    assert obs['policy'].shape == (raw.num_envs, 57) and obs['critic'].shape == (raw.num_envs, 247)
    assert raw.action_manager.total_action_dim == 16
    assert raw.cfg.sim.dt == .005 and raw.cfg.decimation == 4
    assert raw.cfg.observations.policy.enable_corruption and not raw.cfg.observations.critic.enable_corruption
    report = dict(actor_dim=57, critic_dim=247, action_dim=16, onnx_max_error=float(abs(actual-expected).max()),
        ppo_updates=0, optimizer_steps=0, physics_dt=.005, control_dt=.02, phases=[])
    near_edges = torch.tensor([min(b['pos'][0]-b['size'][0]/2 for b in g['boxes'])
        for row in raw.task_geometries for g in row], device=raw.device)
    reset_prefix_boundary = install_training_prefix(runner, raw, output, args.actor_onnx, lambda: raw.rough_handoff_start >= 0)
    for level, entry, steps in ((0, 0, 72), (2, 1, 72), (5, 5, 552)):
        raw.task_started.zero_(); raw.task_frontier = level; raw.entry_stage = entry
        obs = env.reset()
        reset_prefix_boundary()
        if isinstance(obs, tuple): obs = obs[0]
        gain = float(task.mdp.get_gait_level_tensor(raw)[0]); mean = raw.task_level.float().mean().item()
        assert abs(gain-(0. if mean <= 0 else np.exp(mean-3) if mean < 3 else 1.)) < 1e-6
        assert (obs['policy'][:, 21:25].abs() <= .010001).all() and obs['policy'][:, 21:25].abs().sum() > 0
        clean = raw.cfg.observations.critic.joint_pos.func(raw, **raw.cfg.observations.critic.joint_pos.params)
        assert not clean[:, 12:].any()
        material = robot.root_physx_view.get_material_properties()
        masses = robot.root_physx_view.get_masses()
        assert float(material[..., 0].max()-material[..., 0].min()) > .1
        assert masses[:, 0].std() > 0
        assert robot.actuators['leg'].stiffness.std() > 0
        lags = robot.actuators['wheel'].velocities_delay_buffer.time_lags
        assert set(lags.tolist()) == {0, 1}
        start_moving = int((raw.stairs_warmup_steps > 0).sum())
        saturation = contacts = missing_rays = discarded_count = kept_rollout = 0
        max_jump = 0.; sample_count = 0; switch_trace = []
        for i in range(steps):
            previous_root = robot.data.root_pos_w.clone()
            previous_action = raw.action_manager.action.clone()
            switching = (raw.stairs_warmup_steps > 0) & (raw.episode_length_buf == raw.stairs_warmup_steps)
            excluded = (raw.episode_length_buf < raw.stairs_warmup_steps) | (raw.rough_handoff_start >= 0)
            discarded_count += int(excluded.sum()); kept_rollout += int((~excluded).sum())
            with torch.inference_mode():
                action = runner.alg.act(obs)
                obs, reward, done, extras = env.step(action)
                runner.alg.process_env_step(obs, reward, done, extras)
                if runner.alg.storage.step == runner.alg.storage.num_transitions_per_env:
                    runner.alg.compute_returns(obs)
                    batch_count = 0
                    for batch in runner.alg.storage.mini_batch_generator(4, 1): batch_count += len(batch.actions)
                    assert batch_count == kept_rollout//4*4
                    sample_count += batch_count; kept_rollout = 0
                    runner.alg.storage.clear()
            assert torch.isfinite(obs['policy']).all() and torch.isfinite(obs['critic']).all() and torch.isfinite(reward).all()
            hits = raw.scene['height_scanner'].data.ray_hits_w
            base_hits = raw.scene['height_scanner_base'].data.ray_hits_w
            assert hits.shape[1] == 187 and base_hits.shape[1] == 9
            for sensor_name in ('height_scanner', 'height_scanner_base'):
                sensor = raw.scene[sensor_name]
                starts = sensor._ray_starts_w-raw.scene.env_origins[:, None]
                finite = torch.isfinite(sensor.data.ray_hits_w).all(-1)
                strip = ((starts[..., 1]-task.table(raw, 'ymin')[:, None])/task.table(raw, 'strip_width')[:, None]).floor().long().clamp(0, task.table(raw, 'far').shape[1]-1)
                near = near_edges[raw.task_level*2+raw.scene.terrain.terrain_types]
                inside = (starts[..., 0] > near[:, None]+1e-4) & (starts[..., 0] < task.table(raw, 'far').gather(1, strip)-1e-4)
                inside &= (starts[..., 1] > task.table(raw, 'ymin')[:, None]+1e-4) & (starts[..., 1] < task.table(raw, 'ymax')[:, None]-1e-4)
                missing_rays += int((~finite).sum())
                if (inside & ~finite).any():
                    bad = (inside & ~finite).nonzero()
                    (output/'interior_ray_failure.json').write_text(json.dumps(dict(sensor=sensor_name, phase=level, step=i,
                        indices=bad.tolist(), starts=starts[bad[:, 0], bad[:, 1]].tolist(),
                        root=(robot.data.root_pos_w-raw.scene.env_origins)[bad[:, 0]].tolist(),
                        stages=raw.task_level[bad[:, 0]].tolist(), done=done[bad[:, 0]].tolist()), indent=2))
                    raise AssertionError('Missing ray inside modeled mesh; see interior_ray_failure.json')
            forces = raw.scene['contact_forces'].data.net_forces_w[:, raw.stairs_contact_ids]
            contacts += int((forces.norm(dim=-1) > 5).sum())
            saturation += int((robot.data.applied_torque[:, raw.stairs_joint_ids[12:]].abs() >= 13.72).sum())
            valid = switching & ~done.bool()
            if valid.any():
                max_jump = max(max_jump, float((robot.data.root_pos_w[valid]-previous_root[valid]).norm(dim=-1).max()))
                torch.testing.assert_close(raw._action_smooth_prev_prev_action[valid], previous_action[valid])
                ii = valid.nonzero().flatten()[:4]
                switch_trace.append(dict(step=i, ids=ii.tolist(), root=robot.data.root_state_w[ii].tolist(),
                    previous_action=previous_action[ii].tolist(), smooth_previous=raw._action_smooth_prev_prev_action[ii].tolist(),
                    q=robot.data.joint_pos[ii].tolist(), dq=robot.data.joint_vel[ii].tolist(),
                    position_target=robot.data.joint_pos_target[ii].tolist(), velocity_target=robot.data.joint_vel_target[ii].tolist()))
        assert contacts > 0 and sample_count > 0 and len(runner.alg.optimizer.state) == 0
        assert not start_moving or (switch_trace and discarded_count > 0)
        report['phases'].append(dict(geometry_frontier=level, entrance_stage=entry, gait=gain, mean_geometry=mean,
            moving=start_moving, steps=steps, optimizer_samples_inspected=sample_count, prefix_handoff_samples_excluded=discarded_count,
            contacts=contacts, outside_mesh_missing_rays=missing_rays,
            wheel_saturated_control_samples=saturation, switch_max_displacement=max_jump,
            friction_min=float(material[..., 0].min()), friction_max=float(material[..., 0].max()), delays=sorted(set(lags.tolist()))))
        (output/f'check_switches_geometry{level}.json').write_text(json.dumps(switch_trace))
    # Controlled branch fixture, not a claimed successful ascent or a PPO update.
    raw.task_started.zero_(); raw.task_frontier = raw.entry_stage = 0
    obs = env.reset(); reset_prefix_boundary()
    if isinstance(obs, tuple): obs = obs[0]
    original_event_step = raw.wheel_events.step
    recorded_event_masks = []
    def event_step(*values):
        recorded_event_masks.append(values[-1].clone())
        return original_event_step(*values)
    raw.wheel_events.step = event_step
    kept = 0
    for i in range(24):
        kept += int((raw.rough_handoff_start < 0).sum())
        action = runner.alg.act(obs)
        raw.task_geometry.fill_(True)
        obs, reward, done, extras = env.step(action)
        if i == 0:
            assert recorded_event_masks[-1].all(), 'Geometry must not close the Rough wheel diagnostics'
            raw.rough_handoff_start[:8] = raw.episode_length_buf[:8]
        runner.alg.process_env_step(obs, reward, done, extras)
        if i == 0:
            assert runner.alg.storage.dones[0, :8].all(), 'Final student return must end at handoff'
    runner.alg.compute_returns(obs)
    sampled = sum(len(b.actions) for b in runner.alg.storage.mini_batch_generator(4, 1))
    assert sampled == kept//4*4 and len(runner.alg.optimizer.state) == 0
    runner.alg.storage.clear(); raw.wheel_events.step = original_event_step
    report['synthetic_handoff_boundary'] = dict(physics_steps=24, optimizer_samples_inspected=sampled,
        geometry_does_not_close_events=True, student_return_barrier=True, ppo_updates=0)
    (output/'check_passed.json').write_text(json.dumps(report, indent=2))
    print('STAIRS_ROUGH_ZERO_PPO_PASSED', json.dumps(report), flush=True)


def train(env, runner, output, completed):
    import fcntl
    raw = env.unwrapped; initial = completed
    lock = (output.parent/'training.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    budget_path = output.parent/'ppo_budget.jsonl'
    consumed_before = sum(json.loads(line)['consumed_update'] for line in budget_path.read_text().splitlines()) if budget_path.exists() else 0
    assert completed == consumed_before, 'Resume only the latest state of this single experiment'
    assert completed+args.iterations <= 10000
    install_training_prefix(runner, raw, output, args.actor_onnx, lambda: raw.rough_handoff_start >= 0)
    from s10_flat_m20_telemetry import install_telemetry
    install_telemetry(runner, raw, output)
    original_update, original_save = runner.alg.update, runner.save
    optimizer_steps = 0; stopping = False; started = time.monotonic()
    def optimizer_step(*unused):
        nonlocal optimizer_steps
        optimizer_steps += 1
    runner.alg.optimizer.register_step_post_hook(optimizer_step)
    def stop(*unused):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    names = raw.reward_manager.active_terms
    sums = torch.zeros(3, len(names), device=raw.device); counts = torch.zeros(3, device=raw.device)
    nonzero = sums.clone(); gates = torch.zeros(5, device=raw.device)
    compute = raw.reward_manager.compute
    def rewards(dt):
        result = compute(dt)
        # compute() runs after the episode counter advances and before reset.
        masks = ((raw.stairs_warmup_steps > 0) & (raw.episode_length_buf <= raw.stairs_warmup_steps),
                 (raw.rough_handoff_start >= 0) & (raw.episode_length_buf > raw.rough_handoff_start))
        masks = (masks[0], masks[1], ~masks[0] & ~masks[1])
        for j, mask in enumerate(masks):
            sums[j] += raw.reward_manager._step_reward[mask].sum(0)*dt
            nonzero[j] += (raw.reward_manager._step_reward[mask] != 0).sum(0)
            counts[j] += mask.sum()
        cmd = raw.command_manager.get_command('base_velocity'); xy = cmd[:, :2].norm(dim=-1)
        hits = raw.scene['height_scanner_base'].data.ray_hits_w[..., 2]
        valid = torch.isfinite(hits) & (hits.abs() <= 1e6)
        heights = torch.where(valid, hits, 0.).sum(-1)/valid.sum(-1).clamp_min(1)-raw.scene.env_origins[:, 2]
        gates.add_(torch.stack(((xy < .5)&(cmd[:, 2].abs() > .05), (xy < .1)&(cmd[:, 2].abs() > .1),
            (heights > .06)&valid.any(-1), cmd[:, 2].abs() > .1, xy < .06)).sum(1))
        return result
    raw.reward_manager.compute = rewards
    def save_state(reason):
        path = output/f'model_update{completed:04d}.pt'
        info = dict(experiment=args.experiment, new_updates=completed, curriculum=curriculum(raw), stop_reason=reason)
        info['rng'] = dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all(), numpy=np.random.get_state())
        previous_iteration = runner.current_learning_iteration
        runner.current_learning_iteration = completed
        original_save(str(path), info)
        runner.current_learning_iteration = previous_iteration
        info.pop('rng')
        (output/'training_status.json').write_text(json.dumps(dict(**info, checkpoint=str(path), elapsed_s=time.monotonic()-started), indent=2))
    class StopRequested(Exception): pass
    def update():
        nonlocal completed
        before = optimizer_steps
        try:
            result = original_update()
        finally:
            consumed = optimizer_steps > before
            attempt = dict(update=completed+1, optimizer_steps=optimizer_steps-before, consumed_update=int(consumed), launch=str(output))
            for path in (output/'update_attempts.jsonl', budget_path):
                with path.open('a') as f: f.write(json.dumps(attempt)+'\n')
            if consumed: completed += 1
        assert optimizer_steps-before == 20
        raw.task_updates = completed
        row = dict(new_updates=completed, optimizer_steps=optimizer_steps, elapsed_s=time.monotonic()-started,
            learning_rate=runner.alg.learning_rate, std=runner.alg.actor.distribution.log_std_param.exp().tolist(),
            curriculum=curriculum(raw), losses=result, reward_terms=names, phases=['prefix', 'handoff', 'student'],
            samples=counts.tolist(), mean_dt_contribution=(sums/counts[:, None].clamp_min(1)).tolist(),
            nonzero_rate=(nonzero/counts[:, None].clamp_min(1)).tolist(),
            gates=dict(zip(('rotation', 'slide', 'high_terrain', 'airtime_turn', 'stand_still'), (gates/counts.sum().clamp_min(1)).tolist())),
            cuda_peak_mib=torch.cuda.max_memory_allocated()/2**20)
        with (output/'updates.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
        sums.zero_(); nonzero.zero_(); counts.zero_(); gates.zero_()
        if completed % 100 == 0 or completed == initial+args.iterations or stopping:
            save_state('stage_complete' if completed == initial+args.iterations else 'requested_stop' if stopping else 'checkpoint')
        if stopping: raise StopRequested()
        return result
    runner.alg.update = update
    runner.save = lambda *unused, **kwargs: None  # exact completed-count saves above
    try:
        runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=False)
    except StopRequested:
        runner.logger.stop_logging_writer()
    except BaseException:
        raw.task_updates = completed
        save_state('runtime_error')
        raise
    print('STAIRS_ROUGH_TRAIN_FINISHED', completed, flush=True)


def main():
    output = Path(args.output).resolve(); output.mkdir(parents=True, exist_ok=True)
    assert not (output/'updates.jsonl').exists(), 'Use a new launch directory; never overwrite a training ledger'
    torch.manual_seed(args.seed); geometry_check()
    cfg = task.configure(Path(args.geometry).resolve(), args.num_envs, args.mode != 'eval',
        args.eval_stage, args.eval_column, args.moving, args.entry_yaw_offset, not args.edge_aligned, args.entry_y_offset)
    agent = task.S10StairsM20RoughPPORunnerCfg(); check_config(cfg, agent)
    cfg.seed = agent.seed = args.seed
    if args.video:
        from isaaclab.assets import AssetBaseCfg
        from isaaclab.sim.spawners.spawner_cfg import SpawnerCfg
        from s10_stairs_task_eval import spawn_video_camera
        cfg.viewer.cam_prim_path = '/World/StairsVideoCamera'
        cfg.scene.video_camera = AssetBaseCfg(prim_path=cfg.viewer.cam_prim_path, spawn=SpawnerCfg(func=spawn_video_camera))
    raw = ManagerBasedRLEnv(cfg=cfg, render_mode='rgb_array' if args.video else None)
    env = RslRlVecEnvWrapper(raw, clip_actions=100.)
    train_cfg = convert_rsl_rl_cfg_dict(agent.to_dict())
    runner = OnPolicyRunner(env, copy.deepcopy(train_cfg), log_dir=str(output) if args.mode == 'train' else None, device=raw.device)
    critic = {k: v.clone() for k, v in runner.alg.critic.state_dict().items()}
    warmstart_actor_mlp(args.actor_onnx, runner.alg.actor.mlp)
    assert all(torch.equal(v, runner.alg.critic.state_dict()[k]) for k, v in critic.items())
    assert len(runner.alg.optimizer.state) == 0 and runner.current_learning_iteration == 0
    torch.testing.assert_close(runner.alg.actor.distribution.log_std_param.exp(), torch.ones(16, device=raw.device))
    assert runner.alg.learning_rate == .001
    completed = 0
    if args.checkpoint:
        source = torch.load(args.checkpoint, map_location=raw.device, weights_only=False)
        assert source['infos']['experiment'] == args.experiment
        assert args.resume or args.mode == 'eval'
        runner.load(args.checkpoint)
        completed = source['infos']['new_updates']
        runner.current_learning_iteration = completed
        runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]['lr']
        saved = source['infos']['curriculum']
        for attr, key in (('task_frontier', 'frontier'), ('entry_stage', 'entry_stage'), ('task_last_update', 'last_update'),
                          ('entry_last_update', 'entry_last_update'), ('task_upgrades', 'upgrades'), ('task_downgrades', 'downgrades')):
            setattr(raw, attr, saved[key])
        for attr, key in (('task_lifetime_episodes', 'episodes'), ('task_lifetime_success', 'successes'),
                          ('task_stage_episodes', 'window_episodes'), ('task_stage_success', 'window_successes')):
            getattr(raw, attr)[:] = torch.tensor(saved[key], device=raw.device)
        raw.entry_window = saved['entry_window']; raw.curriculum_changes = saved['changes']; raw.task_updates = completed
        raw.task_started.zero_(); env.reset(); task.sync_gait(raw)
        if args.resume:
            rng = source['infos']['rng']
            torch.set_rng_state(rng['torch'].cpu()); torch.cuda.set_rng_state_all([x.cpu() for x in rng['cuda']])
            np.random.set_state(rng['numpy'])
    obs = env.get_observations()
    assert obs['policy'].shape == (args.num_envs, 57) and obs['critic'].shape == (args.num_envs, 247)
    source_audit(raw, output)
    manifest = dict(actor_source=args.actor_onnx, source_checkpoint=args.checkpoint, critic_new=not bool(args.checkpoint), optimizer_states=len(runner.alg.optimizer.state),
        exploration_std=runner.alg.actor.distribution.log_std_param.exp().tolist(), completed=completed,
        actor_dim=57, critic_dim=247, action_dim=16, no_reference_loss=True, curriculum=curriculum(raw))
    (output/'initialization.json').write_text(json.dumps(manifest, indent=2))
    (output/'command.json').write_text(json.dumps(vars(args), indent=2))
    dump_yaml(str(output/'env.yaml'), cfg); dump_yaml(str(output/'agent.yaml'), train_cfg)
    if args.mode == 'check': physical_check(env, runner, output)
    elif args.mode == 'train': train(env, runner, output, completed)
    else:
        from s10_stairs_task_eval import evaluate
        evaluate(env, runner, output, args, task_api=task)
    env.close()


if __name__ == '__main__':
    try: main()
    except BaseException:
        import traceback, sys
        traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush(); os._exit(1)
    finally: app.close()
