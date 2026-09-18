"""Bounded phase experiment: zero-PPO check, fresh/resumed native PPO, fixed evaluation."""
import argparse
import json
from pathlib import Path
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument('--mode', choices=('check', 'train', 'eval'), required=True)
parser.add_argument('--group', choices=('A', 'B', 'C', 'D', 'E'), required=True)
parser.add_argument('--output', required=True)
parser.add_argument('--checkpoint')
parser.add_argument('--num_envs', type=int, default=4096)
parser.add_argument('--steps', type=int, default=1100)
parser.add_argument('--updates', type=int, default=500, help='Additional PPO updates, including when resuming')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import numpy as np
import torch
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner
import rl_training.tasks
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.flat_m20_phase_env_cfg import (
    DeeproboticsS10FlatM20PhaseAEnvCfg, DeeproboticsS10FlatM20PhaseBEnvCfg,
    DeeproboticsS10FlatM20PhaseCEnvCfg, DeeproboticsS10FlatM20PhaseDEnvCfg,
    DeeproboticsS10FlatM20PhaseEEnvCfg,
    DeeproboticsS10FlatM20PhasePPORunnerCfg)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.flat_m20_native_env_cfg import DeeproboticsS10FlatM20NativeEnvCfg
from rl_training.tasks.manager_based.locomotion.velocity.mdp import rewards
from cli_args import convert_rsl_rl_cfg_dict
from onnx_actor_warmstart import warmstart_actor_mlp, load_onnx_gemm_parameters
from s10_flat_m20_telemetry import install_telemetry
from s10_flat_eval import configure_evaluation, actuator_effort_limits
from s10_flat_phase_metrics import cases, score
from s10_flat_ef import verify_continuation

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def main():
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    assert args.updates > 0 and args.updates % 100 == 0
    if args.mode == 'train':
        assert not (out/'ppo_telemetry.jsonl').exists(), 'Use a new output directory for each continuation'
    cfg = {'A': DeeproboticsS10FlatM20PhaseAEnvCfg, 'B': DeeproboticsS10FlatM20PhaseBEnvCfg,
           'C': DeeproboticsS10FlatM20PhaseCEnvCfg, 'D': DeeproboticsS10FlatM20PhaseDEnvCfg,
           'E': DeeproboticsS10FlatM20PhaseEEnvCfg}[args.group]()
    native = DeeproboticsS10FlatM20NativeEnvCfg()
    for name in ('commands', 'events', 'actions', 'terminations', 'curriculum'):
        assert getattr(cfg, name).to_dict() == getattr(native, name).to_dict(), name
    sim, native_sim = cfg.sim.to_dict(), native.sim.to_dict()
    assert {k for k in sim if sim[k] != native_sim[k]} == {'dt', 'render_interval'}
    assert cfg.sim.dt == .0025 and cfg.decimation == 8
    assert cfg.sim.dt * cfg.decimation == native.sim.dt * native.decimation == .02
    assert cfg.scene.contact_forces.update_period == cfg.sim.dt
    assert cfg.scene.contact_forces.history_length == cfg.decimation
    assert all(a.min_delay == 0 and a.max_delay == 2 for a in cfg.scene.robot.actuators.values())
    a, b = cfg.rewards.to_dict(), native.rewards.to_dict()
    changed = [name for name in a if a[name] != b.get(name)]
    expected_changes = set() if args.group == 'A' else {'phase_foot_trajectory_exp', 'joint_pos_limits', 'action_rate_l2'}
    if args.group == 'C':
        expected_changes.add('feet_air_time_ang_z_M20')
        baseline = DeeproboticsS10FlatM20PhaseBEnvCfg().rewards.to_dict()
        assert {key for key in a if a[key] != baseline[key]} == {'feet_air_time_ang_z_M20'}
        term = cfg.rewards.feet_air_time_ang_z_M20
        assert term.weight == 50. and term.params['threshold'] == .2
        assert term.params['foot_height_threshold'] == 0. and term.params['use_gait_level'] is False
    if args.group in ('D', 'E'):
        diagonal_terms = {'rotation_gait_status', 'rotation_gait_symmetry'}
        expected_changes.update(diagonal_terms)
        if args.group == 'D':
            baseline = DeeproboticsS10FlatM20PhaseBEnvCfg().rewards.to_dict()
            assert {key for key in a if a[key] != baseline[key]} == diagonal_terms
            for name, weight in (('rotation_gait_status', 2.), ('rotation_gait_symmetry', 15.)):
                term = getattr(cfg.rewards, name)
                assert term.weight == weight and term.params['use_gait_level'] is False
                assert term.params['lin_vel_threshold'] == .5 and term.params['ang_vel_threshold'] == .05
    if args.group == 'E':
        posture_terms = {'hipx_joint_pos_penalty', 'hipy_joint_pos_penalty', 'knee_joint_pos_penalty'}
        extra = {'feet_air_time_ang_z_M20', 'joint_mirror', 'stand_still', 'track_ang_vel_z_exp'} | posture_terms
        expected_changes.update(extra)
        baseline = DeeproboticsS10FlatM20PhaseDEnvCfg().rewards.to_dict()
        assert {key for key in a if a[key] != baseline[key]} == extra | diagonal_terms
        diagonal = cfg.rewards.rotation_gait_status
        assert diagonal.func is rewards.phase_diagonal_lift and diagonal.weight == 2.
        assert diagonal.params['gait_psi'] == .06 and diagonal.params['height_std'] == .03
        assert diagonal.params['command_threshold'] == .1 and diagonal.params['cycle_time'] == .6
        assert cfg.rewards.rotation_gait_symmetry.weight == 0.
        assert cfg.rewards.track_ang_vel_z_exp.params['std'] == .35
        assert cfg.rewards.track_ang_vel_z_exp.weight == 3.
        term = cfg.rewards.feet_air_time_ang_z_M20
        assert term.weight == 5. and term.params['use_gait_level'] is False
        assert term.params['threshold'] == .15 and term.params['foot_height_threshold'] == .01
        assert term.params['cmd_threshold'] == term.params['lateral_cmd_threshold'] == .1
        assert cfg.rewards.feet_air_time is None
        assert cfg.rewards.joint_mirror.weight == -.03
        assert cfg.rewards.joint_mirror.params['use_gait_level'] is False
        assert cfg.rewards.joint_mirror.params['command_name'] == 'base_velocity'
        assert cfg.rewards.stand_still.func is rewards.stand_still_without_cmd
        for name in posture_terms:
            term = getattr(cfg.rewards, name)
            assert term.func is rewards.joint_pos_penalty_except_turn_side_cmd
            assert term.params['include_mixed_commands'] is True
            assert term.params['ang_cmd_threshold'] == term.params['y_cmd_threshold'] == .1
    assert set(changed) == expected_changes, changed
    assert rewards.gait_level == 0.
    cfg.seed = 42
    cfg.scene.num_envs = args.num_envs
    # Display-only settings avoid remote HDR downloads in headless runs.
    cfg.scene.sky_light.spawn.texture_file = None
    cfg.commands.base_velocity.debug_vis = False
    if args.mode == 'eval':
        configure_evaluation(cfg, 10)
        cfg.scene.num_envs = len(cases())*10
        cfg.scene.env_spacing = 90.
        cfg.episode_length_s = 40.
        cfg.scene.contact_forces.history_length = cfg.decimation
        cfg.commands.base_velocity.heading_command = False
        cfg.commands.base_velocity.rel_heading_envs = 0.
        for name in ('randomize_rigid_body_material', 'randomize_rigid_body_mass', 'randomize_rigid_body_mass_base',
                     'randomize_rigid_body_inertia', 'randomize_com_positions', 'randomize_actuator_gains',
                     'randomize_apply_external_force_torque', 'randomize_push_robot'):
            setattr(cfg.events, name, None)
    dump_yaml(str(out/'env.yaml'), cfg)
    agent = DeeproboticsS10FlatM20PhasePPORunnerCfg()
    agent.seed = 42
    agent.run_name = args.group
    agent.max_iterations = args.updates
    train_cfg = convert_rsl_rl_cfg_dict(agent.to_dict())
    train_cfg['obs_groups'] = {'actor': ['policy'], 'critic': ['critic']}
    dump_yaml(str(out/'agent.yaml'), agent)
    raw = gym.make(f'Flat-M20-Phase{args.group}-59D-Deeprobotics-S10-v0', cfg=cfg).unwrapped
    env = RslRlVecEnvWrapper(raw, clip_actions=100.)
    torch.manual_seed(42)
    runner = OnPolicyRunner(env, train_cfg, log_dir=str(out) if args.mode == 'train' else None, device=cfg.sim.device)
    alg = runner.alg
    if args.checkpoint:
        runner.load(args.checkpoint)
        if args.mode != 'eval':
            runner.current_learning_iteration += 1
            alg.learning_rate = alg.optimizer.param_groups[0]['lr']
            restored = alg.save()
            restored.update(iter=runner.current_learning_iteration, infos=None)
            verify_continuation(args.checkpoint, restored, out/'restoration_check.json')
            torch.save(restored, out/'resume_start.pt')
    else:
        warmstart_actor_mlp('pretrained/s10/policy.onnx', alg.actor.mlp)
    obs = env.get_observations()
    assert obs['policy'].shape == (raw.num_envs, 59) and obs['critic'].shape == (raw.num_envs, 62)
    assert raw.observation_manager.active_terms['policy'][-1] == 'phase'
    assert raw.observation_manager.active_terms['critic'][-1] == 'phase'
    audit = dict(group=args.group, mode=args.mode, num_envs=raw.num_envs, dimensions=[59, 62, 16],
        physics_dt=cfg.sim.dt, decimation=cfg.decimation, cycle_time=cfg.phase_cycle_time,
        changed_reward_terms=changed, gait_level=rewards.gait_level,
        checkpoint=args.checkpoint, start_updates=runner.current_learning_iteration,
        requested_additional_updates=args.updates if args.mode == 'train' else 0,
        learning_rate=alg.learning_rate,
        reward_terms={name:raw.reward_manager.get_term_cfg(name).weight for name in raw.reward_manager.active_terms})
    if args.mode != 'eval' and not args.checkpoint:
        layers = [m for m in alg.actor.mlp.modules() if isinstance(m, torch.nn.Linear)]
        for i, (layer, (w, bias)) in enumerate(zip(layers, load_onnx_gemm_parameters('pretrained/s10/policy.onnx'), strict=True)):
            actual = layer.weight[:, :57] if i == 0 else layer.weight
            assert torch.equal(actual.detach().cpu(), w) and torch.equal(layer.bias.detach().cpu(), bias)
        assert torch.count_nonzero(layers[0].weight[:, 57:]) == 0
        assert not alg.optimizer.state and runner.current_learning_iteration == 0
        assert torch.count_nonzero(alg.actor.distribution.log_std_param) == 0
        with torch.inference_mode():
            sample = obs['policy'][:32].clone()
            expected = alg.actor.mlp(sample)
            sample[:, -2:] *= -1
            assert torch.equal(alg.actor.mlp(sample), expected)
        audit.update(actor_exact_official=True, phase_weights_zero=True, optimizer_empty=True, std=1.)
    write(out/'startup.json', audit)
    print('PHASE_STARTUP_PASSED', json.dumps(audit), flush=True)
    if args.mode == 'train':
        assert raw.num_envs == 4096
        start_updates = runner.current_learning_iteration
        final_updates = start_updates + args.updates
        if not args.checkpoint:
            state = alg.save()
            state.update(iter=0, infos={'completed_updates': 0})
            torch.save(state, out/'warmstart.pt')
        install_telemetry(runner, raw, out, checkpoint_interval=100)
        runner.save = lambda *a, **kw: None  # Telemetry saves each completed block of 100 updates.
        started = time.perf_counter()
        runner.learn(num_learning_iterations=args.updates, init_at_random_ep_len=True)
        rows = [json.loads(line) for line in (out/'ppo_telemetry.jsonl').read_text().splitlines()]
        assert [row['completed_updates'] for row in rows] == list(range(start_updates+1, final_updates+1))
        checkpoint = f'model_{final_updates-1}.pt'
        state = torch.load(out/checkpoint, map_location='cpu', weights_only=False)
        assert state['iter'] == final_updates-1
        assert {int(v['step']) for v in state['optimizer_state_dict']['state'].values()} == {20*final_updates}
        write(out/'complete.json', dict(completed_updates=final_updates, added_updates=args.updates,
            transitions=args.updates*4096*24, train_seconds=time.perf_counter()-started, checkpoint=checkpoint))
        print('PHASE_TRAIN_COMPLETE', args.group, flush=True)
    elif args.mode == 'check':
        if args.group in ('B', 'C', 'D', 'E'):
            term = raw.command_manager.get_term('base_velocity')
            saved = term.vel_command_b.clone()
            config = raw.reward_manager.get_term_cfg('phase_foot_trajectory_exp')
            configs = [config]
            if args.group == 'E':
                configs.append(raw.reward_manager.get_term_cfg('rotation_gait_status'))
                assert raw.reward_manager.get_term_cfg('rotation_gait_symmetry').weight == 0.
            for command, active in (((0., 0., 0.), False), ((.75, 0., 0.), False),
                                    ((0., .25, 0.), True), ((0., 0., .5), True),
                                    ((.75, .25, .5), True), ((-.75, -.25, -.5), True)):
                term.vel_command_b[:] = torch.tensor(command, device=raw.device)
                for config in configs:
                    value = config.func(raw, **config.params)
                    assert torch.isfinite(value).all() and ((value >= 0) & (value <= 1.)).all()
                    assert bool((value > 0).any()) == active, command
            term.vel_command_b[:] = saved
        robot = raw.scene['robot']
        limits = actuator_effort_limits(robot)
        peak_speed = torch.zeros(robot.num_joints, device=raw.device)
        saturated = torch.zeros((), device=raw.device)
        reward_sum = torch.zeros(len(raw.reward_manager.active_terms), device=raw.device)
        with torch.inference_mode():
            for _ in range(args.steps):
                action = alg.actor.mlp(obs['policy'])+torch.randn(raw.num_envs, 16, device=raw.device)
                obs, reward, done, extras = env.step(action)
                assert torch.isfinite(obs['policy']).all() and torch.isfinite(reward).all()
                assert torch.allclose(obs['policy'][:, -2:].square().sum(-1), torch.ones(raw.num_envs, device=raw.device), atol=1e-5)
                peak_speed = torch.maximum(peak_speed, robot.data.joint_vel.abs().amax(0))
                saturated += (robot.data.applied_torque.abs() >= .98*limits).any(-1).sum()
                reward_sum += raw.reward_manager._step_reward.sum(0)
        assert rewards.gait_level == 0.
        write(out/'complete.json', dict(ppo_updates=0, steps=args.steps, peak_joint_speed=peak_speed.tolist(),
            any_joint_saturation_fraction=float(saturated/(args.steps*raw.num_envs)),
            reward_rate=dict(zip(raw.reward_manager.active_terms, (reward_sum/(args.steps*raw.num_envs)).tolist()))))
        print('PHASE_CHECK_COMPLETE', args.group, flush=True)
    else:
        evaluate(env, runner.get_inference_policy(device=raw.device), out)
    env.close()


@torch.inference_mode()
def evaluate(env, policy, out):
    raw = env.unwrapped
    torch.manual_seed(42)
    env.reset()
    robot, contact = raw.scene['robot'], raw.scene['contact_forces']
    ids = robot.find_bodies(['fl_wheel', 'fr_wheel', 'hl_wheel', 'hr_wheel'], preserve_order=True)[0]
    nonwheels = [i for i, name in enumerate(contact.body_names) if 'wheel' not in name]
    command = raw.command_manager.get_term('base_velocity')
    targets = torch.tensor([c for _, c in cases() for _ in range(10)], device=raw.device)
    alive = torch.ones(raw.num_envs, device=raw.device, dtype=torch.bool)
    failed = torch.zeros_like(alive)
    original_reset = raw._reset_idx
    def reset(ids):
        failed[ids] |= alive[ids]
        alive[ids] = False
        return original_reset(ids)
    raw._reset_idx = reset
    contact_ids = contact.find_bodies(['fl_wheel', 'fr_wheel', 'hl_wheel', 'hr_wheel'], preserve_order=True)[0]
    history = {key: [] for key in ('velocity', 'yaw', 'wheel_xy', 'wheel_z', 'wheel_contact',
                                 'valid', 'position', 'joint_pos', 'joint_vel')}
    samples, actions = [], []
    initial = dict(root=robot.data.root_state_w.cpu().numpy().copy(), q=robot.data.joint_pos.cpu().numpy().copy())
    for step in range(1900):
        elapsed = step*raw.step_dt
        command.vel_command_b[:] = targets if 3. <= elapsed < 33. else 0.
        command.is_heading_env[:] = False
        command.is_standing_env[:] = (command.vel_command_b == 0).all(-1)
        obs = raw.observation_manager.compute()
        action = policy(obs)
        if step % 100 == 0:
            samples.append(obs['policy'][:20].cpu().numpy())
            actions.append(action[:20].cpu().numpy())
        env.step(action)
        collision = contact.data.net_forces_w_history[:, :, nonwheels].norm(dim=-1).amax(dim=(1, 2)) > 1.
        failed |= alive & collision
        alive &= ~collision
        d = robot.data
        values = dict(velocity=torch.cat((d.root_lin_vel_b[:, :2], d.root_ang_vel_b[:, 2:3]), -1),
            yaw=d.heading_w, wheel_xy=d.body_pos_w[:, ids, :2]-raw.scene.env_origins[:, None, :2],
            wheel_z=d.body_pos_w[:, ids, 2]-raw.scene.env_origins[:, None, 2],
            wheel_contact=contact.data.current_contact_time[:, contact_ids] > 0.,
            valid=alive.clone(), position=d.root_pos_w-raw.scene.env_origins,
            joint_pos=d.joint_pos, joint_vel=d.joint_vel)
        for key, value in values.items():
            history[key].append(value.cpu().numpy().copy())
    history = {key: np.stack(value) for key, value in history.items()}
    t = (np.arange(1900)+1)*raw.step_dt
    np.savez_compressed(out/'trajectories.npz', time=t, **history)
    np.savez_compressed(out/'initial.npz', **initial)
    np.savez_compressed(out/'actor_samples.npz', observations=np.concatenate(samples), actions=np.concatenate(actions))
    rows = []
    for i in range(raw.num_envs):
        name, target = cases()[i//10]
        result = score(t, history['velocity'][:, i], history['yaw'][:, i], history['wheel_xy'][:, i], history['valid'][:, i], target)
        result.update(case=name, repeat=i%10, failed=bool(failed[i]))
        result['passed'] &= not result['failed']
        rows.append(result)
    groups = [dict(case=name, target=list(cmd), passed=sum(r['passed'] for r in rows if r['case'] == name),
        velocity_pass=sum(r['velocity_pass'] for r in rows if r['case'] == name),
        sustained_turn_pass=sum(r['sustained_turn_pass'] and not r['failed'] for r in rows if r['case'] == name),
        mean_velocity=np.mean([r['mean_velocity'] for r in rows if r['case'] == name], 0).tolist()) for name, cmd in cases()]
    write(out/'results.json', dict(checkpoint=args.checkpoint or 'official actor with zero phase weights',
        criterion='every 2s window from 5--33s: active-axis mean 80--120%, inactive-axis RMSE <= .05; yaw body ratio 80--120% and foot-layout ratio >= .5',
        passed=sum(r['passed'] for r in rows), total=len(rows), groups=groups, episodes=rows))
    print('PHASE_EVAL_COMPLETE', args.group, sum(r['passed'] for r in rows), len(rows), flush=True)


try:
    main()
except BaseException:
    # Isaac shutdown can block; preserve the actual failure before closing the app.
    import traceback
    traceback.print_exc()
    raise
finally:
    app.close()
