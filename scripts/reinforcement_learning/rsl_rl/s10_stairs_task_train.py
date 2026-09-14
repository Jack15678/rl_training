"""Geometry/task-driven S10 upstairs PPO and fixed-entry evaluation."""
import argparse
import copy
import json
import os
from pathlib import Path
import signal
import time
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument('--geometry', required=True)
parser.add_argument('--output', required=True)
parser.add_argument('--checkpoint', required=True)
parser.add_argument('--mode', choices=('train', 'eval', 'check'), required=True)
parser.add_argument('--num_envs', type=int, default=4096)
parser.add_argument('--iterations', type=int, default=1500)
parser.add_argument('--resume', action='store_true')
parser.add_argument('--actor_onnx', default='pretrained/s10/policy.onnx')
parser.add_argument('--eval_stage', type=int, default=5)
parser.add_argument('--eval_column', type=int, default=0)
parser.add_argument('--moving', action='store_true')
parser.add_argument('--entry_yaw_offset', type=float, default=0.)
parser.add_argument('--yaw_rate', type=float, default=0.)
parser.add_argument('--turn_round', action='store_true')
parser.add_argument('--alternating', action='store_true')
parser.add_argument('--channel_aligned', action='store_true')
parser.add_argument('--entry_y_offset', type=float, default=0.)
parser.add_argument('--pulse_fraction', type=float, default=-1.)
parser.add_argument('--pulse_duration', type=float, default=1.)
parser.add_argument('--paired_pulse', action='store_true')
parser.add_argument('--path_feedback', action='store_true')
parser.add_argument('--video_view', choices=('side','top'), default='side')
parser.add_argument('--video_case', type=int, default=0)
parser.add_argument('--substep_diagnostics', action='store_true')
parser.add_argument('--experiment', default='s10_stairs_task_20260913')
parser.add_argument('--video', action='store_true')
parser.add_argument('--seed', type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
assert 1 <= args.iterations <= 1500
assert args.mode != 'train' or args.num_envs == 4096
if args.video: args.enable_cameras = True
app = AppLauncher(args).app

import numpy as np
import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner
from cli_args import convert_rsl_rl_cfg_dict
from s10_stairs_task_env import configure, table, mdp
from s10_stairs_task import check
from s10_policy_prefix import install_training_prefix
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.agents.rsl_rl_ppo_cfg import DeeproboticsS10Stairs57DPPORunnerCfg


def main():
    output = Path(args.output).resolve(); output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); check()
    cfg = configure(Path(args.geometry).resolve(), args.num_envs, args.mode == 'train',
                    args.eval_stage, args.eval_column, args.moving, args.entry_yaw_offset,
                    args.turn_round,args.alternating,args.channel_aligned,args.entry_y_offset)
    cfg.seed = args.seed
    if args.video:
        from isaaclab.assets import AssetBaseCfg
        from isaaclab.sim.spawners.spawner_cfg import SpawnerCfg
        from s10_stairs_task_eval import spawn_video_camera
        cfg.viewer.cam_prim_path='/World/StairsVideoCamera'
        cfg.scene.video_camera=AssetBaseCfg(prim_path=cfg.viewer.cam_prim_path,spawn=SpawnerCfg(func=spawn_video_camera))
    raw = ManagerBasedRLEnv(cfg=cfg, render_mode='rgb_array' if args.video else None)
    env = RslRlVecEnvWrapper(raw, clip_actions=100.)
    agent = DeeproboticsS10Stairs57DPPORunnerCfg(); agent.seed = args.seed; agent.save_interval = 1
    train_cfg = convert_rsl_rl_cfg_dict(agent.to_dict()); train_cfg['check_for_nan'] = True
    # No old task state: fresh value estimator, Adam, exploration and experiment count.
    runner = OnPolicyRunner(env, copy.deepcopy(train_cfg), log_dir=str(output) if args.mode == 'train' else None, device=raw.device)
    obs = env.get_observations(); robot = raw.scene['robot']; ids = raw.stairs_joint_ids
    assert obs['policy'].shape == (args.num_envs, 57) and obs['critic'].shape == (args.num_envs, 181)
    assert raw.action_manager.total_action_dim == 16 and torch.isfinite(obs['critic']).all()
    torch.testing.assert_close(obs['policy'][:, :3], robot.data.root_ang_vel_b*.25)
    torch.testing.assert_close(obs['policy'][:, 3:6], robot.data.projected_gravity_b)
    torch.testing.assert_close(obs['policy'][:, 6:9], raw.command_manager.get_command('base_velocity'))
    q = (robot.data.joint_pos-robot.data.default_joint_pos)[:, ids].clone(); q[:, 12:] = 0.
    torch.testing.assert_close(obs['policy'][:, 9:25], q)
    torch.testing.assert_close(obs['policy'][:, 25:41], robot.data.joint_vel[:, ids]*.05)
    assert not obs['policy'][:, 41:57].any()
    source = torch.load(args.checkpoint, map_location=raw.device, weights_only=False)
    critic_before = {k: v.clone() for k, v in runner.alg.critic.state_dict().items()}
    mlp = {k.removeprefix('mlp.'): v for k, v in source['actor_state_dict'].items() if k.startswith('mlp.')}
    runner.alg.actor.mlp.load_state_dict(mlp, strict=True)
    teacher = copy.deepcopy(runner.alg.actor.mlp).eval(); teacher.load_state_dict(mlp)
    with torch.inference_mode():
        delta = float((runner.alg.actor.mlp(obs['policy'])-teacher(obs['policy'])).abs().max())
    assert delta == 0. and len(runner.alg.optimizer.state) == 0 and runner.current_learning_iteration == 0
    assert (mdp.get_gait_level_tensor(raw) == 1.).all()
    if args.turn_round:
        runner.alg.actor.load_state_dict(source['actor_state_dict'],strict=True)
        runner.alg.critic.load_state_dict(source['critic_state_dict'],strict=True)
        for name in ('actor','critic'):
            for key,value in getattr(runner.alg,name).state_dict().items():
                torch.testing.assert_close(value,source[name+'_state_dict'][key],rtol=0,atol=0)
        assert len(runner.alg.optimizer.state)==0 and runner.alg.learning_rate==1e-4
    else:
        assert all(torch.equal(v, runner.alg.critic.state_dict()[k]) for k, v in critic_before.items())
        torch.testing.assert_close(runner.alg.actor.distribution.log_std_param.exp(), torch.full((16,), .2, device=raw.device))
    manifest = dict(actor_dim=57, critic_dim=181, action_dim=16, actor_only_source=args.checkpoint,
        source_iter=int(source['iter']), mlp_tensors_loaded=list(mlp), actor_max_error=delta,
        critic_new=True, optimizer_states=0, exploration_std=.2, iteration=0, retention=False,
        motion_reference_loaded=False, dt=raw.step_dt, gamma=train_cfg['algorithm']['gamma'],
        gait_level=1., reward_schedule='no gait multiplier curriculum; geometry curriculum only',
        obs_terms=raw.observation_manager.active_terms,
        reward_terms={name: dict(function=term.func.__module__+':'+term.func.__name__, weight=term.weight, params=str(term.params))
            for name in raw.reward_manager.active_terms for term in [raw.reward_manager.get_term_cfg(name)]})
    completed = 0
    if args.turn_round:
        manifest.update(load_mode='actor_critic_exploration_fresh_adam',critic_new=False,
            exploration_std=runner.alg.actor.distribution.log_std_param.exp().detach().cpu().tolist(),
            actual_learning_rate=runner.alg.learning_rate,actor_critic_source_tensors_equal=True,
            actor_only_source=None,source_checkpoint=args.checkpoint,alternating_reward=args.alternating,
            yaw_reward_audit={str(e):float(np.exp(-(e/.15)**2)*raw.step_dt) for e in (0.,.04,.08,.12,.15,.3)})
    if args.resume:
        assert source.get('infos', {}).get('experiment') == args.experiment
        runner.load(args.checkpoint)
        completed = source['infos']['new_updates']
        runner.current_learning_iteration = completed
        saved = source['infos']['curriculum']
        raw.task_frontier = saved['frontier']; raw.task_updates = completed
        raw.task_last_update = saved['last_change_update']; raw.task_upgrades = saved['upgrades']; raw.task_downgrades = saved['downgrades']
        raw.task_lifetime_episodes[:] = torch.tensor(saved['episodes'], device=raw.device)
        raw.task_lifetime_success[:] = torch.tensor(saved['successes'], device=raw.device)
        if args.turn_round:
            raw.turn_stage=saved['turn_stage']; raw.turn_changes=saved['turn_changes']
            raw.turn_last_update=saved['turn_last_update']
            raw.turn_event_count[:]=torch.tensor(saved['wheel_events'],device=raw.device)
            raw.turn_alternate_count[:]=torch.tensor(saved['alternate_events'],device=raw.device)
        runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]['lr']
        raw.task_started.zero_()  # explicit setup reset is not a failed curriculum episode
        obs=env.reset()
        if isinstance(obs,tuple):obs=obs[0]
        assert completed+args.iterations <= 1500
        for name in ('actor', 'critic'):
            for key, value in getattr(runner.alg, name).state_dict().items():
                torch.testing.assert_close(value, source[name+'_state_dict'][key], rtol=0, atol=0)
        restored=runner.alg.optimizer.state_dict()['state']
        for index, values in restored.items():
            for key, value in values.items():
                old=source['optimizer_state_dict']['state'][index][key]
                if isinstance(value, torch.Tensor): torch.testing.assert_close(value.cpu(), old.cpu(), rtol=0, atol=0)
                else: assert value == old
        manifest.update(load_mode='full_current_experiment_resume', critic_new=False,
            optimizer_states=len(restored), exploration_std=runner.alg.actor.distribution.log_std_param.exp().mean().item(),
            iteration=completed, actual_learning_rate=runner.alg.learning_rate, resume_tensors_equal=True)
        manifest['resume_this_experiment'] = dict(completed=completed, actor=True, critic=True, optimizer=True, exploration=True)
    (output/'initialization.json').write_text(json.dumps(manifest, indent=2))
    if args.turn_round:
        with torch.inference_mode():
            np.savez_compressed(output/'initial_tensors.npz',policy_obs=obs['policy'][:32].cpu().numpy(),
                critic_obs=obs['critic'][:32].cpu().numpy(),actor_output=runner.alg.actor.mlp(obs['policy'][:32]).cpu().numpy(),
                exploration_std=runner.alg.actor.distribution.log_std_param.exp().cpu().numpy())
    (output/'command.json').write_text(json.dumps(vars(args), indent=2))
    dump_yaml(str(output/'env.yaml'), cfg); dump_yaml(str(output/'agent.yaml'), train_cfg)
    print('STAIRS_TASK_INTERFACE', json.dumps(manifest), flush=True)
    if args.mode == 'eval':
        from s10_stairs_task_eval import evaluate
        evaluate(env, runner, output, args)
    elif args.mode == 'check':
        if args.eval_stage == 8:
            raw.cfg.training=True; raw.task_frontier=8; obs=env.reset()
            if isinstance(obs, tuple): obs=obs[0]
        from onnx_actor_warmstart import warmstart_actor_mlp
        official=copy.deepcopy(runner.alg.actor.mlp); warmstart_actor_mlp(args.actor_onnx, official)
        for _ in range(160 if args.turn_round else 65 if args.eval_stage == 8 else 8):
            with torch.inference_mode():
                prefix=raw.episode_length_buf < raw.stairs_warmup_steps
                action = torch.where(prefix[:,None], official(obs['policy']), runner.alg.actor.mlp(obs['policy']))
                obs, reward, done, _ = env.step(action)
            assert torch.isfinite(obs['critic']).all() and torch.isfinite(reward).all()
            torch.testing.assert_close(obs['policy'][~done.bool(),41:57], action[~done.bool()].clamp(-100,100))
        if args.eval_stage == 8:
            assert hasattr(raw, 'task_material_randomizer')
            print('STAIRS_LATE_CURRICULUM_CHECK', json.dumps(dict(levels=torch.bincount(raw.task_level,minlength=9).tolist(),
                moving=int((raw.stairs_warmup_steps>0).sum()), updates=0)), flush=True)
        print('STAIRS_TASK_CHECK_PASSED', flush=True)
    else:
        install_training_prefix(runner, raw, output, args.actor_onnx)
        original_update = runner.alg.update; original_save = runner.save
        stopping = False; start = time.monotonic(); initial_completed = completed
        optimizer_steps = 0
        def optimizer_step_done(*unused):
            nonlocal optimizer_steps
            optimizer_steps += 1
        runner.alg.optimizer.register_step_post_hook(optimizer_step_done)
        def request_stop(*unused):
            nonlocal stopping
            stopping = True
        signal.signal(signal.SIGTERM, request_stop); signal.signal(signal.SIGINT, request_stop)
        def curriculum():
            result=dict(frontier=raw.task_frontier, last_change_update=raw.task_last_update,
                distribution=torch.bincount(raw.task_level, minlength=9).tolist(),
                episodes=raw.task_lifetime_episodes.tolist(), successes=raw.task_lifetime_success.tolist(),
                upgrades=raw.task_upgrades, downgrades=raw.task_downgrades)
            if args.turn_round:
                command=raw.command_manager.get_term('base_velocity')
                result.update(turn_stage=raw.turn_stage,turn_changes=raw.turn_changes,turn_last_update=raw.turn_last_update,
                    wheel_events=raw.turn_event_count.tolist(),alternate_events=raw.turn_alternate_count.tolist(),
                    straight_envs=int((command.stair_yaw_targets==0).sum()),
                    positive_envs=int((command.stair_yaw_targets>0).sum()),negative_envs=int((command.stair_yaw_targets<0).sum()))
            return result
        def update():
            nonlocal completed
            begun = time.monotonic()
            before_steps=optimizer_steps
            try:
                result = original_update()
            finally:
                with (output/'update_attempts.jsonl').open('a') as f:
                    f.write(json.dumps(dict(update=completed+1, optimizer_steps=optimizer_steps-before_steps,
                        consumed_update=int(optimizer_steps>before_steps)))+'\n')
            completed += 1; raw.task_updates = completed
            assert completed <= 1500
            assert all(torch.isfinite(p).all() for p in runner.alg.actor.parameters())
            row = dict(new_updates=completed, completed_this_launch=completed-initial_completed,
                elapsed_s=time.monotonic()-start, update_s=time.monotonic()-begun,
                cuda_allocated_peak_mib=torch.cuda.max_memory_allocated()/2**20,
                cuda_reserved_peak_mib=torch.cuda.max_memory_reserved()/2**20,
                learning_rate=runner.alg.learning_rate, std=runner.alg.actor.distribution.log_std_param.exp().mean().item(),
                curriculum=curriculum(), losses=result)
            with (output/'updates.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
            if completed == 1: print('STAIRS_FIRST_FORMAL_UPDATE_PASSED', json.dumps(row), flush=True)
            return result
        class RequestedStop(Exception): pass
        def save(path, infos=None):
            if completed % 100 == 0 or completed % 250 == 0 or stopping or completed == initial_completed+args.iterations:
                path = str(output/f'model_update{completed:04d}.pt')
                original_save(path, dict(experiment=args.experiment, new_updates=completed, curriculum=curriculum()))
                (output/'training_status.json').write_text(json.dumps(dict(checkpoint=path, new_updates=completed,
                    elapsed_s=time.monotonic()-start, curriculum=curriculum(), stopped_by_signal=stopping), indent=2))
            if stopping: raise RequestedStop()
        runner.alg.update = update; runner.save = save
        try: runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=False)
        except RequestedStop: runner.logger.stop_logging_writer()
        print('STAIRS_TASK_TRAIN_FINISHED', completed, flush=True)
    env.close()


if __name__ == '__main__':
    try: main()
    except BaseException:
        import traceback, sys
        traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush(); os._exit(1)
    finally: app.close()
