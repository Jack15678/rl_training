"""Read-only statistics for the frozen M20 run; no extra sampling or optimization."""
import json
from pathlib import Path
import time

import torch


COMMAND_GROUPS = ('zero', 'vx_negative', 'vx_positive', 'vy_negative', 'vy_positive',
                  'yaw_negative', 'yaw_positive', 'combination')


def command_groups(command):
    active = command != 0
    count = active.sum(-1)
    axis = active.long().argmax(-1)
    value = command.gather(1, axis[:, None]).squeeze(1)
    return torch.where(count == 0, 0, torch.where(count == 1, 1 + axis * 2 + (value > 0).long(), 7))


def install_telemetry(runner, env, log_dir, checkpoint_interval=0, stage_start_updates=None):
    path = Path(log_dir)
    path.mkdir(parents=True, exist_ok=True)
    alg = runner.alg
    names = list(env.reward_manager.active_terms)
    termination_names = list(env.termination_manager.active_terms)
    counts = torch.zeros(8, device=env.device)
    rewards = torch.zeros(8, len(names), device=env.device)
    commands = torch.zeros(8, 3, device=env.device)
    command_min = torch.full((3,), float('inf'), device=env.device)
    command_max = -command_min.clone()
    terminations = torch.zeros(len(termination_names), device=env.device)
    elapsed = torch.zeros(env.num_envs, device=env.device)
    episode_steps = torch.zeros(2, device=env.device)
    original_act, original_process, original_update = alg.act, alg.process_env_step, alg.update
    original_kl = alg.actor.get_kl_divergence
    kl_values = []
    slots = None
    completed = runner.current_learning_iteration
    resumed_updates = completed
    stage_start_updates = resumed_updates if stage_start_updates is None else stage_start_updates
    behavior_sums = {}
    started = time.perf_counter()
    (path / 'telemetry_schema.json').write_text(json.dumps(dict(
        command_groups=COMMAND_GROUPS, reward_terms=names, termination_terms=termination_names,
        command_count_unit='actual PPO environment transitions, classified before env.step',
        reward_unit='weighted rate before control dt; per-step contribution is rate * 0.02',
        kl='native PPO minibatch KL values used by adaptive learning-rate controller',
        episode_steps='observed steps between resets; first episodes may be truncated by randomized episode clocks'), indent=2))

    def act(obs):
        nonlocal slots
        command = env.command_manager.get_command('base_velocity')
        slots = command_groups(command)
        counts.add_(torch.bincount(slots, minlength=8))
        commands.index_add_(0, slots, command)
        command_min.copy_(torch.minimum(command_min, command.amin(0)))
        command_max.copy_(torch.maximum(command_max, command.amax(0)))
        return original_act(obs)

    def process(obs, reward, dones, extras):
        rewards.index_add_(0, slots, env.reward_manager._step_reward)
        for name, value in getattr(env, 's10_turn_stop_metrics', {}).items():
            if name not in behavior_sums:
                behavior_sums[name] = torch.zeros((), device=env.device)
            behavior_sums[name].add_(value.sum())
        terminations.add_(torch.stack([env.termination_manager.get_term(name).sum() for name in termination_names]))
        elapsed.add_(1)
        done = dones.bool()
        episode_steps[0].add_(elapsed[done].sum())
        episode_steps[1].add_(done.sum())
        elapsed[done] = 0
        return original_process(obs, reward, dones, extras)

    def kl(*args, **kwargs):
        result = original_kl(*args, **kwargs)
        kl_values.append(result.detach().mean())
        return result

    def update():
        nonlocal completed, started
        with torch.no_grad():
            storage = alg.storage
            residual = storage.returns - storage.values
            stats = dict(returns_mean=float(storage.returns.mean()), returns_std=float(storage.returns.std()),
                critic_rmse_before=float(residual.square().mean().sqrt()),
                explained_variance_before=float(1 - residual.var() / storage.returns.var().clamp_min(1e-8)),
                raw_adv_mean=float(residual.mean()), raw_adv_std=float(residual.std()),
                normalized_adv_mean=float(storage.advantages.mean()), normalized_adv_std=float(storage.advantages.std()))
        losses = original_update()
        completed += 1
        with torch.no_grad():
            assert all(torch.isfinite(p).all() for net in (alg.actor, alg.critic) for p in net.parameters()), 'Nonfinite PPO parameters'
            expected = env.num_envs * runner.cfg['num_steps_per_env']
            assert int(counts.sum()) == expected, (counts, expected)
            std = alg.actor.distribution.log_std_param.exp()
            kl_tensor = torch.stack(kl_values) if kl_values else None
            wall = time.perf_counter() - started
            stats.update(completed_updates=completed, environment_transitions=completed * expected,
                stage_updates=completed-stage_start_updates,
                resume_segment_updates=completed-resumed_updates,
                stage_environment_transitions=(completed-stage_start_updates)*expected,
                turn_stop_sums={name: float(value) for name, value in behavior_sums.items()},
                command_counts=counts.tolist(), command_mean_by_group=(commands / counts[:, None].clamp_min(1)).tolist(),
                command_min=command_min.tolist(), command_max=command_max.tolist(),
                weighted_reward_rate_by_group=(rewards / counts[:, None].clamp_min(1)).tolist(),
                weighted_reward_rate=(rewards.sum(0) / expected).tolist(),
                terminations=terminations.tolist(), observed_episode_steps_sum=float(episode_steps[0]),
                completed_episodes=int(episode_steps[1]), learning_rate=alg.learning_rate, std=std.tolist(),
                adaptive_kl_mean=float(kl_tensor.mean()) if kl_tensor is not None else None,
                adaptive_kl_max=float(kl_tensor.max()) if kl_tensor is not None else None,
                adaptive_kl_calls=len(kl_values), losses=losses, update_wall_seconds=wall,
                transitions_per_second=expected / wall,
                cuda_allocated_bytes=torch.cuda.memory_allocated(), cuda_reserved_bytes=torch.cuda.memory_reserved(),
                cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated())
            with (path / 'ppo_telemetry.jsonl').open('a') as stream:
                stream.write(json.dumps(stats, allow_nan=False) + '\n')
            if checkpoint_interval and (completed-stage_start_updates) % checkpoint_interval == 0:
                state = alg.save()
                state.update(iter=completed-1, infos=None)
                target = path / f'model_{completed-1}.pt'
                torch.save(state, target)
                with (path / 'checkpoint_index.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(file=target.name, completed_updates=completed,
                        stage_updates=completed-stage_start_updates)) + '\n')
            # process_env_step creates these buffers inside RSL-RL inference mode.
            with torch.inference_mode():
                for value in behavior_sums.values():
                    value.zero_()
            for tensor in (counts, rewards, commands, terminations, episode_steps):
                tensor.zero_()
            command_min.fill_(float('inf'))
            command_max.fill_(-float('inf'))
            kl_values.clear()
            started = time.perf_counter()
        return losses

    alg.act, alg.process_env_step, alg.update = act, process, update
    alg.actor.get_kl_divergence = kl


if __name__ == '__main__':
    command = torch.tensor([[0., 0., 0.], [-.25, 0., 0.], [.5, 0., 0.], [0., -.25, 0.],
                            [0., .5, 0.], [0., 0., -.25], [0., 0., .5], [.25, -.25, 0.]])
    assert torch.equal(command_groups(command), torch.arange(8))
    print('M20_TELEMETRY_COMMAND_CHECK_OK')
