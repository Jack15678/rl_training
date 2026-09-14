"""Round-2 initialization, exact checkpoint boundaries and actual command coverage."""
import json
from pathlib import Path
import re
import torch
from s10_flat_m20_telemetry import command_groups


def initialize(runner, source, directory, reference=None):
    checkpoint = torch.load(source, map_location=runner.device, weights_only=False)
    assert checkpoint['iter'] == 799, 'Round 2 starts from the completed round-1 800-update actor'
    before = {k: v.clone() for k, v in runner.alg.critic.state_dict().items()}
    runner.alg.actor.load_state_dict(checkpoint['actor_state_dict'], strict=True)
    assert all(torch.equal(v, before[k]) for k, v in runner.alg.critic.state_dict().items())
    assert runner.current_learning_iteration == 0 and not runner.alg.optimizer.state
    if reference:
        expected = torch.load(reference, map_location=runner.device, weights_only=False)
        for key in ('actor_state_dict', 'critic_state_dict'):
            actual = runner.alg.actor.state_dict() if key.startswith('actor') else before
            assert all(torch.equal(v, expected[key][k]) for k, v in actual.items()), key
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    initial = runner.alg.save()
    initial.update(iter=0, infos=None)
    torch.save(initial, directory / 'initial_actor_std_fresh_critic.pt')
    std = runner.alg.actor.distribution.log_std_param.exp()
    result = dict(source=str(source), source_completed_updates=800, mode='actor-and-log-std-only',
        std_parameterization='distribution.log_std_param; exact tensor copied', std=std.tolist(),
        log_std=runner.alg.actor.distribution.log_std_param.tolist(),
        critic_unchanged=True, optimizer_state_entries=0, new_updates=0,
        identical_to_reference=str(reference) if reference else None,
        learning_rate=runner.alg.learning_rate)
    (directory / 'initialization.json').write_text(json.dumps(result, indent=2))
    print('ROUND2_INITIALIZATION_OK', json.dumps(result), flush=True)


def install(runner, env, log_dir, save_every=100):
    """Keep native PPO loop; save after exactly 100/200/... updates."""
    original_save = runner.save
    runner.cfg['save_interval'] = 1
    def save(path, *args, **kwargs):
        match = re.search(r'model_(\d+)\.pt$', str(path))
        if not match or (int(match[1]) + 1) % save_every == 0:
            return original_save(path, *args, **kwargs)
    runner.save = save
    alg = runner.alg
    original_act, original_process, original_update = alg.act, alg.process_env_step, alg.update
    bins = torch.tensor([.06, .1, .15, .25, .35, .5, 1., 1.5, 2.00001], device=env.device)
    histogram = torch.zeros(8 * 3 * (len(bins) + 1), device=env.device, dtype=torch.long)
    previous = torch.zeros(env.num_envs, 3, device=env.device)
    reset = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
    age = torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long)
    origin = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
    counts = torch.zeros(4, 8, device=env.device, dtype=torch.long)
    current = None
    completed = runner.current_learning_iteration
    def act(obs):
        nonlocal current
        current = env.command_manager.get_command('base_velocity').clone()
        groups = command_groups(current)
        idx = (groups[:, None] * 3 + torch.arange(3, device=env.device)) * (len(bins) + 1)
        idx = idx + torch.bucketize(current.abs().contiguous(), bins)
        histogram.add_(torch.bincount(idx.flatten(), minlength=histogram.numel()))
        moving = (current != 0).any(-1)
        interrupted = (age >= 0) & moving
        counts[3].add_(torch.bincount(origin[interrupted], minlength=8))
        age[interrupted] = -1
        start = (~reset) & (~moving) & (previous != 0).any(-1)
        origin[start] = command_groups(previous)[start]
        counts[0].add_(torch.bincount(origin[start], minlength=8))
        age[start] = 0
        previous.copy_(current)
        return original_act(obs)
    def process(obs, reward, dones, extras):
        active = age >= 0
        age[active] += 1
        failed = active & dones.bool()
        counts[2].add_(torch.bincount(origin[failed], minlength=8))
        complete = active & (~dones.bool()) & (age == 350)
        counts[1].add_(torch.bincount(origin[complete], minlength=8))
        age[failed | complete] = -1
        reset.copy_(dones.bool())
        return original_process(obs, reward, dones, extras)
    def update():
        nonlocal completed
        result = original_update()
        completed += 1
        row = dict(completed_updates=completed, amplitude_bin_upper_edges=bins.tolist(),
            bins='right-inclusive; last overflow; includes actual zero-axis values',
            actual_group_axis_amplitude_counts=histogram.reshape(8, 3, -1).tolist(),
            stop_origins='zero,vx-,vx+,vy-,vy+,yaw-,yaw+,combination',
            motion_to_zero=counts[0].tolist(), complete_2s_brake_5s_hold=counts[1].tolist(),
            censored_reset=counts[2].tolist(), censored_command_change=counts[3].tolist(),
            open_windows=int((age >= 0).sum()), random_initial_episode_clock=False)
        with Path(log_dir, 'command_coverage.jsonl').open('a') as stream:
            stream.write(json.dumps(row) + '\n')
        histogram.zero_()
        counts.zero_()
        return result
    alg.act, alg.process_env_step, alg.update = act, process, update
