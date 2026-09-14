"""One zero-PPO check: actual config diff, continuous mixture and reward denominator."""
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True).app
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from isaaclab.utils.io import dump_yaml
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.flat_m20_round2_env_cfg import (
    DeeproboticsS10FlatM20Round2AEnvCfg, DeeproboticsS10FlatM20Round2BEnvCfg,
    DeeproboticsS10FlatM20Round2PPORunnerCfg, sample_commands)


def differences(a, b, path=''):
    if isinstance(a, dict) and isinstance(b, dict):
        return sum((differences(a.get(k), b.get(k), f'{path}.{k}') for k in a.keys() | b.keys()), [])
    return [] if a == b else [path]


try:
    a, b, ppo = DeeproboticsS10FlatM20Round2AEnvCfg(), DeeproboticsS10FlatM20Round2BEnvCfg(), DeeproboticsS10FlatM20Round2PPORunnerCfg()
    diff = differences(a.to_dict(), b.to_dict())
    assert diff == ['.rewards.feet_slide_ang_z_cmd.weight'], diff
    assert a.rewards.feet_slide_ang_z_cmd.weight == -2 and b.rewards.feet_slide_ang_z_cmd.weight == 0
    assert ppo.num_steps_per_env == 24 and ppo.algorithm.learning_rate == 1e-4
    assert ppo.algorithm.schedule == 'adaptive' and ppo.algorithm.desired_kl == .01
    assert a.scene.num_envs == 4096 and a.episode_length_s == 20 and a.sim.dt * a.decimation == .02
    command = sample_commands(200000, 'cpu', torch.Generator().manual_seed(42))
    active = command != 0
    category = torch.where(active.sum(-1) == 0, 0, torch.where(active.sum(-1) == 1, active.long().argmax(-1) + 1, 4))
    fractions = torch.bincount(category, minlength=5) / len(command)
    torch.testing.assert_close(fractions, torch.tensor([.2, .2, .25, .25, .1]), atol=.005, rtol=0)
    assert (command.abs() <= torch.tensor([2., 1., 2.])).all()
    for axis in range(3):
        values = command[category == axis + 1, axis]
        assert abs(float((values > 0).float().mean()) - .5) < .015
        assert len(values.unique()) > len(values) * .99
        if axis:
            assert float(((values.abs() >= .15) & (values.abs() <= .5)).float().mean()) > .5
        else:
            assert (values.abs() > 1.9).any() and (values.abs() < .2).any()
    errors = torch.tensor([0., .05, .1, .25, .5])
    commands = torch.zeros(5, 3)
    data = SimpleNamespace(root_lin_vel_b=torch.stack((errors, errors*0, errors*0), -1),
        root_ang_vel_b=torch.stack((errors*0, errors*0, errors), -1))
    env = SimpleNamespace(scene={'robot': SimpleNamespace(data=data)}, command_manager=SimpleNamespace(get_command=lambda _: commands))
    rewards = {}
    for name in ('track_lin_vel_xy_exp', 'track_ang_vel_z_exp'):
        term = getattr(a.rewards, name)
        actual = term.func(env, **term.params)
        torch.testing.assert_close(actual, torch.exp(-errors.square() / .35**2))
        rewards[name] = (actual * term.weight).tolist()
    Path('runs').mkdir(exist_ok=True)
    dump_yaml('runs/frozen_A.env.yaml', a)
    dump_yaml('runs/frozen_B.env.yaml', b)
    dump_yaml('runs/frozen.agent.yaml', ppo)
    result = dict(status='passed', ppo_updates=0, config_differences=diff, command_fractions=fractions.tolist(),
        error_values=errors.tolist(), reward_weighted_rates=rewards, denominator=.35**2)
    Path('runs/round2_minimal_check.json').write_text(json.dumps(result, indent=2))
    print('ROUND2_MINIMAL_CHECK_OK', json.dumps(result), flush=True)
finally:
    app.close()
