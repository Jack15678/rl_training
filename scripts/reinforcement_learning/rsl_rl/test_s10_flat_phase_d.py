"""CPU check of the unchanged diagonal formulas with their optional gait gate bypassed."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS

import torch

source = (Path(__file__).resolve().parents[3] /
          'source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/mdp/rewards.py').read_text(encoding='utf-8')
definitions = [ast.get_source_segment(source, node) for node in ast.parse(source).body
               if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in
               ('get_gait_level_tensor', 'rotation_gait_status', 'RotationGaitSymmetry')]


class ManagerTermBase:
    def __init__(self, cfg, env):
        pass


namespace = dict(torch=torch, gait_level=0., ManagerTermBase=ManagerTermBase)
exec('from __future__ import annotations\n'+'\n\n'.join(definitions), namespace)


def main():
    class Scene(dict):
        pass

    command = torch.tensor([[0., 0., .5], [0., 0., -.5], [.2, .1, .5],
                            [.5, .25, .5], [0., .25, 0.], [0., 0., 0.]])
    names = ['fl_wheel', 'fr_wheel', 'hl_wheel', 'hr_wheel']
    finder = lambda name: ([names.index(name)], [name])
    contact = torch.ones(6, 4)
    height = torch.zeros(6, 4, 3)
    sensor = NS(data=NS(current_contact_time=contact), find_bodies=finder)
    asset = NS(data=NS(body_pos_w=height), find_bodies=finder)
    scene = Scene(robot=asset)
    scene.sensors = {'contact_forces': sensor}
    env = NS(scene=scene, num_envs=6, device='cpu', step_dt=.02,
             command_manager=NS(get_command=lambda _: command))
    params = dict(command_name='base_velocity', sensor_cfg=NS(name='contact_forces'),
                  group_a_body_names=['fl_wheel', 'hr_wheel'], group_b_body_names=['fr_wheel', 'hl_wheel'],
                  lin_vel_threshold=.5, ang_vel_threshold=.05)
    gate = torch.tensor([1., 1., 1., 0., 0., 0.])
    status = namespace['rotation_gait_status']
    extra = dict(asset_cfg=NS(name='robot'), target_height=.05)
    assert status(env, **params, **extra, use_gait_level=False).eq(0).all()
    contact[:, [1, 2]] = 0.
    height[:, [1, 2], 2] = .06
    assert status(env, **params, **extra).eq(0).all()
    torch.testing.assert_close(status(env, **params, **extra, use_gait_level=False), gate)
    height[:, [1, 2], 2] = .04
    assert status(env, **params, **extra, use_gait_level=False).eq(0).all()
    # E's 35 mm threshold is strict and binary: the first value above it earns 1.
    for gap, expected in ((.0349, 0.), (.035, 0.), (.0351, 1.), (.04, 1.), (.06, 1.)):
        height[:, [1, 2], 2] = gap
        actual = status(env, **params, asset_cfg=extra['asset_cfg'], target_height=.035, use_gait_level=False)
        torch.testing.assert_close(actual, gate * expected)
    symmetry_params = dict(**params, target_duty=.5, std=.2)
    term = namespace['RotationGaitSymmetry'](NS(params=symmetry_params), env)
    for i in range(250):
        contact[:, [0, 3]] = i % 2
        contact[:, [1, 2]] = 1-i % 2
        value = term(env, **symmetry_params, use_gait_level=False)
    torch.testing.assert_close(value, gate)
    assert term(env, **symmetry_params).eq(0).all()
    # The original formula also rewards synchronous 50/50 hopping: it measures duty, not alternation.
    term = namespace['RotationGaitSymmetry'](NS(params=symmetry_params), env)
    for i in range(250):
        contact.fill_(i % 2)
        value = term(env, **symmetry_params, use_gait_level=False)
    torch.testing.assert_close(value, gate)
    assert namespace['gait_level'] == 0.
    print('PHASE_D_REWARD_CHECK_OK: two bypasses, original gates/formulas, global gait unchanged')


if __name__ == '__main__':
    main()
