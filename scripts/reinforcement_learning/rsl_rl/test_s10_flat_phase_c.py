"""CPU check of the production yaw air-time reward with gait_level left at zero."""
import ast
from pathlib import Path
from types import SimpleNamespace

import torch

source = (Path(__file__).resolve().parents[3] /
          'source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/mdp/rewards.py').read_text(encoding='utf-8')
functions = [ast.get_source_segment(source, node) for node in ast.parse(source).body
             if isinstance(node, ast.FunctionDef) and node.name in
             ('get_gait_level_tensor', 'feet_air_time_ang_z_cmd_M20')]
namespace = dict(torch=torch, gait_level=0., SceneEntityCfg=lambda name: SimpleNamespace(name=name))
exec('from __future__ import annotations\n'+'\n\n'.join(functions), namespace)


def sequence(use_gait_level=True, air_time=.5):
    class Scene(dict):
        pass

    # Positive/negative yaw, mixed yaw, pure side, straight, zero command.
    command = torch.tensor([[0., 0., .5], [0., 0., -.5], [.5, .25, .5],
                            [0., .5, 0.], [.5, 0., 0.], [0., 0., 0.]])
    contact = torch.ones(6, 4)
    first = torch.zeros(6, 4, dtype=torch.bool)
    height = torch.zeros(6, 4, 3)
    sensor = SimpleNamespace(data=SimpleNamespace(current_contact_time=contact,
                            last_air_time=torch.full((6, 4), air_time)),
                            compute_first_contact=lambda _: first)
    scene = Scene(robot=SimpleNamespace(data=SimpleNamespace(body_pos_w=height)))
    scene.env_origins = torch.zeros(6, 3)
    scene.sensors = {'contact_forces': sensor}
    env = SimpleNamespace(scene=scene, num_envs=6, device='cpu', step_dt=.02,
                          command_manager=SimpleNamespace(get_command=lambda _: command))
    params = dict(command_name='base_velocity', threshold=.2, foot_height_threshold=0.,
                  sensor_cfg=SimpleNamespace(name='contact_forces', body_ids=slice(None)),
                  asset_cfg=SimpleNamespace(name='robot', body_ids=slice(None)),
                  use_gait_level=use_gait_level)
    reward = namespace['feet_air_time_ang_z_cmd_M20']
    assert reward(env, **params).eq(0).all()  # Planted feet earn nothing.
    contact.zero_()
    height[:, :, 2] = .03
    assert reward(env, **params).eq(0).all()  # No landing yet.
    first.fill_(True)
    contact.fill_(.02)
    height.zero_()
    return reward(env, **params)


if __name__ == '__main__':
    assert sequence().eq(0).all()  # A/B default behavior is unchanged.
    torch.testing.assert_close(sequence(False), torch.tensor([1.2, 1.2, 1.2, 0., 0., 0.]))
    torch.testing.assert_close(sequence(False, .1), torch.tensor([-.4, -.4, -.4, 0., 0., 0.]))
    assert namespace['gait_level'] == 0.
    print('PHASE_C_REWARD_CHECK_OK: yaw/mixed landing active, default gait gate remains zero')
