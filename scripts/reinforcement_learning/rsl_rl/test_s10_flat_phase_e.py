"""CPU sequences for E's production reward gates, landing state, and stop/posture conflict."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS

import torch

source = (Path(__file__).resolve().parents[3] /
          'source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/mdp/rewards.py').read_text(encoding='utf-8')
names = {'get_gait_level_tensor', 'feet_air_time_ang_z_cmd_M20', 'joint_mirror', 'stand_still_without_cmd',
         'joint_pos_penalty', 'joint_pos_penalty_except_turn_side_cmd'}
definitions = [ast.get_source_segment(source, node) for node in ast.parse(source).body
               if isinstance(node, ast.FunctionDef) and node.name in names]
namespace = dict(torch=torch, gait_level=0., SceneEntityCfg=lambda name: NS(name=name))
exec('from __future__ import annotations\n'+'\n\n'.join(definitions), namespace)


def main():
    class Scene(dict):
        pass

    command = torch.tensor([[0.,0.,.5], [0.,0.,-.5], [0.,.5,0.], [0.,-.5,0.],
                            [2.,.25,0.], [-2.,-.25,-.5], [.5,0.,0.], [-.5,0.,0.],
                            [0.,0.,0.], [2.,.1,.1]])
    gate = torch.tensor([1.,1.,1.,1.,1.,1.,0.,0.,0.,0.])
    n = len(command)
    first = torch.zeros(n, 4, dtype=torch.bool)
    contact = torch.ones(n, 4)
    last_air = torch.full((n, 4), .3)
    height = torch.zeros(n, 4, 3)
    q = torch.zeros(n, 12)
    q[:, 0] = .2
    indices = dict(fl=[0,1,2], fr=[3,4,5], hl=[6,7,8], hr=[9,10,11])
    asset = NS(data=NS(body_pos_w=height, joint_pos=q, default_joint_pos=torch.zeros_like(q),
                       root_lin_vel_b=torch.zeros(n,3),
                       projected_gravity_b=torch.tensor([[0.,0.,-1.]]).repeat(n,1)),
               find_joints=lambda name: (indices[name], [name]*3))
    sensor = NS(data=NS(current_contact_time=contact, last_air_time=last_air),
                compute_first_contact=lambda _: first)
    scene = Scene(robot=asset)
    scene.env_origins = torch.zeros(n, 3)
    scene.sensors = {'contact_forces': sensor}
    env = NS(scene=scene, num_envs=n, device='cpu', step_dt=.02,
             episode_length_buf=torch.full((n,), 10),
             command_manager=NS(get_command=lambda _: command))
    params = dict(command_name='base_velocity', sensor_cfg=NS(name='contact_forces', body_ids=slice(None)),
                  asset_cfg=NS(name='robot', body_ids=slice(None)), threshold=.15, foot_height_threshold=.01,
                  use_gait_level=False, lateral_cmd_threshold=.1)
    air = namespace['feet_air_time_ang_z_cmd_M20']
    assert air(env, **params).eq(0).all()
    contact.zero_()
    height[:, :, 2] = .03
    assert air(env, **params).eq(0).all()  # Air-time is paid on landing, never for hanging in the air.
    contact.fill_(.02)
    first.fill_(True)
    height.zero_()
    torch.testing.assert_close(air(env, **params), .6*gate)
    assert air(env, **params).eq(0).all()  # No peak from the previous flight remains.
    contact.zero_()
    first.zero_()
    height[:, :, 2] = .005
    air(env, **params)
    contact.fill_(.02)
    first.fill_(True)
    height.zero_()
    assert air(env, **params).eq(0).all()  # Contact chatter below 1 cm is not a lift.
    contact.zero_()
    first.zero_()
    height[:, :, 2] = .03
    air(env, **params)
    # Reset only the first environment; other trajectories must retain their peak.
    env.episode_length_buf[0] = 1
    contact.fill_(.02)
    first.fill_(True)
    height.zero_()
    expected = .6*gate
    expected[0] = 0
    torch.testing.assert_close(air(env, **params), expected)
    mirror = namespace['joint_mirror']
    mirror_params = dict(asset_cfg=NS(name='robot'), mirror_joints=[['fl','hr'], ['fr','hl']])
    assert mirror(env, **mirror_params).eq(0).all()  # Legacy terrain gate is unchanged.
    torch.testing.assert_close(mirror(env, **mirror_params, use_gait_level=False,
                                     command_name='base_velocity'), .02*gate)
    cost = namespace['stand_still_without_cmd'](env, command_name='base_velocity',
        command_threshold=.06, asset_cfg=NS(name='robot', joint_ids=slice(None)))
    expected = torch.zeros(n)
    expected[8] = .2
    torch.testing.assert_close(cost, expected)  # Pure yaw must not activate the standing cost.
    posture = namespace['joint_pos_penalty_except_turn_side_cmd']
    posture_params = dict(command_name='base_velocity', asset_cfg=NS(name='robot', joint_ids=slice(None)),
                          stand_still_scale=5., velocity_threshold=.5, command_threshold=.1)
    legacy = posture(env, **posture_params)
    assert legacy[4:6].gt(0).all()  # Original mixed-command restriction is preserved by default.
    expected = torch.tensor([0.,0.,0.,0.,0.,0.,.2,.2,1.,.2])
    torch.testing.assert_close(posture(env, **posture_params, include_mixed_commands=True), expected)
    asset.data.root_lin_vel_b.fill_(2.)
    assert posture(env, **posture_params, include_mixed_commands=True)[:6].eq(0).all()
    assert namespace['gait_level'] == 0.
    print('PHASE_E_REWARD_CHECK_OK: both signs, high-vx mixtures, deadzones, clearance, per-env reset, mirror, stop')


if __name__ == '__main__':
    main()
