"""CPU checks of production phase/contact scoring and the narrower yaw kernel."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace as NS
import torch

source = (Path(__file__).resolve().parents[3] /
    'source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/mdp/rewards.py').read_text(encoding='utf-8')
names = {'_bernstein_torch', '_bezier_curve_torch', 'phase_diagonal_lift', 'track_ang_vel_z_exp'}
definitions = [ast.get_source_segment(source, n) for n in ast.parse(source).body
               if isinstance(n, ast.FunctionDef) and n.name in names]
scope = dict(torch=torch, math=math, SceneEntityCfg=lambda name: NS(name=name))
exec('from __future__ import annotations\n'+'\n\n'.join(definitions), scope)


def main():
    class Scene(dict):
        pass

    command = torch.tensor([[0.,0.,.5], [0.,0.,-.5], [0.,.25,0.], [0.,-.25,0.],
                            [2.,.25,.5], [-2.,-.25,-.5], [.5,0.,0.], [-.5,0.,0.],
                            [0.,0.,0.], [2.,.1,.1]])
    gate = torch.tensor([1.,1.,1.,1.,1.,1.,0.,0.,0.,0.])
    n = len(command)
    xyz, contact = torch.zeros(n,4,3), torch.ones(n,4)
    data = NS(body_pos_w=xyz, root_ang_vel_b=torch.zeros(n,3))
    scene = Scene(robot=NS(data=data))
    scene.sensors = {'contact_forces': NS(data=NS(current_contact_time=contact))}
    env = NS(scene=scene, episode_length_buf=torch.full((n,), 22), step_dt=.02,
             command_manager=NS(get_command=lambda _: command))
    params = dict(command_name='base_velocity', sensor_cfg=NS(name='contact_forces',body_ids=slice(None)),
                  asset_cfg=NS(name='robot',body_ids=slice(None)), cycle_time=.6, gait_psi=.06, height_std=.03)
    reward = lambda: scope['phase_diagonal_lift'](env, **params)
    control = torch.tensor([[0.,0.],[0.,.048],[0.,.06],[0.,.06],[0.,.048],[0.,0.]])
    peak = scope['_bezier_curve_torch'](control, torch.tensor([[7/15]]))[0,0,1]
    previous = reward()
    for height in (.01, .02, float(peak)):
        xyz[:, [0,3], 2] = height
        current = reward()
        assert (current[:6] > previous[:6]).all()  # Dense progress even before leaving contact.
        previous = current
    contact[:, [0,3]] = 0.
    torch.testing.assert_close(reward(), gate)
    contact.fill_(0.)
    assert (reward()[:6] < 1.).all()  # Both diagonals airborne cannot earn full credit.
    contact.fill_(1.)
    assert (reward()[:6] < 1.).all()  # Height alone without matching contact is insufficient.
    contact[:, [0,3]] = 0.
    xyz[:,0,2], xyz[:,3,2] = 2*peak, 0.
    assert (reward()[:6] < .7).all()  # Equal pair mean cannot hide one unlifted wheel.
    xyz.zero_()
    xyz[:,[0,3],2] = peak
    env.episode_length_buf.add_(15)
    assert (reward()[:6] < .4).all()  # Same posture at opposite phase loses credit.
    xyz.zero_()
    xyz[:,[1,2],2] = peak
    contact.fill_(1.)
    contact[:,[1,2]] = 0.
    torch.testing.assert_close(reward(), gate)
    xyz[:,:,2] += torch.arange(n)[:,None]  # World translation does not change clearance.
    torch.testing.assert_close(reward(), gate)
    env.episode_length_buf.zero_()
    xyz.zero_()
    contact.fill_(1.)
    torch.testing.assert_close(reward(), gate)  # Reset/phase boundary tolerates grounded wheels.
    command[:,2] = .25
    narrow = scope['track_ang_vel_z_exp'](env, std=.35, command_name='base_velocity')
    wide = scope['track_ang_vel_z_exp'](env, std=math.sqrt(.5), command_name='base_velocity')
    assert torch.allclose(narrow, torch.full((n,), math.exp(-.25**2/.35**2)))
    assert (narrow < wide).all()
    print('PHASE_CONTACT_CHECK_OK: dense lift, both diagonals, wrong contact, one-leg exploit, mixed gates, reset, yaw std')


if __name__ == '__main__':
    main()
