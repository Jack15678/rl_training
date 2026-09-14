"""Reuse strict scorer unchanged; optional subsets and physical-step diagnostics."""
import argparse
from pathlib import Path
import runpy
import sys
import json
import numpy as np

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--round2_subset', choices=('light', 'heldout'))
parser.add_argument('--round2_diagnostic', action='store_true')
args, remaining = parser.parse_known_args()
import s10_flat_acceptance as acceptance
cases = acceptance.acceptance_cases()
if args.round2_subset == 'light':
    cases = [c for c in cases if (c['kind'] == 'core' and
        ((c['first'][1] or c['first'][2]) and max(map(abs, c['first'])) <= .5 or abs(c['first'][0]) == .5))
        or c['name'] in ('stop', 'vx_+2', 'switch_x_to_y', 'switch_y_to_yaw')]
elif args.round2_subset == 'heldout':
    cases = []
    for axis, name in ((1, 'vy'), (2, 'yaw')):
        for magnitude in (.18, .32, .43):
            for sign in (-1, 1):
                command = [0., 0., 0.]
                command[axis] = sign * magnitude
                cases.append(dict(name=f'{name}_{sign*magnitude:+.2f}', first=command, second=None, kind='core'))
acceptance.acceptance_cases = lambda: cases
original_evaluate = acceptance.evaluate


def evaluate(env, policy, output_path, repeats=10, **kwargs):
    import torch
    base = env.unwrapped
    robot, sensor = base.scene['robot'], base.scene['contact_forces']
    selected = [i*repeats+j for i,c in enumerate(cases) if abs(c['first'][2]) in (.25,.5)
        and c['kind'] == 'core' for j in range(2)]
    wheels = [i for i, n in enumerate(robot.body_names) if 'wheel' in n]
    buffers = {k: [] for k in ('root_link', 'wheel_link', 'root_translation', 'omega_cross_r',
        'leg_relative', 'joint_pos', 'joint_vel', 'position_target', 'velocity_target',
        'computed_torque', 'applied_torque', 'contact_force', 'weighted_reward_rate', 'command')}
    original_scene_update, original_step = base.scene.update, env.step
    recording = False
    def update(dt):
        original_scene_update(dt)
        if not recording:
            return
        root = robot.data.root_link_state_w[selected]
        body = robot.data.body_link_state_w[selected][:, wheels]
        translation = root[:, None, 7:10].expand(-1, len(wheels), -1)
        rotation = torch.linalg.cross(root[:, None, 10:13].expand_as(translation), body[:, :, :3]-root[:, None, :3])
        values = dict(root_link=root, wheel_link=body, root_translation=translation,
            omega_cross_r=rotation, leg_relative=body[:, :, 7:10]-translation-rotation,
            joint_pos=robot.data.joint_pos[selected], joint_vel=robot.data.joint_vel[selected],
            position_target=robot.data.joint_pos_target[selected], velocity_target=robot.data.joint_vel_target[selected],
            computed_torque=robot.data.computed_torque[selected], applied_torque=robot.data.applied_torque[selected],
            contact_force=sensor.data.net_forces_w[selected])
        for key, value in values.items():
            buffers[key].append(value.detach().cpu().numpy().copy())
    def step(action):
        nonlocal recording
        command = base.command_manager.get_command('base_velocity')[selected].cpu().numpy().copy()
        recording = True
        try:
            result = original_step(action)
        finally:
            recording = False
        buffers['command'].append(command)
        buffers['weighted_reward_rate'].append(base.reward_manager._step_reward[selected].cpu().numpy().copy())
        return result
    if args.round2_diagnostic:
        assert len(selected) == 8 and len(wheels) == 4
        assert hasattr(robot.data, 'root_link_state_w') and hasattr(robot.data, 'body_link_state_w')
        base.scene.update, env.step = update, step
    try:
        result = original_evaluate(env, policy, output_path, repeats, **kwargs)
    finally:
        base.scene.update, env.step = original_scene_update, original_step
    if args.round2_diagnostic:
        destination = Path(output_path).with_suffix('.physical.npz')
        np.savez_compressed(destination, **{k: np.stack(v) for k,v in buffers.items()})
        meta = dict(env_ids=selected, cases=[cases[i//repeats]['name'] for i in selected],
            physics_dt=base.cfg.sim.dt, control_dt=base.step_dt, wheel_names=[robot.body_names[i] for i in wheels],
            joint_names=robot.joint_names, contact_body_names=sensor.body_names,
            rewards=list(base.reward_manager.active_terms), reward_unit='actual weighted rate; contribution=rate*control_dt',
            state_columns='world link-frame position xyz, quaternion wxyz, link-origin linear xyz, angular xyz',
            decomposition='wheel link-origin velocity = root translation + root omega cross link-origin offset + articulated relative motion',
            contact='net body forces in world frame; actual contact point positions unavailable; no contact slip estimate',
            timing='scene.update after each physics integration; applied torque used in that substep',
            torque_limits_nm=[50. if 'wheel' not in n else 14. for n in robot.joint_names])
        destination.with_suffix('.json').write_text(json.dumps(meta, indent=2))
    if args.round2_subset:
        path = Path(output_path)
        report = json.loads(path.read_text())
        report['subset'] = args.round2_subset
        report['not_full_acceptance'] = True
        path.write_text(json.dumps(report, indent=2))
    return result


acceptance.evaluate = evaluate
sys.argv = [str(Path(__file__).with_name('play.py')), *remaining]
runpy.run_path(sys.argv[0], run_name='__main__')
