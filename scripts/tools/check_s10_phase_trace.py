"""Check real MuJoCo runner traces, including mixed 57D/59D slots and phase resets."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


def check(trace, policies):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    sessions = [ort.InferenceSession(str(p), options, providers=['CPUExecutionProvider']) for p in policies]
    robot_to_policy = np.array([0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 3, 7, 11, 15])
    policy_to_robot = np.argsort(robot_to_policy)
    default = np.array([0., -.3, .6]*2+[0., .3, -.6]*2+[0.]*4)
    scale = np.array([.125, .25, .25, 5.]*4)
    previous = np.zeros(16)
    errors = dict(observation=0., phase=0., action=0., decoder=0.)
    ideal_phase_error = 0.
    rows = [json.loads(line) for line in Path(trace).read_text().splitlines()]
    assert rows, 'No policy inference frames captured'
    widths, reset_frames = set(), []
    for index, row in enumerate(rows):
        if index == 0 or row['policy_slot'] != rows[index-1]['policy_slot']:
            assert row['phase_step'] == 0, 'Phase must reset on entry/model switch'
        else:
            assert row['phase_step'] in (0, rows[index-1]['phase_step']+1), 'Phase must advance once per inference'
        obs = np.array(row['observation'], dtype=np.float32)
        session = sessions[row['policy_slot']]
        assert session.get_inputs()[0].shape == [1, len(obs)]
        assert len(obs) in (57, 59, 174) and np.isfinite(obs).all()
        widths.add(len(obs))
        if row['phase_step'] == 0:
            previous = np.zeros(16)
            reset_frames.append(index)
        q = np.array(row['joint_pos_robot'])[robot_to_policy]
        q[12:] = 0.
        expected = np.r_[np.array(row['base_omega'])*.25, obs[3:6], row['command'],
                         q-default, np.array(row['joint_vel_robot'])[robot_to_policy]*.05, previous]
        errors['observation'] = max(errors['observation'], float(np.max(np.abs(obs[:57]-expected))))
        assert abs(np.linalg.norm(obs[3:6])-1.) < 1e-5
        if len(obs) == 59:
            cycle = float(session.get_modelmeta().custom_metadata_map.get('phase_cycle_time', '.6'))
            # The SDK stores agent_timestep as float, then promotes it to double.
            angle = 2*np.pi*row['phase_step']*float(np.float32(.02))/cycle
            errors['phase'] = max(errors['phase'], float(np.max(np.abs(obs[57:]-[np.sin(angle), np.cos(angle)]))))
            ideal = 2*np.pi*row['phase_step']*.02/cycle
            ideal_phase_error = max(ideal_phase_error, float(np.max(np.abs(obs[57:]-[np.sin(ideal), np.cos(ideal)]))))
        actual = np.array(row['raw_action_policy'])
        inferred = session.run(None, {'obs': obs[None]})[0][0]
        errors['action'] = max(errors['action'], float(np.max(np.abs(actual-inferred))))
        decoded = actual[policy_to_robot]*scale+default[policy_to_robot]
        errors['decoder'] = max(errors['decoder'], float(np.max(np.abs(decoded-row['decoded_command_robot']))))
        previous = actual
    assert max(errors.values()) < 1e-5, errors
    return dict(frames=len(rows), widths=sorted(widths), reset_frames=reset_frames,
                max_abs_errors=errors, ideal_20ms_phase_max_abs_error=ideal_phase_error)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('--policies', nargs='+', type=Path, required=True, help='ONNX files in slot order 0,1,2,3')
    args = parser.parse_args()
    print(json.dumps(check(args.trace, args.policies), indent=2))
