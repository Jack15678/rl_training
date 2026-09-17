"""Record the existing S10 ROS/MuJoCo pipeline; run with the racing ROS overlay sourced."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import numpy as np


def profile(case):
    command = {'forward': (.5, 0., 0.), 'backward': (-.5, 0., 0.),
               'side': (0., .5, 0.), 'turn': (0., 0., .5), 'mixed': (.5, .25, .5)}[case]
    phases = [(3., (0., 0., 0.)), (30., command), (5., (0., 0., 0.))]
    if case in ('side', 'turn', 'mixed'):
        phases += [(30., tuple(-v for v in command)), (5., (0., 0., 0.))]
    return phases


def command_at(phases, elapsed):
    for duration, command in phases:
        if elapsed < duration:
            return command
        elapsed -= duration
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--racing', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--group', choices=list('ABC'))
    parser.add_argument('--case', choices=['forward', 'backward', 'side', 'turn', 'mixed'])
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        for case in ('forward', 'backward', 'side', 'turn', 'mixed'):
            phases = profile(case)
            assert command_at(phases, 0.) == (0., 0., 0.)
            assert command_at(phases, 3.) == phases[1][1]
            assert command_at(phases, 33.) == (0., 0., 0.)
            assert command_at(phases, sum(p[0] for p in phases)) is None
            if len(phases) == 5:
                assert command_at(phases, 38.) == tuple(-v for v in phases[1][1])
        print('profile boundary checks passed')
        return
    if any(v is None for v in (args.racing, args.output, args.group, args.case)):
        parser.error('--racing, --output, --group and --case are required')

    import rclpy
    from geometry_msgs.msg import Twist
    from std_msgs.msg import UInt8
    from s10_perception.sim_node import PerceptionSimulationNode

    args.output.mkdir(parents=True, exist_ok=True)
    prefix = args.output / f'{args.group}900_{args.case}'
    policy = args.racing / f'policies/phase_abc_20260917/{args.group}900.onnx'
    xml = args.racing / 'upstream/goai_embodied_future_material/src/S10_sdk_deploy/S10_description/s10_mjcf/mjcf/S10.xml'
    assert policy.is_file() and xml.is_file()
    phases = profile(args.case)

    class RecordingDone(Exception):
        pass

    class Recorder(PerceptionSimulationNode):
        def __init__(self):
            super().__init__(xml_path=str(xml))
            self.publisher = self.create_publisher(Twist, '/cmd_vel', 10)
            self.create_subscription(UInt8, '/robot_state', self.on_state, 10)
            self.state = None
            self.started = None
            self.wall_start = time.monotonic()
            self.samples = []

        def on_state(self, msg):
            self.state = msg.data

        def _publish_robot_state(self, step):
            super()._publish_robot_state(step)
            if step % 20:
                return
            if self.started is None:
                if self.state == 6:
                    self.started = self.data.time
                    self.wall_start = time.monotonic()
                elif time.monotonic() - self.wall_start > 40:
                    raise RuntimeError('SDK did not enter RL control within 40 seconds')
                else:
                    return
            elapsed = self.data.time - self.started
            command = command_at(phases, elapsed)
            if command is None:
                raise RecordingDone
            message = Twist()
            message.linear.x, message.linear.y, message.angular.z = command
            self.publisher.publish(message)
            self.samples.append([elapsed, time.monotonic()-self.wall_start, self.state,
                                 *command, *self.data.qpos.copy(), *self.data.qvel.copy()])

    env = os.environ.copy()
    env.pop('S10_MANUAL', None)
    env['S10_POLICY_PATH'] = str(policy)
    env['S10_POLICY_SLOT'] = '0'
    env['S10_POLICY_TRACE_PATH'] = str(prefix.with_suffix('.jsonl'))
    env['S10_POLICY_TRACE_STEPS'] = '30000'
    rclpy.init()
    node = Recorder()
    complete = False
    with prefix.with_suffix('.log').open('w') as log:
        process = subprocess.Popen(['ros2', 'run', 's10_sdk_deploy', 'rl_deploy'],
                                   cwd=args.racing, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            node.start()
        except RecordingDone:
            complete = True
        finally:
            # Only terminate the policy process group created for this recording.
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            samples = np.asarray(node.samples)
            np.savez_compressed(prefix.with_suffix('.npz'), samples=samples)
            metadata = dict(model=f'{args.group}900', case=args.case, policy=str(policy),
                            xml=str(xml), phases=phases, complete=complete,
                            columns='sim_time,wall_time,state,cmd[3],qpos[23],qvel[22]',
                            simulator='existing PerceptionSimulationNode, SDK rl_deploy ROS command bridge',
                            physics_dt=.001, policy_dt=.02, phase_period=.6,
                            wheel_friction=float(os.environ.get('S10_WHEEL_FRICTION', '2.0')),
                            samples=len(samples))
            if len(samples):
                metadata['sim_seconds'] = float(samples[-1, 0])
                metadata['wall_seconds'] = float(samples[-1, 1])
                metadata['realtime_factor'] = float(samples[-1, 0]/samples[-1, 1])
                metadata['rl_active_fraction'] = float(np.mean(samples[:, 2] == 6))
            prefix.with_suffix('.json').write_text(json.dumps(metadata, indent=2))
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
    assert complete and len(samples) > 100 and np.isfinite(samples).all()
    print(json.dumps(metadata), flush=True)


if __name__ == '__main__':
    main()
