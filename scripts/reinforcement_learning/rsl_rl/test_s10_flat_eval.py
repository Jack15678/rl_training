"""CPU check of protocol switches, failed-reset exclusion and report generation."""

import ast
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

import torch

from s10_flat_eval import actuator_effort_limits, command_cases, configure_evaluation, evaluate, observation_term_slice


def check_stand_still_gate():
    commands = torch.tensor([
        [0.0, 0.0, 0.0], [0.0, 0.0, 0.05], [0.0, 0.0, 0.07], [0.0, 0.0, 0.1],
        [0.05, 0.0, 0.0], [0.07, 0.0, 0.0], [0.05, 0.0, 0.05],
    ])
    joint_deviation = torch.arange(1.0, 8.0)
    old = joint_deviation * (torch.linalg.norm(commands[:, :2], dim=1) < 0.06)
    rewards_path = Path(__file__).parents[3] / "source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/mdp/rewards.py"
    node = next(node for node in ast.parse(rewards_path.read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name == "stand_still_without_cmd")
    scene_entity_cfg_type = type("SceneEntityCfg", (), {
        "__init__": lambda self, name: setattr(self, "name", name),
    })
    namespace = {"torch": torch, "ManagerBasedRLEnv": object, "Articulation": object,
                 "SceneEntityCfg": scene_entity_cfg_type}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(rewards_path), "exec"), namespace)
    asset_cfg = NS(name="robot", joint_ids=[0])
    env = NS(scene={"robot": NS(data=NS(joint_pos=joint_deviation[:, None],
                                          default_joint_pos=torch.zeros(7, 1)))},
             command_manager=NS(get_command=lambda _: commands))
    new = namespace["stand_still_without_cmd"](env, "base_velocity", 0.06, asset_cfg)
    assert old.tolist() == [1, 2, 3, 4, 5, 0, 7]
    assert new.tolist() == [1, 2, 0, 0, 5, 0, 0]
    gate_commands = torch.tensor([
        [0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.0, 0.25, 0.0], [0.0, 0.0, 0.25],
        [0.5, 0.25, 0.25], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1], [0.0, 0.11, 0.0], [0.0, 0.0, 0.11],
    ])
    gate_deviation = torch.arange(1.0, 10.0)
    gate_env = NS(scene={"robot": NS(data=NS(joint_pos=gate_deviation[:, None],
                                               default_joint_pos=torch.zeros(9, 1),
                                               root_lin_vel_b=torch.zeros(9, 3)))},
                  command_manager=NS(get_command=lambda _: gate_commands))
    function_nodes = [node for node in ast.parse(rewards_path.read_text()).body
                      if isinstance(node, ast.FunctionDef) and node.name in
                      {"joint_pos_penalty", "joint_pos_penalty_except_turn_side_cmd"}]
    gate_namespace = {**namespace, "RayCaster": object}
    exec(compile(ast.fix_missing_locations(ast.Module(body=function_nodes, type_ignores=[])),
                 str(rewards_path), "exec"), gate_namespace)
    gated = gate_namespace["joint_pos_penalty_except_turn_side_cmd"](
        gate_env, "base_velocity", asset_cfg, stand_still_scale=5.0,
        velocity_threshold=0.5, command_threshold=0.1,
    )
    assert gated.tolist() == [5, 2, 0, 0, 5, 30, 35, 0, 0]
    flat_cfg = Path(__file__).parents[3] / "source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_s10/flat_env_cfg.py"
    flat_cfg_text = flat_cfg.read_text()
    assert 'stand_still.params["command_threshold"] = 0.06' in flat_cfg_text
    assert "hipx_joint_pos_penalty.func = mdp.joint_pos_penalty_except_turn_side_cmd" in flat_cfg_text


def main():
    check_stand_still_gate()
    cases = command_cases()
    assert len(cases) == 31 and len({name for name, _ in cases}) == 31
    for axis in range(3):
        assert any(cmd[axis] < 0 and sum(v != 0 for v in cmd) == 1 for _, cmd in cases)
        assert any(cmd[axis] > 0 and sum(v != 0 for v in cmd) == 1 for _, cmd in cases)
    n = len(cases) * 10
    zeros = lambda *shape: torch.zeros(*shape)
    command = NS(vel_command_b=zeros(n, 3), is_standing_env=zeros(n), is_heading_env=zeros(n))
    data = NS(root_lin_vel_b=zeros(n, 3), root_ang_vel_b=zeros(n, 3),
              projected_gravity_b=torch.tensor((0., 0., -1.)).repeat(n, 1),
              joint_vel=zeros(n, 16), applied_torque=zeros(n, 16),
              joint_vel_limits=torch.full((n, 16), 65.5), joint_effort_limits=torch.full((n, 16), 1e9))
    wheels = [1, 5, 9, 13]
    legs = [i for i in range(16) if i not in wheels]
    actuators = {
        'wheel': NS(joint_indices=wheels, effort_limit=torch.full((n, 4), 14.), velocity_limit=torch.full((n, 4), 65.5), cfg=NS()),
        'leg': NS(joint_indices=legs, effort_limit=torch.full((n, 12), 50.), velocity_limit=torch.full((n, 12), 25.76), cfg=NS()),
    }
    robot = NS(data=data, joint_names=[str(i) for i in range(16)], actuators=actuators, find_joints=lambda _: (wheels, []))
    limits = actuator_effort_limits(robot)
    assert (limits[:, wheels] == 14).all() and (limits[:, legs] == 50).all()
    data.applied_torque[1, wheels] = 14
    data.applied_torque[2, wheels] = 7
    data.applied_torque[3, wheels] = 7
    data.joint_effort_limits[3, wheels] = 7  # Lower solver threshold stays a separate metric.
    contact = NS(body_names=['base', 'wheel'], data=NS(net_forces_w_history=zeros(n, 3, 2, 3)))
    cfg = NS(seed=123, sim=NS(dt=0.025), decimation=4, scene=NS(robot=NS(spawn=NS(usd_path='test.usd', articulation_props=NS(enabled_self_collisions=False)), actuators={})),
             actions='test', observations=NS(policy=NS()), events=NS(randomize_reset_base=NS()), commands=NS(base_velocity=NS()))
    configure_evaluation(cfg, 10)
    assert cfg.scene.num_envs == n and cfg.episode_length_s > 20
    observation_manager = NS(
        active_terms={'policy': ['base_ang_vel', 'projected_gravity', 'velocity_commands', 'rest']},
        group_obs_term_dim={'policy': [(3,), (3,), (3,), (48,)]},
    )
    assert observation_term_slice(observation_manager, 'policy', 'velocity_commands') == slice(6, 9)
    reward_manager = NS(
        active_terms=['synthetic_tracking'],
        _step_reward=torch.full((n, 1), 2.0),
        get_term_cfg=lambda _: NS(weight=1.0),
    )
    class FakeEnv:
        def __init__(self):
            self.unwrapped = self
            self.device, self.step_dt, self.num_envs, self.cfg = 'cpu', 0.1, n, cfg
            self.scene = {'robot': robot, 'contact_forces': contact}
            self.command_manager = NS(get_term=lambda _: command)
            self.observation_manager = observation_manager
            self.observation_manager.compute = lambda **_: {
                'policy': torch.cat((zeros(n, 6), command.vel_command_b.clone(), zeros(n, 48)), dim=1)
            }
            self.reward_manager = reward_manager
            self.action_manager = NS(total_action_dim=16)
        def reset(self):
            self.steps = 0
        def step(self, action):
            assert torch.equal(action[:, :3], command.vel_command_b)
            data.root_lin_vel_b[:, :2] = action[:, :2]
            data.root_ang_vel_b[:, 2] = action[:, 2]
            self.steps += 1
            done = torch.zeros(n, dtype=torch.bool)
            done[0] = self.steps == 1
            # Auto-reset produces an extreme value which must never enter env 0's scores.
            data.root_lin_vel_b[0] = 1000
            return None, None, done, {}
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / 'eval.json'
        reference_path = Path(tmp) / 'reference.pt'
        policy = lambda obs: torch.cat((obs['policy'][:, 6:9], zeros(n, 13)), dim=1)
        assert evaluate(FakeEnv(), policy, str(path), reference_output_path=reference_path) == 0
        report = json.loads(path.read_text())
        assert report['episodes'][0]['failed'] and report['episodes'][0]['sample_count'] == 0
        assert report['episodes'][0]['rmse'] is None
        assert report['episodes'][0]['weighted_reward_rate'] is None
        row = report['episodes'][20]
        assert max(row['rmse']) < 1e-6
        assert row['stop_complete'] and 0 <= row['stop_time_s'] < 0.2
        assert row['stop_distance_m'] > 0
        assert abs(row['weighted_reward_rate']['synthetic_tracking'] - 2) < 1e-5
        assert abs(row['tracking_window_reward_return']['synthetic_tracking'] - 16) < 1e-4
        assert len(report['groups']) == 31
        assert report['reward_diagnostic']['policy_command_observation_slice'] == [6, 9]
        assert report['reward_diagnostic']['policy_command_global_max_abs_error'] == 0
        full, half, solver_lower = report['episodes'][1:4]
        for key in ('torque_saturation_fraction', 'wheel_torque_saturation_fraction'):
            assert full[key] == 1 and half[key] == 0 and solver_lower[key] == 0
        for key in ('solver_effort_limit_request_fraction', 'wheel_solver_effort_limit_request_fraction'):
            assert full[key] == 0 and half[key] == 0 and solver_lower[key] == 1
        audit = json.loads(path.with_suffix('.audit.json').read_text())
        assert audit['effort_limits_loaded'] == [1e9] * 16
        assert [audit['actuator_effort_limits_joint_order'][i] for i in wheels] == [14] * 4
        reference = torch.load(reference_path, weights_only=True)
        assert reference['observations'].shape == (2360, 57)
        assert reference['actions'].shape == (2360, 16)
        assert reference['metadata']['sample_counts']['stop'] == 360
        assert all(count == 400 for name, count in reference['metadata']['sample_counts'].items() if name != 'stop')
        assert not reference['actions'].requires_grad
    print('Flat protocol CPU check passed (synthetic dynamics, not physics validation).')


if __name__ == '__main__':
    main()
