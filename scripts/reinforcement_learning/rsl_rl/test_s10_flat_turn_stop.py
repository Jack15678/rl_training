"""Reward sequence checks on CPU; optional real Isaac configuration/resume/zero-PPO smoke."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
MDP = ROOT / "source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/mdp"


def cpu_check():
    import torch
    # Test the production tensor/state logic without importing a simulator on Windows.
    manager = ModuleType("isaaclab.managers")
    class ManagerTermBase:
        def __init__(self, cfg, env):
            self.cfg, self._env = cfg, env
    manager.ManagerTermBase = ManagerTermBase
    previous = sys.modules.get("isaaclab.managers")
    sys.modules["isaaclab.managers"] = manager
    try:
        spec = importlib.util.spec_from_file_location("turn_stop_under_test", MDP / "s10_turn_stop_rewards.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if previous is None:
            sys.modules.pop("isaaclab.managers", None)
        else:
            sys.modules["isaaclab.managers"] = previous

    class Scene(dict):
        pass
    n = 3
    command = torch.zeros(n, 3)
    data = SimpleNamespace(root_lin_vel_b=torch.zeros(n, 3), root_ang_vel_b=torch.zeros(n, 3),
        root_pos_w=torch.zeros(n, 3), heading_w=torch.zeros(n), body_pos_w=torch.zeros(n, 4, 3),
        joint_pos=torch.zeros(n, 16), default_joint_pos=torch.zeros(n, 16),
        joint_vel=torch.zeros(n, 16), joint_vel_target=torch.zeros(n, 16))
    forces = torch.zeros(n, 8, 4, 3)
    scene = Scene(robot=SimpleNamespace(data=data))
    scene.sensors = {"contact_forces": SimpleNamespace(data=SimpleNamespace(net_forces_w_history=forces))}
    scene.env_origins = torch.zeros(n, 3)
    env = SimpleNamespace(num_envs=n, device="cpu", step_dt=.02, scene=scene,
        command_manager=SimpleNamespace(get_command=lambda _: command))
    robot = SimpleNamespace(name="robot", joint_ids=list(range(12)), body_ids=list(range(4)))
    wheels = SimpleNamespace(name="robot", joint_ids=list(range(12, 16)))
    sensor = SimpleNamespace(name="contact_forces", body_ids=list(range(4)))
    common = dict(command_name="base_velocity", asset_cfg=robot, linear_threshold=.03, yaw_threshold=.05)
    command[:] = torch.tensor([[0., 0., 0.], [0., 0., .25], [.025, .025, 0.]])
    assert module.stop_requested(command).tolist() == [True, False, False]
    data.root_lin_vel_b[:, 0] = .4
    data.root_ang_vel_b[:, 2] = .2
    assert module.stop_linear_velocity(env, **common)[0] > 0  # Moving -> stop is penalized immediately.
    assert module.stop_yaw_velocity(env, **common)[0] > 0
    assert module.stop_linear_velocity(env, **common)[1:].sum() == 0
    data.joint_vel[:, 12:] = 2.
    wheel_args = {**common, "asset_cfg": wheels}
    torch.testing.assert_close(module.stop_wheel_velocity(env, **wheel_args), torch.tensor([4., 0., 0.]))
    data.joint_vel_target[:, 12:] = 100.
    data.joint_vel[:, 12:] = 0.
    assert module.stop_wheel_velocity(env, **wheel_args).sum() == 0  # Nonzero target/holding torque is allowed.

    allowance = [.15, .30, .45] * 4
    data.joint_pos[:, :12] = torch.tensor(allowance)
    assert module.stop_leg_posture(env, **common, allowed_deviation=allowance).sum() == 0
    data.joint_pos[0, 0] += .2
    one = module.stop_leg_posture(env, **common, allowed_deviation=allowance)
    data.joint_pos[0, :12] = torch.tensor(allowance) + .2
    torch.testing.assert_close(module.stop_leg_posture(env, **common, allowed_deviation=allowance), one)
    torch.testing.assert_close(one, torch.tensor([.04, 0., 0.]))

    # Exercise the real shared posture functions, including their old default path.
    source = (MDP / "rewards.py").read_text(encoding="utf-8")
    functions = [ast.get_source_segment(source, node) for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name in ("joint_pos_penalty", "joint_pos_penalty_except_turn_side_cmd")]
    namespace = dict(torch=torch, stop_requested=module.stop_requested)
    exec("from __future__ import annotations\n" + "\n\n".join(functions), namespace)
    pose = dict(command_name="base_velocity", asset_cfg=robot, stand_still_scale=5.,
                velocity_threshold=.1, command_threshold=.1)
    assert namespace["joint_pos_penalty"](env, **pose)[0] > 0
    assert namespace["joint_pos_penalty"](env, **pose,
        stop_linear_threshold=.03, stop_yaw_threshold=.05)[0] == 0
    assert namespace["joint_pos_penalty_except_turn_side_cmd"](env, **pose,
        stop_linear_threshold=.03, stop_yaw_threshold=.05)[1] == 0

    motion = module.StopPoseMotion(SimpleNamespace(params=common), env)
    command[:, 0] = .5
    motion(env, **common)
    command.zero_()
    data.root_pos_w[:, 0] += .002
    torch.testing.assert_close(motion(env, **common), torch.ones(n))
    data.root_pos_w[:, 0] -= .002
    torch.testing.assert_close(motion(env, **common), torch.ones(n))  # Moving back is not rewarded.
    data.heading_w[:] = torch.pi - .01
    command[:, 0] = .5
    motion(env, **common)
    command.zero_()
    data.heading_w[:] = -torch.pi + .01
    torch.testing.assert_close(motion(env, **common), torch.full((n,), 5.), atol=1e-4, rtol=0)
    motion.reset(torch.tensor([0]))
    data.root_pos_w[0, 0] += 100.
    assert motion(env, **common)[0] == 0  # Reset teleport is not drift.

    gait = module.DiagonalTurnGait(SimpleNamespace(params={}), env)
    args = dict(command_name="base_velocity", sensor_cfg=sensor, asset_cfg=robot)
    command[:] = torch.tensor([0., 0., .25])
    data.root_lin_vel_b.zero_()
    data.root_ang_vel_b[:, 2] = torch.tensor([.25, 0., -.25])
    def phase(which):
        forces.zero_()
        data.body_pos_w[:, :, 2] = .131
        indices = [0, 1] if which == 1 else [2, 3]
        forces[:, :, indices, 2] = 20.
        data.body_pos_w[:, indices, 2] = .081
    phase(1)
    for _ in range(4):
        reward = gait(env, **args)
    assert reward[0] > 0 and reward[1:].sum() == 0
    assert not env.s10_turn_stop_metrics["diagonal_exchanges"].any()
    for _ in range(31):
        reward = gait(env, **args)
    assert reward.sum() == 0  # Hanging the same pair cannot earn forever.
    phase(2)
    for _ in range(4):
        reward = gait(env, **args)
    assert reward[0] > 1 and reward[1:].sum() == 0
    assert env.s10_turn_stop_metrics["diagonal_exchanges"].all()
    gait.reset()
    for _ in range(4):
        gait(env, **args)
    assert not env.s10_turn_stop_metrics["diagonal_exchanges"].any()
    command.zero_()
    assert gait(env, **args).sum() == 0
    command[:, 2] = .25
    phase(1)
    forces[:, :, 2, 2] = 2.  # A swing wheel still loaded: invalid even at a high position.
    for _ in range(5):
        assert gait(env, **args).sum() == 0
    phase(1)
    data.body_pos_w[:, 3, 2] = .082  # Only one wheel of the swing pair lifted.
    for _ in range(5):
        assert gait(env, **args).sum() == 0
    forces.zero_()  # Both groups flying is not diagonal support.
    data.body_pos_w[:, :, 2] = .131
    for _ in range(5):
        assert gait(env, **args).sum() == 0
    print("TURN_STOP_CPU_CHECK_PASSED", flush=True)


def isaac_check(args):
    import gymnasium as gym
    import torch
    from isaaclab.utils.io import dump_yaml
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner
    from cli_args import convert_rsl_rl_cfg_dict
    from s10_flat_ef import verify_continuation
    from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.flat_turn_stop_env_cfg import (
        DeeproboticsS10FlatTurnStopEnvCfg, DeeproboticsS10FlatTurnStopPPORunnerCfg)
    from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.flat_m20_native_env_cfg import (
        DeeproboticsS10FlatM20NativeEnvCfg)
    from rl_training.tasks.manager_based.locomotion.velocity.mdp import rewards
    cfg, reference = DeeproboticsS10FlatTurnStopEnvCfg(), DeeproboticsS10FlatM20NativeEnvCfg()
    for name in ("commands", "observations", "actions", "events", "terminations", "curriculum"):
        assert getattr(cfg, name).to_dict() == getattr(reference, name).to_dict(), name
    assert cfg.sim.dt == .0025 and cfg.decimation == 8 and rewards.gait_level == 0.
    assert cfg.scene.contact_forces.history_length == 8
    assert all(a.max_delay == 2 for a in cfg.scene.robot.actuators.values())
    for name in ("hipx_joint_pos_penalty", "hipy_joint_pos_penalty", "knee_joint_pos_penalty"):
        assert getattr(cfg.rewards, name).params["stop_linear_threshold"] == .03
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    cfg.scene.num_envs = args.num_envs
    cfg.scene.sky_light.spawn.texture_file = None
    cfg.commands.base_velocity.debug_vis = False
    cfg.seed = 42
    agent = DeeproboticsS10FlatTurnStopPPORunnerCfg()
    dump_yaml(str(output.with_suffix(".env.yaml")), cfg)
    dump_yaml(str(output.with_suffix(".agent.yaml")), agent)
    env = RslRlVecEnvWrapper(gym.make("Flat-TurnStop-57D-Deeprobotics-S10-v0", cfg=cfg), clip_actions=100.)
    runner = OnPolicyRunner(env, convert_rsl_rl_cfg_dict(agent.to_dict()), log_dir=None, device=cfg.sim.device)
    runner.load(args.checkpoint)
    runner.current_learning_iteration += 1
    restored = runner.alg.save()
    restored.update(iter=runner.current_learning_iteration)
    verify_continuation(args.checkpoint, restored, output.with_suffix(".resume.json"))
    policy = runner.get_inference_policy(device=cfg.sim.device)
    obs = env.get_observations()
    assert obs["policy"].shape == (args.num_envs, 57) and obs["critic"].shape == (args.num_envs, 60)
    metrics = {}
    with torch.inference_mode():
        for _ in range(args.steps):
            obs, reward, _, _ = env.step(policy(obs))
            assert all(torch.isfinite(x).all() for x in (obs["policy"], obs["critic"], reward))
            for name, value in env.unwrapped.s10_turn_stop_metrics.items():
                metrics[name] = metrics.get(name, 0.) + float(value.sum())
    result = dict(status="passed", ppo_updates=0, steps=args.steps, physical_seconds=args.steps*.02,
        num_envs=args.num_envs, restored_completed_updates=runner.current_learning_iteration,
        metrics=metrics, gait_level=rewards.gait_level,
        limitation="Integration/resume smoke, not trained behavior or a complete actuator stability acceptance.")
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("TURN_STOP_ISAAC_CHECK_PASSED", json.dumps(result), flush=True)
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--isaac", action="store_true")
    parser.add_argument("--steps", type=int, default=1100)
    parser.add_argument("--num_envs", type=int, default=32)
    parser.add_argument("--checkpoint")
    parser.add_argument("--output", default="runs/turn_stop_check.json")
    if "--isaac" in sys.argv:
        from isaaclab.app import AppLauncher
        AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.isaac:
        if not args.checkpoint or not Path(args.checkpoint).is_file():
            parser.error("--isaac needs the explicit continuation checkpoint")
        app = AppLauncher(args).app
        try:
            cpu_check()
            isaac_check(args)
        finally:
            app.close()
    else:
        cpu_check()
