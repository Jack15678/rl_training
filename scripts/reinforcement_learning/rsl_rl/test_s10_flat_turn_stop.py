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
    return locals()


def cpu_round2_check():
    import torch
    state = cpu_check()
    env, command, data, forces = (state[k] for k in ("env", "command", "data", "forces"))
    env.cfg = SimpleNamespace(lift_level=0)
    data.projected_gravity_b = torch.tensor([[0., 0., -1.]]*3)
    env.action_manager = SimpleNamespace(active_terms=["joint_pos", "joint_vel"], action_term_dim=[12, 4],
        action=torch.zeros(3, 16), prev_action=torch.zeros(3, 16))
    package = ModuleType("turn_stop_test_mdp"); package.__path__ = [str(MDP)]
    manager = ModuleType("isaaclab.managers")
    manager.ManagerTermBase = state["ManagerTermBase"]
    helper = ModuleType("turn_stop_test_mdp.rewards")
    source = (MDP/"rewards.py").read_text(encoding="utf-8")
    node = next(x for x in ast.parse(source).body if isinstance(x, ast.FunctionDef) and x.name == "_get_action_term_slice")
    exec("from __future__ import annotations\n"+ast.get_source_segment(source, node), helper.__dict__)
    injected = {"turn_stop_test_mdp": package, "turn_stop_test_mdp.s10_turn_stop_rewards": state["module"],
                "turn_stop_test_mdp.rewards": helper, "isaaclab.managers": manager}
    previous = {k: sys.modules.get(k) for k in injected};sys.modules.update(injected)
    try:
        spec = importlib.util.spec_from_file_location("turn_stop_test_mdp.dense", MDP/"s10_turn_stop_round2_rewards.py")
        module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        modes = torch.tensor([[0.,0.,0.],[1.,0.,0.],[-1.,0.,0.],[0.,.25,0.],[0.,0.,.5],
            [.75,.25,0.],[.75,0.,.5],[0.,.25,.5],[.75,.25,.5],[-.75,-.25,0.],[-.75,0.,-.5],
            [0.,-.25,-.5],[-.75,-.25,-.5],[1.5,.25,-.5]])
        strength = module.component_strength(modes)
        assert strength[:3].sum() == 0 and (strength[3:] == 1).all()
        assert module.component_strength(torch.tensor([[0., .03, .05]])).item() == 0
        assert 0 < module.component_strength(torch.tensor([[0., .09, 0.]])).item() < 1
        posture = dict(asset_cfg=state['robot'], command_name='base_velocity', allowed_deviation=[.15,.30,.45]*4)
        data.joint_pos[:, :12] = torch.tensor(posture['allowed_deviation'])+.2
        for mode in modes[1:]:
            command[:] = mode
            torch.testing.assert_close(module.posture_envelope(env, **posture), torch.full((3,), .04))
        command.zero_()
        torch.testing.assert_close(module.posture_envelope(env, **posture), torch.full((3,), .01))
        for order in (1, 2):
            sm = module.LegActionChange(SimpleNamespace(params={'action_term_name':'joint_pos'}), env)
            args = dict(command_name='base_velocity',action_term_name='joint_pos',order=order)
            command[:] = torch.tensor([[1.,0.,0.],[.75,.25,0.],[-.75,0.,-.5]])
            for step, value in enumerate([0.,1.,3.]):
                env.action_manager.prev_action.copy_(env.action_manager.action)
                env.action_manager.action[:, :12] = value
                cost = sm(env, **args)
                if step < order: assert cost.sum() == 0
            assert cost[0] > 0
            torch.testing.assert_close(cost[1:], cost[0].expand(2)*.25)
            sm.reset()
            for _ in range(3):
                env.action_manager.prev_action.copy_(env.action_manager.action)
                env.action_manager.action[:, 12:] += 10.
                cost = sm(env, **args)
            assert cost.sum() == 0  # Wheel actions are excluded; zero leg values are legitimate history.
            sm.reset(torch.tensor([0]));assert sm(env, **args)[0] == 0

        lift_args = dict(command_name='base_velocity',asset_cfg=state['robot'],sensor_cfg=state['sensor'])
        command[:] = torch.tensor([.75,.25,.5]);data.root_lin_vel_b.zero_();data.root_ang_vel_b.zero_()
        data.body_pos_w[:,:,2] = .081;forces.zero_();forces[:,:,:,2] = 50.
        forces[1:,:,:2,2] = 25.;data.body_pos_w[2,:2,2] += .002
        lift = module.DenseDiagonalLift(SimpleNamespace(params={}), env)
        result = lift(env, **lift_args)
        assert result[2] > result[1] > result[0] > 0  # Unload and sub-centimeter lift improve separately.
        assert env.s10_turn_stop_metrics['lift_height_rate'][2] > 0
        for mode in modes:
            command[:] = mode;lift.reset();result = lift(env, **lift_args)
            if mode[1:].abs().sum() == 0: assert result.sum() == 0
            else: assert result[2] > 0
        command[:] = torch.tensor([.75,.25,.5])
        data.root_lin_vel_b[:,:2] = command[:,:2];data.root_ang_vel_b[:,2] = command[:,2]
        def phase(swing):
            forces.zero_();forces[:,:,:,2] = 50.;forces[:,:,swing,2] = 0
            data.body_pos_w[:,:,2] = .081;data.body_pos_w[:,swing,2] = .107
        phase([0,1]);lift.reset()
        for _ in range(4):lift(env, **lift_args)
        assert not env.s10_turn_stop_metrics['diagonal_exchanges'].any()
        phase([2,3])
        for _ in range(4):lift(env, **lift_args)
        assert env.s10_turn_stop_metrics['diagonal_exchanges'].all()
        assert (env.s10_turn_stop_metrics['lift_strict_exchange_rate'] > 0).all()
        for _ in range(40):result = lift(env, **lift_args)
        assert (result <= 0).all()  # Same pair cannot receive perpetual positive process rewards.
        for swing in ([0,3], [0,1,2,3]):
            phase(swing);lift.reset()
            for _ in range(5):result = lift(env, **lift_args)
            assert not env.s10_turn_stop_metrics['diagonal_exchanges'].any()
            assert (result <= 0).all()
    finally:
        for key, value in previous.items():
            if value is None:sys.modules.pop(key,None)
            else:sys.modules[key] = value
    print('TURN_STOP_ROUND2_REWARD_CHECK_PASSED',flush=True)

    # Exercise production command clock/sequence functions with the native scheduling contract.
    source = (MDP.parent/'config/wheeled/deeprobotics_s10/flat_turn_stop_round2_env_cfg.py').read_text(encoding='utf-8')
    selected = [ast.get_source_segment(source, x) for x in ast.parse(source).body
                if isinstance(x, (ast.FunctionDef, ast.ClassDef)) and x.name in ('sample_motion','TurnStopSequenceCommand')]
    class Uniform:
        def __init__(self,cfg,env):
            self.cfg,self._env,self.num_envs,self.device=cfg,env,env.num_envs,env.device
            self.time_left=torch.zeros(self.num_envs);self.vel_command_b=torch.zeros(self.num_envs,3)
            self.is_standing_env=torch.zeros(self.num_envs,dtype=torch.bool);self.is_heading_env=self.is_standing_env.clone()
        def reset(self,ids):self._resample_command(ids);self.time_left[ids]=10.;return {}
        def _resample_command(self,ids):self.is_heading_env[ids]=False
        def _update_command(self):pass
        def compute(self,dt):
            self.time_left-=dt;ids=(self.time_left<=0).nonzero().flatten()
            if len(ids):self._resample_command(ids);self.time_left[ids]=10.
            self._update_command()
    namespace=dict(torch=torch,UniformVelocityCommand=Uniform)
    exec('\n\n'.join(selected),namespace)
    world=SimpleNamespace(num_envs=32,device='cpu',step_dt=.02,episode_length_buf=torch.zeros(32,dtype=torch.long),reset_buf=torch.zeros(32,dtype=torch.bool))
    term=namespace['TurnStopSequenceCommand'](SimpleNamespace(sequence_fraction=1.),world);term.reset()
    counts=torch.zeros(6,dtype=torch.long)
    for step in range(6000):
        if step%3000 == 0:counts.zero_()
        counts[term.sequence_phase[0]]+=1
        phase=int(term.sequence_phase[0]);cmd=term.vel_command_b
        if phase in (0,3,5):assert (cmd==0).all()
        world.episode_length_buf+=1;world.reset_buf[:]=world.episode_length_buf>=3000
        if world.reset_buf.any():
            assert counts.tolist()==[150,300,300,1600,500,150],counts
            term.reset();world.episode_length_buf.zero_()
        term.compute(.02)
    torch.manual_seed(42);term.cfg.sequence_fraction=0.;term.reset()
    assert (term.sequence_type==-1).all()
    large=SimpleNamespace(num_envs=32768,device='cpu',step_dt=.02,episode_length_buf=torch.zeros(32768,dtype=torch.long),reset_buf=torch.zeros(32768,dtype=torch.bool))
    sample=namespace['TurnStopSequenceCommand'](SimpleNamespace(sequence_fraction=0.),large);sample.reset()
    cmd=sample.vel_command_b;active=cmd!=0;count=active.sum(dim=1)
    groups=torch.where(count==0,0,torch.where(count==1,1+active.long().argmax(dim=1),4))
    ratios=torch.bincount(groups,minlength=5)/len(cmd)
    torch.testing.assert_close(ratios,torch.tensor([.15,.20,.25,.20,.20]),atol=.01,rtol=0)
    assert (cmd.abs()<=torch.tensor([2.,1.,2.])).all()
    for axis in range(3):
        nonzero=cmd[:,axis]!=0
        assert .47<float((cmd[nonzero,axis]>0).float().mean())<.53
    assert ((cmd[:,0].abs()>.5)&(cmd[:,1:].abs().sum(dim=1)>0)).any()
    print('TURN_STOP_ROUND2_COMMAND_CLOCK_CHECK_PASSED',flush=True)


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
    task = "Flat-TurnStop-57D-Deeprobotics-S10-v0"
    agent = DeeproboticsS10FlatTurnStopPPORunnerCfg()
    if args.round2:
        from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.flat_turn_stop_round2_env_cfg import (
            DeeproboticsS10FlatTurnStopRound2EnvCfg, DeeproboticsS10FlatTurnStopRound2PPORunnerCfg)
        cfg, reference = DeeproboticsS10FlatTurnStopRound2EnvCfg(), cfg
        agent = DeeproboticsS10FlatTurnStopRound2PPORunnerCfg()
        task = "Flat-TurnStop-R2-57D-Deeprobotics-S10-v0"
    for name in (("observations", "actions", "events", "terminations", "curriculum") if args.round2 else
                 ("commands", "observations", "actions", "events", "terminations", "curriculum")):
        assert getattr(cfg, name).to_dict() == getattr(reference, name).to_dict(), name
    assert cfg.sim.dt == .0025 and cfg.decimation == 8 and rewards.gait_level == 0.
    assert cfg.scene.contact_forces.history_length == 8
    assert all(a.max_delay == 2 for a in cfg.scene.robot.actuators.values())
    for name in ("hipx_joint_pos_penalty", "hipy_joint_pos_penalty", "knee_joint_pos_penalty"):
        if args.round2:assert getattr(cfg.rewards, name) is None
        else:assert getattr(cfg.rewards, name).params["stop_linear_threshold"] == .03
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    cfg.scene.num_envs = args.num_envs
    cfg.scene.sky_light.spawn.texture_file = None
    cfg.commands.base_velocity.debug_vis = False
    cfg.seed = 42
    dump_yaml(str(output.with_suffix(".env.yaml")), cfg)
    dump_yaml(str(output.with_suffix(".agent.yaml")), agent)
    env = RslRlVecEnvWrapper(gym.make(task, cfg=cfg), clip_actions=100.)
    runner = OnPolicyRunner(env, convert_rsl_rl_cfg_dict(agent.to_dict()), log_dir=None, device=cfg.sim.device)
    runner.load(args.checkpoint)
    runner.current_learning_iteration += 1
    runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]['lr']
    if args.round2:assert runner.current_learning_iteration == 2000
    restored = runner.alg.save()
    restored.update(iter=runner.current_learning_iteration)
    verify_continuation(args.checkpoint, restored, output.with_suffix(".resume.json"))
    policy = runner.get_inference_policy(device=cfg.sim.device)
    obs = env.get_observations()
    assert obs["policy"].shape == (args.num_envs, 57) and obs["critic"].shape == (args.num_envs, 60)
    metrics = {}
    sequence_complete = sequence_censored = 0
    term = env.unwrapped.command_manager.get_term('base_velocity')
    trace_commands, trace_phases, trace_resets = [], [], []
    with torch.inference_mode():
        for _ in range(args.steps):
            if args.round2:
                old_phase, old_kind = term.sequence_phase.clone(), term.sequence_type.clone()
                trace_commands.append(term.command.cpu().numpy().copy())
                trace_phases.append(term.sequence_phase.cpu().numpy().copy())
            obs, reward, done, _ = env.step(policy(obs))
            if args.round2:
                sequence_complete += int(((old_kind>=0)&(old_phase==3)&(term.sequence_phase==4)&~done.bool()).sum())
                sequence_censored += int(((old_kind>=0)&(old_phase==3)&done.bool()).sum())
                trace_resets.append(done.cpu().numpy().copy())
            assert all(torch.isfinite(x).all() for x in (obs["policy"], obs["critic"], reward))
            for name, value in env.unwrapped.s10_turn_stop_metrics.items():
                metrics[name] = metrics.get(name, 0.) + float(value.sum())
    result = dict(status="passed", ppo_updates=0, steps=args.steps, physical_seconds=args.steps*.02,
        num_envs=args.num_envs, restored_completed_updates=runner.current_learning_iteration,
        metrics=metrics, gait_level=rewards.gait_level,
        limitation="Integration/resume smoke, not trained behavior or a complete actuator stability acceptance.")
    if args.round2:
        import numpy as np
        np.savez_compressed(output.with_suffix('.clock.npz'), commands=np.stack(trace_commands),
            phases=np.stack(trace_phases), resets=np.stack(trace_resets), dt=env.unwrapped.step_dt)
        assert sequence_complete > 0, 'No real 30s post-braking sequence completed'
        assert all(metrics.get(k, 0.) > 0 for k in ('lift_gate_samples', 'lift_unload_rate', 'lift_height_rate'))
        result.update(actual_lr=runner.alg.learning_rate,sequence_hold30_complete=sequence_complete,
            sequence_hold_reset_censored=sequence_censored,
            reward_terms=list(env.unwrapped.reward_manager.active_terms),
            loaded_modules={k: v.__file__ for k,v in sys.modules.items() if getattr(v,'__file__',None)
                            and ('flat_turn_stop_round2' in k or 's10_turn_stop_round2_rewards' in k)})
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("TURN_STOP_ISAAC_CHECK_PASSED", json.dumps(result), flush=True)
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--isaac", action="store_true")
    parser.add_argument("--round2", action="store_true")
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
            cpu_round2_check() if args.round2 else cpu_check()
            isaac_check(args)
        finally:
            app.close()
    else:
        cpu_round2_check() if args.round2 else cpu_check()
