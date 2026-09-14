"""Compare resolved M20/S10 configurations; optionally exercise physical steps without PPO."""
import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=0)
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--output", default="runs/m20_native_check.json")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import numpy as np
from onnx.reference import ReferenceEvaluator
import torch
from isaaclab.utils.io import dump_yaml
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_m20.flat_env_cfg import DeeproboticsM20FlatEnvCfg
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_m20.agents.rsl_rl_ppo_cfg import DeeproboticsM20FlatPPORunnerCfg
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.flat_m20_native_env_cfg import DeeproboticsS10FlatM20NativeEnvCfg, DeeproboticsS10FlatM20NativePPORunnerCfg
from rl_training.tasks.manager_based.locomotion.velocity.mdp import rewards

from onnx_actor_warmstart import warmstart_actor_mlp


def main():
    original, cfg = DeeproboticsM20FlatEnvCfg(), DeeproboticsS10FlatM20NativeEnvCfg()
    agent, baseline_agent = DeeproboticsS10FlatM20NativePPORunnerCfg(), DeeproboticsM20FlatPPORunnerCfg()
    for name in ("sim", "commands", "events", "actions", "rewards", "terminations", "curriculum"):
        assert getattr(cfg, name).to_dict() == getattr(original, name).to_dict(), name
    scene, reference_scene = cfg.scene.to_dict(), original.scene.to_dict()
    scene.pop("robot"); reference_scene.pop("robot")
    assert scene == reference_scene
    for name in ("policy", "critic"):
        group, reference = getattr(cfg.observations, name).to_dict(), getattr(original.observations, name).to_dict()
        for term in ("joint_pos", "joint_vel"):
            for field in ("func", "params"):
                group[term].pop(field); reference[term].pop(field)
        assert group == reference, name
    actual_ppo, original_ppo = agent.to_dict(), baseline_agent.to_dict()
    actual_ppo.pop("experiment_name"); original_ppo.pop("experiment_name")
    assert actual_ppo == original_ppo
    assert cfg.sim.dt == .005 and cfg.decimation == 4 and cfg.scene.num_envs == 4096
    assert rewards.gait_level == 0., "Run in a fresh process; a previous task changed the global reward scalar"
    assert cfg.commands.base_velocity.heading_command
    assert cfg.commands.base_velocity.rel_positive_lin_x_envs == 0
    assert cfg.commands.base_velocity.obstacle_terrain_type_range is None
    assert agent.max_iterations == 5000 and agent.policy.init_noise_std == 1.
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    dump_yaml(str(output.with_suffix(".env.yaml")), cfg)
    dump_yaml(str(output.with_suffix(".agent.yaml")), agent)
    result = dict(config_comparison="passed", ppo_updates=0, physics_steps=0,
                  allowed_differences=["S10 robot asset", "ordered joint position/velocity observations", "experiment name"],
                  gait_level=rewards.gait_level, physics_dt=cfg.sim.dt, decimation=cfg.decimation)
    if args.steps:
        cfg.scene.num_envs = args.num_envs
        cfg.seed = 42
        cfg.scene.sky_light.spawn.texture_file = None  # Headless rendering only; avoid a remote HDR download.
        cfg.commands.base_velocity.debug_vis = False
        dump_yaml(str(output.with_suffix(".physical.env.yaml")), cfg)
        env = gym.make("Flat-M20-Native-57D-Deeprobotics-S10-v0", cfg=cfg).unwrapped
        obs, _ = env.reset()
        assert obs["policy"].shape == (args.num_envs, 57) and obs["critic"].shape == (args.num_envs, 60)
        actor = torch.nn.Sequential(torch.nn.Linear(57,512),torch.nn.ELU(),torch.nn.Linear(512,256),
            torch.nn.ELU(),torch.nn.Linear(256,128),torch.nn.ELU(),torch.nn.Linear(128,16)).to(env.device).eval()
        warmstart_actor_mlp("pretrained/s10/policy.onnx", actor)
        session = ReferenceEvaluator("pretrained/s10/policy.onnx")
        inputs = obs["policy"][:32]
        with torch.inference_mode():
            actual = actor(inputs).cpu().numpy()
        expected = session.run(None, {session.input_names[0]: inputs.cpu().numpy()})[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
        command = env.command_manager.get_term("base_velocity")
        zero_samples = heading_samples = ended = 0
        with torch.inference_mode():
            for _ in range(args.steps):
                assert torch.isfinite(obs["policy"]).all()
                # M20 adds +/- .01 observation noise after zeroing wheel-angle slots.
                assert obs["policy"][:, 21:25].abs().max() <= .010001
                zero_samples += int(command.is_standing_env.sum())
                heading_samples += int(command.is_heading_env.sum())
                action = (actor(obs["policy"]) + torch.randn(args.num_envs,16,device=env.device)).clamp(-100.,100.)
                obs, reward, terminated, truncated, _ = env.step(action)
                assert torch.isfinite(reward).all() and torch.isfinite(obs["critic"]).all()
                ended += int((terminated | truncated).sum())
        assert rewards.gait_level == 0.
        material = env.scene["robot"].root_physx_view.get_material_properties()
        result.update(physics_steps=args.steps, num_envs=args.num_envs, physical_seconds=args.steps*env.step_dt,
            actor_dim=57, critic_dim=60, action_dim=16, onnx_max_error=float(np.max(np.abs(actual-expected))),
            zero_command_samples=zero_samples, heading_command_samples=heading_samples, ended_episodes=ended,
            friction_min=float(material[...,0].min()), friction_max=float(material[...,0].max()),
            policy_noise_enabled=cfg.observations.policy.enable_corruption)
        assert zero_samples > 0 and heading_samples > 0
        assert result["friction_max"] > result["friction_min"]
        env.close()
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("M20_NATIVE_CHECK_PASSED", json.dumps(result), flush=True)


try:
    main()
finally:
    app.close()
