"""Local bounded integration check of measured-state rewards with official-actor PPO."""
import argparse
import copy
import json
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--reference_root", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--iterations", type=int, default=4)
parser.add_argument("--eval_seconds", type=float, default=4.)
parser.add_argument("--reference_weight", type=float, default=.5)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if not (4 <= args.num_envs <= 32 and 1 <= args.iterations <= 20 and 0 < args.eval_seconds <= 5):
    parser.error("Smoke scope: 4..32 environments, 1..20 updates, evaluation <=5 s")
if not 0 <= args.reference_weight <= 2:
    parser.error("Reference weight must be finite and in [0,2]")
output = Path(args.output).resolve()
if output.exists() and any(output.iterdir()):
    parser.error("Use a new empty output directory")
output.mkdir(parents=True, exist_ok=True)
app = AppLauncher(args).app

import numpy as np
import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import RewardTermCfg
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from onnx.reference import ReferenceEvaluator
from rsl_rl.runners import OnPolicyRunner
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.flat_env_cfg import (
    DeeproboticsS10Flat57DEnvCfg, DeeproboticsS10Flat57DPPORunnerCfg,
)
from cli_args import convert_rsl_rl_cfg_dict
from onnx_actor_warmstart import warmstart_actor_mlp
from s10_flat_eval import configure_evaluation
from s10_flat_reference import flat_reference_reward, command_group


def write(name, data):
    (output/name).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def set_smoke_commands(raw):
    # Synthetic task commands, not calibrated STEER labels. Match known direction coverage.
    targets = torch.tensor([[1.,0,0],[-1.,0,0],[0,0,1.5],[0,.3,0]],device=raw.device)
    targets = targets[torch.arange(raw.num_envs, device=raw.device) % 4]
    command = raw.command_manager.get_term("base_velocity")
    command.vel_command_b[:] = targets
    command.is_standing_env[:] = False
    command.is_heading_env[:] = False
    return targets


@torch.inference_mode()
def evaluate(env, runner, label):
    raw, robot = env.unwrapped, env.unwrapped.scene["robot"]
    torch.manual_seed(12345)
    np.random.seed(12345)
    print(label.upper()+"_RESET_START", flush=True)
    env.reset()
    print(label.upper()+"_RESET_DONE", flush=True)
    initial = dict(root=robot.data.root_state_w.cpu().numpy().copy(),
                   q=robot.data.joint_pos.cpu().numpy().copy(), dq=robot.data.joint_vel.cpu().numpy().copy())
    if label == "after":
        with np.load(output/"before_initial.npz") as before:
            for key in initial:
                np.testing.assert_allclose(initial[key], before[key], rtol=0, atol=1e-6)
    np.savez_compressed(output/(label+"_initial.npz"), **initial)
    targets = set_smoke_commands(raw)
    policy = runner.get_inference_policy(device=raw.device)
    alive = torch.ones(raw.num_envs, dtype=torch.bool, device=raw.device)
    count = torch.zeros(raw.num_envs, device=raw.device)
    sq_error = torch.zeros_like(targets)
    score_sum = count.clone()
    max_tilt = count.clone()
    first_end = torch.full_like(count, -1.)
    history = []
    for step in range(round(args.eval_seconds/raw.step_dt)):
        set_smoke_commands(raw)
        with torch.inference_mode():
            obs = raw.observation_manager.compute(update_history=False)
            assert obs["policy"].shape == (raw.num_envs, 57)
            torch.testing.assert_close(obs["policy"][:, 6:9], targets)
            action = policy(obs)
            actual = torch.cat((robot.data.root_lin_vel_b[:,:2],robot.data.root_ang_vel_b[:,2:3]), -1)
            score = flat_reference_reward(raw, args.reference_root)
            tilt = torch.rad2deg(torch.acos((-robot.data.projected_gravity_b[:,2]).clamp(-1,1)))
            count += alive
            sq_error += (actual-targets).square()*alive[:,None]
            score_sum += score*alive
            max_tilt = torch.maximum(max_tilt, tilt*alive)
            assert torch.isfinite(action).all() and torch.isfinite(actual).all() and torch.isfinite(score).all()
            history.append(torch.cat((actual, score[:,None], tilt[:,None], alive[:,None]),-1).cpu().numpy())
            _, _, done, _ = env.step(action)
            newly_done = alive & done.bool()
            first_end[newly_done] = (step+1)*raw.step_dt
            alive &= ~done.bool()
    rows = [dict(env=i, command=targets[i].tolist(), observed_samples=int(count[i]),
                 velocity_rmse=(sq_error[i]/count[i].clamp_min(1)).sqrt().tolist(),
                 mean_reference_score=float(score_sum[i]/count[i].clamp_min(1)),
                 max_observed_tilt_deg=float(max_tilt[i]), early_termination_s=float(first_end[i]))
            for i in range(raw.num_envs)]
    result = dict(protocol="4 synthetic commands, nominal resets, first episode only; not full task acceptance",
                  duration_s=args.eval_seconds, early_terminations=int((~alive).sum()), rows=rows)
    write(label+".json", result)
    np.savez_compressed(output/(label+".npz"), trace=np.stack(history),
                        columns=np.array(["vx","vy","wz","reference_score","tilt_deg","alive"]),
                        time_s=np.arange(len(history))*raw.step_dt)
    print(label.upper(), json.dumps(result), flush=True)


def main():
    torch.manual_seed(42)
    cfg = DeeproboticsS10Flat57DEnvCfg()
    configure_evaluation(cfg, 10)
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device or "cpu"
    cfg.seed = 42
    cfg.episode_length_s = 6.
    cfg.scene.sky_light.spawn.texture_file = None
    cfg.rewards.measured_state_reference = RewardTermCfg(func=flat_reference_reward,
        weight=args.reference_weight, params={"root": str(Path(args.reference_root).resolve())})
    raw = ManagerBasedRLEnv(cfg=cfg)
    env = RslRlVecEnvWrapper(raw, clip_actions=100.)
    agent = DeeproboticsS10Flat57DPPORunnerCfg()
    agent.device = raw.device
    agent.seed = 42
    agent.num_steps_per_env = 24
    agent.save_interval = 1
    agent.algorithm.num_mini_batches = 1
    agent.algorithm.num_learning_epochs = 2
    agent.algorithm.learning_rate = 1e-4
    train_cfg = convert_rsl_rl_cfg_dict(agent.to_dict())
    runner = OnPolicyRunner(env, copy.deepcopy(train_cfg), log_dir=str(output/"ppo"), device=raw.device)
    official = "pretrained/s10/policy.onnx"
    warmstart_actor_mlp(official, runner.alg.actor.mlp)
    sample = np.random.default_rng(42).normal(size=(8,57)).astype("f4")
    with torch.no_grad():
        actual = runner.alg.actor.mlp(torch.tensor(sample,device=raw.device)).cpu().numpy()
    error = float(abs(actual-ReferenceEvaluator(official).run(None,{"obs":sample})[0]).max())
    assert error < 1e-4 and len(runner.alg.optimizer.state) == 0
    checkpoint = runner.alg.save()
    checkpoint.update(iter=runner.current_learning_iteration, infos=None)
    torch.save(checkpoint, output/"actor_warmstart.pt")
    evaluate(env, runner, "before")
    bank = raw.flat_reference_bank
    manifest = bank.manifest()
    manifest.update(actor_dim=57, action_dim=raw.action_manager.total_action_dim, actor_source=official,
                    actor_onnx_max_abs_error=error, critic_reinitialized=True, optimizer_reinitialized=True,
                    physics_device=raw.device, physics_dt=cfg.sim.dt, policy_dt=raw.step_dt,
                    reference_reward_weight=args.reference_weight, iterations=args.iterations,
                    state_teleport_during_rollout=False, expert_state_resets=False,
                    full_training_validation=False)
    write("manifest.json", manifest)
    dump_yaml(str(output/"env.yaml"), cfg)
    dump_yaml(str(output/"agent.yaml"), train_cfg)
    initial = [p.detach().clone() for p in runner.alg.actor.parameters()]
    with torch.inference_mode():
        env.reset()
        set_smoke_commands(raw)
        obs = env.get_observations()
    assert obs["policy"].shape == (args.num_envs,57) and raw.action_manager.total_action_dim == 16
    assert not obs["policy"][:,41:57].any()
    robot = raw.scene["robot"].data
    ids = raw.flat_reference_joint_ids
    expected_q = (robot.joint_pos-robot.default_joint_pos)[:, ids].clone()
    expected_q[:,12:] = 0
    torch.testing.assert_close(obs["policy"][:,9:25], expected_q)
    torch.testing.assert_close(obs["policy"][:,25:41], robot.joint_vel[:,ids]*.05)
    torch.testing.assert_close(obs["policy"][:,:3], robot.root_ang_vel_b*.25)
    torch.testing.assert_close(obs["policy"][:,3:6], robot.projected_gravity_b)
    start_score = flat_reference_reward(raw, args.reference_root)
    assert (start_score > 0).all(), "Training batch must exercise every reference group"
    assert set(command_group(obs["policy"][:,6:9]).tolist()) == {1,2,3,4}
    write("training_entry.json", dict(groups=command_group(obs["policy"][:,6:9]).tolist(),
                                     scores=start_score.tolist()))
    runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=False)
    delta = max(float((p-old).abs().max()) for p, old in zip(runner.alg.actor.parameters(), initial))
    assert delta > 0 and all(torch.isfinite(p).all() for p in runner.alg.actor.parameters())
    runner.save(str(output/"smoke_checkpoint.pt"))
    evaluate(env, runner, "after")
    write("result.json", dict(integration_passed=True, actor_parameter_max_change=delta,
        completed_updates=args.iterations, production_policy=False, held_out_rollout_evaluated=False,
        reference_term=raw.reward_manager.get_term_cfg("measured_state_reference").weight))
    print("FLAT_SOFT_REFERENCE_SMOKE_PASSED", flush=True)
    env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import os
        import sys
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)  # This headless runtime can hang in app.close after a Python startup error.
    finally:
        app.close()
