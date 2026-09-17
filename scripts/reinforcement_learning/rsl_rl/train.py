# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2024-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Script to train RL agent with RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import copy
import hashlib
import json
import sys
import os
from pathlib import Path

from isaaclab.app import AppLauncher

# local imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import cli_args

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument("--stage_start_checkpoint", type=str, default=None,
    help="Original checkpoint for this continuation stage; retain it when recovering a later checkpoint.")
parser.add_argument("--actor_onnx", type=str, default=None, help="Warm-start only the actor from a 57-D ONNX policy.")
parser.add_argument("--round2_actor_checkpoint", type=str, default=None)
parser.add_argument("--round2_initial_reference", type=str, default=None)
parser.add_argument("--flat_reference_root", type=str, default=None, help="Measured-state soft prior for S10 flat PPO.")
parser.add_argument("--flat_reference_weight", type=float, default=0.5)
parser.add_argument("--flat_ablation", choices=("A", "B", "C", "D", "E", "F"), default=None)
parser.add_argument("--flat_motion_seconds", type=float, choices=(10.,30.), default=10.)
parser.add_argument("--retention_dataset", type=str, default=None, help="Fixed official observation-action reference set.")
parser.add_argument("--retention_coef", type=float, default=1.0, help="Behavior-retention loss coefficient.")
parser.add_argument("--retention_batch_size", type=int, default=256)
parser.add_argument("--iteration_chunk", type=int, default=0, help="Pause this many iterations for fixed evaluation.")
parser.add_argument("--pause_dir", type=str, default=None, help="Marker directory used with --iteration_chunk.")
parser.add_argument("--domain_randomization_stage", type=int, choices=(0, 1, 2), default=0, help="S10 domain-randomization stage.")
parser.add_argument(
    "--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes."
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
turn_stop = args_cli.task in ("Flat-TurnStop-57D-Deeprobotics-S10-v0", "Flat-TurnStop-R2-57D-Deeprobotics-S10-v0")
turn_stop_r2 = args_cli.task == "Flat-TurnStop-R2-57D-Deeprobotics-S10-v0"
if args_cli.stage_start_checkpoint and not os.path.isfile(args_cli.stage_start_checkpoint):
    parser.error("--stage_start_checkpoint must be an existing explicit checkpoint")
if turn_stop and (not args_cli.resume or not args_cli.checkpoint or not os.path.isfile(args_cli.checkpoint)):
    parser.error("TurnStop continuation requires --resume and an explicit existing --checkpoint path.")
if turn_stop and (args_cli.flat_reference_root or args_cli.retention_dataset or args_cli.flat_ablation):
    parser.error("TurnStop uses no reference, retention loss or legacy ablation.")
round3 = bool(args_cli.task and args_cli.task.startswith("Flat-M20-R3"))
round2 = bool(args_cli.task and args_cli.task.startswith("Flat-M20-R2")) or round3
if args_cli.round2_actor_checkpoint and (not round2 or args_cli.resume or args_cli.actor_onnx):
    parser.error("Round-2 actor/std initialization requires its task and no resume/ONNX.")
if round2 and (args_cli.flat_reference_root or args_cli.retention_dataset or args_cli.flat_ablation):
    parser.error("Round 2 has no reference, retention or legacy ablation.")
if round2 and not (args_cli.round2_actor_checkpoint or args_cli.resume):
    parser.error("Round 2 needs the specified actor/std source or its own continuation checkpoint.")
if args_cli.actor_onnx and args_cli.resume:
    parser.error("--actor_onnx and --resume are mutually exclusive; warm-start creates a fresh PPO run.")
if args_cli.flat_ablation and (args_cli.task != "Flat-57D-Deeprobotics-S10-v0" or
    (args_cli.flat_ablation == "D") != bool(args_cli.flat_reference_root) or
    (args_cli.flat_ablation == "D" and args_cli.flat_reference_weight != .1)):
    parser.error("Flat ablation requires Flat57D; only D uses reference, with weight 0.1.")
if args_cli.flat_reference_root and (
    args_cli.task != "Flat-57D-Deeprobotics-S10-v0" or not 0 < args_cli.flat_reference_weight <= 2
):
    parser.error("Flat reference requires Flat-57D-Deeprobotics-S10-v0 and finite weight in (0, 2].")
if args_cli.retention_coef < 0 or args_cli.retention_batch_size <= 0:
    parser.error("--retention_coef must be non-negative and --retention_batch_size must be positive.")
if (args_cli.iteration_chunk > 0) != bool(args_cli.pause_dir):
    parser.error("--iteration_chunk and --pause_dir must be supplied together.")

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# suppress noisy omni.usd warnings (e.g. unresolved visual prim references)
import carb
carb.logging.acquire_logging().set_level_threshold_for_source(
    "omni.usd", carb.logging.LogSettingBehavior.OVERRIDE, carb.logging.LEVEL_ERROR
)

"""Check for minimum supported RSL-RL version."""

import importlib.metadata as metadata
import platform
from packaging import version

# check minimum supported rsl-rl version
RSL_RL_VERSION = "5.0.1"
installed_version = metadata.version("rsl-rl-lib")
if version.parse(installed_version) < version.parse(RSL_RL_VERSION):
    if platform.system() == "Windows":
        cmd = [r".\isaaclab.bat", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    else:
        cmd = ["./isaaclab.sh", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    print(
        f"Please install the correct version of RSL-RL.\nExisting version is: '{installed_version}'"
        f" and required version is: '{RSL_RL_VERSION}'.\nTo install the correct version, run:"
        f"\n\n\t{' '.join(cmd)}\n"
    )
    exit(1)

"""Rest everything follows."""

import gymnasium as gym
import torch
from datetime import datetime

from rsl_rl.runners import OnPolicyRunner
from rsl_rl.utils import resolve_callable

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import rl_training.tasks  # noqa: F401
from rl_training.envs.amp_locomotion_env import AmpLocomotionEnv, AmpRslRlVecEnvWrapper

from onnx_actor_warmstart import warmstart_actor_mlp
from training_pause import StopTraining, install_checkpoint_pause

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Train with RSL-RL agent."""
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    if args_cli.actor_onnx and agent_cfg.resume:
        raise ValueError("--actor_onnx and --resume are mutually exclusive; warm-start creates a fresh PPO run.")
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    if hasattr(env_cfg, "domain_randomization_stage"):
        from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.general_env_cfg import (
            configure_s10_domain_randomization,
        )
        configure_s10_domain_randomization(env_cfg, args_cli.domain_randomization_stage)
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    runner_class_name = getattr(agent_cfg, "class_name", "OnPolicyRunner")
    is_custom_runner = runner_class_name not in ("OnPolicyRunner", "DistillationRunner")
    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # multi-gpu training configuration
    if args_cli.distributed:
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = f"cuda:{app_launcher.local_rank}"

        # set seed to have diversity in different threads
        seed = agent_cfg.seed + app_launcher.local_rank
        env_cfg.seed = seed
        agent_cfg.seed = seed

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # The Ray Tune workflow extracts experiment name using the logging line below, hence, do not change it (see PR #2346, comment-2819298849)
    print(f"Exact experiment name requested from command line: {log_dir}")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)

    if args_cli.flat_ablation:
        from s10_flat_ablation import configure_ablation
        if args_cli.flat_ablation in ("E", "F"):
            from s10_flat_ef import configure_ef
            configure_ef(env_cfg, args_cli.flat_ablation, args_cli.flat_motion_seconds)
        else:
            configure_ablation(env_cfg, args_cli.flat_ablation)
    if args_cli.flat_reference_root:
        from isaaclab.managers import RewardTermCfg
        from s10_flat_reference import flat_reference_reward

        reference_root = str(Path(args_cli.flat_reference_root).expanduser().resolve())
        env_cfg.rewards.measured_state_reference = RewardTermCfg(
            func=flat_reference_reward, weight=args_cli.flat_reference_weight, params={"root": reference_root}
        )

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    if args_cli.flat_reference_root:
        flat_reference_reward(env.unwrapped, reference_root)  # Validate sources before PPO starts.
        reference_manifest = env.unwrapped.flat_reference_bank.manifest()
        reference_manifest.update(reward_weight=args_cli.flat_reference_weight, expert_state_resets=False)
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        Path(log_dir, "flat_reference.json").write_text(
            json.dumps(reference_manifest, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # save resume path before creating a new log_dir
    _algo_class_name = getattr(getattr(agent_cfg, "algorithm", None), "class_name", None)
    if agent_cfg.resume or _algo_class_name == "Distillation":
        resume_path = (os.path.abspath(args_cli.checkpoint) if turn_stop else
                       get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint))

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    if isinstance(env.unwrapped, AmpLocomotionEnv):
        env = AmpRslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    else:
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # convert config to dict and create runner
    train_cfg = cli_args.convert_rsl_rl_cfg_dict(agent_cfg.to_dict())
    retention_dataset = None
    if args_cli.retention_dataset:
        retention_dataset = os.path.abspath(os.path.expanduser(args_cli.retention_dataset))
        if not os.path.isfile(retention_dataset):
            raise FileNotFoundError(f"Retention dataset does not exist: {retention_dataset}")
        train_cfg["algorithm"].update(
            class_name="behavior_retention_ppo:BehaviorRetentionPPO",
            retention_dataset=retention_dataset,
            retention_coef=args_cli.retention_coef,
            retention_batch_size=args_cli.retention_batch_size,
        )
    final_train_cfg = copy.deepcopy(train_cfg)
    runner_class = resolve_callable(runner_class_name) if is_custom_runner else OnPolicyRunner
    if round2:
        torch.manual_seed(42)  # Identical fresh critic regardless of environment RNG consumption.
    runner = runner_class(env, train_cfg, log_dir=log_dir, device=agent_cfg.device)
    
    # write git state to logs
    runner.add_git_repo_to_log(__file__)
    # load the checkpoint
    if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        runner.load(resume_path)
        continuation_stage_start = None
        if turn_stop:
            original = torch.load(args_cli.stage_start_checkpoint or resume_path, map_location="cpu", weights_only=True)
            continuation_stage_start = int(original["iter"])+1
            if turn_stop_r2:
                source = torch.load(resume_path, map_location="cpu", weights_only=True)
                state = (source.get("infos") or {}).get("s10_turn_stop_round2", {})
                if state.get("stage_start_updates") != continuation_stage_start:
                    state = {}
                env.unwrapped.s10_training_state = state
                env.unwrapped.s10_lift_level = int(state.get("lift_level", env_cfg.lift_level))
        if args_cli.flat_ablation or round2 or turn_stop:
            # Saved iter is the completed update's index; continue at the next index.
            runner.current_learning_iteration += 1
            resumed = runner.alg.save()
            resumed.update(iter=runner.current_learning_iteration, infos=None)
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            torch.save(resumed, Path(log_dir, "resume_start.pt"))
            if args_cli.flat_ablation in ("E", "F") or turn_stop:
                from s10_flat_ef import verify_continuation
                verify_continuation(resume_path,resumed,Path(log_dir,"restoration_check.json"))
            Path(log_dir, "resume_source.json").write_text(json.dumps({
                "checkpoint": str(resume_path), "next_iteration": runner.current_learning_iteration,
                "requested_additional_updates": agent_cfg.max_iterations,
            }, indent=2), encoding="utf-8")
        if agent_cfg.resume and hasattr(runner.alg, "learning_rate"):
            runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]["lr"]
            print(f"[INFO]: Restored learning rate from optimizer: {runner.alg.learning_rate:.12g}")
    elif args_cli.round2_actor_checkpoint:
        from s10_flat_m20_round2 import initialize
        initialize(runner, args_cli.round2_actor_checkpoint, log_dir, args_cli.round2_initial_reference)
    elif args_cli.actor_onnx:
        actor_onnx_path = os.path.abspath(os.path.expanduser(args_cli.actor_onnx))
        if not os.path.isfile(actor_onnx_path):
            raise FileNotFoundError(f"Actor ONNX file does not exist: {actor_onnx_path}")
        warmstart_actor_mlp(actor_onnx_path, runner.alg.actor.mlp)
        warmstart_path = os.path.join(log_dir, "model_0_actor_warmstart.pt")
        if getattr(runner, "gpu_global_rank", 0) == 0:
            os.makedirs(log_dir, exist_ok=True)
            checkpoint = runner.alg.save()
            checkpoint["iter"] = runner.current_learning_iteration
            checkpoint["infos"] = None
            torch.save(checkpoint, warmstart_path)
            print(f"[INFO] Saved fresh actor warm-start checkpoint: {warmstart_path}")
            linear_layers = [module for module in runner.alg.actor.mlp.modules() if isinstance(module, torch.nn.Linear)]
            with open(actor_onnx_path, "rb") as actor_file:
                actor_sha256 = hashlib.sha256(actor_file.read()).hexdigest()
            manifest = {
                "mode": "actor-only",
                "actor_source": actor_onnx_path,
                "actor_source_sha256": actor_sha256,
                "actor_observation_dim": linear_layers[0].in_features,
                "actor_action_dim": linear_layers[-1].out_features,
                "critic_reinitialized": True,
                "critic_parameter_count": sum(parameter.numel() for parameter in runner.alg.critic.parameters()),
                "optimizer_reinitialized": len(runner.alg.optimizer.state) == 0,
                "ppo_iteration": runner.current_learning_iteration,
                "resume_used": False,
            }
            with open(os.path.join(log_dir, "actor_warmstart.json"), "w", encoding="utf-8") as manifest_file:
                json.dump(manifest, manifest_file, indent=2)
            print(f"[INFO] Actor-only warm-start manifest: {json.dumps(manifest, sort_keys=True)}")

    if retention_dataset and getattr(runner, "gpu_global_rank", 0) == 0:
        os.makedirs(log_dir, exist_ok=True)
        with open(retention_dataset, "rb") as dataset_file:
            dataset_sha256 = hashlib.sha256(dataset_file.read()).hexdigest()
        retention_manifest = {
            "dataset": retention_dataset,
            "dataset_sha256": dataset_sha256,
            "samples": int(runner.alg.retention_observations.shape[0]),
            "observation_dim": int(runner.alg.retention_observations.shape[1]),
            "action_dim": int(runner.alg.retention_actions.shape[1]),
            "coefficient": runner.alg.retention_coef,
            "batch_size": runner.alg.retention_batch_size,
            "loss": "0.5 * mean(square(leg[0:12])) + 0.5 * mean(square(wheel[12:16]))",
            "gradient": "raw PPO actor gradient + scaled retention gradient, then one actor max-norm clip",
            "metadata": runner.alg.retention_metadata,
        }
        Path(log_dir, "behavior_retention.json").write_text(
            json.dumps(retention_manifest, indent=2), encoding="utf-8"
        )
        print(f"[INFO] Behavior-retention manifest: {json.dumps(retention_manifest, sort_keys=True)}")

    # dump the configuration into log-directory
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    dump_yaml(os.path.join(log_dir, "params", "train_cfg.yaml"), final_train_cfg)
    
    # run training
    if args_cli.flat_ablation in ("E", "F"):
        from s10_flat_ef import install_telemetry
        install_telemetry(runner, env.unwrapped, log_dir)
    elif args_cli.task in ("Flat-M20-57D-Deeprobotics-S10-v0", "Flat-M20-Native-57D-Deeprobotics-S10-v0") or round2 or turn_stop:
        from s10_flat_m20_telemetry import install_telemetry
        install_telemetry(runner, env.unwrapped, log_dir, checkpoint_interval=100 if turn_stop else 0,
                          stage_start_updates=continuation_stage_start if turn_stop else None)
    if round2:
        from s10_flat_m20_round2 import install
        install(runner, env.unwrapped, log_dir, save_every=50 if round3 else 100)
    if round3:
        from s10_flat_m20_round3 import install as install_kl_guard, BranchStop
        install_kl_guard(runner, env.unwrapped, log_dir)
    random_episode_start = args_cli.flat_ablation not in ("E", "F") and not round2 and not turn_stop_r2
    if round3:
        try:
            runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=False)
        except BranchStop:
            runner.logger.stop_logging_writer()
    elif args_cli.iteration_chunk <= 0:
        runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=random_episode_start)
    else:
        install_checkpoint_pause(
            runner,
            total_iterations=agent_cfg.max_iterations,
            chunk=args_cli.iteration_chunk,
            pause_dir=args_cli.pause_dir,
            log_dir=log_dir,
        )
        try:
            runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=random_episode_start)
        except StopTraining:
            runner.logger.stop_logging_writer()

    if args_cli.flat_ablation:
        command = env.unwrapped.command_manager.get_term("base_velocity")
        coverage = command.coverage() if args_cli.flat_ablation in ("E", "F") else {
            "targets": command.targets.tolist(), "sample_counts_zero_then_targets": command.sample_counts.tolist(),
            "stop_from_counts_zero_then_targets": command.stop_from_counts.tolist(),
            "stop_probability_phase1": command.stop_probability, "slot_seconds": 7,
        }
        Path(log_dir, "command_coverage.json").write_text(json.dumps(coverage, indent=2), encoding="utf-8")
    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
