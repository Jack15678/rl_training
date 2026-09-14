"""U2 Isaac replay, bounded PPO segments and deterministic full-entry evaluation."""
import argparse
import json
import os
from pathlib import Path
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["replay", "verify", "train", "eval"], required=True)
parser.add_argument("--reference", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--iterations", type=int, default=200)
parser.add_argument("--checkpoint")
parser.add_argument("--state_bank")
parser.add_argument("--normal_fraction", type=float, default=.2)
parser.add_argument("--rsi_start", type=float, default=4.)
parser.add_argument("--rsi_end", type=float, default=5.5)
parser.add_argument("--perturb", action="store_true")
parser.add_argument("--rsi_eval", action="store_true", help="Separate diagnostic only; never the main full-entry evaluation")
parser.add_argument("--duration", type=float, default=15.)
parser.add_argument("--max_seconds", type=float, default=1800.)
parser.add_argument("--video", action="store_true")
parser.add_argument("--trace_env", type=int, default=0, help="Environment recorded in the diagnostic trace and video")
parser.add_argument("--observe_impact", action="store_true", help="Replay only: log the legacy 600 N threshold without terminating; collisions remain enabled")
parser.add_argument("--substep_trace", action="store_true", help="Replay only: record physical substeps, applied PD and base/terrain contact points")
parser.add_argument("--physics_dt", type=float, default=.0025, choices=[.0025, .001])
parser.add_argument("--contact_rule", choices=["legacy_peak", "impulse"], default="impulse",
    help="impulse: experimental load guard 30 Ns per nonwheel body over 50 ms; not a hardware safety limit")
parser.add_argument("--matched_material", action=argparse.BooleanOptionalAction, default=True,
    help="Use the supplied MuJoCo sliding friction 1 and non-bouncing contacts; disable only for legacy comparison")
parser.add_argument("--progress_reference", action="store_true", help="Align soft-reference reward to validated Isaac progress and use potential shaping")
parser.add_argument("--actor_onnx", default="pretrained/s10/policy.onnx")
parser.add_argument("--learning_rate", type=float, default=3e-4)
parser.add_argument("--std_cap", type=float)
parser.add_argument("--bc_checkpoint", help="Actor-only BC weights; critic/optimizer/count are always fresh")
parser.add_argument("--collect_all", action="store_true", help="Record causal observations/actions for every first episode")
parser.add_argument("--eval_starts", type=float, nargs="+", help="Exact validated RSI starts, repeated by environment index; 0 is normal")
parser.add_argument("--entry_scale", type=float, default=1.)
parser.add_argument("--recovery_prefixes", type=float, nargs="+", help="Replay only: student prefix, then physically validate expert recovery")
parser.add_argument("--retention_dataset")
parser.add_argument("--retention_coef", type=float, default=3.)
parser.add_argument("--stop_control", choices=["wheels_zero", "pose_hold"], help="Diagnostic only: after measured full ascent, continuously execute zero wheel targets, optionally hold actual leg pose")
parser.add_argument("--collect_caches", action="store_true", help="Record causal reset caches alongside actual observations/actions")
parser.add_argument("--eval_bank_indices", type=int, nargs="+", help="Exact real landing-bank rows, evaluation/validation only")
parser.add_argument("--validate_landing", action="store_true", help="Verify observation and one-second issued-action continuation of real BC01 landing candidates")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.checkpoint and args.bc_checkpoint:
    parser.error("Choose resume checkpoint or fresh BC actor, not both")
if args.stop_control and args.mode != "eval":
    parser.error("Truth-triggered stop control is an evaluation diagnostic only")
if args.collect_caches and not args.collect_all:
    parser.error("collect_caches requires collect_all")
if args.eval_bank_indices is not None and (args.mode not in ("eval", "verify") or not args.state_bank):
    parser.error("Bank row evaluation needs a state bank and eval/verify mode")
if args.validate_landing and (args.mode != "verify" or not args.eval_bank_indices):
    parser.error("Landing verification needs verify mode and explicit candidate rows")
if args.eval_starts and (args.mode != "eval" or not args.state_bank):
    parser.error("Exact starts require eval and a validated state bank")
if args.recovery_prefixes and (args.mode != "replay" or not args.bc_checkpoint or not args.collect_all):
    parser.error("Recovery collection requires replay, BC actor and collect_all")
if not 0 <= args.trace_env < args.num_envs:
    parser.error("trace_env must select an existing environment")
if args.rsi_eval and (args.mode != "eval" or not args.state_bank):
    parser.error("--rsi_eval requires eval mode and a validated state bank")
if (args.observe_impact or args.substep_trace) and args.mode != "replay":
    parser.error("Impact observation and substep tracing are replay-only diagnostics")
if args.progress_reference and not args.state_bank:
    parser.error("Progress reference requires the validated Isaac state bank")
if args.video:
    args.enable_cameras = True
started = time.monotonic()
app = AppLauncher(args).app

import runpy
runpy.run_path("scripts/tools/prepare_s10_usd_paths.py")

import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab.utils.io import dump_yaml
from s10_high_step_env import HighStepEnv, configure, setup, ensure_camera, trace_snapshot
from s10_high_step_reference import hold_counter
from s10_stairs_reference import POLICY_JOINT_NAMES
from onnx_actor_warmstart import warmstart_actor_mlp
from cli_args import convert_rsl_rl_cfg_dict
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.agents.rsl_rl_ppo_cfg import DeeproboticsS10StepPPORunnerCfg

torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = False
out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
import shutil
(out/"source").mkdir(exist_ok=True)
for name in ("s10_high_step.py", "s10_high_step_env.py", "s10_high_step_reference.py"):
    shutil.copyfile(Path(__file__).with_name(name), out/"source"/name)
cfg = configure(args.reference, args.num_envs, args.duration, args.mode != "train", args.state_bank if args.mode != "verify" or args.validate_landing else None)
cfg.validate_landing = args.validate_landing
cfg.eval_bank_indices = args.eval_bank_indices
cfg.normal_fraction = args.normal_fraction if args.mode == "train" else 1.
if args.rsi_eval:
    cfg.normal_fraction = 0.
cfg.rsi_start, cfg.rsi_end = args.rsi_start, args.rsi_end
cfg.entry_perturbation = args.perturb
cfg.entry_scale = args.entry_scale
cfg.eval_starts = args.eval_starts
cfg.observe_impact = args.observe_impact
cfg.contact_rule = args.contact_rule
cfg.progress_reference = args.progress_reference
if args.matched_material:
    cfg.sim.physics_material.static_friction = cfg.sim.physics_material.dynamic_friction = 1.
    cfg.sim.physics_material.restitution = 0.
    cfg.scene.terrain.physics_material.static_friction = cfg.scene.terrain.physics_material.dynamic_friction = 1.
cfg.sim.dt = args.physics_dt
cfg.decimation = round(.02 / args.physics_dt)
cfg.sim.render_interval = cfg.decimation
cfg.scene.contact_forces.update_period = cfg.sim.dt
cfg.scene.contact_forces.history_length = round(.05 / cfg.sim.dt)+cfg.decimation-1 if args.contact_rule == "impulse" else cfg.decimation
if args.substep_trace:
    from isaaclab.sensors import ContactSensorCfg
    cfg.scene.base_terrain_contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/base_link",
        update_period=cfg.sim.dt, filter_prim_paths_expr=["/World/ground/terrain/mesh"],
        track_contact_points=True, max_contact_data_count_per_prim=32)
if args.video:
    from isaaclab.assets import AssetBaseCfg
    import isaaclab.sim as sim_utils
    cfg.scene.record_camera = AssetBaseCfg(prim_path="/World/RecordingRig",
        spawn=sim_utils.PinholeCameraCfg(func=ensure_camera, focal_length=24., horizontal_aperture=30.))
base = HighStepEnv(cfg, render_mode="rgb_array" if args.video else None)
env = RslRlVecEnvWrapper(base, clip_actions=100.)
setup(base)
robot, ref, ids = base.scene["robot"], base.ledge_ref, base.ledge_joints
(out/"reference_manifest.json").write_text(json.dumps(ref.manifest(), indent=2), encoding="utf-8")
(out/"arguments.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
dump_yaml(str(out/"env.yaml"), cfg)
audit = dict(physics_dt=cfg.sim.dt, policy_dt=base.step_dt, actor_dim=174, action_dim=16,
    joint_names=robot.joint_names, policy_joint_names=list(POLICY_JOINT_NAMES),
    policy_joint_ids=ids, loaded_position_limits=robot.data.joint_pos_limits[0, ids].tolist(),
    loaded_velocity_limits=robot.data.joint_vel_limits[0, ids].tolist(),
    actuator_effort_limits=base.ledge_limits[0, ids].tolist(), self_collision=True,
    action_scale=[.125, .25, .25]*4+[5.]*4,
    default_joint_pos=robot.data.default_joint_pos[0, ids].tolist(),
    source_frequency_hz=200, original_action_labels=False, terrain_correction_applied_again=False)
(out/"interface_audit.json").write_text(json.dumps(audit, indent=2))
if args.substep_trace:
    from pxr import Usd, UsdPhysics
    import isaaclab.sim as sim_utils
    stage = sim_utils.get_current_stage()
    physics = []
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        if path.startswith("/World/envs/env_0/Robot") or "terrain" in path:
            attrs = {a.GetName():str(a.Get()) for a in prim.GetAttributes()
                     if any(x in a.GetName().lower() for x in ("physics", "physx", "radius", "height", "size", "xformop"))}
            if attrs:
                physics.append(dict(path=path, type=prim.GetTypeName(), attributes=attrs))
    (out/"physics_audit.json").write_text(json.dumps(dict(prims=physics, body_names=robot.body_names,
        masses=robot.root_physx_view.get_masses()[0].tolist(),
        inertias=robot.root_physx_view.get_inertias()[0].tolist(),
        coms=robot.root_physx_view.get_coms()[0].tolist(),
        actual_materials=robot.root_physx_view.get_material_properties()[0].tolist()), indent=2))
assert base.observation_manager.group_obs_dim["policy"] == (174,)
assert env.num_actions == 16


def make_runner():
    agent = DeeproboticsS10StepPPORunnerCfg()
    agent.seed = 42
    agent.num_steps_per_env = 32
    agent.save_interval = 20
    agent.policy.init_noise_std = args.std_cap if args.std_cap is not None and not args.checkpoint else .4
    agent.algorithm.learning_rate = args.learning_rate
    agent.algorithm.schedule = "fixed"
    agent.algorithm.entropy_coef = .005
    agent.algorithm.num_learning_epochs = 5
    agent.algorithm.num_mini_batches = 4
    train_cfg = convert_rsl_rl_cfg_dict(agent.to_dict())
    train_cfg["obs_groups"] = {"actor": ["policy"], "critic": ["critic"]}
    if args.retention_dataset:
        train_cfg["algorithm"].update(class_name="behavior_retention_ppo:BehaviorRetentionPPO",
            retention_dataset=args.retention_dataset, retention_coef=args.retention_coef, retention_batch_size=512)
    dump_yaml(str(out/"train_cfg.yaml"), train_cfg)
    runner = OnPolicyRunner(env, train_cfg, log_dir=str(out) if args.mode == "train" else None, device=base.device)
    if args.checkpoint:
        runner.load(args.checkpoint)
        runner.current_learning_iteration += 1
        if args.mode == "train":
            runner.alg.learning_rate = args.learning_rate
            for group in runner.alg.optimizer.param_groups:
                group["lr"] = args.learning_rate
            if args.std_cap is not None:
                if args.std_cap <= 0:
                    raise ValueError("Exploration std cap must be positive")
                with torch.no_grad():
                    runner.alg.actor.distribution.log_std_param.clamp_(max=np.log(args.std_cap))
    else:
        warmstart_actor_mlp(args.actor_onnx, runner.alg.actor.mlp)
        assert len(runner.alg.optimizer.state) == 0 and runner.current_learning_iteration == 0
        manifest = dict(actor_source=args.actor_onnx, actor_dim=174, action_dim=16,
            critic_reinitialized=True, optimizer_reinitialized=True, exploration_reinitialized=True,
            iteration=0, init_std=agent.policy.init_noise_std, resume_used=False,
            added_height_columns_zero=bool((runner.alg.actor.mlp[0].weight[:, 57:] == 0).all()))
        (out/"actor_warmstart.json").write_text(json.dumps(manifest, indent=2))
        if args.bc_checkpoint:
            state = torch.load(args.bc_checkpoint, map_location=base.device, weights_only=False)
            runner.alg.actor.mlp.load_state_dict({k.removeprefix("mlp."):v for k,v in state["actor_state_dict"].items() if k.startswith("mlp.")})
            manifest.update(actor_source=args.bc_checkpoint, official_ancestry=args.actor_onnx,
                added_height_columns_zero=bool((runner.alg.actor.mlp[0].weight[:,57:] == 0).all()))
            (out/"actor_warmstart.json").write_text(json.dumps(manifest,indent=2))
            (out/"bc_actor_load.json").write_text(json.dumps(dict(source=args.bc_checkpoint,
                optimizer_states=len(runner.alg.optimizer.state), iteration=runner.current_learning_iteration,
                critic_fresh=True, exploration_fresh=True), indent=2))
            if args.mode == "train" and args.retention_dataset:
                import copy
                teacher = copy.deepcopy(runner.alg.actor.mlp).eval().requires_grad_(False)
                dataset = torch.load(args.retention_dataset,map_location=base.device,weights_only=True)
                climb_mask = dataset.get("climb_mask", torch.ones(len(dataset["observations"]),device=base.device,dtype=torch.bool))
                assert climb_mask.dtype == torch.bool and climb_mask.any()
                with torch.no_grad():
                    error = (teacher(dataset["observations"][climb_mask])-dataset["actions"][climb_mask]).abs().max()
                if error > 2e-5:
                    raise ValueError(f"Climbing retention labels do not match frozen BC01: {float(error)}")
                torch.save(dict(actor_state_dict={"mlp."+k:v.cpu() for k,v in teacher.state_dict().items()},
                    source=args.bc_checkpoint, frozen=True),out/"frozen_bc01_teacher.pt")
                (out/"retention_teacher_check.json").write_text(json.dumps(dict(actual_action_max_error=float(error),
                    teacher_requires_grad=any(p.requires_grad for p in teacher.parameters()),samples=int(climb_mask.sum()),
                    separately_validated_finishing_samples=int((~climb_mask).sum())),indent=2))
        if args.mode == "train":
            checkpoint = runner.alg.save()
            checkpoint.update(iter=0, infos=None)
            torch.save(checkpoint, out/("model_0_bc_actor.pt" if args.bc_checkpoint else "model_0_actor_warmstart.pt"))
    return runner


def rollout(policy=None):
    obs = env.get_observations()
    n, dt, device = base.num_envs, base.step_dt, base.device
    recorded = args.trace_env
    initial_offset = base.ledge_offset.clone()
    initial_bank_pick = base.ledge_bank_pick.clone()
    base.ledge_trace_env = recorded
    base.ledge_capture_terminal_video = args.video
    alive = torch.ones(n, dtype=torch.bool, device=device)
    reached = torch.zeros_like(alive)
    hold = torch.zeros(n, device=device)
    maximum = torch.zeros_like(hold)
    support_run = torch.zeros_like(hold)
    ascent_time = torch.full_like(hold, -1.)
    success_time = torch.full_like(hold, -1.)
    collision = torch.zeros_like(alive)
    saturation = torch.zeros_like(hold)
    samples = torch.zeros_like(hold)
    min_margin = torch.full_like(hold, float("inf"))
    max_drift = torch.zeros_like(hold)
    hold_anchor = torch.zeros(n, 2, device=device)
    window_drift = torch.zeros_like(hold)
    window_margin = torch.full_like(hold, float("inf"))
    best_hold_drift = torch.zeros_like(hold)
    best_hold_margin = torch.full_like(hold, float("inf"))
    first_5s_drift = torch.full_like(hold, float("nan"))
    first_5s_margin = torch.full_like(hold, float("nan"))
    failure = torch.zeros_like(alive)
    tilt_failure = torch.zeros_like(alive)
    impact_failure = torch.zeros_like(alive)
    failure_time = torch.full_like(hold, -1.)
    max_support = torch.zeros_like(hold)
    max_tilt = torch.zeros_like(hold)
    peak_nonwheel_force = torch.zeros_like(hold)
    peak_contact_impulse = torch.zeros_like(hold)
    last_speed, last_angular = torch.zeros_like(hold), torch.zeros_like(hold)
    trace = {k: [] for k in ("root", "q", "dq", "action", "observation", "braking", "elapsed", "support", "speed", "angular", "tilt", "margin", "nonwheel_force", "saturation", "nonwheel_body_forces", "contact_force_history", "body_positions", "terminated", "reference_phase", "reference_clock", "reference_match_score")}
    held_q = None
    takeover_rows = []
    takeover_done = torch.zeros_like(alive)
    takeover_q = torch.zeros(n, 12, device=device)
    batch_trace = []
    recovery_policy = make_runner().get_inference_policy(device=device) if args.recovery_prefixes else None
    prefixes = torch.tensor(np.resize(args.recovery_prefixes or [0.], n), device=device)
    writer = None
    substeps = []
    effort_samples = torch.zeros(n, device=device)
    effort_saturated = torch.zeros(n, device=device)
    peak_torque = torch.zeros_like(robot.data.applied_torque)
    original_update = base.scene.update
    before = {}
    if args.substep_trace:
        original_write = base.scene.write_data_to_sim
        def diagnostic_write():
            before["q_before"] = robot.data.joint_pos[recorded, ids].clone()
            before["dq_before"] = robot.data.joint_vel[recorded, ids].clone()
            original_write()
            before["torque"] = robot.data.applied_torque[recorded, ids].clone()
            before["position_target"] = robot.data.joint_pos_target[recorded, ids].clone()
            before["velocity_target"] = robot.data.joint_vel_target[recorded, ids].clone()
        base.scene.write_data_to_sim = diagnostic_write
    def diagnostic_update(dt):
        original_update(dt)
        torque = robot.data.applied_torque.abs()
        effort_samples.add_(alive)
        effort_saturated.add_((torque/base.ledge_limits >= .98).any(-1) & alive)
        peak_torque.copy_(torch.maximum(peak_torque, torque*alive[:,None]))
        if args.substep_trace and bool(alive[recorded]):
            root = robot.data.root_state_w[recorded].clone()
            root[:3] -= base.scene.env_origins[recorded]
            sensor = base.scene["base_terrain_contact"].data
            row = dict(before, root=root, q=robot.data.joint_pos[recorded, ids],
                dq=robot.data.joint_vel[recorded, ids],
                forces=base.scene["contact_forces"].data.net_forces_w[recorded],
                body_positions=robot.data.body_pos_w[recorded]-base.scene.env_origins[recorded],
                terrain_force=sensor.force_matrix_w[recorded],
                terrain_contact_position=sensor.contact_pos_w[recorded]-base.scene.env_origins[recorded])
            substeps.append({k:v.detach().cpu().numpy().copy() for k,v in row.items()})
    base.scene.update = diagnostic_update
    if args.video:
        import imageio.v2 as imageio
        writer = imageio.get_writer(str(out/"rollout.mp4"), fps=25, codec="libx264", quality=7)
        from pxr import UsdGeom
        import isaaclab.sim as sim_utils
        stage = sim_utils.get_current_stage()
        for index in range(n):
            if index != recorded:
                # Visibility only: other environments keep their physics and collision filters.
                UsdGeom.Imageable.Get(stage, f"/World/envs/env_{index}/Robot").MakeInvisible()
        selected_imageable = UsdGeom.Imageable.Get(stage, f"/World/envs/env_{recorded}/Robot")
        visibility_before = str(selected_imageable.ComputeVisibility())
        selected_imageable.MakeVisible()
        def update_recording_camera():
            position = robot.data.root_pos_w[recorded].cpu().numpy()
            base.sim.set_camera_view(position+np.array([-1.6,-3.2,1.3]), position+np.array([.65,0.,.05]))
        base.ledge_camera_update = update_recording_camera
        update_recording_camera()
        # Isaac's lazy render() reads the annotator before its first rendered frame.
        # Attach the same native annotator first; graphics warm-up must not advance physics.
        import omni.replicator.core as rep
        base._render_product = rep.create.render_product(cfg.viewer.cam_prim_path, cfg.viewer.resolution)
        base._rgb_annotator = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        base._rgb_annotator.attach([base._render_product])
        for _ in range(8):
            base.sim.render()
        preview = base.render()
        (out/"video_audit.json").write_text(json.dumps(dict(selected_env=recorded,
            selected_visibility_before=visibility_before, selected_visibility=str(selected_imageable.ComputeVisibility()),
            root_world=robot.data.root_pos_w[recorded].tolist(), environment_origin=base.scene.env_origins[recorded].tolist(),
            first_rgb_min=int(preview.min()), first_rgb_max=int(preview.max()), first_rgb_mean=float(preview.mean()),
            graphics_warmup_steps=8, graphics_warmup_advances_physics=False), indent=2))
        if preview.max() == 0:
            raise RuntimeError("Black recording preview; physical evaluation must not be presented as a visible video")
    with torch.inference_mode():
        for step in range(round(args.duration/dt)):
            elapsed = step*dt
            policy_observation = obs["policy"][recorded].clone()
            if args.collect_all:
                root_before = robot.data.root_state_w.clone()
                root_before[:, :3] -= base.scene.env_origins
                batch_row = dict(observation=obs["policy"].clone(), root_before=root_before,
                    q_before=robot.data.joint_pos[:, ids].clone(), dq_before=robot.data.joint_vel[:, ids].clone(),
                    valid=alive.clone(), expert=alive & ((elapsed >= prefixes) if recovery_policy else (policy is None)),
                    elapsed=initial_offset+elapsed)
                if args.collect_caches:
                    batch_row.update({"cache_"+name:getattr(base, "ledge_"+name).clone() for name in
                        ("braking", "reached", "hold", "max_hold", "support_run", "anchor", "previous_potential", "previous_tracking")})
                    batch_row["previous_action"] = base.action_manager.prev_action.clone()
                    batch_row["contact_history_before"] = base.scene["contact_forces"].data.net_forces_w_history.clone()
            previous_braking = base.ledge_braking.clone()
            if policy is None:
                target = ref.query(torch.full((n,), elapsed, device=device))
                action = torch.zeros(n, 16, device=device)
                if elapsed <= ref.end-ref.start+ref.delay:
                    # Encode the reference tracker's leg velocity feed-forward in the same position interface:
                    # kp*(q_ref-q)+kd*(dq_ref-dq) == kp*(q_ref+kd/kp*dq_ref-q)-kd*dq.
                    desired_q = target["q"][:, :12] + (2./80.)*target["dq"][:, :12]
                    desired_dq = target["dq"][:, 12:]
                else:
                    if held_q is None:
                        held_q = robot.data.joint_pos[:, ids[:12]].clone()
                    if recovery_policy is not None:
                        takeover = (elapsed >= prefixes) & (elapsed < prefixes+dt-1e-6)
                        held_q[takeover] = robot.data.joint_pos[takeover][:, ids[:12]]
                    desired_q, desired_dq = held_q, torch.zeros(n, 4, device=device)
                action[:, :12] = (desired_q-robot.data.default_joint_pos[:, ids[:12]])/action.new_tensor([.125, .25, .25]*4)
                action[:, 12:] = desired_dq/5.
                if recovery_policy is not None:
                    student_action = recovery_policy(obs)
                    action = torch.where((elapsed < prefixes)[:, None], student_action, action)
            else:
                action = policy(obs)
            if args.stop_control:
                new_takeover = reached & alive & ~takeover_done
                takeover_q[new_takeover] = robot.data.joint_pos[new_takeover][:, ids[:12]]
                for i in torch.where(new_takeover)[0].tolist():
                    root_at_takeover = robot.data.root_state_w[i].clone()
                    root_at_takeover[:3] -= base.scene.env_origins[i]
                    takeover_rows.append(dict(env=i, time_s=elapsed, root=root_at_takeover.tolist(),
                        q=robot.data.joint_pos[i,ids].tolist(), dq=robot.data.joint_vel[i,ids].tolist(),
                        previous_action=base.action_manager.action[i].tolist(), actor_action=action[i].tolist()))
                takeover_done |= new_takeover
                action = action.clone()
                action[takeover_done,12:] = 0.
                if args.stop_control == "pose_hold":
                    held_action = (takeover_q-robot.data.default_joint_pos[:,ids[:12]])/action.new_tensor([.125,.25,.25]*4)
                    action[takeover_done,:12] = held_action[takeover_done]
            base.ledge_terminal_snapshot = None
            base.ledge_terminal_image = None
            obs, reward, done, extras = env.step(action)
            if args.collect_all:
                batch_row.update(action=action.clamp(-100., 100.).clone(), terminated=done.clone(),
                    support=base.ledge_metrics["supported"].clone())
                batch_trace.append({k:v.cpu().numpy().copy() for k,v in batch_row.items()})
            assert not (previous_braking & ~base.ledge_braking & ~done.bool()).any(), "Braking phase reactivated ascent"
            m = base.ledge_metrics  # Pre-reset metrics computed by termination/reward managers.
            if not torch.isfinite(obs["policy"]).all() or not torch.isfinite(reward).all():
                raise FloatingPointError("Nonfinite rollout")
            support_run = hold_counter(support_run, m["full"] & alive, dt)
            newly = (support_run >= .2-1e-6) & ~reached & alive
            ascent_time[newly] = (step+1)*dt
            reached |= newly
            holding = m["good"] & alive & ~done.bool()
            xy = robot.data.root_pos_w[:, :2]-base.scene.env_origins[:, :2]
            begin = holding & (hold == 0)
            hold_anchor[begin] = xy[begin]
            window_drift[begin] = 0
            window_margin[begin] = float("inf")
            window_drift = torch.where(holding, torch.maximum(window_drift, (xy-hold_anchor).norm(dim=-1)), window_drift)
            window_margin = torch.where(holding, torch.minimum(window_margin, m["margin"]), window_margin)
            hold = hold_counter(hold, holding, dt)
            better = hold > maximum
            best_hold_drift[better] = window_drift[better]
            best_hold_margin[better] = window_margin[better]
            maximum = torch.maximum(maximum, hold)
            success = (hold >= 5.-1e-5) & (success_time < 0) & alive
            success_time[success] = (step+1)*dt
            first_5s_drift[success] = window_drift[success]
            first_5s_margin[success] = window_margin[success]
            collision |= (m["nonwheel_force"] > 10.) & alive
            peak_nonwheel_force = torch.maximum(peak_nonwheel_force, torch.where(alive, m["nonwheel_force"], 0.))
            peak_contact_impulse = torch.maximum(peak_contact_impulse, torch.where(alive, m["contact_impulse"], 0.))
            last_speed = torch.where(alive, m["speed"], last_speed)
            last_angular = torch.where(alive, m["angular"], last_angular)
            max_tilt = torch.maximum(max_tilt, torch.where(alive, m["tilt"], 0.))
            max_support = torch.maximum(max_support, m["supported"].sum(-1)*alive)
            saturation += (m["saturation"] >= .98) & alive
            samples += alive
            min_margin = torch.where(reached & alive, torch.minimum(min_margin, m["margin"]), min_margin)
            max_drift = torch.where(reached & alive, torch.maximum(max_drift, m["drift"]), max_drift)
            failed_now = done.bool() & alive & (step < round(args.duration/dt)-2)
            failure |= failed_now
            failure_time[failed_now] = (step+1)*dt
            tilt_failure |= failed_now & (m["tilt"] > np.deg2rad(60))
            impact_failure |= failed_now & m["impact_danger"] & (not args.observe_impact)
            recorded_was_alive = bool(alive[recorded])
            if recorded_was_alive:
                entries = base.ledge_terminal_snapshot if done[recorded] else trace_snapshot(base, recorded)
                assert entries is not None, "Terminal physical state must be captured before reset"
                entries.update(elapsed=torch.tensor((step+1)*dt), observation=policy_observation,
                               terminated=done[recorded].clone())
                for key, value in entries.items():
                    trace[key].append(value.cpu().numpy().copy())
            alive &= ~done.bool()
            if writer and alive[recorded] and step % 2 == 0:
                update_recording_camera()
                writer.append_data(base.render())
            elif writer and recorded_was_alive and base.ledge_terminal_image is not None:
                writer.append_data(base.ledge_terminal_image)
            if not alive.any():
                break
    assert torch.equal(effort_samples, samples*cfg.decimation), "Torque samples must cover every physical substep exactly once"
    if writer:
        writer.close()
    np.savez_compressed(out/"trace.npz", **{k:np.asarray(v) for k,v in trace.items()})
    if substeps:
        np.savez_compressed(out/"substeps.npz", **{k:np.asarray([row[k] for row in substeps]) for k in substeps[0]})
    rows = []
    for i in range(n):
        hold_success = bool(reached[i]) and bool(success_time[i] >= 0) and not bool(failure[i])
        success = hold_success
        rows.append(dict(env=i, entry_case=i%9 if args.perturb else 0, entry_scale=args.entry_scale,
            student_prefix_s=float(prefixes[i]) if args.recovery_prefixes else 0., full_ascent=bool(reached[i]), success_5s=success,
            initial_reference_elapsed_s=float(initial_offset[i]),
            initial_bank_row=int(initial_bank_pick[i]) if initial_bank_pick[i] >= 0 else None,
            source_entry_case=int(base.ledge_bank["entry_case"][initial_bank_pick[i]]) if initial_bank_pick[i] >= 0 and "entry_case" in base.ledge_bank else None,
            hold_5s_ignoring_collision=hold_success,
            collision_free_success_5s=hold_success and not bool(collision[i]),
            ascent_time_s=float(ascent_time[i]) if reached[i] else None,
            success_time_s=float(success_time[i]) if success_time[i] >= 0 else None,
            max_continuous_hold_s=float(maximum[i]), drift_after_ascent_m=float(max_drift[i]) if reached[i] else None,
            min_wheel_center_margin_after_ascent_m=float(min_margin[i]) if reached[i] else None,
            drift_during_best_hold_m=float(best_hold_drift[i]) if maximum[i] > 0 else None,
            min_wheel_center_margin_during_best_hold_m=float(best_hold_margin[i]) if maximum[i] > 0 else None,
            drift_during_first_5s_hold_m=float(first_5s_drift[i]) if success_time[i] >= 0 else None,
            min_wheel_center_margin_during_first_5s_hold_m=float(first_5s_margin[i]) if success_time[i] >= 0 else None,
            nonwheel_collision=bool(collision[i]), torque_saturation_fraction=float(saturation[i]/samples[i].clamp_min(1)),
            substep_torque_saturation_fraction=float(effort_saturated[i]/effort_samples[i].clamp_min(1)),
            peak_applied_torque_by_policy_joint_nm=peak_torque[i,ids].tolist(),
            torque_substep_samples=int(effort_samples[i]),
            peak_nonwheel_force_n=float(peak_nonwheel_force[i]),
            peak_nonwheel_scalar_impulse_ns=float(peak_contact_impulse[i]),
            legacy_600n_exceeded=bool(peak_nonwheel_force[i] > 600.),
            episode_duration_s=float(samples[i]*dt), final_horizontal_speed_m_s=float(last_speed[i]),
            final_angular_speed_rad_s=float(last_angular[i]),
            max_tilt_deg=float(max_tilt[i]*180/np.pi), max_supported_wheels=int(max_support[i]),
            failed=bool(failure[i]), tilt_failure=bool(tilt_failure[i]), impact_failure=bool(impact_failure[i]),
            failure_time_s=float(failure_time[i]) if failure_time[i] >= 0 else None,
            failure_stage="none" if success else "collision" if hold_success else
                "deceleration_or_hold" if reached[i] else "rear_follow" if max_support[i] >= 2 else "approach_or_front_lift"))
    result = dict(schema_version=2, mode=args.mode, checkpoint=args.checkpoint, bc_checkpoint=args.bc_checkpoint,
        recovery_diagnostic=bool(args.recovery_prefixes), trace_env=recorded, deterministic_actor=policy is not None,
        stop_control_diagnostic=args.stop_control, takeovers=takeover_rows,
        expert_actions_in_main_evaluation=False if policy is not None and not args.stop_control else "diagnostic controller",
        normal_entry_only=not (args.rsi_eval or args.eval_starts or args.eval_bank_indices), diagnostic_rsi=bool(args.rsi_eval or args.eval_starts or args.eval_bank_indices), ideal_scan_baseline=True, episodes=rows,
        full_ascent_rate=sum(r["full_ascent"] for r in rows)/n,
        success_5s_rate=sum(r["success_5s"] for r in rows)/n,
        collision_free_success_5s_rate=sum(r["collision_free_success_5s"] for r in rows)/n,
        hold_5s_rate_ignoring_collision=sum(r["hold_5s_ignoring_collision"] for r in rows)/n,
        nonwheel_body_names=[base.scene["contact_forces"].body_names[i] for i in base.ledge_nonwheels],
        contact_body_names=base.scene["contact_forces"].body_names, body_names=robot.body_names,
        physics_dt=base.physics_dt, contact_history_order="newest_first",
        torque_policy_joint_names=list(POLICY_JOINT_NAMES),
        torque_sampling="torque_saturation_fraction: control-step snapshots; substep_torque_saturation_fraction: every physical substep",
        trace_includes_terminal_state=True, impact_observation_only=args.observe_impact,
        video_selected_robot_only=args.video, video_camera_tracks_recorded_root=args.video,
        acceptance_eligible=not args.observe_impact and not args.stop_control,
        contact_rule=args.contact_rule, contact_load_window_s=.05 if args.contact_rule == "impulse" else base.step_dt,
        success_definition="full ascent and continuous 5s hold with no tilt/load termination; nonwheel contact >10N is reported separately",
        elapsed_wall_s=time.monotonic()-started)
    (out/"fixed.json").write_text(json.dumps(result, indent=2))
    if batch_trace:
        np.savez_compressed(out/"trajectories.npz", **{k:np.stack([row[k] for row in batch_trace]) for k in batch_trace[0]},
            success=np.array([r["success_5s"] for r in rows]), entry_case=np.array([r["entry_case"] for r in rows]),
            entry_scale=np.array(args.entry_scale), student_prefix_s=prefixes.cpu().numpy())
    print("RESULT", json.dumps({k:v for k,v in result.items() if k not in ("episodes", "takeovers")}), flush=True)


def verify_states():
    """Restore complete Isaac states, replay only logged issued actions, then admit valid continuations."""
    with np.load(args.state_bank, allow_pickle=False) as source:
        trace = {k:source[k].copy() for k in source.files}
    if args.validate_landing:
        picks = np.resize(args.eval_bank_indices, base.num_envs)
        observation = env.get_observations()["policy"]
        expected_obs = torch.tensor(trace["observation"][picks], device=base.device)
        observation_error = (observation-expected_obs).abs().amax(-1)
        history_error = (observation[:,41:57]-expected_obs[:,41:57]).abs().amax(-1)
        braking_equal = base.ledge_braking == torch.tensor(trace["cache_braking"][picks],device=base.device)
        initial_root = robot.data.root_state_w.clone(); initial_root[:,:3] -= base.scene.env_origins
        root_error = (initial_root-torch.tensor(trace["root"][picks],device=base.device)).abs().amax(-1)
        position_error, velocity_error = torch.zeros_like(root_error), torch.zeros_like(root_error)
        bad = torch.zeros(base.num_envs,dtype=torch.bool,device=base.device)
        with torch.inference_mode():
            for step in range(50):
                obs, reward, done, extras = env.step(torch.tensor(trace["continuation_action"][picks,step],device=base.device))
                actual = robot.data.root_state_w.clone(); actual[:,:3] -= base.scene.env_origins
                expected = torch.tensor(trace["continuation_root"][picks,step],device=base.device)
                position_error = torch.maximum(position_error,(actual[:,:3]-expected[:,:3]).norm(dim=-1))
                velocity_error = torch.maximum(velocity_error,(actual[:,7:10]-expected[:,7:10]).norm(dim=-1))
                bad |= done.bool() | base.ledge_metrics["impact_danger"]
        passed = (~bad & (position_error < .05) & (velocity_error < .3) & (observation_error < 1e-3) & braking_equal & (root_error < 1e-4)).cpu().numpy()
        accepted = np.array([p for p in np.unique(picks) if passed[picks == p].all()],dtype=int)
        report = dict(source=args.state_bank, accepted=len(accepted), candidates=len(trace["root"]),
            accepted_indices=accepted.tolist(), continuation_seconds=1., actual_velocity_preserved=True,
            rows=[dict(candidate=int(p),passed=bool(ok),observation_max_error=float(oe),history_max_error=float(he),
                initial_root_max_error=float(re),braking_cache_equal=bool(be),max_position_error_m=float(pe),max_velocity_error_m_s=float(ve))
                for p,ok,oe,he,re,be,pe,ve in zip(picks,passed,observation_error,history_error,root_error,braking_equal,position_error,velocity_error)])
        (out/"state_validation.json").write_text(json.dumps(report,indent=2))
        if len(accepted):
            np.savez_compressed(out/"state_bank.npz",validated=np.array(True),
                **{k:v[accepted] for k,v in trace.items() if k != "validated"})
        print("LANDING_VALIDATION",json.dumps(report),flush=True)
        return
    candidates = np.where((trace["elapsed"] >= .5) & (trace["elapsed"] <= 5.5) &
        (trace["tilt"] < np.deg2rad(50)) & ~trace["terminated"].astype(bool))[0][::10]
    candidates = candidates[candidates+50 < len(trace["elapsed"])]
    if len(candidates) == 0:
        raise ValueError("No nonterminal Isaac candidate states")
    picks = np.resize(candidates, base.num_envs)
    env_ids = torch.arange(base.num_envs, device=base.device)
    root = torch.tensor(trace["root"][picks], device=base.device)
    root[:, :3] += base.scene.env_origins
    q, dq = robot.data.default_joint_pos.clone(), robot.data.default_joint_vel.clone()
    q[:, ids] = torch.tensor(trace["q"][picks], device=base.device)
    dq[:, ids] = torch.tensor(trace["dq"][picks], device=base.device)
    robot.write_root_pose_to_sim(root[:, :7], env_ids=env_ids)
    robot.write_root_velocity_to_sim(root[:, 7:], env_ids=env_ids)
    robot.write_joint_state_to_sim(q, dq, env_ids=env_ids)
    for actuator in robot.actuators.values():
        actuator.reset(env_ids)
    history = torch.tensor(trace["action"][picks], device=base.device)
    base.action_manager.action[:] = history
    base.action_manager.prev_action[:] = history
    base.ledge_offset[:] = torch.tensor(trace["elapsed"][picks], device=base.device)
    base.episode_length_buf.zero_()
    bad = torch.zeros(base.num_envs, dtype=torch.bool, device=base.device)
    max_nonwheel_force = torch.zeros(base.num_envs, device=base.device)
    position_error, velocity_error = torch.zeros(base.num_envs, device=base.device), torch.zeros(base.num_envs, device=base.device)
    with torch.inference_mode():
        for step in range(1, 51):
            action = torch.tensor(trace["action"][picks+step], device=base.device)
            obs, reward, done, extras = env.step(action)
            actual = robot.data.root_state_w.clone()
            actual[:, :3] -= base.scene.env_origins
            expected = torch.tensor(trace["root"][picks+step], device=base.device)
            position_error = torch.maximum(position_error, (actual[:, :3]-expected[:, :3]).norm(dim=-1))
            velocity_error = torch.maximum(velocity_error, (actual[:, 7:10]-expected[:, 7:10]).norm(dim=-1))
            max_nonwheel_force = torch.maximum(max_nonwheel_force, base.ledge_metrics["nonwheel_force"])
            bad |= done.bool() | base.ledge_metrics["impact_danger"]
    # PhysX contact warm-start caches are not serialized. Admit physically close, safe continuations.
    passed = (~bad & (position_error < .05) & (velocity_error < .3)).cpu().numpy()
    accepted = np.array([p for p in np.unique(picks) if passed[picks == p].all()], dtype=int)
    report = dict(source=args.state_bank, continuation_seconds=1., candidates=len(candidates),
        accepted=len(accepted), nonwheel_contact_allowed_below_termination=True,
        qualification="physical state-continuation validation only; does not certify collision-free ascent",
        tested_rows=[dict(frame=int(p), elapsed=float(trace["elapsed"][p]),
        passed=bool(ok), max_position_error_m=float(pe), max_velocity_error_m_s=float(ve),
        max_nonwheel_force_n=float(force), nonwheel_contact=bool(force > 10))
        for p,ok,pe,ve,force in zip(picks, passed, position_error, velocity_error, max_nonwheel_force)])
    (out/"state_validation.json").write_text(json.dumps(report, indent=2))
    if len(accepted):
        np.savez_compressed(out/"state_bank.npz", validated=np.array(True),
            support_transition_time_s=np.array([trace["elapsed"][np.where(trace["support"].sum(-1) >= k)[0][0]] for k in range(1, 5)]),
            **{k:trace[k][accepted] for k in ("root", "q", "dq", "action", "elapsed")})
    print("STATE_VALIDATION", json.dumps(report), flush=True)


try:
    if args.mode == "verify":
        verify_states()
    elif args.mode == "replay":
        rollout()
    elif args.mode == "eval":
        runner = make_runner()
        rollout(runner.get_inference_policy(device=base.device))
    else:
        runner = make_runner()
        original_update = runner.alg.update
        update_rows = []
        monitor_climb_mask = None
        if args.retention_dataset:
            monitor_climb_mask = torch.load(args.retention_dataset,map_location=base.device,weights_only=True).get("climb_mask")
        def logged_update():
            losses = original_update()
            row = dict(iteration=runner.current_learning_iteration, **{k:float(v) for k,v in losses.items()})
            if args.retention_dataset:
                with torch.no_grad():
                    delta = runner.alg.actor.mlp(runner.alg.retention_observations)-runner.alg.retention_actions
                    if monitor_climb_mask is not None:
                        tail = delta[~monitor_climb_mask]
                        row["finish_leg_target_rmse_rad"] = float((tail[:,:12]*tail.new_tensor([.125,.25,.25]*4)).square().mean().sqrt())
                        row["finish_wheel_target_rmse_rad_s"] = float(tail[:,12:].square().mean().sqrt()*5.)
                        delta = delta[monitor_climb_mask]
                    row["climb_leg_target_rmse_rad"] = float((delta[:,:12]*delta.new_tensor([.125,.25,.25]*4)).square().mean().sqrt())
                    row["climb_wheel_target_rmse_rad_s"] = float(delta[:,12:].square().mean().sqrt()*5.)
            if not all(np.isfinite(v) for v in row.values()):
                raise FloatingPointError("Nonfinite PPO/retention metrics")
            update_rows.append(row)
            (out/"update_metrics.json").write_text(json.dumps(update_rows,indent=2))
            return losses
        runner.alg.update = logged_update
        original_save = runner.save
        class BudgetStop(Exception):
            pass
        def bounded_save(path, infos=None):
            original_save(path, infos)
            finite = all(torch.isfinite(p).all() for p in runner.alg.actor.parameters())
            if not finite:
                raise FloatingPointError("Nonfinite actor checkpoint")
            status = dict(iteration=runner.current_learning_iteration, wall_seconds=time.monotonic()-started,
                          checkpoint=str(path), finite=bool(finite), normal_fraction=cfg.normal_fraction)
            (out/"status.json").write_text(json.dumps(status, indent=2))
            if status["wall_seconds"] >= args.max_seconds or (out/"stop_after_checkpoint").exists():
                raise BudgetStop()
        runner.save = bounded_save
        try:
            runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=False)
        except BudgetStop:
            runner.logger.stop_logging_writer()
        (out/"completed.json").write_text(json.dumps(dict(iteration=runner.current_learning_iteration,
            elapsed_wall_s=time.monotonic()-started), indent=2))
except Exception as error:
    import traceback
    traceback.print_exc()
    (out/"error.json").write_text(json.dumps(dict(error=repr(error))))
    raise
finally:
    env.close()
    app.close()
