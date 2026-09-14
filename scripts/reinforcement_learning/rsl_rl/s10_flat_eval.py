"""Fixed command protocol shared by ONNX B0 and PPO B1, without auto-reset scoring."""

import csv
import hashlib
import json
import math
from pathlib import Path

import torch


RETENTION_CASES = ("stop", "vx_-0.25", "vx_+0.25", "vx_-0.5", "vx_+0.5", "vx_+2")


def observation_term_slice(manager, group, term):
    """Return a flattened slice for one term in a concatenated observation group."""
    names = manager.active_terms[group]
    if term not in names:
        raise ValueError(f"Observation term {group}.{term} is not active")
    dims = [math.prod(shape) for shape in manager.group_obs_term_dim[group]]
    index = names.index(term)
    start = sum(dims[:index])
    return slice(start, start + dims[index])


def actuator_effort_limits(robot):
    """Map model limits into articulation joint order; solver limits are separate."""
    limits = torch.full_like(robot.data.applied_torque, float("nan"))
    for actuator in robot.actuators.values():
        limits[:, actuator.joint_indices] = actuator.effort_limit
    if not torch.isfinite(limits).all() or not (limits > 0).all():
        raise ValueError("Every evaluated joint needs a finite positive actuator effort limit")
    return limits


def command_cases():
    cases = [("stop", (0.0, 0.0, 0.0))]
    for axis, name in enumerate(("vx", "vy", "yaw")):
        for speed in ((0.25, 0.5, 1.0, 1.5, 2.0) if axis < 2 else (0.25, 0.5, 1.0)):
            for sign in (-1, 1):
                command = [0.0] * 3
                command[axis] = sign * speed
                cases.append((f"{name}_{sign * speed:+g}", tuple(command)))
    cases += [("arc_left", (1.0, 0.0, 0.5)), ("arc_right", (1.0, 0.0, -0.5)),
              ("diagonal_left", (0.5, 0.5, 0.0)), ("diagonal_right", (0.5, -0.5, 0.0))]
    return cases


def configure_evaluation(cfg, repeats):
    if repeats < 10:
        raise ValueError("Flat validation requires at least 10 repeats per group")
    cfg.scene.num_envs = len(command_cases()) * repeats
    cfg.episode_length_s = 25.0  # protocol ends at 20 s, before time-out
    cfg.observations.policy.enable_corruption = False
    cfg.events.randomize_reset_base.params = {
        name: {axis: (0.0, 0.0) for axis in ("x", "y", "z", "roll", "pitch", "yaw")}
        for name in ("pose_range", "velocity_range")
    }
    cfg.commands.base_velocity.resampling_time_range = (1000.0, 1000.0)
    for actuator in cfg.scene.robot.actuators.values():
        actuator.min_delay = actuator.max_delay = 0


def retention_episode_qualifies(row):
    """Accept only official behaviors already supported by the fixed B0 evidence."""
    if row["failed"] or row["rmse"] is None:
        return False
    case = row["case"]
    if case == "stop":
        return row["stop_complete"]
    if case in {"vx_-0.25", "vx_+0.25", "vx_-0.5", "vx_+0.5"}:
        return row["rmse"][0] <= 0.1 and row["direction_correct"][0] >= 0.99
    if case == "vx_+2":
        return row["actual_velocity"][0] >= 1.9 and row["rmse"][0] <= 0.1
    return False


def evaluate(env, policy, output_path, repeats=10, reference_output_path=None, reference_source=None):
    base = env.unwrapped
    device, dt = base.device, base.step_dt
    cases = command_cases()
    targets = torch.tensor([cmd for _, cmd in cases for _ in range(repeats)], device=device)
    n = len(targets)
    if n != base.num_envs:
        raise ValueError(f"Expected {n} environments")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    env.reset()
    robot = base.scene["robot"]
    contact = base.scene["contact_forces"]
    non_wheels = [i for i, name in enumerate(contact.body_names) if "wheel" not in name]
    wheels = robot.find_joints(".*wheel_joint")[0]
    model_effort_limits = actuator_effort_limits(robot)
    command = base.command_manager.get_term("base_velocity")
    command_obs_slice = observation_term_slice(base.observation_manager, "policy", "velocity_commands")
    reward_names = base.reward_manager.active_terms
    reward_weights = {name: base.reward_manager.get_term_cfg(name).weight for name in reward_names}
    audit = {
        "physics_dt": base.cfg.sim.dt,
        "decimation": base.cfg.decimation,
        "policy_dt": dt,
        "usd_path": base.cfg.scene.robot.spawn.usd_path,
        "joint_names": robot.joint_names,
        "velocity_limits_loaded": robot.data.joint_vel_limits[0].tolist(),
        "effort_limits_loaded": robot.data.joint_effort_limits[0].tolist(),
        "actuator_effort_limits_joint_order": model_effort_limits[0].tolist(),
        "actuators": {name: {key: str(getattr(act.cfg, key, None)) for key in
            ("effort_limit", "effort_limit_sim", "velocity_limit", "velocity_limit_sim", "stiffness", "damping", "min_delay", "max_delay")}
            for name, act in robot.actuators.items()},
        "action_config": str(base.cfg.actions),
        "wrapper_clip_actions": getattr(env, "clip_actions", None),
        "self_collisions": base.cfg.scene.robot.spawn.articulation_props.enabled_self_collisions,
    }
    for key, method in (("physx_max_velocities", "get_dof_max_velocities"), ("physx_max_forces", "get_dof_max_forces")):
        view = getattr(robot, "root_physx_view", None)
        audit[key] = getattr(view, method)()[0].tolist() if hasattr(view, method) else "API unavailable; inspect live USD"
    audit["actuator_effective_limits"] = {
        name: {key: getattr(act, key)[0].tolist() for key in ("velocity_limit", "effort_limit")}
        for name, act in robot.actuators.items()
    }
    path.with_suffix(".audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    alive = torch.ones(n, dtype=torch.bool, device=device)
    failed = torch.zeros_like(alive)
    collision = torch.zeros_like(alive)
    counts = torch.zeros(n, device=device)
    means = torch.zeros(n, 3, device=device)
    errors = torch.zeros_like(means)
    correct = torch.zeros_like(means)
    drift = torch.zeros_like(means)
    transition_errors = torch.zeros_like(means)
    transition_counts = torch.zeros(n, device=device)
    residual = torch.zeros_like(means)
    residual_counts = torch.zeros(n, device=device)
    peak_tilt = torch.zeros(n, device=device)
    stop_run = torch.zeros(n, device=device)
    stop_time = torch.full((n,), -1.0, device=device)
    stop_distance = torch.zeros(n, device=device)
    torque_sat = torch.zeros(n, device=device)
    wheel_sat = torch.zeros(n, device=device)
    samples = torch.zeros(n, device=device)
    peak_wheel = torch.zeros(n, device=device)
    peak_torque = torch.zeros(n, device=device)
    peak_wheel_torque = torch.zeros(n, device=device)
    wheel_torque_sat = torch.zeros(n, device=device)
    solver_limit_requests = torch.zeros(n, device=device)
    wheel_solver_limit_requests = torch.zeros(n, device=device)
    stop_complete = torch.zeros_like(alive)
    nonfinite = False
    reward_returns = torch.zeros(n, len(reward_names), device=device)
    reward_counts = torch.zeros(n, device=device)
    command_obs_error = torch.zeros(n, device=device)
    action_abs = torch.zeros(n, base.action_manager.total_action_dim, device=device)
    reference_records = []
    reference_stride = round(0.2 / dt)
    if reference_output_path and not math.isclose(reference_stride * dt, 0.2, abs_tol=1.0e-9):
        raise ValueError("Retention collection requires a policy dt that divides 0.2 s")
    candidate_case = torch.tensor(
        [cases[index // repeats][0] in RETENTION_CASES for index in range(n)],
        dtype=torch.bool,
        device=device,
    )
    with path.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("time_s", "env", "vx", "vy", "wz", "tilt_rad", "wheel_peak_rad_s", "torque_peak_nm", "collision", "wheel_torque_peak_nm"))
        for step in range(round(20.0 / dt)):
            t = step * dt
            command.vel_command_b.copy_(targets if 3.0 <= t < 13.0 else torch.zeros_like(targets))
            command.is_standing_env[:] = False
            command.is_heading_env[:] = False
            # Recompute after setting commands; never use a cached pre-switch observation.
            obs = base.observation_manager.compute(update_history=False)
            expected_command = targets if 3.0 <= t < 13.0 else torch.zeros_like(targets)
            observed_command = obs["policy"][:, command_obs_slice]
            command_obs_error = torch.maximum(
                command_obs_error,
                torch.where(alive, (observed_command - expected_command).abs().amax(dim=1), 0),
            )
            with torch.inference_mode():
                actions = policy(obs)
            if reference_output_path and 5.0 <= t < 13.0 and step % reference_stride == 0:
                selected = alive & candidate_case
                reference_records.append(
                    (
                        selected.nonzero().flatten().cpu(),
                        obs["policy"][selected].detach().cpu(),
                        actions[selected].detach().cpu(),
                    )
                )
            if not torch.isfinite(actions).all() or not torch.isfinite(obs["policy"]).all():
                nonfinite = True
                failed |= alive
                break
            vel = torch.cat((robot.data.root_lin_vel_b[:, :2], robot.data.root_ang_vel_b[:, 2:3]), dim=1)
            tilt = torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1, 1))
            force = contact.data.net_forces_w_history[:, :, non_wheels].norm(dim=-1).amax(dim=(1, 2))
            wheel = robot.data.joint_vel[:, wheels].abs().amax(dim=1)
            torque = robot.data.applied_torque.abs().amax(dim=1)
            wheel_torque = robot.data.applied_torque[:, wheels].abs().amax(dim=1)
            if not torch.isfinite(torch.cat((vel, wheel[:, None], torque[:, None]), dim=1)).all():
                nonfinite = True
                failed |= alive
                break
            collision |= alive & (force > 1.0)
            peak_tilt = torch.maximum(peak_tilt, torch.where(alive, tilt, 0))
            peak_wheel = torch.maximum(peak_wheel, torch.where(alive, wheel, 0))
            peak_torque = torch.maximum(peak_torque, torch.where(alive, torque, 0))
            peak_wheel_torque = torch.maximum(peak_wheel_torque, torch.where(alive, wheel_torque, 0))
            wheel_torque_sat += alive & (robot.data.applied_torque[:, wheels].abs() >= 0.98 * model_effort_limits[:, wheels]).any(dim=1)
            samples += alive
            torque_sat += alive & (robot.data.applied_torque.abs() >= 0.98 * model_effort_limits).any(dim=1)
            solver_requests = robot.data.applied_torque.abs() >= 0.98 * robot.data.joint_effort_limits
            solver_limit_requests += alive & solver_requests.any(dim=1)
            wheel_solver_limit_requests += alive & solver_requests[:, wheels].any(dim=1)
            wheel_sat += alive & (robot.data.joint_vel[:, wheels].abs() >= 0.98 * robot.data.joint_vel_limits[:, wheels]).any(dim=1)
            if 5.0 <= t < 13.0:
                counts += alive
                means += vel * alive[:, None]
                errors += (vel - targets).square() * alive[:, None]
                correct += (vel * targets > 0.0) * alive[:, None]
                drift += vel.abs() * (targets == 0) * alive[:, None]
            if 3.0 <= t < 5.0:
                transition_counts += alive
                transition_errors += (vel - targets).square() * alive[:, None]
            if t >= 19.0:
                residual_counts += alive
                residual += vel.abs() * alive[:, None]
            if t >= 13.0:
                unsettled = alive & ~stop_complete
                stop_distance += unsettled * vel[:, :2].norm(dim=1) * dt
                quiet = (vel[:, :2].norm(dim=1) < 0.05) & (vel[:, 2].abs() < 0.05)
                stop_run = torch.where(alive & quiet, stop_run + dt, 0)
                newly_stopped = unsettled & (stop_run >= 0.5)
                stop_time[newly_stopped] = t - 13.0 - 0.5 + dt
                stop_complete |= newly_stopped
            if step % 5 == 0:
                values = torch.cat((vel, tilt[:, None], wheel[:, None], torque[:, None], (force > 1)[:, None], wheel_torque[:, None]), dim=1).cpu().tolist()
                for i in alive.nonzero().flatten().tolist():
                    writer.writerow((round(t, 5), i, *values[i]))
            alive_before_step = alive.clone()
            with torch.inference_mode():
                _, _, dones, _ = env.step(actions)
            if 5.0 <= t < 13.0:
                reward_returns += base.reward_manager._step_reward * dt * alive_before_step[:, None]
                reward_counts += alive_before_step
                action_abs += actions.abs() * alive_before_step[:, None]
            failed |= alive & dones.bool()
            alive &= ~dones.bool()
            if not alive.any():
                break
    episodes = []
    for i in range(n):
        episodes.append({
            "case": cases[i // repeats][0], "repeat": i % repeats, "command": targets[i].tolist(),
            "sample_count": int(counts[i]), "actual_velocity": (means[i] / counts[i].clamp_min(1)).tolist(),
            "rmse": (errors[i] / counts[i].clamp_min(1)).sqrt().tolist() if counts[i] else None,
            "direction_correct": [float(correct[i, j] / counts[i].clamp_min(1)) if targets[i, j] else None for j in range(3)],
            "non_target_axis_mean_abs_drift": [float(drift[i, j] / counts[i].clamp_min(1)) if not targets[i, j] else None for j in range(3)],
            "acceleration_transition_rmse": (transition_errors[i] / transition_counts[i].clamp_min(1)).sqrt().tolist() if transition_counts[i] else None,
            "final_stop_mean_abs_velocity": (residual[i] / residual_counts[i]).tolist() if residual_counts[i] else None,
            "failed": bool(failed[i]), "collision": bool(collision[i]), "peak_tilt_rad": float(peak_tilt[i]),
            "stop_time_s": float(stop_time[i]) if stop_complete[i] else None,
            "stop_distance_m": float(stop_distance[i]), "stop_complete": bool(stop_complete[i]),
            "torque_saturation_fraction": float(torque_sat[i] / samples[i].clamp_min(1)),
            "wheel_speed_limit_fraction": float(wheel_sat[i] / samples[i].clamp_min(1)),
            "peak_wheel_rad_s": float(peak_wheel[i]), "peak_torque_nm": float(peak_torque[i]),
            "wheel_torque_saturation_fraction": float(wheel_torque_sat[i] / samples[i].clamp_min(1)),
            "solver_effort_limit_request_fraction": float(solver_limit_requests[i] / samples[i].clamp_min(1)),
            "wheel_solver_effort_limit_request_fraction": float(wheel_solver_limit_requests[i] / samples[i].clamp_min(1)),
            "peak_wheel_torque_nm": float(peak_wheel_torque[i]),
            "policy_command_max_abs_error": float(command_obs_error[i]),
            "mean_abs_action": (action_abs[i] / reward_counts[i].clamp_min(1)).tolist() if reward_counts[i] else None,
            "weighted_reward_rate": {
                name: float(reward_returns[i, j] / (reward_counts[i].clamp_min(1) * dt))
                for j, name in enumerate(reward_names)
            } if reward_counts[i] else None,
            "tracking_window_reward_return": {
                name: float(reward_returns[i, j]) for j, name in enumerate(reward_names)
            } if reward_counts[i] else None,
        })
    groups = []
    for name, _ in cases:
        rows = [row for row in episodes if row["case"] == name]
        valid = [row for row in rows if row["sample_count"] > 0]
        groups.append({"case": name, "n": len(rows), "tracking_n": len(valid),
                       "failure_rate": sum(row["failed"] for row in rows) / len(rows),
                       "collision_rate": sum(row["collision"] for row in rows) / len(rows),
                       "mean_rmse": [sum(row["rmse"][j] for row in valid) / len(valid) for j in range(3)] if valid else None,
                       "actual_velocity": [sum(row["actual_velocity"][j] for row in valid) / len(valid) for j in range(3)] if valid else None,
                       "weighted_reward_rate": {
                           term: sum(row["weighted_reward_rate"][term] for row in valid) / len(valid)
                           for term in reward_names
                       } if valid else None,
                       "tracking_window_reward_return": {
                           term: sum(row["tracking_window_reward_return"][term] for row in valid) / len(valid)
                           for term in reward_names
                       } if valid else None})
    report = {"status": "invalid_nonfinite" if nonfinite else "evaluation_complete", "seed": base.cfg.seed,
              "dt": dt, "repeats": repeats, "protocol_s": {"settle": 3, "command": 10, "stop": 7},
              "tracking_window_s": [5, 13], "episodes": episodes, "groups": groups,
              "reward_diagnostic": {
                  "term_weights": reward_weights,
                  "weighted_reward_rate": "Mean term value * configured weight; RewardManager dt factor divided back out.",
                  "tracking_window_reward_return": "Sum of weighted term values * policy dt over the valid 5-13 s segment.",
                  "policy_command_observation_slice": [command_obs_slice.start, command_obs_slice.stop],
                  "policy_command_global_max_abs_error": float(command_obs_error.max()),
              },
              "torque_metric_definition": {
                  "torque_saturation_fraction": "Any joint applied_torque >= 98% of its mapped actuator.effort_limit (absolute value).",
                  "solver_effort_limit_request_fraction": "Any torque request >= 98% of joint_effort_limits; separate solver threshold, not measured post-solver torque.",
                  "wheel_prefix": "Same definitions restricted to resolved wheel joint indices.",
              },
              "limitations": ["Nominal fixed initial state repeats; not robustness trials.",
                  "Terminal reset state is excluded; termination flags count failures.",
                  "Stop distance includes the 0.5 s confirmation window; null time means censored."]}
    if reference_output_path:
        if nonfinite:
            raise ValueError("Refusing to save a reference dataset after non-finite evaluation")
        eligible = torch.tensor(
            [index for index, row in enumerate(episodes) if retention_episode_qualifies(row)], dtype=torch.long
        )
        selected_observations = []
        selected_actions = []
        selected_case_ids = []
        for env_ids, observations, actions in reference_records:
            keep = torch.isin(env_ids, eligible)
            selected_observations.append(observations[keep])
            selected_actions.append(actions[keep])
            selected_case_ids.append((env_ids[keep] // repeats).to(torch.long))
        observations = torch.cat(selected_observations)
        actions = torch.cat(selected_actions)
        case_ids = torch.cat(selected_case_ids)
        counts = {
            name: int((case_ids == next(index for index, case in enumerate(cases) if case[0] == name)).sum())
            for name in RETENTION_CASES
        }
        if observations.shape[1:] != (57,) or actions.shape[1:] != (16,) or not all(counts.values()):
            raise ValueError(f"Invalid retention reference coverage: {counts}")
        source_path = Path(reference_source).resolve() if reference_source else None
        source_sha256 = hashlib.sha256(source_path.read_bytes()).hexdigest() if source_path else None
        reference_path = Path(reference_output_path)
        reference_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "observations": observations,
                "actions": actions,
                "case_ids": case_ids,
                "metadata": {
                    "source": str(source_path) if source_path else None,
                    "source_sha256": source_sha256,
                    "seed": base.cfg.seed,
                    "cases": list(RETENTION_CASES),
                    "sample_counts": counts,
                    "sample_period_s": reference_stride * dt,
                    "tracking_window_s": [5, 13],
                    "observation_dim": 57,
                    "action_dim": 16,
                    "action_groups": {"leg": [0, 12], "wheel": [12, 16]},
                    "selection": "Whole failed trajectories discarded; stop labels only from the stop case.",
                    "known_bias": "vx_+0.5 B0 mean RMSE is about 0.0749; vx_+2 post-command stopping is not labeled.",
                },
            },
            reference_path,
        )
        report["retention_reference"] = {
            "path": str(reference_path.resolve()),
            "samples": int(observations.shape[0]),
            "sample_counts": counts,
            "source_sha256": source_sha256,
        }
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return 2 if nonfinite else 0
