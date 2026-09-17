"""Frozen September 11 acceptance: per-command tracking and anchored 5 s stopping."""
import json
from pathlib import Path

import numpy as np
import torch

from s10_flat_eval import command_cases, configure_evaluation as configure_legacy


def acceptance_cases():
    core = [(name, cmd) for name, cmd in command_cases() if name != "stop"
            and sum(v != 0 for v in cmd) == 1
            and max(abs(v) for v in cmd) <= (0.5 if cmd[1] else 1.0)]
    cases = [dict(name="stop", first=(0., 0., 0.), second=None, kind="static")]
    cases += [dict(name=name, first=cmd, second=None, kind="core") for name, cmd in core]
    cases += [dict(name="vx_+2", first=(2., 0., 0.), second=None, kind="regression")]
    for sign in (-1, 1):
        cases += [dict(name=f"combo_{sign:+d}", first=(.25, sign*.25, sign*.25), second=None, kind="combination")]
        cases += [dict(name=f"combo_back_{sign:+d}", first=(-.25, sign*.25, sign*.25), second=None, kind="combination")]
    for axis, name in enumerate(("vx", "vy", "yaw")):
        for sign in (-1, 1):
            cmd = [0., 0., 0.]
            cmd[axis] = sign*.5
            cases.append(dict(name=f"reverse_{name}_{sign:+d}", first=cmd,
                              second=[-v for v in cmd], kind="switch"))
    cases.append(dict(name="switch_x_to_y", first=(.5, 0., 0.), second=(0., .25, 0.), kind="switch"))
    cases.append(dict(name="switch_y_to_yaw", first=(0., -.25, 0.), second=(0., 0., -.5), kind="switch"))
    return cases


def configure_evaluation(cfg, repeats):
    configure_legacy(cfg, repeats)
    cfg.scene.num_envs = len(acceptance_cases()) * repeats
    cfg.scene.env_spacing = 32.0  # +2 m/s regression travels 20 m; prevent inter-robot contacts.
    cfg.scene.contact_forces.history_length = cfg.decimation


def perturb_initial_state(cfg):
    """Separate state-changing test; nominal acceptance settings remain the default."""
    cfg.flat_initial_state_perturbation = True
    cfg.events.randomize_reset_base.params = dict(
        pose_range={"x":(-.05,.05),"y":(-.05,.05),"z":(0.,0.),
                    "roll":(-.02,.02),"pitch":(-.02,.02),"yaw":(-.1,.1)},
        velocity_range={"x":(-.03,.03),"y":(-.03,.03),"z":(0.,0.),
                        "roll":(0.,0.),"pitch":(0.,0.),"yaw":(-.03,.03)})
    # The inherited reset scales default dq=0, so only q is perturbed here; root velocities change above.
    cfg.events.randomize_reset_joints.params = dict(position_range=(.98,1.02),velocity_range=(-.03,.03))


def score_hold(time, velocity, position, yaw, valid, start, end):
    mask = (time >= start-1e-7) & (time <= end+1e-7)
    complete = bool(mask.sum() >= 2 and valid[mask].all() and time[mask][-1] >= end-1e-7)
    if not complete:
        return dict(passed=False, complete=False)
    vel, pos, heading = velocity[mask], position[mask], np.unwrap(yaw[mask])
    p95_xy = float(np.percentile(np.linalg.norm(vel[:, :2], axis=1), 95))
    p95_yaw = float(np.percentile(np.abs(vel[:, 2]), 95))
    drift = float(np.linalg.norm(pos-pos[0], axis=1).max())
    yaw_drift = float(np.abs(heading-heading[0]).max())
    return dict(complete=True, p95_xy_m_s=p95_xy, p95_yaw_rad_s=p95_yaw,
                max_displacement_m=drift, max_yaw_change_deg=float(np.rad2deg(yaw_drift)),
                passed=bool(p95_xy <= .02 and p95_yaw <= .02 and drift <= .03 and yaw_drift <= np.deg2rad(3)))


def summarize(time, velocity, position, yaw, valid, failed, fallen, collision, repeats):
    rows = []
    for i in range(velocity.shape[1]):
        case = acceptance_cases()[i//repeats]
        segments = [(5., 13., case["first"])] if case["second"] is None else [
            (5., 8., case["first"]), (10., 13., case["second"])]
        tracking = []
        for start, end, target in segments:
            mask = (time >= start-1e-7) & (time < end-1e-7)
            complete = bool(valid[mask, i].all() and mask.any())
            observed = mask & valid[:, i]
            error = velocity[observed, i]-target
            if not len(error):
                tracking.append(dict(target=list(target), window_s=[start,end], complete=False,
                    rmse=None, actual_velocity=None, non_target_rmse=None, target_pass=False, passed=False))
                continue
            rmse = np.sqrt(np.mean(error**2, axis=0))
            limits = np.maximum(.05, np.abs(target)*.2)
            tracking.append(dict(target=list(target), window_s=[start, end], complete=complete,
                rmse=rmse.tolist(), actual_velocity=velocity[observed, i].mean(0).tolist(),
                non_target_rmse=[float(rmse[j]) if target[j] == 0 else None for j in range(3)],
                target_pass=bool(complete and np.all(rmse[np.array(target)!=0] <= limits[np.array(target)!=0])),
                passed=bool(complete and np.all(rmse <= limits))))
        hold = score_hold(time, velocity[:, i], position[:, i], yaw[:, i], valid[:, i], 15., 20.)
        initial_hold = score_hold(time, velocity[:, i], position[:, i], yaw[:, i], valid[:, i], 2., 7.) if case["kind"] == "static" else None
        stop_mask = time >= 13.-1e-7
        quiet = (np.linalg.norm(velocity[stop_mask, i, :2], axis=1) <= .02) & (np.abs(velocity[stop_mask, i, 2]) <= .02) & valid[stop_mask, i]
        # First time after which *every* remaining sample stays quiet, not the first transient crossing.
        sustained = np.logical_and.accumulate(quiet[::-1])[::-1]
        stop_times, stop_pos = time[stop_mask], position[stop_mask, i]
        quiet_index = int(np.flatnonzero(sustained)[0]) if sustained.any() else None
        brake_end = quiet_index if quiet_index is not None else min(len(stop_times)-1, int(round(2/(time[1]-time[0]))))
        brake_distance = float(np.linalg.norm(np.diff(stop_pos[:brake_end+1], axis=0), axis=1).sum()) if valid[stop_mask, i][:brake_end+1].all() else None
        safety = not bool(failed[i] or fallen[i] or collision[i])
        hold["passed"] = bool(hold["passed"] and safety)
        if initial_hold is not None:
            initial_hold["passed"] = bool(initial_hold["passed"] and safety)
        rows.append(dict(case=case["name"], kind=case["kind"], repeat=i%repeats, tracking=tracking,
            tracking_pass=bool(safety and all(s["passed"] for s in tracking)), hold=hold, initial_hold=initial_hold,
            stop_pass=bool(hold["passed"] and (initial_hold is None or initial_hold["passed"])),
            brake_time_s=float(stop_times[quiet_index]-13) if quiet_index is not None else None,
            brake_time_censored=quiet_index is None, brake_distance_m=brake_distance,
            brake_distance_window="to sustained quiet" if quiet_index is not None else "first 2 s (censored)",
            failed=bool(failed[i]), fallen=bool(fallen[i]), collision=bool(collision[i])))
    groups = []
    for case in acceptance_cases():
        group = [r for r in rows if r["case"] == case["name"]]
        holds = [r["hold"] for r in group if r["hold"]["complete"]]
        groups.append(dict(case=case["name"], kind=case["kind"], n=repeats,
            tracking_pass=sum(r["tracking_pass"] for r in group), stop_pass=sum(r["stop_pass"] for r in group),
            mean_rmse=[np.mean([r["tracking"][j]["rmse"] for r in group if r["tracking"][j]["complete"]], axis=0).tolist()
                if any(r["tracking"][j]["complete"] for r in group) else None for j in range(len(group[0]["tracking"]))],
            **{key:sum(r[key] for r in group) for key in ("failed", "fallen", "collision")},
            hold_max_displacement_m=max((h["max_displacement_m"] for h in holds), default=None),
            hold_mean_displacement_m=float(np.mean([h["max_displacement_m"] for h in holds])) if holds else None,
            hold_worst_p95_xy_m_s=max((h["p95_xy_m_s"] for h in holds), default=None),
            hold_worst_p95_yaw_rad_s=max((h["p95_yaw_rad_s"] for h in holds), default=None),
            hold_max_yaw_change_deg=max((h["max_yaw_change_deg"] for h in holds), default=None)))
    required = [g for g in groups if g["kind"] in ("core", "static")]
    return dict(episodes=rows, groups=groups, core_qualified=all(
        g["tracking_pass"] >= .9*repeats and g["stop_pass"] == repeats and not(g["failed"] or g["fallen"] or g["collision"])
        for g in required))


@torch.inference_mode()
def evaluate(env, policy, output_path, repeats=10, **unused):
    from isaaclab.utils.io import dump_yaml
    base, path = env.unwrapped, Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dump_yaml(str(path.with_suffix(".env.yaml")), base.cfg)
    dt, n = base.step_dt, base.num_envs
    cases = acceptance_cases()
    assert repeats >= 10 and n == len(cases)*repeats
    if getattr(base.cfg, "flat_initial_state_perturbation", False):
        # Actor/critic construction consumes RNG differently; pair actual reset states across policies.
        torch.manual_seed(base.cfg.seed)
    env.reset()
    robot, contact = base.scene["robot"], base.scene["contact_forces"]
    non_wheels = [j for j, name in enumerate(contact.body_names) if "wheel" not in name]
    term = base.command_manager.get_term("base_velocity")
    first = torch.tensor([c["first"] for c in cases for _ in range(repeats)], device=base.device)
    second = torch.tensor([c["second"] or c["first"] for c in cases for _ in range(repeats)], device=base.device)
    alive = torch.ones(n, dtype=torch.bool, device=base.device)
    failed, fallen, collision = (torch.zeros_like(alive) for _ in range(3))
    history, obs_samples, action_samples = [], [], []
    behavior_history = []
    capture_motion = getattr(base.cfg, "turn_stop_round2", False)
    physical_history, root_history, dense_reward_history, next_actions = [], [], [], []
    capture_behavior = getattr(base.cfg.rewards, "diagonal_turn_gait", None) is not None or capture_motion
    if capture_behavior:
        wheel_names = ["fl_wheel", "hr_wheel", "fr_wheel", "hl_wheel"]
        wheel_bodies = robot.find_bodies(wheel_names, preserve_order=True)[0]
        wheel_contacts = contact.find_bodies(wheel_names, preserve_order=True)[0]
        wheel_joints = robot.find_joints([name+"_joint" for name in wheel_names], preserve_order=True)[0]
        leg_joints = robot.find_joints(base.cfg.leg_joint_names, preserve_order=True)[0]
    initial = {"root":robot.data.root_state_w.cpu().numpy().copy(), "q":robot.data.joint_pos.cpu().numpy().copy(),
               "dq":robot.data.joint_vel.cpu().numpy().copy()}
    np.savez_compressed(path.with_suffix(".initial.npz"), **initial)
    original_reset = base._reset_idx
    def safety():
        tilt = torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1, 1))
        force = contact.data.net_forces_w_history[:, :, non_wheels].norm(dim=-1).amax(dim=(1, 2))
        fallen.logical_or_(alive & (tilt > np.pi/3))
        collision.logical_or_(alive & (force > 1.))
        return tilt, force
    def capture_terminal(ids):
        safety()  # Read actual terminal contacts before Isaac clears the sensor buffers.
        failed[ids] |= alive[ids]
        alive[ids] = False
        return original_reset(ids)
    base._reset_idx = capture_terminal
    nonfinite = False
    try:
        for step in range(round(20/dt)+1):
            t = step*dt
            target = first if 3 <= t < 8 else second if 8 <= t < 13 else torch.zeros_like(first)
            term.vel_command_b.copy_(target)
            term.is_standing_env[:] = False
            term.is_heading_env[:] = False
            obs = base.observation_manager.compute(update_history=False)
            assert obs["policy"].shape == (n, 57)
            torch.testing.assert_close(obs["policy"][:, 6:9], target, rtol=0, atol=0)
            action = policy(obs)
            assert action.shape == (n, 16)
            vel = torch.cat((robot.data.root_lin_vel_b[:, :2], robot.data.root_ang_vel_b[:, 2:3]), -1)
            pos = robot.data.root_pos_w[:, :2]
            q = robot.data.root_quat_w
            yaw = torch.atan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]), 1-2*(q[:,2]**2+q[:,3]**2))
            tilt, force = safety()
            finite = all(torch.isfinite(x).all() for x in (action, obs["policy"], vel, pos, yaw, force))
            if not finite:
                nonfinite = True
                failed |= alive
                alive[:] = False
                break
            history.append(torch.cat((vel, pos, yaw[:,None], alive[:,None], tilt[:,None], force[:,None]), -1).cpu().numpy())
            if capture_behavior:
                wheel_force = contact.data.net_forces_w_history[:, :, wheel_contacts]
                behavior_history.append(torch.cat((
                    target, robot.data.joint_vel[:, wheel_joints], robot.data.joint_vel_target[:, wheel_joints],
                    robot.data.joint_pos[:, leg_joints],
                    robot.data.body_pos_w[:, wheel_bodies, 2] - base.scene.env_origins[:, 2:3] - 0.081,
                    wheel_force[..., 2].amin(dim=1), wheel_force.norm(dim=-1).amax(dim=1)), -1).cpu().numpy())
            if capture_motion:
                physical_history.append(torch.stack((robot.data.joint_pos, robot.data.joint_vel,
                    robot.data.joint_pos_target, robot.data.joint_vel_target,
                    robot.data.computed_torque, robot.data.applied_torque), dim=1).cpu().numpy().copy())
                root_history.append(robot.data.root_state_w.cpu().numpy().copy())
                next_actions.append(action.cpu().numpy().copy())
            if step%25 == 0:
                obs_samples.append(obs["policy"][::repeats].cpu().numpy())
                action_samples.append(action[::repeats].cpu().numpy())
            if step == round(20/dt):
                break
            _, _, done, _ = env.step(action)
            if capture_motion:
                dense_reward_history.append(base.reward_manager._step_reward.cpu().numpy().copy())
            failed |= alive & done.bool()
            alive &= ~done.bool()
    finally:
        base._reset_idx = original_reset
    trace = np.stack(history)
    time = np.arange(len(trace))*dt
    np.savez_compressed(path.with_suffix(".npz"), time_s=time, trace=trace,
        columns=np.array(["vx", "vy", "wz", "x", "y", "yaw", "valid", "tilt", "non_wheel_force"]),
        observations=np.concatenate(obs_samples), actions=np.concatenate(action_samples))
    if capture_behavior:
        np.savez_compressed(path.with_suffix(".behavior.npz"), time_s=time, values=np.stack(behavior_history),
            wheel_names=np.array(wheel_names), leg_joint_names=np.array(base.cfg.leg_joint_names),
            columns=np.array(["cmd_x", "cmd_y", "cmd_yaw"] +
                [f"{name}_actual_dq" for name in wheel_names] + [f"{name}_target_dq" for name in wheel_names] +
                base.cfg.leg_joint_names + [f"{name}_clearance" for name in wheel_names] +
                [f"{name}_support_fz_min" for name in wheel_names] + [f"{name}_force_norm_max" for name in wheel_names]),
            valid=trace[:, :, 6].astype(bool), pose_velocity_trace=trace)
    if capture_motion:
        np.savez_compressed(path.with_suffix(".motion.npz"), time_s=time,
            physical=np.stack(physical_history), root_state=np.stack(root_history),
            policy_action_next=np.stack(next_actions), weighted_reward_rate=np.stack(dense_reward_history),
            reward_names=np.array(base.reward_manager.active_terms), joint_names=np.array(robot.joint_names),
            physical_columns=np.array(["joint_pos", "joint_vel", "position_target", "velocity_target", "computed_torque", "applied_torque"]),
            target_timing="targets are last applied at sampled state; policy_action_next is applied over next control interval")
    if nonfinite or len(trace) != round(20/dt)+1:
        report = dict(status="invalid_nonfinite", core_qualified=False)
    else:
        report = summarize(time, trace[:,:,:3], trace[:,:,3:5], trace[:,:,5], trace[:,:,6].astype(bool),
            failed.cpu().numpy(), fallen.cpu().numpy(), collision.cpu().numpy(), repeats)
        report["status"] = "evaluation_complete"
    report.update(seed=base.cfg.seed, repeats=repeats, dt=dt, physics_dt=base.cfg.sim.dt,
        protocol="3 s settle; 10 s command (switch cases at 8 s); zero at 13 s; fixed hold [15,20] s; static also [2,7] s",
        tracking="Per segment RMSE <= max(.05, .2*abs(command)) on all 3 axes; zero axes <=.05; >=9/10 per core command",
        stop="P95 planar/yaw speed <=.02; anchored max planar drift <=.03 m and yaw <=3 deg; 10/10 per core case",
        collision=f"Any non-wheel net contact >1 N in all {base.cfg.decimation} physics substeps; includes terminal frame and any self contact",
        fall="Tilt >60 degrees; all early terminations also fail acceptance",
        observations="57D, deterministic actor, no noise or delay; configured joint reset retained; nominal physics",
        usd_path=base.cfg.scene.robot.spawn.usd_path, env_spacing=base.cfg.scene.env_spacing,
        initial_state_parameters=dict(root=base.cfg.events.randomize_reset_base.params,
                                      joints=base.cfg.events.randomize_reset_joints.params))
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("FLAT_ACCEPTANCE_COMPLETE", json.dumps({k:report[k] for k in ("status", "core_qualified", "seed")}), flush=True)
    return 2 if nonfinite else 0
