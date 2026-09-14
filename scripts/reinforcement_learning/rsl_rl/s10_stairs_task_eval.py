"""Fixed-entry physics evaluation; one explicit base-gait handoff, no state reconstruction."""
import copy
import json
from pathlib import Path
import numpy as np
import torch
from onnx_actor_warmstart import warmstart_actor_mlp
from s10_flat_eval import actuator_effort_limits
from s10_stairs_reference import rollout_metrics, wheel_lateral_extent
from s10_stairs_task_env import wheel_state, table, complete, fallen, update_events


def spawn_video_camera(prim_path, cfg, **kwargs):
    """Create the viewport camera during scene spawn, before its controller reads it."""
    import carb
    from pxr import Gf, UsdGeom
    from isaaclab.sim import standardize_xform_ops
    from isaaclab.sim.utils import get_current_stage
    stage=get_current_stage()
    # Isaac's environment viewport controller still calls the default camera path.
    if not stage.GetPrimAtPath('/OmniverseKit_Persp').IsValid():
        UsdGeom.Camera.Define(stage,'/OmniverseKit_Persp')
    if not stage.GetPrimAtPath(prim_path).IsValid():
        camera=UsdGeom.Camera.Define(stage,prim_path)
        settings=carb.settings.get_settings(); prefix='/persistent/app/primCreation/typedDefaults/camera/'
        focal=settings.get(prefix+'focalLength'); clipping=settings.get(prefix+'clippingRange')
        assert focal>0 and len(clipping)==2
        camera.CreateFocalLengthAttr(float(focal)); camera.CreateClippingRangeAttr(Gf.Vec2f(*clipping))
    assert stage.GetPrimAtPath(prim_path).IsA(UsdGeom.Camera)
    standardize_xform_ops(stage.GetPrimAtPath(prim_path))
    return stage.GetPrimAtPath(prim_path)


def evaluate(env, runner, output, args, task_api=None):
    complete = globals()['complete'] if task_api is None else task_api.complete
    base = env.unwrapped; robot = base.scene['robot']; n = base.num_envs; dt = base.step_dt
    policy = runner.get_inference_policy(device=base.device)
    official = copy.deepcopy(runner.alg.actor.mlp).eval(); warmstart_actor_mlp(args.actor_onnx, official)
    obs = env.get_observations()
    if args.moving:
        for _ in range(round(1./dt)):
            with torch.inference_mode():
                action = official(obs['policy']); obs, _, done, _ = env.step(action)
            assert not done.any()
            torch.testing.assert_close(obs['policy'][:, 41:57], action.clamp(-100, 100))
        if task_api is None:
            base.episode_length_buf.zero_(); base.stairs_warmup_steps.zero_()
    torch.testing.assert_close(obs['policy'][:, 41:57], base.action_manager.action)
    np.savez_compressed(output/'entry_state.npz', root=robot.data.root_state_w.cpu().numpy(),
        q=robot.data.joint_pos.cpu().numpy(), dq=robot.data.joint_vel.cpu().numpy(),
        previous_action=base.action_manager.action.cpu().numpy(),
        position_target=robot.data.joint_pos_target.cpu().numpy(), velocity_target=robot.data.joint_vel_target.cpu().numpy())
    device = base.device; ids = base.stairs_wheel_ids
    substeps={'force':[],'torque':[]}
    if args.substep_diagnostics:
        # Same post-physics scene.update hook as the existing flat mechanism diagnostic.
        original_scene_update=base.scene.update
        def scene_update(dt):
            original_scene_update(dt)
            substeps['force'].append(base.scene['contact_forces'].data.net_forces_w[:,base.stairs_contact_ids].clone())
            substeps['torque'].append(robot.data.applied_torque[:,base.stairs_joint_ids].clone())
        base.scene.update=scene_update
    alive = torch.ones(n, dtype=torch.bool, device=device)
    geom_time = torch.full((n,), float('inf'), device=device)
    handoff_time = geom_time.clone(); records = {}; writer = None
    pulse_start=torch.full_like(geom_time,float('inf'))
    video_events=torch.zeros(4,device=device,dtype=torch.long)
    video_event_times={}
    vi=args.video_case
    assert 0<=vi<n
    count = int(table(base, 'count')[0]); height = float(table(base, 'height')[0])
    edges = table(base, 'edges')[0].cpu().numpy(); ymin = float(table(base, 'ymin')[0]); ymax = float(table(base, 'ymax')[0])
    duration = float((edges[count-1].mean()-table(base, 'entry_x')[0].item()+1.)/.35*1.8+8.)
    limits = actuator_effort_limits(robot)
    if args.video:
        import imageio.v2 as imageio
        from pxr import UsdGeom
        from PIL import Image, ImageDraw
        for i, path in enumerate(base.scene.env_prim_paths):
            if i!=vi: UsdGeom.Imageable(base.scene.stage.GetPrimAtPath(path+'/Robot')).MakeInvisible()
        selected = UsdGeom.Imageable(base.scene.stage.GetPrimAtPath(base.scene.env_prim_paths[vi]+'/Robot'))
        selected.MakeVisible()
        assert selected.ComputeVisibility() != UsdGeom.Tokens.invisible
        # Same headless-camera creation used by play.py; this view stays fixed.
        camera=UsdGeom.Camera(spawn_video_camera(base.cfg.viewer.cam_prim_path,None))
        origin = base.scene.env_origins[vi].cpu().numpy(); length = edges[count-1].mean()+1.
        eye = origin+np.array([length/2+3., -max(8., length*1.5), max(4.5, count*height+3.)])
        target = origin+np.array([length/2, 0., count*height*.5])
        if args.video_view=='top':
            eye=target+np.array([0.,-.01,max(9.,length*1.25)])
        base.sim.set_camera_view(eye, target, camera_prim_path=base.cfg.viewer.cam_prim_path)
        g = base.task_geometries[args.eval_stage][args.eval_column]
        points = []
        for b in g['boxes']:
            p, s = np.array(b['pos']), np.array(b['size'])
            for sign, boundary in ((-1, ymin), (1, ymax)):
                if abs(p[1]+sign*s[1]/2-boundary) < 1e-5:
                    for end in (-1, 1): points.append(tuple(origin+p+np.array([end*s[0]/2, sign*s[1]/2, s[2]/2+.012])))
        curve = UsdGeom.BasisCurves.Define(base.scene.stage, '/World/ActualStairSides')
        curve.CreatePointsAttr(points); curve.CreateCurveVertexCountsAttr([2]*(len(points)//2))
        curve.CreateTypeAttr('linear'); curve.CreateWidthsAttr([.015]); curve.CreateDisplayColorAttr([(1., .05, .05)])
        writer = imageio.get_writer(str(output/'stairs_handoff_1x.mp4'), fps=25, codec='libx264', quality=7)
        base.render(); base.render()  # initialize the render product without advancing physics
        (output/'video_camera.json').write_text(json.dumps(dict(eye=eye.tolist(), target=target.tolist(), fps=25,
            model=args.checkpoint, geometry=args.geometry, column=args.eval_column, case=vi, moving_prefix_s=int(args.moving), raw_physics=True,
            focal_length=float(camera.GetFocalLengthAttr().Get()), horizontal_aperture=float(camera.GetHorizontalApertureAttr().Get()),
            vertical_aperture=float(camera.GetVerticalApertureAttr().Get()), clipping_range=list(camera.GetClippingRangeAttr().Get()))))
    for step in range(round((duration+10)/dt)+1):
        t = step*dt; update_events(base)
        pos, force, over, support, levels, strip = wheel_state(base)
        fall = fallen(base); first = alive & over.all(-1) & torch.isinf(geom_time) & ~fall
        geom_time[first] = t
        ready = complete(base) & alive & torch.isinf(handoff_time) & ~fall
        handoff_time[ready] = t
        if task_api is not None:
            base.rough_handoff_start[ready] = base.episode_length_buf[ready]
        base_policy = torch.isfinite(handoff_time)
        cmd = base.command_manager.get_term('base_velocity').vel_command_b
        cmd[:, 2] = args.yaw_rate if 1. <= t < 3. else 0.
        if args.pulse_fraction>=0:
            trigger=(base.task_rear>=max(1,int(np.ceil(args.pulse_fraction*count)))) & torch.isinf(pulse_start)
            pulse_start[trigger]=t
            phase=t-pulse_start
            first=(phase>=0)&(phase<args.pulse_duration)
            second=args.paired_pulse & (phase>=args.pulse_duration+.4)&(phase<2*args.pulse_duration+.4)
            cmd[:,2]=args.yaw_rate*(first.float()-second.float())
        if args.path_feedback:
            # Evaluation-only privileged centerline controller; output is BODY angular z.
            w,x,y,z=robot.data.root_quat_w.unbind(-1)
            roll=torch.atan2(2*(w*x+y*z),1-2*(x*x+y*y))
            pitch=torch.asin((2*(w*y-z*x)).clamp(-1,1))
            yaw=torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
            lateral=(robot.data.root_pos_w-base.scene.env_origins)[:,1]
            desired_heading_rate=(-.8*yaw-.12*lateral).clamp(-.12,.12)
            cmd[:,2]=((desired_heading_rate*torch.cos(pitch)-torch.sin(roll)*robot.data.root_ang_vel_b[:,1])/torch.cos(roll).clamp_min(.5)).clamp(-.12,.12)
        cmd[base_policy, 2] = 0.
        obs = env.get_observations()
        with torch.inference_mode(): action = torch.where(base_policy[:, None], official(obs['policy']), policy(obs))
        torch.testing.assert_close(obs['policy'][:, 6:9], cmd)
        torch.testing.assert_close(obs['policy'][:, 41:57], base.action_manager.action)
        assert torch.isfinite(action).all() and torch.isfinite(obs['critic']).all()
        omega = robot.data.body_ang_vel_w[:, ids]; radius = torch.zeros_like(omega); radius[..., 2] = -.081
        contact_vel = robot.data.body_lin_vel_w[:, ids]+torch.cross(omega, radius, dim=-1)
        slip = contact_vel[..., :2].norm(dim=-1); contact = force[..., 2] > 5
        sat = (robot.data.applied_torque.abs() >= limits*.98).any(-1)
        root = robot.data.root_pos_w-base.scene.env_origins
        extent = wheel_lateral_extent(robot.data.body_quat_w[:, ids])
        far = table(base, 'far').gather(1, strip)
        values = dict(time_s=np.array(t), alive=alive, root=root, root_velocity=robot.data.root_lin_vel_w,
            root_velocity_b=robot.data.root_lin_vel_b, gravity_z=robot.data.projected_gravity_b[:, 2],
            root_quat=robot.data.root_quat_w, root_ang_vel_b=robot.data.root_ang_vel_b,
            wheel_pos=pos, wheel_over=over, wheel_physical_over=over, wheel_supported=support,
            support_steps=base.stairs_support_steps, support_total_steps=base.task_support_total, wheel_force=force, wheel_lateral_extent=extent,
            policy_obs=obs['policy'], raw_action=action, command=cmd, base_policy=base_policy,
            saturated=sat, slip_sq_sum=(slip.square()*contact).sum(-1), contact_count=contact.sum(-1),
            platform_exit=pos[..., 0] > far, fall=fall, rear_level=base.task_rear,
            joint_pos=robot.data.joint_pos[:, base.stairs_joint_ids], joint_vel=robot.data.joint_vel[:, base.stairs_joint_ids],
            cached_joint_pos_target=robot.data.joint_pos_target[:, base.stairs_joint_ids],
            cached_joint_vel_target=robot.data.joint_vel_target[:, base.stairs_joint_ids],
            applied_torque=robot.data.applied_torque[:, base.stairs_joint_ids])
        if args.turn_round:
            video_events+=base.wheel_events.pulse[vi]
            values.update(wheel_quat=robot.data.body_quat_w[:,ids],wheel_velocity=robot.data.body_lin_vel_w[:,ids],
                wheel_angular_velocity=omega,wheel_level=levels,wheel_tread_support=base.wheel_events.support,
                wheel_event=base.wheel_events.pulse,alternate_event=base.wheel_events.alternate,
                wheel_clearance_latched=base.wheel_events.clear,wheel_airborne_latched=base.wheel_events.armed)
        if args.substep_diagnostics:
            values.update(physics_force=torch.stack(substeps['force'],dim=1) if substeps['force'] else force[:,None].expand(-1,base.cfg.decimation,-1,-1),
                physics_torque=torch.stack(substeps['torque'],dim=1) if substeps['torque'] else values['applied_torque'][:,None].expand(-1,base.cfg.decimation,-1))
            assert values['physics_force'].shape[1]==base.cfg.decimation
            substeps={'force':[],'torque':[]}
        for k, v in values.items(): records.setdefault(k, []).append(v.detach().cpu().numpy().copy() if isinstance(v, torch.Tensor) else v)
        if writer is not None and bool(alive[vi]):
            for name,hit in (('tire_touch',((pos[vi,:,1]-extent[vi]<=ymin)|(pos[vi,:,1]+extent[vi]>=ymax)).any()),
                ('center_exit',((pos[vi,:,1]<ymin)|(pos[vi,:,1]>ymax)).any()),('fall',fall[vi])):
                if bool(hit):video_event_times.setdefault(name,t)
        if writer is not None and step % 2 == 0 and bool(alive[vi]):
            im = Image.fromarray(base.render()); draw = ImageDraw.Draw(im)
            quat = robot.data.root_quat_w[vi]; w,x,y,z = quat.tolist()
            yaw = np.degrees(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
            margin = float(torch.minimum(pos[vi, :, 1]-extent[vi]-ymin, ymax-pos[vi, :, 1]-extent[vi]).min())
            draw.rectangle((0, 0, 960, 127), fill=(8, 12, 16))
            lines = [f'{Path(args.checkpoint).name} case{vi} | {count} steps {height:.3f}m | 1x physical rollout',
                f't={t:.2f}s cmd=(0.35,0,{float(cmd[vi,2]):+.2f}) vx={float(robot.data.root_lin_vel_b[vi,0]):.3f} yaw={yaw:+.1f} y={float(root[vi,1]):+.3f} margin={margin:.3f}',
                f'rear level={int(base.task_rear[vi])}/{count} geometry={float(geom_time[vi]):.2f}s base handoff={float(handoff_time[vi]):.2f}s',
                f'valid lift-clear-load FL/FR/HL/HR={video_events.tolist()} | red lines: modeled side boundaries',
                'first events: '+', '.join(f'{key}={video_event_times[key]:.2f}s' if key in video_event_times else key+'=none' for key in ('tire_touch','center_exit','fall'))]
            for j, line in enumerate(lines): draw.text((8, 5+24*j), line, fill=(240, 240, 240))
            writer.append_data(np.asarray(im))
        alive &= ~fall & (t < handoff_time+2.-1e-9)
        alive &= ~(torch.isinf(handoff_time) & ((t >= geom_time+8.) | (t >= duration)))
        if not alive.any(): break
        with torch.inference_mode(): obs, reward, done, _ = env.step(action)
        assert not done.any() and torch.isfinite(reward).all()
        torch.testing.assert_close(obs['policy'][:, 41:57], action.clamp(-100, 100))
    if writer is not None: writer.close()
    if args.substep_diagnostics:base.scene.update=original_scene_update
    data = {k: np.asarray(v) for k,v in records.items()}; np.savez_compressed(output/'rollout.npz', **data)
    report = rollout_metrics(data, .35, 2.)
    t = data['time_s']; dt = t[1]-t[0]
    for i, row in enumerate(report['rows']):
        active = data['alive'][:, i]; first = lambda mask: int(np.flatnonzero(mask)[0]) if mask.any() else None
        hi = first(data['base_policy'][:, i] & active); fi = first(data['fall'][:, i] & active)
        end = first(t >= t[hi]+2.-1e-9) if hi is not None else None
        row['handoff_survived_2s'] = bool(end is not None and active[end] and (fi is None or fi > end))
        row['last_support_ready'] = hi is not None
        margin = np.minimum(data['wheel_pos'][:, i, :, 1]-data['wheel_lateral_extent'][:, i]-ymin,
                            ymax-data['wheel_pos'][:, i, :, 1]-data['wheel_lateral_extent'][:, i])
        row['minimum_tire_margin_m'] = float(margin[active].min())
        si = first(((data['wheel_pos'][:,i,:,1] < ymin) | (data['wheel_pos'][:,i,:,1] > ymax)).any(-1) & active)
        row['tire_edge_time_s'] = float(t[first((margin <= 0).any(-1)&active)]) if ((margin <= 0).any(-1)&active).any() else None
        row['side_exit_time_s'] = float(t[si]) if si is not None else None
        rear = int(data['rear_level'][np.flatnonzero(active)[-1], i])
        x = data['root'][:, i, 0]; tail = x[active][-round(6/dt):]
        stuck = not row['last_support_ready'] and len(tail) >= round(6/dt) and np.ptp(tail) < .08 and fi is None
        row['failure_class'] = ('side_exit_without_fall' if si is not None and fi is None else
            'side_exit_then_fall' if si is not None and fi is not None and si < fi else
            'top_far_edge_fall' if row['fall_after_platform_exit'] else 'internal_fall' if fi is not None else
            ('first_stall' if rear == 0 else 'last_stall' if rear >= count-1 else 'mid_stall') if stuck else
            'success' if row['handoff_survived_2s'] else 'support_or_timeout')
        pulse = active & (t >= 1.) & (t < 3.)
        row['pulse_mean_wz'] = float(data['root_ang_vel_b'][pulse, i, 2].mean())
        row['pulse_yaw_rate_error'] = float(np.sqrt(np.mean((data['root_ang_vel_b'][pulse, i, 2]-data['command'][pulse, i, 2])**2)))
    good = [r for r in report['rows'] if r['handoff_survived_2s']]
    report.update(checkpoint=args.checkpoint, geometry=args.geometry, count=count, height=height,
        moving_entry=args.moving, entry_yaw_offset=args.entry_yaw_offset, yaw_rate=args.yaw_rate,
        width=ymax-ymin, duration_limit_s=duration, handoff_survived_2s=len(good),
        last_support_ready=sum(r['last_support_ready'] for r in report['rows']),
        completed_mean_vx=float(np.mean([r['ascent']['mean_vx_m_s'] for r in good])) if good else None,
        all_mean_vx=float(np.mean([r['ascent']['mean_vx_m_s'] for r in report['rows']])),
        failures={name: sum(r['failure_class']==name for r in report['rows']) for name in set(r['failure_class'] for r in report['rows'])})
    (output/'metrics.json').write_text(json.dumps(report, indent=2))
    if args.turn_round:
        from s10_stairs_task_diagnostics import analyze
        analyze(data,base.task_geometries[args.eval_stage][args.eval_column],output)
    print('STAIRS_TASK_EVALUATION', json.dumps({k:v for k,v in report.items() if k!='rows'}), flush=True)
