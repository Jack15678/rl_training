"""Fixed 80--120% velocity acceptance and sustained body/foot-layout turning."""
import numpy as np


def cases():
    result = [("stop", (0., 0., 0.))]
    for axis, name, speeds in ((0, "vx", (.25, .5, 1., 2.)), (1, "vy", (.25, .5, 1.)), (2, "yaw", (.25, .5, 1.))):
        for speed in speeds:
            for sign in (-1, 1):
                command = [0., 0., 0.]
                command[axis] = sign*speed
                result.append((f"{name}_{sign*speed:+g}", tuple(command)))
    for sx in (-1, 1):
        for sy in (-1, 1):
            result += [(f"xy_{sx}_{sy}", (.5*sx, .25*sy, 0.)),
                       (f"x_yaw_{sx}_{sy}", (.5*sx, 0., .5*sy)),
                       (f"y_yaw_{sx}_{sy}", (0., .25*sx, .5*sy)),
                       (f"xyz_{sx}_{sy}", (.5*sx, .25*sy, .5*sy))]
    return result


def wheel_layout_heading(wheel_xy):
    centered = wheel_xy-wheel_xy.mean(axis=-2, keepdims=True)
    reference = centered[0]
    cross = (reference[..., 0]*centered[..., 1]-reference[..., 1]*centered[..., 0]).sum(axis=-1)
    dot = (reference*centered).sum(axis=(-2, -1))
    return np.unwrap(np.arctan2(cross, dot), axis=0)


def score(time, velocity, yaw, wheel_xy, valid, target):
    """Every 2 s window from 5 to 33 s must track; foot-layout yaw rejects planted torsion."""
    target = np.asarray(target)
    active = target != 0
    yaw = np.unwrap(yaw)
    layout = wheel_layout_heading(wheel_xy)
    windows = []
    for start in np.arange(5., 33., 2.):
        mask = (time >= start-1e-6) & (time < start+2.-1e-6)
        ids = np.flatnonzero(mask)
        complete = bool(len(ids) >= 99 and valid[mask].all())
        mean = velocity[mask].mean(0)
        rmse = np.sqrt(((velocity[mask]-target)**2).mean(0))
        ratio = mean[active]/target[active]
        passed = complete and bool(np.all((ratio >= .8) & (ratio <= 1.2)))
        passed &= bool(np.all(rmse[~active] <= .05))
        duration = time[ids[-1]]-time[ids[0]]
        heading_ratio = layout_ratio = None
        sustained = True
        if target[2]:
            heading_ratio = float((yaw[ids[-1]]-yaw[ids[0]])/(target[2]*duration))
            layout_ratio = float((layout[ids[-1]]-layout[ids[0]])/(target[2]*duration))
            sustained = .8 <= heading_ratio <= 1.2 and layout_ratio >= .5
        windows.append(dict(window=[float(start), float(start+2)], complete=complete,
            velocity=mean.tolist(), rmse=rmse.tolist(), active_axis_ratios=ratio.tolist(),
            heading_ratio=heading_ratio, foot_layout_ratio=layout_ratio,
            velocity_pass=bool(passed), sustained_turn_pass=bool(sustained)))
    moving = (time >= 5.-1e-6) & (time < 33.-1e-6)
    return dict(target=target.tolist(), windows=windows,
        velocity_pass=all(w['velocity_pass'] for w in windows),
        sustained_turn_pass=all(w['sustained_turn_pass'] for w in windows),
        passed=all(w['velocity_pass'] and w['sustained_turn_pass'] for w in windows),
        mean_velocity=velocity[moving].mean(0).tolist(),
        rmse=np.sqrt(((velocity[moving]-target)**2).mean(0)).tolist(),
        body_yaw_travel=float(yaw[moving][-1]-yaw[moving][0]),
        foot_layout_yaw_travel=float(layout[moving][-1]-layout[moving][0]))


if __name__ == '__main__':
    t = np.arange(0., 38., .02)
    q = np.array([[.3, .2], [.3, -.2], [-.3, .2], [-.3, -.2]])
    theta = .5*t
    rotation = np.stack((np.cos(theta), -np.sin(theta), np.sin(theta), np.cos(theta)), -1).reshape(-1, 2, 2)
    feet = np.einsum('tij,fj->tfi', rotation, q)
    v = np.tile([0., 0., .5], (len(t), 1))
    ok = np.ones(len(t), bool)
    assert score(t, v, theta, feet, ok, [0., 0., .5])['passed']
    planted = np.broadcast_to(q, feet.shape)
    assert not score(t, v, theta, planted, ok, [0., 0., .5])['passed']
    stopped = theta.clip(max=2.)
    assert not score(t, v, stopped, feet, ok, [0., 0., .5])['passed']
    v[:, 2] = .39
    assert not score(t, v, theta, feet, ok, [0., 0., .5])['passed']
    assert np.allclose(wheel_layout_heading(feet+np.stack((t, t*.3), -1)[:, None]), theta)
    print('PHASE_ACCEPTANCE_CHECK_PASSED')
