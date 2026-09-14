"""Geometry-only upstairs curriculum. No motion file, reference pose, or action labels."""
import copy
import json
from pathlib import Path

import numpy as np
import torch

from s10_stairs_reference import POLICY_JOINT_NAMES, WHEEL_RADIUS, extend_top_platform

# Height, count; then matched targets, entrance variation, moving entry, physics.
STAGES = [(0.09, 4), (0.09, 6), (0.12, 6), (0.16, 6), (0.16, 10),
          (None, None), (None, None), (None, None), (None, None)]


def load_geometry(folder):
    folder = Path(folder)
    fit, = json.loads((folder / 'fitted_flights.json').read_text())
    assert fit['direction'] == 'stairs_up'
    yaw = fit['yaw_rad']; c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    boxes = json.loads((folder / 'terrain_boxes.json').read_text())
    for b in boxes:
        assert abs(b['yaw'] - yaw) < 1e-6 and min(b['size']) > 0
        p = (np.array(b['pos']) - fit['origin_m']) @ rotation
        p[2] -= fit['parameters'][1]
        b.update(pos=p.tolist(), yaw=0.)
    return dict(name=folder.name, count=fit['count'], height=fit['parameters'][2],
                tread=fit['parameters'][3], slope=fit['parameters'][4:6],
                boxes=extend_top_platform(boxes, fit['count'], 10.))


def level_boxes(geometry, level):
    return sorted((b for b in geometry['boxes'] if b['name'].split('_')[1] == f'Step{level}'),
                  key=lambda b: b['pos'][1])


def procedural(template, height, count, tread=None):
    g = copy.deepcopy(template); g.update(height=height, count=count, tread=tread or template['tread'])
    strips = level_boxes(template, 1); boxes = []
    for j, b in enumerate(strips):
        edge = b['pos'][0] - b['size'][0] / 2
        for k in range(count + 1):
            x = -3. if k == 0 else edge + (k - 1) * g['tread']
            length = edge + 3. if k == 0 else (g['tread'] if k < count else 12.)
            z = k * height
            boxes.append(dict(name=f'Task_Step{k}_{j}', pos=[x + length/2, b['pos'][1], (z-.2)/2],
                              size=[length, b['size'][1], z+.2], yaw=0.))
    g['boxes'] = boxes
    return g


def curriculum_geometries(folder):
    originals = [load_geometry(Path(folder) / name) for name in ('145331_flight2', '145331_flight3')]
    return [[procedural(originals[0], h, n) if h is not None else copy.deepcopy(g)
             for g in originals] for h, n in STAGES]


def geometry_table(g):
    rows = [level_boxes(g, k) for k in range(1, g['count']+1)]
    assert all(len(r) == len(rows[0]) for r in rows)
    y = np.array([b['pos'][1] for b in rows[0]])
    widths = np.array([b['size'][1] for b in rows[0]])
    assert np.allclose(widths, widths[0]) and np.allclose(np.diff(y), widths[0], atol=1e-6)
    edges = np.full((14, len(y)), 1e5)
    for k, row in enumerate(rows):
        edges[k] = [b['pos'][0]-b['size'][0]/2 for b in row]
    tops = rows[-1]
    return dict(edges=edges.tolist(), ymin=float(y[0]-widths[0]/2),
                ymax=float(y[-1]+widths[-1]/2), strip_width=float(widths[0]),
                far=[b['pos'][0]+b['size'][0]/2 for b in tops],
                entry_x=float(edges[0, len(y)//2]-.75), count=g['count'], height=g['height'])


def point_levels(points, edges, ymin, ymax, strip_width, radius=0.):
    """Actual piecewise-constant strip boundaries, shared by scan, reward and evaluation."""
    strip = ((points[..., 1]-ymin[:, None])/strip_width[:, None]).floor().long().clamp(0, edges.shape[-1]-1)
    selected = edges.gather(2, strip[:, None, :].expand(-1, edges.shape[1], -1)).transpose(1, 2)
    over = points[..., 0, None]-radius > selected + (0.02 if radius else 0.)
    inside = (points[..., 1] >= ymin[:, None]) & (points[..., 1] <= ymax[:, None])
    return over.sum(-1)*inside, strip


def rear_completion(levels, wheel_z, force_z, height, gravity_z, previous):
    candidate = levels[:, 2:].amin(-1)
    on_surface = ((wheel_z[:, 2:]-WHEEL_RADIUS-levels[:, 2:]*height[:, None]).abs() < .055).all(-1)
    valid = (force_z[:, 2:] > 5).all(-1) & on_surface & (gravity_z < -.75)
    reached = torch.where(valid, candidate, previous)
    highest = torch.maximum(previous, reached)
    return highest, highest-previous


class WheelCrossingEvents:
    """50 Hz conservative tread events; net forces cannot identify an exact contact point."""
    def __init__(self, n, device):
        self.level = torch.zeros(n, 4, dtype=torch.long, device=device)
        self.off = torch.zeros_like(self.level)
        self.land = torch.zeros_like(self.level)
        self.support_run = torch.zeros_like(self.level)
        self.armed = torch.zeros_like(self.level, dtype=torch.bool)
        self.clear = torch.zeros_like(self.armed)
        self.last_time = torch.full((n, 4, 15), -100., device=device)
        self.pulse = torch.zeros_like(self.armed)
        self.alternate = torch.zeros(n, 2, dtype=torch.bool, device=device)
        self.support = torch.zeros_like(self.armed)

    def reset(self, ids):
        for name in ('level', 'off', 'land', 'support_run', 'armed', 'clear', 'pulse', 'alternate', 'support'):
            getattr(self, name)[ids] = 0
        self.last_time[ids] = -100.

    def step(self, pos, force, levels, center_levels, heights, time_s, active):
        bottom = pos[..., 2]-WHEEL_RADIUS
        self.support = (force[..., 2] > 10.) & ((bottom-levels*heights[:, None]).abs() < .025)
        self.support_run = torch.where(self.support, self.support_run+1, 0)
        # Remember actual starting tread; a clear/load event is still required for credit.
        self.off = torch.where(force.norm(dim=-1) < 3., self.off+1, 0)
        self.armed |= (self.off >= 2) & (self.support_run == 0) & (self.last_time[..., 0] > -99.)
        self.last_time[..., 0] = torch.where(self.support_run >= 3, time_s[:, None], self.last_time[..., 0])
        other_support = self.support.sum(-1)[:, None]-self.support.long()
        self.clear |= self.armed & (center_levels == self.level+1) & (bottom >= (self.level+1)*heights[:, None]+.008) & (other_support >= 2)
        landed = self.armed & self.clear & (levels == self.level+1) & self.support & (other_support >= 2)
        self.land = torch.where(landed, self.land+1, 0)
        target = levels.clamp(0, 14)
        previous = self.last_time.gather(2, target[..., None])[..., 0]
        self.pulse = (self.land >= 3) & (previous < -99.) & active[:, None]
        new_time = torch.where(self.pulse, time_s[:, None], previous)
        self.last_time.scatter_(2, target[..., None], new_time[..., None])
        pair = torch.tensor([1, 0, 3, 2], device=pos.device)
        peer_time = self.last_time[:, pair].gather(2, target[..., None])[..., 0]
        lag = time_s[:, None]-peer_time
        stagger = self.pulse & (lag >= .08) & (lag <= 1.5)
        self.alternate = stagger.reshape(-1, 2, 2).any(-1)
        # End a attempt after higher-tread loading, even if it lacked clearance.
        advanced = (self.support_run >= 3) & (levels > self.level)
        settled_back = (self.support_run >= 3) & (levels == self.level)
        self.level = torch.where(advanced, levels, self.level)
        self.armed &= ~(advanced | settled_back)
        self.clear &= ~(advanced | settled_back)
        return .00625*self.pulse.sum(-1)+.0125*self.alternate.sum(-1)


def check():
    edges = torch.tensor([[[.75, .85], [1.32, 1.42]]])
    p = torch.tensor([[[1., -.5, .2], [1., .5, .2], [.9, -.5, .2], [.9, .5, .2]]])
    levels, _ = point_levels(p, edges, torch.tensor([-1.]), torch.tensor([1.]), torch.tensor([1.]), .081)
    assert levels.tolist() == [[1, 1, 1, 0]]
    prev = torch.tensor([0]); z = torch.full((1, 4), .181); force = torch.full((1, 4), 20.)
    reached, pulse = rear_completion(torch.ones(1, 4, dtype=torch.long), z, force, torch.tensor([.1]), torch.tensor([-1.]), prev)
    assert pulse.item() == 1
    assert rear_completion(torch.ones(1, 4, dtype=torch.long), z, force, torch.tensor([.1]), torch.tensor([-1.]), reached)[1].item() == 0
    assert rear_completion(torch.ones(1, 4, dtype=torch.long), z+.2, force*0, torch.tensor([.1]), torch.tensor([-1.]), prev)[1].item() == 0
    print('STAIRS_TASK_CPU_CHECK_PASSED')


if __name__ == '__main__':
    check()
