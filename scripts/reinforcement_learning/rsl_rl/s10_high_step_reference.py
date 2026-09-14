"""U2 measured-state soft reference; it contains no original controller actions."""
import json
import re
from pathlib import Path

import numpy as np
import torch

from s10_stairs_reference import POLICY_JOINT_NAMES, joint_mapping


class LedgeReference:
    def __init__(self, folder, device="cpu"):
        self.folder = Path(folder)
        self.config = json.loads((self.folder / "configuration.json").read_text(encoding="utf-8"))
        self.alignment = json.loads((self.folder / "selected_alignment.json").read_text(encoding="utf-8"))
        if self.config["id"] != "150146_U2" or self.config["mode"] != "up":
            raise ValueError("This experiment accepts only ascent U2")
        self.order = joint_mapping(self.alignment["joint_names"], list(POLICY_JOINT_NAMES))
        with np.load(self.folder / "reference.npz", allow_pickle=False) as data:
            t = data["time_s"]
            if not np.isfinite(t).all() or not np.all(np.diff(t) > 0):
                raise ValueError("Invalid source clock")
            self.start, self.end = float(t[0]), float(t[-1])
            self.time = torch.tensor(t, dtype=torch.float64, device=device)
            self.values = {
                "q": torch.tensor(data["joint_position"][:, self.order], dtype=torch.float32, device=device),
                "dq": torch.tensor(data["joint_velocity"][:, self.order], dtype=torch.float32, device=device),
                "quat": torch.tensor(data["base_quaternion_wxyz"], dtype=torch.float32, device=device),
            }
            self.initial_gyro = data["initial_gyro"].copy()
        if abs(self.start-self.config["start"]) > 1e-5 or abs(self.end-self.config["end"]) > 1e-5:
            raise ValueError("Source interval differs from configuration")
        if any(not torch.isfinite(v).all() for v in self.values.values()):
            raise ValueError("Nonfinite reference")
        if (self.values["quat"].norm(dim=-1)-1).abs().max() > 1e-3:
            raise ValueError("Quaternion must be normalized wxyz")
        self.delay = float(self.alignment["action_delay_s"])
        self.boxes = []
        usda = (self.folder / "selected_terrain.usda").read_text(encoding="utf-8")
        # ponytail: parser is limited to this package's two exported collision cubes; use USD API for new schemas.
        for name, block in re.findall(r'def Cube "([^"]+)"[^\{]*\{([^}]+)\}', usda):
            def vector(key):
                match = re.search(r'xformOp:'+key+r' = \(([^)]+)\)', block)
                if not match:
                    raise ValueError("Missing cube transform")
                return np.fromstring(match[1], sep=",")
            yaw = float(re.search(r'xformOp:rotateZ = ([\d.eE+\-]+)', block)[1]) * np.pi/180
            self.boxes.append(dict(name=name, pos=vector("translate"), size=vector("scale"), yaw=yaw))
        if {b["name"] for b in self.boxes} != {"Ground", "MatchedLedge"}:
            raise ValueError("Unexpected terrain schema")
        self.box = next(b for b in self.boxes if b["name"] == "MatchedLedge")
        normal = np.array([np.cos(self.box["yaw"]), np.sin(self.box["yaw"])])
        edge = self.box["pos"][:2] @ normal - self.box["size"][0]/2
        if not np.allclose(normal, self.alignment["edge_normal_xy"], atol=1e-6) or abs(edge-self.alignment["edge_horizontal_distance_m"]) > 1e-6:
            raise ValueError("USDA/alignment disagree; never add distance correction twice")

    def query(self, elapsed, delayed=True):
        source = elapsed.to(self.time) + self.start - (self.delay if delayed else 0.)
        valid = (source >= self.start) & (source <= self.end)
        j = torch.searchsorted(self.time, source).clamp(1, len(self.time)-1)
        i = j-1
        alpha = ((source-self.time[i])/(self.time[j]-self.time[i])).float().clamp(0, 1)[:, None]
        out = {}
        for key, data in self.values.items():
            a, b = data[i], data[j]
            if key == "quat":
                b = torch.where((a*b).sum(-1, keepdim=True) < 0, -b, b)
            out[key] = torch.lerp(a, b, alpha)
            if key == "quat":
                out[key] = torch.nn.functional.normalize(out[key], dim=-1)
        out["valid"] = valid
        return out

    def manifest(self):
        return {"configuration": self.config, "alignment": self.alignment,
                "source_interval_s": [self.start, self.end], "policy_joint_names": list(POLICY_JOINT_NAMES),
                "source_to_policy_columns": self.order, "source_frequency_hz": 200,
                "sdk_direction_offset_already_applied": True, "quaternion_order": "wxyz",
                "training_ready": False, "usage": "unconfirmed state soft reference, user-authorized simulation",
                "original_action_labels": False, "geometry": "supplied 3m-deep simulation platform, not measured short platform",
                "observation": "174D ideal raycast simulation baseline; no real lidar validation"}


def stable_mask(speed, angular_speed, tilt, supported, margin):
    return (speed < .05) & (angular_speed < .1) & (tilt < np.deg2rad(10)) & supported.all(-1) & (margin > 0)


def hold_counter(previous, good, dt):
    return torch.where(good, previous+dt, torch.zeros_like(previous))


def contact_load(force_history, nonwheel_ids, physics_dt, control_substeps):
    """Per-body normal-force load: instantaneous peak and scalar impulse over the supplied history."""
    loads = force_history[:, :, nonwheel_ids].norm(dim=-1)
    peak = loads[:, :control_substeps].amax(dim=(1, 2))
    width = min(round(.05/physics_dt), loads.shape[1])
    cumulative = torch.cat((torch.zeros_like(loads[:, :1]), loads.cumsum(1)), 1)
    impulse = ((cumulative[:, width:]-cumulative[:, :-width])*physics_dt).amax(dim=(1, 2))
    return peak, impulse


def progress_phase(clock, progress, reference_progress, reference_time):
    """Cap the clock by validated simulated progress; 0.6 s covers the measured 0.512 s stationary lift interval."""
    distance = reference_progress.cummax(0).values
    j = torch.searchsorted(distance, progress).clamp(1, len(distance)-1)
    alpha = ((progress-distance[j-1])/(distance[j]-distance[j-1]).clamp_min(1e-6)).clamp(0, 1)
    phase = torch.lerp(reference_time[j-1], reference_time[j], alpha)
    return torch.minimum(clock, phase+.6)


def support_progress(previous_best, count):
    return torch.maximum(previous_best, count), (count-previous_best).clamp_min(0)


def upward_step_command(heights, ray_x):
    """Only an ascending front surface requests approach; the far drop must request stop."""
    front = heights[:, ray_x > .6].mean(-1)
    rear = heights[:, ray_x < -.25].mean(-1)
    return .25*((front-rear) > .15).float()
