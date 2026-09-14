"""State-only S10 stair references. No action labels or reconstructed contacts."""
import json
import copy
from pathlib import Path

import numpy as np
import torch


# Exporter uses the SDK/MJCF actuator order, but has already applied direction/offset.
SOURCE_JOINT_NAMES = tuple(f"{leg}_{joint}_joint" for leg in ("fl", "fr", "hl", "hr")
                           for joint in ("hipx", "hipy", "knee", "wheel"))
POLICY_JOINT_NAMES = tuple(n for n in SOURCE_JOINT_NAMES if "wheel" not in n) + tuple(
    n for n in SOURCE_JOINT_NAMES if "wheel" in n)
WHEEL_RADIUS = 0.081


def joint_mapping(source, target):
    if len(set(source)) != len(source) or set(source) != set(target):
        raise ValueError("Joint names must be unique and match the S10 joint set")
    return [source.index(name) for name in target]


def valid_intervals(time, valid, max_gap=0.05):
    """Inclusive index intervals; never delete an invalid row and join its neighbours."""
    starts = np.flatnonzero(valid & np.r_[True, ~valid[:-1] | (np.diff(time) > max_gap)])
    ends = np.flatnonzero(valid & np.r_[~valid[1:] | (np.diff(time) > max_gap), True])
    return [(int(a), int(b)) for a, b in zip(starts, ends) if b > a]


def quat_product(a, b):
    w1, v1 = a[..., :1], a[..., 1:]
    w2, v2 = b[..., :1], b[..., 1:]
    return np.concatenate((w1*w2-(v1*v2).sum(-1, keepdims=True),
                           w1*v2+w2*v1+np.cross(v1, v2)), axis=-1)


def normalized_scores(q, ref_q, quat, ref_quat, wheels, ref_wheels, xy, ref_xy, xy_lateral_only=False):
    """Dimensionless errors before dataset quality weights; absolute Z is absent."""
    leg = torch.exp(-((q-ref_q)/0.45).square().mean(-1))
    angle = 2 * torch.acos((quat*ref_quat).sum(-1).abs().clamp(0, 1))
    orientation = torch.exp(-(angle/0.35).square())
    wheel = torch.exp(-((wheels-ref_wheels)/8.0).square().mean(-1))
    route_error=(xy-ref_xy)/0.8
    if xy_lateral_only:
        route_error=route_error*route_error.new_tensor([0.,1.])
    route = torch.exp(-route_error.square().mean(-1))
    return torch.stack((leg, orientation, wheel, route), -1)


def handoff_ready(over, supported, gravity_z, velocity, tilt_rate):
    stable = (gravity_z < -0.94) & (velocity[:,2].abs()<0.2) & (velocity[:,1].abs()<0.25)
    stable &= tilt_rate.norm(dim=-1)<1.0
    return over.all(-1) & supported[:,2:].all(-1) & (supported.sum(-1)>=3) & stable


def handoff_support_score(over, supported, gravity_z):
    # Only the last-edge support transition, not a platform-driving objective.
    return over.all(-1) * (supported[:,2:].float().sum(-1) + (supported.sum(-1)>=3).float()
                          + torch.exp(-((gravity_z+1)/0.06).square()))


def forward_progress_score(world_vx, world_command_x):
    return torch.minimum(world_vx.clamp(-.5,.8),world_command_x.clamp(0,.8))


def longitudinal_speed_cost(body_vx, command_vx, tolerance=.10):
    """Dimensionless dead-band Huber cost; short step accelerations remain possible."""
    error=((body_vx-command_vx).abs()-tolerance).clamp_min(0)/command_vx.abs().clamp_min(.20)
    return torch.where(error<=1,error.square(),2*error-1)


def student_storage_view(storage, valid, normalize=True):
    """Reuse native feedforward PPO batches over student transitions only, after GAE."""
    view=copy.copy(storage)
    mask=valid.flatten()
    if not mask.any():
        raise ValueError("No student transitions in this rollout")
    for name in ('observations','actions','values','returns','actions_log_prob','rewards','dones'):
        setattr(view,name,getattr(storage,name).flatten(0,1)[mask].unsqueeze(0))
    view.distribution_params=tuple(p.flatten(0,1)[mask].unsqueeze(0) for p in storage.distribution_params)
    view.advantages=view.returns-view.values
    if normalize:
        view.advantages=(view.advantages-view.advantages.mean())/(view.advantages.std()+1e-8)
    view.num_transitions_per_env=1
    view.num_envs=int(mask.sum())
    return view


def extend_top_platform(boxes, count, extension):
    """Extend only the far side: last-step entry, height and strip curvature stay fixed."""
    if not np.isfinite(extension) or extension < 0:
        raise ValueError("Platform extension must be finite and nonnegative")
    result = copy.deepcopy(boxes)
    for box in result:
        if box["name"].split("_")[1] == f"Step{count}":
            box["pos"][0] += extension/2
            box["size"][0] += extension
    return result


def extend_lateral_support(boxes, strips):
    """Diagnostic edge-strip continuation; original collision boxes stay byte-for-byte intact."""
    if not isinstance(strips, int) or not 0 <= strips <= 8:
        raise ValueError("Diagnostic extension accepts 0..8 extra strips per side")
    result = copy.deepcopy(boxes)
    for level in sorted({b["name"].split("_")[1] for b in boxes}):
        row = [b for b in boxes if b["name"].split("_")[1] == level]
        for sign in (-1, 1):
            edge = max(row, key=lambda b: sign*b["pos"][1])
            for i in range(1, strips+1):
                extra = copy.deepcopy(edge)
                extra["name"] += f"_Diagnostic{sign}_{i}"
                extra["pos"][1] += sign*i*edge["size"][1]
                result.append(extra)
    return result


def entry_case_jitter(case_ids):
    jitter = ((case_ids[:,None]*case_ids.new_tensor([1,3,7,11,13,17]))%37)/18.-1.
    jitter[case_ids==0] = 0.
    return jitter


def wheel_lateral_extent(quat):
    """URDF cylinder support function along world Y; body-local axle is Y, half width .0185 m."""
    w,x,y,z = quat.unbind(-1)
    axle_y = (1-2*(x*x+z*z)).clamp(-1,1)
    return WHEEL_RADIUS*torch.sqrt((1-axle_y.square()).clamp_min(0)) + .0185*axle_y.abs()


def physical_wheel_over(pos, boxes, count, top_height):
    """Geometric crossing on the actual top strips; old safety corridor is separate."""
    tops=[b for b in boxes if b["name"].split("_")[1]==f"Step{count}"]
    centers=pos.new_tensor([b["pos"] for b in tops]); sizes=pos.new_tensor([b["size"] for b in tops])
    nearest=(pos[...,1,None]-centers[:,1]).abs().argmin(-1)
    c,s=centers[nearest],sizes[nearest]
    return ((pos[...,0]-WHEEL_RADIUS>c[...,0]-s[...,0]/2+.02)
            & ((pos[...,1]-c[...,1]).abs()<=s[...,1]/2+1e-5)
            & (pos[...,2]-WHEEL_RADIUS>=top_height-.055))


def rollout_metrics(data, command_x, post_seconds=2.):
    """Score ascent, finite top observation and optional takeover separately at 50 Hz."""
    t=np.asarray(data["time_s"]); dt=float(np.median(np.diff(t)))
    n=data["wheel_over"].shape[1]
    commands=np.broadcast_to(np.asarray(command_x), (n,))
    rows=[]
    def first(mask):
        ids=np.flatnonzero(mask)
        return int(ids[0]) if len(ids) else None
    def longest(mask):
        edges=np.diff(np.r_[False,mask,False].astype(int))
        return float(max(np.flatnonzero(edges==-1)-np.flatnonzero(edges==1),default=0)*dt)
    for i in range(n):
        active=data["alive"][:,i].astype(bool) if "alive" in data else np.ones(len(t),bool)
        fall=(data["gravity_z"][:,i]>-0.5)
        if "fall" in data: fall=data["fall"][:,i].astype(bool)
        fi=first(fall & active)
        before_fall=(np.arange(len(t)) <= (fi if fi is not None else len(t))) & active
        geom=first(data.get("wheel_physical_over",data["wheel_over"])[:,i].all(-1)&before_fall&~fall)
        legacy_geom=first(data["wheel_over"][:,i].all(-1)&before_fall&~fall)
        # Recorded 50 Hz boundaries can differ by floating-point roundoff (6.1+2 != 8.1).
        end=first(t>=t[geom]+post_seconds-1e-9) if geom is not None else None
        top=(t>=t[geom])&(t<=t[geom]+post_seconds+1e-9)&before_fall if geom is not None else np.zeros(len(t),bool)
        ascent=before_fall & (t<=t[geom] if geom is not None else np.ones(len(t),bool))
        support=data["wheel_supported"][:,i]
        physical=(support[:,2:].all(-1)&(support.sum(-1)>=3))
        passed=first((data["support_steps"][:,i]>=round(.3/dt)) & before_fall)
        exit_id=first(data["platform_exit"][:,i].any(-1)&active) if "platform_exit" in data else None
        row={"env":i,"command_m_s":float(commands[i]),"geometric_complete":geom is not None,
             "legacy_corridor_geometric_complete":legacy_geom is not None,
             "geometric_time_s":float(t[geom]) if geom is not None else None,
             "fall_before_geometry":fi is not None and (geom is None or fi<geom),
             "fall_time_s":float(t[fi]) if fi is not None else None,
             "top_window_s":post_seconds,"top_window_complete":bool(end is not None and active[end] and (fi is None or fi>end)),
             "top_window_fall":bool(geom is not None and fi is not None and t[fi]<=t[geom]+post_seconds),
             "continuous_support_0p3":bool(passed is not None and (geom is not None and t[passed]<=t[geom]+post_seconds)),
             "support_time_s":float(t[passed]) if passed is not None else None,
             "max_continuous_support_s":float(data["support_steps"][top,i].max(initial=0)*dt),
             "top_rear_and_three_support_fraction":float(physical[top].mean()) if top.any() else None,
             "platform_exit_time_s":float(t[exit_id]) if exit_id is not None else None,
             "fall_after_platform_exit":bool(fi is not None and exit_id is not None and geom is not None and geom<=exit_id<fi),
             "geometry_vx_world_m_s":float(data["root_velocity"][geom,i,0]) if geom is not None else None}
        vx=data.get("root_velocity_b",data["root_velocity"])[:,i,0]
        row["speed_frame"]="body" if "root_velocity_b" in data else "world (historical)"
        row["geometry_vx_body_m_s"]=float(vx[geom]) if geom is not None and "root_velocity_b" in data else None
        for name,mask in (("ascent",ascent),("top",top)):
            if not mask.any(): continue
            v=vx[mask]; error=v-commands[i]
            width=min(round(.5/dt),len(v))
            smooth=np.convolve(error,np.ones(width)/width,mode="valid")
            row[name]={"mean_vx_m_s":float(v.mean()),"speed_mae_m_s":float(abs(error).mean()),
                "speed_rmse_0p5s_m_s":float(np.sqrt(np.mean(smooth**2))),
                "overspeed_seconds":float((error>.15).sum()*dt),
                "longest_overspeed_s":longest(error>.15),
                "peak_tilt_rad":float(np.arccos(np.clip(-data["gravity_z"][mask,i],-1,1)).max())}
            if "saturated" in data:
                row[name]["saturation_fraction"]=float(data["saturated"][mask,i].mean())
                row[name]["slip_rms_m_s"]=float(np.sqrt(data["slip_sq_sum"][mask,i].sum()/max(1,data["contact_count"][mask,i].sum())))
        if "base_policy" in data:
            si=first(data["base_policy"][:,i])
            row["takeover_time_s"]=float(t[si]) if si is not None else None
            row["takeover_survived_window"]=bool(si is not None and row["top_window_complete"])
        if "wheel_pos" in data:
            lateral=first((abs(data["wheel_pos"][:,i,:,1])>=1.6).any(-1)&before_fall)
            row["lateral_limit_time_s"]=float(t[lateral]) if lateral is not None else None
            row["geometry_requires_lateral_margin"]="wheel_physical_over" not in data
        rows.append(row)
    return {"episodes":n,"geometric_complete":sum(r["geometric_complete"] for r in rows),
        "fall_before_geometry":sum(r["fall_before_geometry"] for r in rows),
        "continuous_support_0p3":sum(r["continuous_support_0p3"] for r in rows),
        "top_window_complete":sum(r["top_window_complete"] for r in rows),
        "top_window_fall":sum(r["top_window_fall"] for r in rows),
        "fall_after_platform_exit":sum(r["fall_after_platform_exit"] for r in rows),"rows":rows}


class StairReference:
    def __init__(self, folder, device="cpu"):
        self.folder = Path(folder)
        self.summary = json.loads((self.folder / "summary.json").read_text(encoding="utf-8"))
        flights = json.loads((self.folder / "fitted_flights.json").read_text(encoding="utf-8"))
        if len(flights) != 1 or flights[0]["direction"] != "stairs_up":
            raise ValueError("This first-round loader accepts one upstairs flight per package")
        self.fit = flights[0]
        self.source_boxes = json.loads((self.folder / "terrain_boxes.json").read_text(encoding="utf-8"))
        self.origin = np.array(self.fit["origin_m"], dtype=float)
        yaw = self.fit["yaw_rad"]
        c, s = np.cos(yaw), np.sin(yaw)
        self.rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        self.ground = self.fit["parameters"][1]
        self.count = self.fit["count"]
        self.height, self.depth = self.fit["parameters"][2:4]
        self.boxes = []
        for box in self.source_boxes:
            pos = self.transform_points(np.array(box["pos"]))
            if abs(box["yaw"]-yaw) > 1e-6 or min(box["size"]) <= 0:
                raise ValueError("Unexpected box orientation or nonpositive extent")
            self.boxes.append(dict(name=box["name"], pos=pos.tolist(), size=box["size"], yaw=0.0))
        with np.load(self.folder / "training_reference.npz", allow_pickle=False) as data:
            t = data["time_s"].copy()
            if t.ndim != 1 or len(t) < 2 or not np.all(np.diff(t) > 0) or not np.isfinite(t).all():
                raise ValueError("Source times must be finite and strictly increasing")
            if data["contact_label_valid"].any():
                raise ValueError("Unexpected contact label schema")
            order = joint_mapping(list(SOURCE_JOINT_NAMES), list(POLICY_JOINT_NAMES))
            arrays = {"q": data["joint_position_rad"][:, order].copy(),
                      "dq": data["joint_velocity_rad_s"][:, order].copy(),
                      "pos": self.transform_points(data["root_position_m"]),
                      "quat": quat_product(np.array([np.cos(-yaw/2), 0, 0, np.sin(-yaw/2)]),
                                           data["root_quaternion_wxyz"]),
                      "weights": np.stack((data["joint_reference_weight"],
                                           data["orientation_reference_weight"],
                                           0.2*data["joint_reference_weight"],
                                           data["root_xy_weight"]), -1)}
            valid = data["reference_valid"].copy()
        for key, value in arrays.items():
            if len(value) != len(t) or not np.isfinite(value).all():
                raise ValueError(f"Nonfinite or malformed {key}")
        if np.max(abs(np.linalg.norm(arrays["quat"], axis=1)-1)) > 1e-3:
            raise ValueError("Reference quaternion is not normalized")
        arrays["quat"] /= np.linalg.norm(arrays["quat"], axis=1, keepdims=True)
        self.intervals = [(float(t[a]), float(t[b])) for a, b in valid_intervals(t, valid)]
        self.time = torch.tensor(t, dtype=torch.float64, device=device)
        self.valid = torch.tensor(valid, device=device)
        self.values = {k: torch.tensor(v, dtype=torch.float32, device=device) for k, v in arrays.items()}

    def transform_points(self, xyz):
        out = (xyz-self.origin) @ self.rotation
        out[..., 2] -= self.ground
        return out

    def sample_start(self, duration, count, low, high, rng):
        spans = [(max(a, low), min(b, high)-duration) for a, b in self.intervals]
        spans = [(a, b) for a, b in spans if b >= a]
        if not spans:
            raise ValueError("No continuous valid interval fits the requested duration")
        lengths = np.array([max(b-a, 1e-9) for a, b in spans])
        ids = rng.choice(len(spans), count, p=lengths/lengths.sum())
        return np.array([rng.uniform(*spans[i]) for i in ids])

    def query(self, times):
        times = times.to(device=self.time.device, dtype=torch.float64)
        j = torch.searchsorted(self.time, times).clamp(1, len(self.time)-1)
        i = j-1
        alpha = ((times-self.time[i])/(self.time[j]-self.time[i])).float()
        valid = self.valid[i] & self.valid[j] & (self.time[j]-self.time[i] <= 0.05)
        valid &= (alpha >= 0) & (alpha <= 1)
        # An exact valid sample is permitted even when its neighbour is invalid.
        exact_j, exact_i = times == self.time[j], times == self.time[i]
        valid |= (exact_j & self.valid[j]) | (exact_i & self.valid[i])
        out = {}
        for key, data in self.values.items():
            a, b = data[i], data[j]
            if key == "quat":
                b = torch.where((a*b).sum(-1, keepdim=True) < 0, -b, b)
            # Invalid intervals return no interpolated reference, even with zero weights.
            value = torch.lerp(a, b, alpha.clamp(0, 1).unsqueeze(-1))
            if key == "quat":
                value = torch.nn.functional.normalize(value, dim=-1)
            out[key] = torch.where(valid.unsqueeze(-1), value, torch.zeros_like(value))
        out["valid"] = valid
        return out

    def manifest(self):
        return {"package": self.folder.name, "recording_id": self.summary["recording_id"],
                "source_folder": str(self.folder), "source_joint_names": SOURCE_JOINT_NAMES,
                "policy_joint_names": POLICY_JOINT_NAMES, "sdk_conversion_applied_again": False,
                "transform": {"origin": self.origin.tolist(), "rotation": self.rotation.tolist(),
                              "ground_z_in_rotated_frame": self.ground},
                "fit": self.fit, "continuous_valid_intervals_s": self.intervals,
                "absolute_z_reward": False, "contact_supervision": False, "action_labels": False,
                "error_scales": {"leg_rad": 0.45, "orientation_rad": 0.35, "wheel_rad_s": 8, "xy_m": 0.8}}
