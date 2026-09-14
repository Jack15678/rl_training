"""Measured-state soft prior for flat S10 trials; no action or world-path labels."""
import json
from pathlib import Path

import numpy as np
import torch

from s10_stairs_reference import POLICY_JOINT_NAMES, joint_mapping


TRAIN_CLIPS = {"forward": 1, "backward": 2, "turn": 3, "sideways": 4}
HELD_OUT_CLIPS = ("second_recording",)


def command_group(command):
    """Only the four recorded pure-axis directions; unmatched commands receive no prior."""
    magnitude, axis = command.abs().max(-1)
    dominant = command.gather(-1, axis[:, None]).squeeze(-1)
    other = command.abs().sum(-1)-magnitude
    pure = (magnitude > .05) & (other <= .05)
    group = torch.zeros_like(axis)
    group = torch.where(pure & (axis == 0) & (dominant > 0), 1, group)
    group = torch.where(pure & (axis == 0) & (dominant < 0), 2, group)
    group = torch.where(pure & (axis == 2) & (dominant > 0), 3, group)
    return torch.where(pure & (axis == 1) & (dominant > 0), 4, group)


class FlatReferenceBank:
    def __init__(self, root, device="cpu", stride=4):
        if stride < 1:
            raise ValueError("Reference stride must be positive")
        self.root = Path(root)
        self.clips = []
        self.sources = {}
        for name in (*TRAIN_CLIPS, *HELD_OUT_CLIPS):
            source = json.loads((self.root/name/"source.json").read_text(encoding="utf-8"))
            self.sources[name] = source
            with np.load(self.root/name/"reference.npz", allow_pickle=False) as data:
                time = data["time_s"]
                if time.ndim != 1 or len(time) < 2 or not np.isfinite(time).all() or not (np.diff(time) > 0).all():
                    raise ValueError(f"{name}: invalid reference time")
                order = joint_mapping(data["joint_names"].tolist(), list(POLICY_JOINT_NAMES))
                valid = data["reference_valid"]
                if valid.dtype != np.bool_ or valid.shape != time.shape:
                    raise ValueError(f"{name}: invalid reference mask")
                arrays = [data["joint_position_rad"][:, order[:12]],
                          data["joint_velocity_rad_s"][:, order[12:]],
                          data["projected_gravity"], data["angular_velocity_body_rad_s"]]
                for value, width in zip(arrays, (12, 4, 3, 3)):
                    if value.shape != (len(time), width) or not np.isfinite(value).all():
                        raise ValueError(f"{name}: malformed/nonfinite state")
                if np.max(abs(np.linalg.norm(arrays[2], axis=-1)-1)) > .001:
                    raise ValueError(f"{name}: gravity vectors must have unit length")
                indices = np.arange(0, len(time), stride)
                indices = indices[valid[indices]]
                if not len(indices):
                    raise ValueError(f"{name}: no valid sampled reference")
                source["sampled_frames"] = len(indices)
                source["group"] = TRAIN_CLIPS.get(name)
                if name in TRAIN_CLIPS:
                    tensors = [torch.tensor(a[indices], dtype=torch.float32, device=device) for a in arrays]
                    self.clips.append((TRAIN_CLIPS[name], tensors))
        train_ids = {self.sources[n]["recording_id"] for n in TRAIN_CLIPS}
        if train_ids & {self.sources[n]["recording_id"] for n in HELD_OUT_CLIPS}:
            raise ValueError("Held-out recording overlaps training recordings")
        self.stride = stride

    @torch.no_grad()
    def score(self, q_policy, dq_policy, gravity, angular_velocity, command):
        groups = command_group(command)
        reward = torch.zeros(len(command), device=command.device)
        states = (q_policy[:, :12], dq_policy[:, 12:], gravity, angular_velocity)
        for group, reference in self.clips:
            selected = torch.where(groups == group)[0]
            if not len(selected):
                continue
            scores = torch.zeros(len(selected), len(reference[0]), device=command.device)
            for value, target, scale, weight in zip(states, reference, (.25, 5., .25, 1.), (.5, .2, .2, .1)):
                error = ((value[selected, None]-target[None])/scale).square().mean(-1)
                scores += weight*torch.exp(-error)
            # ponytail: nearest complete frame has no temporal-transition model; use AMP if that becomes necessary.
            reward[selected] = scores.max(-1).values
        return reward

    def manifest(self):
        return dict(kind="command-grouped nearest measured state; not AMP or action cloning",
                    source_root=str(self.root), sources=self.sources, train_clips=list(TRAIN_CLIPS),
                    held_out_clips=list(HELD_OUT_CLIPS), policy_joint_names=POLICY_JOINT_NAMES,
                    source_frame_stride=self.stride, resampled_time_series=False,
                    scales=[.25, 5., .25, 1.], channel_weights=[.5, .2, .2, .1],
                    command_labels=False, command_speed_calibrated=False, root_position_reward=False,
                    contact_supervision=False, action_labels=False, reference_in_actor=False,
                    human_confirmation="pending", training_ready=False)


def flat_reference_reward(env, root):
    if not hasattr(env, "flat_reference_bank"):
        env.flat_reference_bank = FlatReferenceBank(root, env.device)
        env.flat_reference_joint_ids = env.scene["robot"].find_joints(list(POLICY_JOINT_NAMES), preserve_order=True)[0]
    robot = env.scene["robot"].data
    ids = env.flat_reference_joint_ids
    return env.flat_reference_bank.score(robot.joint_pos[:, ids], robot.joint_vel[:, ids],
        robot.projected_gravity_b, robot.root_ang_vel_b, env.command_manager.get_command("base_velocity"))
