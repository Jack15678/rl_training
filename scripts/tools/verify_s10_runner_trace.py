#!/usr/bin/env python3
"""Verify an S10 deployment-runner JSONL trace against its ONNX policy contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from onnx.reference import ReferenceEvaluator


ROBOT_TO_POLICY = np.array([0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 3, 7, 11, 15])
POLICY_TO_ROBOT = np.array([0, 1, 2, 12, 3, 4, 5, 13, 6, 7, 8, 14, 9, 10, 11, 15])
DEFAULT_POLICY = np.array(
    [0, -0.3, 0.6, 0, -0.3, 0.6, 0, 0.3, -0.6, 0, 0.3, -0.6, 0, 0, 0, 0],
    dtype=np.float32,
)
DEFAULT_ROBOT = DEFAULT_POLICY[POLICY_TO_ROBOT]
ACTION_SCALE_ROBOT = np.tile(np.array([0.125, 0.25, 0.25, 5.0], dtype=np.float32), 4)


def max_error(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(np.max(np.abs(actual - expected)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--atol", type=float, default=1.0e-5)
    args = parser.parse_args()

    records = [json.loads(line) for line in args.trace.read_text().splitlines() if line.strip()]
    if not records:
        raise ValueError(f"Trace is empty: {args.trace}")
    evaluator = ReferenceEvaluator(str(args.policy))
    previous_action = np.zeros(16, dtype=np.float32)
    worst = {"observation": 0.0, "onnx_action": 0.0, "decoder": 0.0}

    for index, record in enumerate(records):
        observation = np.asarray(record["observation"], dtype=np.float32)
        raw_action = np.asarray(record["raw_action_policy"], dtype=np.float32)
        decoded = np.asarray(record["decoded_command_robot"], dtype=np.float32)
        joint_pos = np.asarray(record["joint_pos_robot"], dtype=np.float32)[ROBOT_TO_POLICY]
        joint_vel = np.asarray(record["joint_vel_robot"], dtype=np.float32)[ROBOT_TO_POLICY]
        expected_joint_pos = joint_pos.copy()
        expected_joint_pos[12:] = 0.0
        expected_joint_pos -= DEFAULT_POLICY

        if observation.shape != (174,) or raw_action.shape != (16,) or decoded.shape != (16,):
            raise ValueError(f"Trace row {index} has invalid dimensions")
        observation_errors = (
            max_error(observation[:3], np.asarray(record["base_omega"], dtype=np.float32) * 0.25),
            max_error(observation[6:9], np.asarray(record["command"], dtype=np.float32)),
            max_error(observation[9:25], expected_joint_pos),
            max_error(observation[25:41], joint_vel * 0.05),
            max_error(observation[41:57], previous_action),
        )
        worst["observation"] = max(worst["observation"], *observation_errors)

        onnx_action = evaluator.run(None, {"obs": observation[None]})[0][0]
        worst["onnx_action"] = max(worst["onnx_action"], max_error(raw_action, onnx_action))
        expected_decoded = raw_action[POLICY_TO_ROBOT] * ACTION_SCALE_ROBOT + DEFAULT_ROBOT
        worst["decoder"] = max(worst["decoder"], max_error(decoded, expected_decoded))
        previous_action = raw_action

    if max(worst.values()) > args.atol:
        raise AssertionError(f"S10 runner trace mismatch: {worst}, atol={args.atol}")
    print(json.dumps({"frames": len(records), "max_abs_error": worst}, indent=2))


if __name__ == "__main__":
    main()
