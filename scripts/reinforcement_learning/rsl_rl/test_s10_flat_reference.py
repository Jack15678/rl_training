"""Small runnable checks: permutation, masks, groups, holdout, and full-frame reward."""
import json
import argparse
from pathlib import Path
import tempfile

import numpy as np
import torch

from s10_flat_reference import FlatReferenceBank, TRAIN_CLIPS, HELD_OUT_CLIPS, command_group
from s10_stairs_reference import SOURCE_JOINT_NAMES, POLICY_JOINT_NAMES


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        names = list(reversed(SOURCE_JOINT_NAMES))
        q = np.tile(np.array([POLICY_JOINT_NAMES.index(n)*.1 for n in names]), (4, 1))
        dq = q*2
        gravity = np.tile([0., 0., -1.], (4, 1))
        omega = np.zeros((4, 3))
        for name in (*TRAIN_CLIPS, *HELD_OUT_CLIPS):
            folder = root/name
            folder.mkdir()
            (folder/"source.json").write_text(json.dumps(dict(recording_id="holdout" if name in HELD_OUT_CLIPS else "train")))
            np.savez(folder/"reference.npz", time_s=np.arange(4)*.005, joint_names=names,
                joint_position_rad=q, joint_velocity_rad_s=dq, projected_gravity=gravity,
                angular_velocity_body_rad_s=omega, reference_valid=np.array([False, True, True, True]))
        bank = FlatReferenceBank(root, stride=1)
        assert len(bank.clips) == 4 and len(bank.clips[0][1][0]) == 3
        qp = torch.arange(16)[None]*.1
        vp = qp*2
        g = torch.tensor([[0., 0., -1.]])
        w = torch.zeros(1, 3)
        cmd = torch.tensor([[1., 0., 0.]])
        assert torch.allclose(bank.score(qp, vp, g, w, cmd), torch.ones(1))
        qp[:, 12:] += 1000  # Wheel phase must not enter the score.
        assert torch.allclose(bank.score(qp, vp, g, w, cmd), torch.ones(1))
        assert bank.score(qp+1, vp, g, w, cmd).item() < .51
        assert bank.score(qp, vp, g, w, -cmd*0).item() == 0
        commands = torch.tensor([[1.,0,0],[-1.,0,0],[0,0,1.],[0,.3,0],[0,-.3,0],[0,0,-1.],[.3,.3,0]])
        assert command_group(commands).tolist() == [1,2,3,4,0,0,0]
        (root/"second_recording"/"source.json").write_text(json.dumps(dict(recording_id="train")))
        try:
            FlatReferenceBank(root, stride=1)
        except ValueError as e:
            assert "overlaps" in str(e)
        else:
            raise AssertionError("Recording leakage was accepted")
    print("FLAT REFERENCE CHECKS PASSED")


def check_training_checkpoint(path):
    """Optional end-to-end check of a specific fresh train.py reference run."""
    from onnx_actor_warmstart import load_onnx_gemm_parameters

    path = Path(path)
    initial = torch.load(path.parent/"model_0_actor_warmstart.pt", map_location="cpu", weights_only=True)
    trained = torch.load(path, map_location="cpu", weights_only=True)
    manifest = json.loads((path.parent/"flat_reference.json").read_text(encoding="utf-8"))
    assert initial["iter"] == 0 and not initial["optimizer_state_dict"]["state"]
    initialization = json.loads((path.parent/"actor_warmstart.json").read_text(encoding="utf-8"))
    assert initialization["critic_reinitialized"] and not initialization["resume_used"]
    for index, (weight, bias) in enumerate(load_onnx_gemm_parameters(initialization["actor_source"])):
        torch.testing.assert_close(initial["actor_state_dict"][f"mlp.{index*2}.weight"], weight, rtol=0, atol=0)
        torch.testing.assert_close(initial["actor_state_dict"][f"mlp.{index*2}.bias"], bias, rtol=0, atol=0)
    assert trained["optimizer_state_dict"]["state"] and 0 < manifest["reward_weight"] <= 2
    assert manifest["held_out_clips"] == list(HELD_OUT_CLIPS) and not manifest["reference_in_actor"]
    for group in ("actor_state_dict", "critic_state_dict"):
        assert all(torch.isfinite(value).all() for value in trained[group].values())
    delta = max(float((value-initial["actor_state_dict"][key]).abs().max())
                for key, value in trained["actor_state_dict"].items() if key.startswith("mlp."))
    assert delta > 0, "PPO did not update actor weights"
    assert trained["actor_state_dict"]["mlp.0.weight"].shape == (512, 57)
    assert trained["actor_state_dict"]["mlp.6.weight"].shape == (16, 128)
    print(f"FLAT TRAINING CHECK PASSED: iteration index {trained['iter']}, actor delta {delta:.9g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", help="Also check this exact train.py checkpoint and its run manifests.")
    args = parser.parse_args()
    main()
    if args.checkpoint:
        check_training_checkpoint(args.checkpoint)
