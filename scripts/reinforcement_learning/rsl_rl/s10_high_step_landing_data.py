"""Build BC01 climbing-only retention and real moving landing-state candidates."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch


def build(source, output):
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    z = dict(np.load(source/"trajectories.npz", allow_pickle=False))
    rows = json.loads((source/"fixed.json").read_text())["episodes"]
    valid = z["valid"][1:] & ~z["terminated"][:-1].astype(bool)
    assert np.abs(z["observation"][1:,:,41:57]-z["action"][:-1])[valid].max() < 1e-6
    xs, ys, manifest, picks = {0:[],1:[]}, {0:[],1:[]}, [], []
    for row in rows:
        i, case = row["env"], row["entry_case"]
        if not row["full_ascent"]:
            continue
        landing = int(round(row["ascent_time_s"]/.02))
        take = (z["elapsed"][:,i] < row["ascent_time_s"]-1e-6) & z["valid"][:,i] & ~z["terminated"][:,i].astype(bool)
        split = int(case in (7,8))
        xs[split].append(z["observation"][take,i]); ys[split].append(z["action"][take,i])
        manifest.append(dict(env=i, entry_case=case, split="validation" if split else "train",
            climb_samples=int(take.sum()), full_task_success=row["success_5s"], ascent_time_s=row["ascent_time_s"]))
        for shift in (-5, 0, 10):
            frame = landing+shift
            assert z["valid"][frame,i] and not z["terminated"][frame,i]
            picks.append((frame,i,split,shift*.02))
    for split in (0,1):
        x, y = np.concatenate(xs[split]), np.concatenate(ys[split])
        order = np.random.default_rng(42).permutation(len(x))
        torch.save(dict(observations=torch.from_numpy(x[order]), actions=torch.from_numpy(y[order]),
            metadata=dict(source=str(source), source_actor="frozen BC01", scope="successful climb prefix only, unstable tail excluded",
                validation_entry_cases=[7,8], trajectories=manifest)), output/("climb_validation.pt" if split else "climb_retention.pt"))
    frames, envs = np.array([p[0] for p in picks]), np.array([p[1] for p in picks])
    data = {dst:z[src][frames,envs] for dst,src in dict(root="root_before",q="q_before",dq="dq_before",
        action="observation", elapsed="elapsed", observation="observation",previous_action="previous_action",
        contact_history="contact_history_before").items()}
    data["action"] = data["observation"][:,41:57].copy()
    for k in z:
        if k.startswith("cache_"):
            data[k] = z[k][frames,envs]
    # One second of actual subsequent commands and corresponding pre-action states.
    for name, source_key in (("continuation_action","action"),("continuation_root","root_before")):
        shift = 0 if source_key == "action" else 1
        data[name] = np.stack([z[source_key][f+shift:f+50+shift,e] for f,e in zip(frames,envs)])
    data.update(validated=np.array(False), train_mask=np.array([not p[2] for p in picks]),
        source_frame=frames, source_env=envs, entry_case=z["entry_case"][envs],
        event_offset_s=np.array([p[3] for p in picks]))
    np.savez_compressed(output/"landing_candidates.npz", **data)
    report = dict(source=str(source), trajectories=manifest, candidates=len(picks),
        train_candidates=int(data["train_mask"].sum()), validation_candidates=int((~data["train_mask"]).sum()),
        train_samples=sum(len(x) for x in xs[0]), validation_samples=sum(len(x) for x in xs[1]),
        initial_speed_range=np.linalg.norm(data["root"][:,7:9],axis=-1)[[np.argmin(np.linalg.norm(data["root"][:,7:9],axis=-1)),np.argmax(np.linalg.norm(data["root"][:,7:9],axis=-1))]].tolist(),
        perturbations_not_used="All entry_scale=0.5 trajectories; cases7/8 reserved whole-entry for validation",
        complete_task_labels_unchanged=True, physical_continuation_not_yet_validated=True)
    (output/"data_manifest.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("source"); p.add_argument("output")
    a = p.parse_args(); build(a.source,a.output)
