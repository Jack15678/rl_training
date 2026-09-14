"""Balanced BC from physically successful Isaac controller trajectories; no simulator needed."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from onnx_actor_warmstart import warmstart_actor_mlp

STAGES = ["front_lift", "second_wheel", "rear_follow", "braking", "hold"]


def actor():
    return nn.Sequential(nn.Linear(174, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(),
                         nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 16))


def read_data(paths, recovery_tail_only=False):
    rows, manifest = [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            x, y = z["observation"], z["action"]
            assert x.shape[:2] == y.shape[:2] and x.shape[-1] == 174 and y.shape[-1] == 16
            assert np.isfinite(x).all() and np.isfinite(y).all() and np.abs(y).max() <= 100
            valid_pair = z["valid"][1:] & ~z["terminated"][:-1].astype(bool)
            history_error = float(np.abs(x[1:, :, 41:57]-y[:-1])[valid_pair].max())
            assert history_error < 1e-6, "Observation/action causal alignment failed"
            stage = np.digitize(z["elapsed"], [2.52, 3.08, 3.78, 5.6])
            for i, success in enumerate(z["success"]):
                case = int(z["entry_case"][i])
                split = "validation" if case in (7, 8) else "train"
                take = z["valid"][:, i] & z["expert"][:, i] & ~z["terminated"][:, i].astype(bool) & bool(success)
                if recovery_tail_only and z["student_prefix_s"][i] > 0:
                    take &= (z["elapsed"][:, i] >= 5.5) & (z["student_prefix_s"][i] >= 5.5)
                item = dict(path=str(path), trajectory=i, entry_case=case, entry_scale=float(z["entry_scale"]),
                    split=split, success=bool(success), accepted_samples=int(take.sum()),
                    student_prefix_s=float(z["student_prefix_s"][i]), history_error=history_error)
                manifest.append(item)
                if take.any():
                    rows.append((x[take, i], y[take, i], stage[take, i], np.full(take.sum(), split == "validation")))
    if not rows:
        raise ValueError("No physically successful expert samples")
    data = [torch.from_numpy(np.concatenate([r[k] for r in rows])).float() for k in range(4)]
    return (*data[:2], data[2].long(), data[3].bool()), manifest


def errors(prediction, target):
    delta = prediction-target
    scale = delta.new_tensor([.125, .25, .25]*4)
    return dict(leg_target_rmse_rad=float(((delta[:, :12]*scale).square().mean()).sqrt()),
                wheel_target_rmse_rad_s=float((delta[:, 12:].square().mean()).sqrt()*5.))


def loss(prediction, target):
    # Normalize physical leg target error by .25 rad, wheel target error by 5 rad/s.
    delta = prediction-target
    return .5*((delta[:, :12]*delta.new_tensor([.5, 1., 1.]*4)).square().mean()+delta[:, 12:].square().mean())


def fit(args):
    started = time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copyfile(__file__, out/Path(__file__).name)
    data, manifest = read_data(args.datasets, args.recovery_tail_only)
    x, y, stages, validation = [t.to(args.device) for t in data]
    buckets = [torch.where((~validation) & (stages == s))[0] for s in range(5)]
    if any(len(b) == 0 for b in buckets) or not validation.any():
        raise ValueError("Need all five training stages and held-out whole entries")
    model = actor().to(args.device)
    warmstart_actor_mlp(args.actor_onnx, model)
    initial = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if args.bc_checkpoint:
        state = torch.load(args.bc_checkpoint, map_location=args.device, weights_only=False)
        model.load_state_dict({k.removeprefix("mlp."):v for k,v in state["actor_state_dict"].items() if k.startswith("mlp.")})
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    (out/"initialization.json").write_text(json.dumps(dict(actor_source=args.actor_onnx,
        bc_continuation=args.bc_checkpoint, old_model_resume=False, critic_created=False,
        optimizer_state_count=len(optimizer.state), bc_iteration=0, added_columns_zero=bool((initial["0.weight"][:,57:] == 0).all())), indent=2))
    torch.save(dict(actor_state_dict={"mlp."+k:v for k,v in initial.items()}, iter=0), out/"official_initial_actor.pt")
    (out/"data_manifest.json").write_text(json.dumps(dict(trajectories=manifest, stages=STAGES,
        stage_boundaries_s=[2.52,3.08,3.78,5.6], validation_entry_cases=[7,8],
        source="actual issued synthetic Isaac expert actions, not recorded joint feedback",
        actor_input="174D existing ideal scan; no phase, contact or reference ID",
        accepted_samples=len(x), train_samples=int((~validation).sum()), validation_samples=int(validation.sum()),
        recovery_tail_only=args.recovery_tail_only,
        human_training_ready_unchanged=True), indent=2))
    # Same visible state with distant-time contradictory targets would disprove a memoryless fit.
    with torch.no_grad():
        probe = torch.arange(0, len(x), max(1, len(x)//1200), device=args.device)
        scale = x.std(0).clamp_min(.1)
        distances = torch.cdist(x[probe]/scale, x[probe]/scale)/174**.5
        distances.fill_diagonal_(float("inf"))
        near = distances < .01
        action_gap = torch.cdist(y[probe], y[probe])/4.
        (out/"label_conflicts.json").write_text(json.dumps(dict(sampled_rows=len(probe),
            near_visible_rms_threshold=.01, near_pairs=int(near.sum()/2),
            max_near_action_rms=float(action_gap[near].max()) if near.any() else None,
            conflicting_pairs_over_action_rms_0_2=int((near & (action_gap > .2)).sum()/2)), indent=2))
    log, best = [], float("inf")
    for step in range(args.steps+1):
        if step % 100 == 0 or step == args.steps:
            with torch.no_grad():
                prediction = model(x)
                stage_metrics = {}
                score = 0.
                for s, name in enumerate(STAGES):
                    take = validation & (stages == s)
                    stage_metrics[name] = errors(prediction[take], y[take])
                    score += float(loss(prediction[take], y[take]))/5
                row = dict(step=step, balanced_validation_loss=score, stages=stage_metrics,
                    train=errors(prediction[~validation], y[~validation]), elapsed_s=time.monotonic()-started)
                log.append(row)
                print(json.dumps(row), flush=True)
                state = dict(actor_state_dict={"mlp."+k:v.detach().cpu() for k,v in model.state_dict().items()},
                    bc_optimizer_state_dict=optimizer.state_dict(), iter=step, bc_only=True,
                    official_source=args.actor_onnx)
                if score < best:
                    best = score
                    torch.save(state, out/"bc_best.pt")
                torch.save(state, out/"bc_last.pt")
                (out/"metrics.json").write_text(json.dumps(log, indent=2))
            if step == args.steps or time.monotonic()-started >= args.max_seconds:
                break
        indices = torch.cat([b[torch.randint(len(b), (args.batch_size//5,), device=args.device)] for b in buckets])
        optimizer.zero_grad(set_to_none=True)
        objective = loss(model(x[indices]), y[indices])
        if not torch.isfinite(objective):
            raise FloatingPointError("Nonfinite BC objective")
        objective.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        for group in optimizer.param_groups:
            group["lr"] = args.learning_rate*(.1+.9*(1-(step+1)/args.steps))
    # Balanced fixed auxiliary set, shuffled once; validation trajectories never enter PPO supervision.
    g = torch.Generator(device=args.device).manual_seed(99)
    balanced = torch.cat([b[torch.randint(len(b), (2000,), device=args.device, generator=g)] for b in buckets])
    balanced = balanced[torch.randperm(len(balanced), device=args.device, generator=g)]
    torch.save(dict(observations=x[balanced].cpu(), actions=y[balanced].cpu(),
        metadata=dict(source="successful Isaac controller", split="train_only", stages=STAGES)), out/"retention.pt")
    (out/"completed.json").write_text(json.dumps(dict(steps=step, best_validation_loss=best,
        elapsed_s=time.monotonic()-started, arguments=vars(args)), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--actor_onnx", default="pretrained/s10/policy.onnx")
    p.add_argument("--bc_checkpoint")
    p.add_argument("--recovery_tail_only", action="store_true")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch_size", type=int, default=1000)
    p.add_argument("--learning_rate", type=float, default=.0003)
    p.add_argument("--max_seconds", type=float, default=180.)
    p.add_argument("--device", default="cuda")
    fit(p.parse_args())
