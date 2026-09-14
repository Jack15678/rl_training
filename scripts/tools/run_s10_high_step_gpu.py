"""Host-side serial GPU budget guard; stops only the container it creates."""
import json
from pathlib import Path
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[2]
label, requested, *arguments = sys.argv[1:]
mode = arguments[arguments.index("--mode")+1]
if (root/"runs/training_stop.json").exists() and (mode in ("bc", "train") or (mode == "replay" and "--collect_all" in arguments)):
    raise SystemExit("This experiment's training/data expansion is closed; only evaluation/delivery remains")
for option in ("--checkpoint", "--state_bank", "--bc_checkpoint", "--retention_dataset"):
    if option in arguments and not (root/arguments[arguments.index(option)+1]).is_file():
        raise SystemExit(f"Missing input for {option}; GPU job was not started")
ledger_path = root/"runs/gpu_budget.json"
ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else []
budget_file = root/"gpu_budget_config.json"
budget = json.loads(budget_file.read_text()) if budget_file.exists() else {"total_seconds":7200}
used = sum(row["wall_seconds"] for row in ledger)
remaining = budget["total_seconds"]-used
if budget.get("training_method") == "bc01_landing_retention_ppo":
    if mode == "bc":
        raise SystemExit("This round continues BC01 with restricted PPO; no new full BC")
    # Only explicitly named final evaluations may consume the delivery reserve.
    if not (mode == "eval" and label.startswith("r4_final")):
        remaining -= budget["final_reserve_seconds"]
    if mode == "train":
        remaining = min(remaining, budget["ppo_seconds"]-sum(r["wall_seconds"] for r in ledger if r.get("mode") == "train"))
        if "--retention_dataset" not in arguments or "--state_bank" not in arguments:
            raise SystemExit("BC01 finishing PPO requires its climbing retention set and validated landing states")
gate_path = root/"runs/bc_gate.json"
if "bc_gate_seconds" in budget:
    gate = json.loads(gate_path.read_text()) if gate_path.exists() else {}
    if mode == "train" and not gate.get("passed"):
        raise SystemExit("PPO requires a recorded pure-actor 3/3 normal or 1.5s gate within the BC budget")
    if mode == "train":
        remaining = min(remaining-budget["final_reserve_seconds"],
            budget["ppo_seconds"]-sum(r["wall_seconds"] for r in ledger if r.get("mode") == "train"))
    if mode == "bc" or (mode == "replay" and "--collect_all" in arguments):
        remaining = min(remaining, budget["bc_gate_seconds"]-used)
limit = min(float(requested), remaining-30)
if limit <= 0:
    raise SystemExit("GPU budget exhausted")
name = "s10-high-step-"+label
command = ["docker", "run", "--name", name, "--gpus", "all", "--ipc=host", "--init",
    "-e", "ACCEPT_EULA=Y", "-e", "OMNI_KIT_ACCEPT_EULA=YES", "-e", "NVIDIA_DRIVER_CAPABILITIES=all", "-e", "PYTHONUNBUFFERED=1",
    "-v", f"{root}:/workspace/rl_training",
    "-v", "/data/rl_training/deep_robotics_model:/workspace/rl_training/deep_robotics_model:ro",
    "-w", "/workspace/rl_training"]
for volume, destination in [("kit-cache", "/isaac-sim/kit/cache"), ("ov-cache", "/root/.cache/ov"),
    ("gl-cache", "/root/.cache/nvidia/GLCache"), ("compute-cache", "/root/.nv/ComputeCache"),
    ("data", "/root/.local/share/ov"), ("logs", "/root/.nvidia-omniverse/logs")]:
    command += ["-v", f"rl_training_isaac-{volume}:{destination}"]
if mode == "bc":
    bc_arguments = arguments.copy()
    del bc_arguments[bc_arguments.index("--mode"):bc_arguments.index("--mode")+2]
    command += ["rl-training:isaaclab-2.3.2", "scripts/reinforcement_learning/rsl_rl/s10_high_step_bc.py",
        "--output", f"runs/{label}", *bc_arguments]
else:
    command += ["rl-training:isaaclab-2.3.2", "scripts/reinforcement_learning/rsl_rl/s10_high_step.py",
        "--headless", "--reference", "references/150146_U2", "--output", f"runs/{label}", *arguments]
started = time.monotonic()
record = dict(label=label, mode=mode, container=name, utc_start=time.time(), hard_limit_seconds=limit, command=command)
(root/f"runs/{label}.launch.json").write_text(json.dumps(record, indent=2))
with (root/f"runs/{label}.log").open("w") as log:
    try:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=limit)
        record["exit_code"] = result.returncode
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "stop", "--time", "20", name], stdout=log, stderr=subprocess.STDOUT)
        record["exit_code"] = 124
record["wall_seconds"] = time.monotonic()-started
record["container_state"] = json.loads(subprocess.check_output(["docker", "inspect", name]))[0]["State"]
# Isaac shutdown can mask Python exceptions with exit 0; require the task's actual result artifact.
expected = {"bc":"completed.json", "train":"completed.json", "eval":"fixed.json", "replay":"fixed.json", "verify":"state_validation.json"}[mode]
if record["exit_code"] == 0 and ((root/f"runs/{label}/error.json").exists() or not (root/f"runs/{label}/{expected}").exists()):
    record["exit_code"] = 2
ledger.append(record)
ledger_path.write_text(json.dumps(ledger, indent=2))
cumulative = sum(row["wall_seconds"] for row in ledger)
if mode == "eval" and record["exit_code"] == 0 and cumulative <= budget.get("bc_gate_seconds", -1):
    evaluation = json.loads((root/f"runs/{label}/fixed.json").read_text())
    if evaluation["deterministic_actor"] and evaluation["expert_actions_in_main_evaluation"] is False:
        for start in (0., 1.5):
            rows = [r for r in evaluation["episodes"] if abs(r["initial_reference_elapsed_s"]-start)<.001 and r["entry_case"] == 0]
            if len(rows) >= 3 and all(r["success_5s"] for r in rows):
                gate_path.write_text(json.dumps(dict(passed=True, run=label, start_s=start,
                    successes=len(rows), cumulative_gpu_seconds=cumulative, arguments=arguments), indent=2))
print(json.dumps(dict(label=label, exit_code=record["exit_code"], wall_seconds=record["wall_seconds"],
    cumulative_seconds=sum(row["wall_seconds"] for row in ledger))), flush=True)
sys.exit(record["exit_code"])
