"""Server-side serial GPU stage with a cumulative, Docker-state-based 7200 s cap."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import re
import subprocess
import tarfile
import time

LABEL = "s10-stairs-round1-20260910"


def run(*args):
    return subprocess.check_output(args,text=True).strip()


def accounting():
    names=run("docker","ps","-aq","--filter",f"label=experiment={LABEL}").split()
    rows=[]
    for name in names:
        info=json.loads(run("docker","inspect",name))[0]
        state=info["State"]
        def timestamp(value):
            micros=int((value[20:-1]+"000000")[:6]) if "." in value else 0
            return datetime.fromisoformat(value[:19]).replace(tzinfo=timezone.utc,microsecond=micros)
        start=timestamp(state["StartedAt"])
        end=datetime.now(timezone.utc) if state["Running"] else timestamp(state["FinishedAt"])
        rows.append({"name":info["Name"].lstrip("/"),"started":state["StartedAt"],"finished":state["FinishedAt"],
                     "image_id":info["Image"],
                     "running":state["Running"],"exit_code":state["ExitCode"],"oom":state["OOMKilled"],
                     "seconds":max(0,(end-start).total_seconds())})
    # Count completed PPO log records, including smoke and discarded continuations.
    account_root=Path(args.account_root).resolve() if args.account_root else root
    counts={str(p.relative_to(account_root)):len(re.findall(r"Learning iteration\s+\d+/\d+",p.read_text(errors="replace")))
            for p in account_root.glob("**/runs/*.log")}
    for path in account_root.glob("**/runs/*/update_attempts.jsonl"):
        # A failed update that already changed optimizer state consumes one update.
        counts[str(path.parent.with_suffix('.log').relative_to(account_root))]=sum(json.loads(line)["consumed_update"] for line in path.read_text().splitlines())
    return {"limit_seconds":args.seconds_cap or None,"total_seconds":sum(row["seconds"] for row in rows),"containers":rows,
            "ppo_iterations":sum(counts.values()),"ppo_iterations_by_log":{k:v for k,v in counts.items() if v}}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",required=True)
    parser.add_argument("--account_root",help="Optional common budget for sequential branches with separate source/output roots")
    parser.add_argument("--label",default=LABEL)
    parser.add_argument("--name")
    parser.add_argument("--limit",type=float,default=600)
    parser.add_argument("--account",action="store_true")
    parser.add_argument("--seconds_cap",type=float,default=7200)
    parser.add_argument("--updates_cap",type=int,default=1000)
    parser.add_argument("--wait_seconds",type=float,default=0)
    parser.add_argument("command",nargs=argparse.REMAINDER)
    args=parser.parse_args()
    LABEL=args.label
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+",LABEL):
        raise ValueError("Invalid experiment label")
    root=Path(args.root).resolve(); (root/"runs").mkdir(parents=True,exist_ok=True)
    (root/"source"/"runs").mkdir(exist_ok=True)
    with ((Path(args.account_root) if args.account_root else root)/"budget.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        budget=accounting()
        if args.account:
            print(json.dumps(budget,indent=2))
        else:
            if any(row["running"] for row in budget["containers"]):
                raise RuntimeError("Another stage in this experiment is still running")
            wait_until=time.monotonic()+args.wait_seconds
            # Other authorized jobs may share this 24 GB GPU; never stop them.
            while int(run("nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits")) < 8192:
                if time.monotonic()>=wait_until:
                    raise RuntimeError("Less than 8 GiB GPU memory is free; resource wait expired")
                time.sleep(2)
            allowed=min(args.limit or float("inf"),(args.seconds_cap-budget["total_seconds"]-2) if args.seconds_cap else float("inf"))
            if allowed<30 or not args.name or not args.command:
                raise ValueError("No usable budget or stage command")
            name=f"{LABEL}-{args.name}"
            command=args.command[1:] if args.command[0]=="--" else args.command
            if command[command.index("--mode")+1] in ("train","smoke"):
                requested=int(command[command.index("--iterations")+1]) if "--iterations" in command else 10
                if budget["ppo_iterations"]+requested>args.updates_cap:
                    raise ValueError("This stage would exceed the cumulative PPO update cap")
            docker=["docker","run","-d","--name",name,"--label",f"experiment={LABEL}","--gpus","all",
                "--init","--ipc","host","-e","ACCEPT_EULA=Y","-e","OMNI_KIT_ACCEPT_EULA=YES",
                "-e","NVIDIA_DRIVER_CAPABILITIES=all","-e","PYTHONUNBUFFERED=1","-e","OMP_NUM_THREADS=4",
                "-v",f"{root}/source:/workspace/rl_training:ro","-v",f"{root}/runs:/workspace/rl_training/runs",
                "-w","/workspace/rl_training"]
            for volume,destination in (("kit-cache","/isaac-sim/kit/cache"),("ov-cache","/root/.cache/ov"),
                ("gl-cache","/root/.cache/nvidia/GLCache"),("compute-cache","/root/.nv/ComputeCache"),
                ("data","/root/.local/share/ov"),("logs","/root/.nvidia-omniverse/logs")):
                docker += ["-v",f"rl_training_isaac-{volume}:{destination}"]
            docker += ["rl-training:isaaclab-2.3.2",*command]
            with tarfile.open(root/"runs"/f"{args.name}_code.tar.gz","w:gz") as archive:
                archive.add(__file__,arcname="server_stage.py")
                for path in (root/"source").rglob("*.py"):
                    archive.add(path,arcname=str(path.relative_to(root/"source")))
            (root/"runs"/f"{args.name}_launch.json").write_text(json.dumps({"command":docker,"allowed_seconds":allowed if allowed!=float("inf") else None},indent=2))
            run(*docker)
            start=time.monotonic()
            with (root/"runs"/f"{args.name}.log").open("w") as log:
                follower=subprocess.Popen(["docker","logs","-f",name],stdout=log,stderr=subprocess.STDOUT)
                try:
                    waiter=subprocess.Popen(["docker","wait",name],stdout=subprocess.DEVNULL)
                    with (root/"runs"/f"{args.name}_resources.jsonl").open("a") as resources:
                        while waiter.poll() is None:
                            resources.write(json.dumps({"time":time.time(),"gpu":run("nvidia-smi","--query-gpu=memory.used,memory.free,utilization.gpu","--format=csv,noheader,nounits"),"host":run("free","-m")})+"\n")
                            resources.flush()
                            try: waiter.wait(timeout=2)
                            except subprocess.TimeoutExpired: pass
                            if time.monotonic()-start>allowed-20: raise subprocess.TimeoutExpired(name,allowed)
                except subprocess.TimeoutExpired:
                    subprocess.run(["docker","stop","-t","15",name],check=True,timeout=18)
                finally:
                    if json.loads(run("docker","inspect",name))[0]["State"]["Running"]:
                        subprocess.run(["docker","kill",name],check=True)
                    follower.wait(timeout=10)
            budget=accounting()
            snapshot=root/"runs"/f".gpu_accounting_{LABEL}.tmp"
            snapshot.write_text(json.dumps(budget,indent=2))
            snapshot.replace(root/"runs"/"gpu_accounting.json")
            print(json.dumps({"total_seconds":budget["total_seconds"],"latest":budget["containers"][0]},indent=2))
            mode=command[command.index("--mode")+1]
            is_task=any("s10_stairs_task_train.py" in part for part in command)
            marker=({"train":"STAIRS_TASK_TRAIN_FINISHED","check":"STAIRS_TASK_CHECK_PASSED","eval":"STAIRS_TASK_EVALUATION"} if is_task else {"train":"STAIRS_TRAIN_FINISHED","smoke":"STAIRS_SMOKE_PASSED","eval":"STAIRS_EVALUATION"})[mode]
            if marker not in (root/"runs"/f"{args.name}.log").read_text(errors="replace"):
                raise RuntimeError("Stage completion marker missing; container exit code alone is insufficient")
