"""CPU check: new-round reserve enforced; closed old experiments stay closed."""
import json
from pathlib import Path
import tempfile
import sys

source=Path(__file__).with_name("run_s10_high_step_gpu.py").read_text().split('name = "s10-high-step-"')[0]
with tempfile.TemporaryDirectory() as folder:
    root=Path(folder); (root/"runs").mkdir()
    for name in ("bank.npz","retention.pt"):
        (root/name).touch()
    argv=sys.argv
    sys.argv=["driver","check","120","--mode","train","--state_bank","bank.npz","--retention_dataset","retention.pt"]
    try:
        budget=dict(total_seconds=3600,final_reserve_seconds=900,ppo_seconds=2100,training_method="bc01_landing_retention_ppo")
        (root/"gpu_budget_config.json").write_text(json.dumps(budget))
        (root/"runs/gpu_budget.json").write_text(json.dumps([dict(wall_seconds=2650,mode="eval")]))
        ns={"__file__":str(root/"scripts/tools/run_s10_high_step_gpu.py")}
        exec(compile(source,"budget_check","exec"),ns)
        assert ns["limit"]==20, "900s delivery reserve plus 30s shutdown allowance"
        sys.argv[4]="eval"
        exec(compile(source,"intermediate_eval_check","exec"),ns)
        assert ns["limit"]==20
        sys.argv[1]="r4_final_fixed"
        exec(compile(source,"delivery_check","exec"),ns)
        assert ns["limit"]==120
        sys.argv[1],sys.argv[4]="check","train"
        (root/"runs/training_stop.json").write_text("{}")
        try:
            exec(compile(source,"closed_check","exec"),ns)
        except SystemExit as e:
            assert "closed" in str(e)
        else:
            raise AssertionError("Closed experiment allowed training")
    finally:
        sys.argv=argv
print("PASS: independent 3600s budget, 900s delivery reserve, old closure preserved; no container launched")
