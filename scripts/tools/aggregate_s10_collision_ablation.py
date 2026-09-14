"""Aggregate the fixed six-branch S10 collision ablation without inventing missing results."""

import argparse
import csv
import json
from pathlib import Path


BRANCHES = (
    "m499-direct-open-seed42",
    "m499-reflex-open-seed42",
    "m499-reflex-closed-seed42",
    "m0-direct-open-seed42",
    "m0-reflex-open-seed42",
    "m0-reflex-closed-seed42",
)
HASHES = {
    "m499": "676d45a611a665799e6f41da29b15c74d6e10e4d655cbe2fc04de3254ea003f2",
    "m0": "0ac99f3093d4a984d7587b88d57300cbf7ec2f788401dfa1570d1e4800568f6b",
}


def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def row_for(root: Path, branch: str) -> dict:
    directory = root / branch
    initializer, method, control, _ = branch.split("-", 3)
    heldout = load_json(directory / "heldout.json")
    matrix = load_json(directory / "stairs_matrix.json")
    failed = (directory / "FAILED").read_text(encoding="utf-8").strip() if (directory / "FAILED").exists() else ""
    summary = heldout.get("summary", {}) if heldout else {}
    metrics = summary.get("metrics", {})
    matrix_cells = matrix.get("cells", []) if matrix else []
    return {
        "branch": branch,
        "initializer": initializer,
        "initializer_sha256": HASHES[initializer],
        "stage1": method,
        "control": control,
        "seed": 42,
        "stage1_iterations": 400,
        "stage2_iterations": 600,
        "num_envs": 4096,
        "status": "complete" if (directory / "SUCCESS").exists() else f"failed: {failed}" if failed else "pending",
        "final_checkpoint": (directory / "final_checkpoint.txt").read_text(encoding="utf-8").strip() if (directory / "final_checkpoint.txt").exists() else "",
        "heldout_success_rate": summary.get("total_success_rate"),
        "last_riser_27cm_success_rate": summary.get("last_riser_27cm_success_rate"),
        "regular_7cm_success_rate": summary.get("regular_7cm_success_rate"),
        "mean_success_time_s": summary.get("mean_success_time_s"),
        "stall_ratio": summary.get("stall_ratio"),
        "nan_inf_count": summary.get("nan_inf_count"),
        "lateral_error_rms_m": metrics.get("lateral_error_m", {}).get("rms"),
        "lateral_error_peak_m": metrics.get("lateral_error_m", {}).get("peak"),
        "yaw_error_rms_rad": metrics.get("yaw_error_rad", {}).get("rms"),
        "yaw_error_peak_rad": metrics.get("yaw_error_rad", {}).get("peak"),
        "command_vx_rms_mps": metrics.get("command_vx_mps", {}).get("rms"),
        "command_vx_peak_mps": metrics.get("command_vx_mps", {}).get("peak"),
        "command_vy_rms_mps": metrics.get("command_vy_mps", {}).get("rms"),
        "command_vy_peak_mps": metrics.get("command_vy_mps", {}).get("peak"),
        "command_wz_rms_rps": metrics.get("command_wz_rps", {}).get("rms"),
        "command_wz_peak_rps": metrics.get("command_wz_rps", {}).get("peak"),
        "regular_matrix_successes": sum(bool(cell.get("success")) for cell in matrix_cells) if matrix_cells else None,
        "regular_matrix_total": len(matrix_cells) if matrix_cells else None,
        "heldout_result": str(directory / "heldout.json") if heldout else "",
        "matrix_result": str(directory / "stairs_matrix.json") if matrix else "",
        "wp18_result": next((str(path) for path in sorted((directory / "wp18").glob("*.json"))), "") if (directory / "wp18").exists() else "",
    }


def fmt(value):
    return "—" if value is None or value == "" else f"{value:.3f}" if isinstance(value, float) else str(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--doc", type=Path)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    rows = [row_for(args.root, branch) for branch in BRANCHES]

    with (args.root / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    comparisons = {
        "reflex_value": ((BRANCHES[0], BRANCHES[1]), (BRANCHES[3], BRANCHES[4])),
        "closed_loop_value": ((BRANCHES[1], BRANCHES[2]), (BRANCHES[4], BRANCHES[5])),
        "initializer_value": tuple((BRANCHES[index], BRANCHES[index + 3]) for index in range(3)),
    }
    (args.root / "summary.json").write_text(
        json.dumps({"experiments": rows, "comparisons": comparisons}, indent=2), encoding="utf-8"
    )
    lines = [
        "# S10 collision-reflex ablation summary",
        "",
        "Screening run only: 400 + 600 iterations per branch, 4096 envs, seed 42.",
        "",
        "| branch | status | held-out | 27 cm last | regular matrix | lateral RMS | vy RMS | wz RMS |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        matrix = (
            f"{row['regular_matrix_successes']}/{row['regular_matrix_total']}"
            if row["regular_matrix_total"] is not None
            else "—"
        )
        lines.append(
            f"| {row['branch']} | {row['status']} | {fmt(row['heldout_success_rate'])} | "
            f"{fmt(row['last_riser_27cm_success_rate'])} | {matrix} | {fmt(row['lateral_error_rms_m'])} | "
            f"{fmt(row['command_vy_rms_mps'])} | {fmt(row['command_wz_rms_rps'])} |"
        )
    lines += [
        "",
        "Planned comparisons: direct-open vs reflex-open; reflex-open vs reflex-closed; matched m0 vs m499.",
        "Pending and failed cells are intentionally left without inferred values.",
        "",
    ]
    markdown = "\n".join(lines)
    (args.root / "summary.md").write_text(markdown, encoding="utf-8")

    if args.doc:
        start, end = "<!-- S10_QUEUE_RESULTS_START -->", "<!-- S10_QUEUE_RESULTS_END -->"
        document = args.doc.read_text(encoding="utf-8") if args.doc.exists() else "# S10 collision-reflex ablation\n"
        block = f"{start}\n\n{markdown}\n{end}"
        if start in document and end in document:
            document = document[: document.index(start)] + block + document[document.index(end) + len(end) :]
        else:
            document = document.rstrip() + "\n\n" + block + "\n"
        args.doc.write_text(document, encoding="utf-8")


if __name__ == "__main__":
    main()
