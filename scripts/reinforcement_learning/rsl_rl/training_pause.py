"""Pause one continuous RSL-RL learn loop after fixed checkpoint boundaries."""

import json
import time
from pathlib import Path

import torch


class StopTraining(Exception):
    """Internal signal raised only after a requested checkpoint is safely saved."""


def install_checkpoint_pause(runner, total_iterations, chunk, pause_dir, log_dir, poll_interval=1.0):
    if total_iterations <= 0 or chunk <= 0:
        raise ValueError("total_iterations and chunk must be positive")
    pause_dir = Path(pause_dir).resolve()
    pause_dir.mkdir(parents=True, exist_ok=True)
    original_save = runner.save
    original_interval = runner.cfg["save_interval"]
    initial_iteration = runner.current_learning_iteration
    saved_iterations = set()

    def save_and_pause(path, *save_args, **save_kwargs):
        iteration = int(Path(path).stem.removeprefix("model_"))
        completed = iteration - initial_iteration + 1
        is_boundary = completed % chunk == 0
        should_save = iteration % original_interval == 0 or is_boundary or completed == total_iterations
        if not should_save or iteration in saved_iterations:
            return
        original_save(path, *save_args, **save_kwargs)
        saved_iterations.add(iteration)
        if not is_boundary or completed >= total_iterations:
            return

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        token = f"{Path(log_dir).name}__completed_{completed:04d}"
        ready_path = pause_dir / f"{token}.ready.json"
        continue_path = pause_dir / f"{token}.continue"
        stop_path = pause_dir / f"{token}.stop"
        for stale_path in (ready_path, continue_path, stop_path):
            stale_path.unlink(missing_ok=True)
        paused_iteration = runner.current_learning_iteration
        paused_lengths = runner.env.episode_length_buf.detach().clone()
        paused_learning_rate = runner.alg.optimizer.param_groups[0]["lr"]
        paused_cpu_rng = torch.random.get_rng_state().clone()
        paused_cuda_rng = torch.cuda.get_rng_state().clone() if torch.cuda.is_available() else None
        temporary_path = ready_path.with_suffix(".tmp")
        temporary_path.write_text(
            json.dumps(
                {
                    "run": Path(log_dir).name,
                    "completed_iterations": completed,
                    "last_iteration_index": iteration,
                    "checkpoint": str(Path(path).resolve()),
                    "episode_length_sum": int(paused_lengths.sum()),
                    "cpu_rng_checksum": int(paused_cpu_rng.sum()),
                    "cuda_rng_checksum": int(paused_cuda_rng.sum()) if paused_cuda_rng is not None else None,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        temporary_path.replace(ready_path)
        print(f"[INFO] Training paused for fixed evaluation: {ready_path}", flush=True)
        while not continue_path.exists() and not stop_path.exists():
            time.sleep(poll_interval)
        if stop_path.exists():
            stop_path.unlink(missing_ok=True)
            ready_path.unlink(missing_ok=True)
            print(f"[INFO] Stop marker received after {completed} completed iterations.")
            raise StopTraining
        continue_path.unlink(missing_ok=True)
        ready_path.unlink(missing_ok=True)
        if (
            runner.current_learning_iteration != paused_iteration
            or runner.alg.optimizer.param_groups[0]["lr"] != paused_learning_rate
            or not torch.equal(runner.env.episode_length_buf, paused_lengths)
            or not torch.equal(torch.random.get_rng_state(), paused_cpu_rng)
            or (paused_cuda_rng is not None and not torch.equal(torch.cuda.get_rng_state(), paused_cuda_rng))
        ):
            raise RuntimeError("Training state changed while paused for fixed evaluation")

    runner.cfg["save_interval"] = 1
    runner.save = save_and_pause
    return saved_iterations


__all__ = ["StopTraining", "install_checkpoint_pause"]
