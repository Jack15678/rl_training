"""CPU check of the in-learn checkpoint pause wrapper."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

import training_pause
from training_pause import StopTraining, install_checkpoint_pause


class FakeRunner:
    def __init__(self):
        parameter = torch.nn.Parameter(torch.zeros(()))
        self.cfg = {"save_interval": 100}
        self.current_learning_iteration = 0
        self.env = NS(episode_length_buf=torch.tensor([11, 29]))
        self.alg = NS(optimizer=torch.optim.SGD([parameter], lr=0.03))
        self.saved = []

    def save(self, path):
        self.saved.append(int(Path(path).stem.removeprefix("model_")))
        Path(path).write_text("checkpoint", encoding="utf-8")


def simulate_base_learn(runner, total, output_dir):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    start = runner.current_learning_iteration
    for iteration in range(start, start + total):
        runner.current_learning_iteration = iteration
        if iteration % runner.cfg["save_interval"] == 0:
            runner.save(Path(output_dir, f"model_{iteration}.pt"))
    runner.save(Path(output_dir, f"model_{runner.current_learning_iteration}.pt"))


def respond(control_dir, actions):
    ready_files = list(Path(control_dir).glob("*.ready.json"))
    assert len(ready_files) == 1
    ready = ready_files[0]
    completed = json.loads(ready.read_text())["completed_iterations"]
    action = actions.pop(completed)
    Path(str(ready).removesuffix(".ready.json") + f".{action}").touch()


def main():
    rng = torch.random.get_rng_state().clone()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        runner = FakeRunner()
        install_checkpoint_pause(runner, 500, 100, root / "control_stop", root / "run", poll_interval=0.001)
        actions = {100: "continue", 200: "stop"}
        with patch.object(training_pause.time, "sleep", side_effect=lambda _: respond(root / "control_stop", actions)):
            try:
                simulate_base_learn(runner, 500, root / "checkpoints_stop")
                raise AssertionError("stop marker did not interrupt the fake learn loop")
            except StopTraining:
                pass
        assert not actions
        assert runner.current_learning_iteration == 199
        assert runner.saved == [0, 99, 100, 199]

        runner = FakeRunner()
        install_checkpoint_pause(runner, 205, 100, root / "control_full", root / "run", poll_interval=0.001)
        actions = {100: "continue", 200: "continue"}
        with patch.object(training_pause.time, "sleep", side_effect=lambda _: respond(root / "control_full", actions)):
            simulate_base_learn(runner, 205, root / "checkpoints_full")
        assert not actions
        assert runner.current_learning_iteration == 204
        assert runner.saved == [0, 99, 100, 199, 200, 204]
        assert not list((root / "control_full").glob("*completed_0205*.ready.json"))
        runner = FakeRunner()
        runner.current_learning_iteration = 50
        runner.cfg["save_interval"] = 25
        install_checkpoint_pause(runner, 60, 25, root / "control_resume", root / "run", poll_interval=.001)
        actions = {25: "continue", 50: "continue"}
        with patch.object(training_pause.time, "sleep", side_effect=lambda _: respond(root / "control_resume", actions)):
            simulate_base_learn(runner, 60, root / "checkpoints_resume")
        assert not actions and runner.current_learning_iteration == 109
        assert runner.saved == [50, 74, 75, 99, 100, 109]
    assert torch.equal(rng, torch.random.get_rng_state())
    print("Training pause check passed (100 continue, 200 stop, non-multiple final 205 no wait).")


if __name__ == "__main__":
    main()
