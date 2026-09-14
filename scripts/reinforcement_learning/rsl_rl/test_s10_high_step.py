"""Small CPU check for the actual reference and continuous holding gate."""
import sys
import ast
from pathlib import Path
from types import SimpleNamespace
import torch
from s10_high_step_reference import LedgeReference, stable_mask, hold_counter, upward_step_command, support_progress, contact_load, progress_phase


def check_terminal_capture():
    # Execute the actual reset hook without importing the Isaac runtime on this CPU check.
    source = ast.parse(Path(__file__).with_name("s10_high_step_env.py").read_text())
    nodes = [n for n in source.body if getattr(n, "name", None) in ("trace_snapshot", "HighStepEnv")]
    class Parent:
        def _reset_idx(self, env_ids):
            for value in vars(self.scene["robot"].data).values():
                value.zero_()
            self.scene["contact_forces"].data.net_forces_w_history.zero_()
            self.action_manager.action.zero_()
    ns = {"ManagerBasedRLEnv": Parent, "torch": torch}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "terminal_capture", "exec"), ns)
    class Scene(dict):
        env_origins = torch.tensor([[2., 0., 0.]])
    env = ns["HighStepEnv"]()
    root = torch.zeros(1, 13)
    root[0, 0], root[0, 3] = 3., 1.
    force = torch.zeros(1, 8, 2, 3)
    force[0, 3, 0, 0] = 700.
    env.scene = Scene(robot=SimpleNamespace(data=SimpleNamespace(root_state_w=root,
        joint_pos=torch.ones(1,16), joint_vel=torch.ones(1,16), body_pos_w=torch.ones(1,2,3))),
        contact_forces=SimpleNamespace(data=SimpleNamespace(net_forces_w_history=force, net_forces_w=force[:,0])))
    env.action_manager = SimpleNamespace(action=torch.ones(1,16))
    env.ledge_capture_terminal_video = True
    env.render = lambda: root[0, :3].numpy().copy()
    env.ledge_trace_env, env.ledge_joints, env.ledge_nonwheels = 0, list(range(16)), [0]
    env.ledge_braking, env.extras = torch.tensor([False]), {}
    env.ledge_metrics = {k:torch.tensor([1.]) for k in
        ("speed", "angular", "tilt", "margin", "nonwheel_force", "saturation", "reference_phase", "reference_clock", "reference_match_score")}
    env.ledge_metrics["supported"] = torch.ones(1,4,dtype=torch.bool)
    env._reset_idx(torch.tensor([0]))
    saved = env.ledge_terminal_snapshot
    assert not root.any() and not force.any(), "The fake simulator must really reset"
    assert saved["root"][0] == 1. and saved["root"][3] == 1.
    assert saved["contact_force_history"][3,0,0] == 700.
    assert saved["q"].eq(1).all() and saved["action"].eq(1).all()
    assert env.ledge_terminal_image[0] == 3., "Terminal render must also precede reset"


def main(folder):
    check_terminal_capture()
    forces = torch.zeros(2, 20, 2, 3)
    forces[0, 3, 0, 0] = 4000.  # 10 Ns short impact, preserved in peak reporting.
    forces[1, :, 1, 0] = 700.   # 35 Ns sustained load, must trip the experimental guard.
    peak, impulse = contact_load(forces, [0, 1], .0025, 8)
    assert peak.tolist() == [4000., 700.] and torch.allclose(impulse, torch.tensor([10., 35.]))
    assert (impulse > 30.).tolist() == [False, True]
    overlapping = torch.zeros(1, 27, 1, 3)
    overlapping[:, 7:27, :, 0] = 700.
    assert contact_load(overlapping, [0], .0025, 8)[1].item() > 30., "Check every substep window, including the oldest ending"
    phase = progress_phase(torch.tensor([10., 1., 10.]), torch.tensor([0., .5, 2.]),
        torch.tensor([0., 1., 2.]), torch.tensor([0., 3., 5.5]))
    assert torch.allclose(phase, torch.tensor([.6, 1., 6.1]))  # Clock expiry alone cannot advance a stuck reference.
    assert 30.*(.99*.8-.8) < 0  # Matching and parking cannot collect positive shaping repeatedly.
    assert 30.*(.99*.8-.8)/.02 + 12.*(.8-1.) < 0
    # Execute the actual stage cap: body progress cannot stand in for front-wheel support.
    source = ast.parse(Path(__file__).with_name("s10_high_step_env.py").read_text())
    node = next(n for n in source.body if getattr(n, "name", None) == "reference_time")
    ns = {"torch":torch, "progress_phase":progress_phase}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "reference_time", "exec"), ns)
    class Scene(dict):
        env_origins = torch.zeros(4,3)
    fake = SimpleNamespace(episode_length_buf=torch.ones(4)*500, step_dt=.02, ledge_offset=torch.zeros(4),
        cfg=SimpleNamespace(progress_reference=True), ledge_braking=torch.tensor([False,False,False,True]),
        ledge_previous_potential=torch.tensor([0.,1.,2.,4.]),
        ledge_ref=SimpleNamespace(alignment={"edge_normal_xy":[1.,0.]}),
        ledge_bank={"root":torch.tensor([[0.,0.],[2.,0.]]), "elapsed":torch.tensor([0.,5.5]),
                    "support_transition_time_s":torch.tensor([2.52,3.08,3.36,3.54])},
        scene=Scene(robot=SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.ones(4,3)*2))))
    assert torch.allclose(ns["reference_time"](fake),torch.tensor([2.52,3.08,3.36,10.]))
    ref = LedgeReference(folder)
    t = torch.tensor([0., 1., 5.5, 6.])
    result = ref.query(t)
    assert result["q"].shape == (4, 16)
    assert torch.allclose(result["q"][0], ref.values["q"][0])
    assert not bool(result["valid"][-1])  # No looping/end-frame reward.
    assert ref.order == [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 3, 7, 11, 15]
    z, support = torch.zeros(4), torch.ones(4, 4, dtype=torch.bool)
    support[1, 3] = False
    gate = stable_mask(torch.tensor([.01, .01, .06, .01]), z, z, support, torch.tensor([.1, .1, .1, -.01]))
    assert gate.tolist() == [True, False, False, False]
    hold = hold_counter(torch.ones(4), gate, .02)
    assert torch.allclose(hold, torch.tensor([1.02, 0., 0., 0.]))
    commands = upward_step_command(torch.tensor([[0., .3], [.3, .3], [.3, 0.]]), torch.tensor([-.5, 1.]))
    assert commands.tolist() == [.25, 0., 0.]  # Far edge cannot restart forward cruising.
    best, total = torch.tensor([0.]), 0.
    for count in [0., 2., 2., 1., 2., 4., 4.]:
        best, increment = support_progress(best, torch.tensor([count]))
        total += increment.item()
    assert total == 4.  # Standing on two wheels and repeatedly unloading/reloading cannot farm progress.
    print("PASS: reference/holding checks and terminal state + substep forces survive automatic reset")


if __name__ == "__main__":
    main(sys.argv[1])
