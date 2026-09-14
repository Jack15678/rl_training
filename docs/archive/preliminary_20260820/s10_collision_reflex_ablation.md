# S10 blind stair collision-reflex ablation

## Scope and deployment contract

This is a six-branch, single-seed screening experiment, not a production-model or statistical-significance claim. Every actor remains 57D→16D: 12 leg position targets and four wheel velocity targets, with the existing S10 joint order, action scale, PD actuators, domain randomization, privileged critic input, and stability regularizers. The actor receives no height map, centerline error, absolute pose, contact bits, terrain label, phase, or history.

Both initial actors use actor-only warm-start. The runner is constructed before actor weights are copied, so critic, optimizer, learning iteration, and PPO state are fresh. `--actor_onnx` and full `--resume` are mutually exclusive. Each run writes `actor_warmstart.json` recording the source hash, 57→16 shape, empty optimizer state, fresh critic parameter count, iteration zero, and `resume_used=false`.

| initializer | file | SHA-256 | interface |
|---|---|---|---|
| I0 | `pretrained/s10/policy.onnx` | `0ac99f3093d4a984d7587b88d57300cbf7ec2f788401dfa1570d1e4800568f6b` | 57→16 |
| I499 | `pretrained/s10/s10_stairs_stable_up_57d_model499.onnx` | `676d45a611a665799e6f41da29b15c74d6e10e4d655cbe2fc04de3254ea003f2` | 57→16 |

## Competition WP17→WP19 geometry measurement

The official server-side `S10_track.xml` was available. Geometry was measured from its actual collision meshes with MuJoCo vertical rays at 2.5 mm spacing along the waypoint centerlines, excluding non-colliding overlay markers. WP17→WP18 is 8.1435 m and WP18→WP19 is 8.8800 m.

WP17→WP18 ascending risers, in order, are approximately:

```text
6.25, 12.50, 12.50, 12.50, 12.50, 12.50, 12.50,
12.50, 12.50, 12.50, 14.06, 15.62, 12.50, 10.94 cm
```

Their measured tread runs are approximately:

```text
42.25, 42.50, 42.25, 42.50, 42.25, 42.50, 42.25,
42.50, 42.25, 59.00, 47.00, 47.00, 47.25 cm
```

The next WP18→WP19 riser is approximately 15.63 cm. Thus the logged “about 27 cm” relief is not a single 27 cm competition riser: the last 10.94 cm rise before WP18 plus the next 15.63 cm rise is 26.57 cm cumulative. The synthetic training and held-out suite nevertheless retain a true 27 cm single-riser case as a deliberate robustness stress test. Side views are rendered by `scripts/tools/render_s10_collision_profiles.py`; the `last_riser_27cm` label means one physical 0.27 m height discontinuity.

## Tasks and controlled factors

| task ID | terrain | command |
|---|---|---|
| `UnevenStairs-Open-57D-Deeprobotics-S10-v0` | independent-riser/depth stairs | `vy=wz=0` |
| `UnevenStairs-Closed-57D-Deeprobotics-S10-v0` | identical stairs | centerline closed loop |
| `DiscreteObstacle-Open-57D-Deeprobotics-S10-v0` | random full-width discrete obstacles | `vy=wz=0` |
| `DiscreteObstacle-Closed-57D-Deeprobotics-S10-v0` | identical obstacles | centerline closed loop |

The closed-loop command is generated from simulator truth but only the resulting existing three-dimensional velocity command enters the actor:

```text
vy = clip(-0.35 * lateral_error, ±0.12 m/s)
wz = clip(-0.55 * heading_error - 0.20 * lateral_error, ±0.25 rad/s)
```

Open and closed tasks share terrain seed 42, PPO seed 42, forward-speed sampling, initialization, rewards, terminations, budget, and hyperparameters. No centerline reward was added.

Uneven stairs use 6/10/14/18 steps; ordinary risers are 0.05–0.10 m, independent treads are 0.20–0.45 m, and one outlier follows a 0.12/0.18/0.22/0.27 m curriculum with a late bias but retained middle cases. One third of columns are regular stairs with 0.25/0.30/0.40 m tread sampling. Discrete-obstacle cells use four random full-width obstacles, random first distance and gaps, 0.10–0.40 m depths, ordinary 0.05–0.12 m heights, and the same maximum-height curriculum.

## Fixed queue order and budget

Each branch runs Stage 1 for 400 iterations, exports fixed `model_399.pt`, then actor-only warm-starts Stage 2 for 600 iterations with a new critic and optimizer. It saves every 100 iterations and expects Stage 2 `model_599.pt`. All training uses 4096 envs and seed 42, serially on one RTX 4090.

1. `m499-direct-open-seed42`
2. `m499-reflex-open-seed42`
3. `m499-reflex-closed-seed42`
4. `m0-direct-open-seed42`
5. `m0-reflex-open-seed42`
6. `m0-reflex-closed-seed42`

Automated evaluation contains six held-out profiles (regular 7 cm, last single 27 cm, alternating risers, alternating treads, middle outlier, unseen random seed), the existing 132-cell regular stair matrix, and an available WP17→WP19 MuJoCo segment replay. The held-out JSON records success/time, stall, pose and velocity RMS/peak, contact/impact, action rate/smoothness, joint acceleration, non-wheel collisions, terminations, NaN/Inf, command RMS/peak, and a decimated contact trace.

Explicitly excluded this round: parallel training, more than 1000 iterations per branch, multi-seed claims, direct-closed, full factorial expansion, MPC, actor history/contact observations, terrain booleans, new critic privileges, IK trajectories, phase rewards, and gait/leg-lift state machines.

<!-- S10_QUEUE_RESULTS_START -->

Queue results are pending. The server-side aggregator replaces only this marked section with actual complete/failed/pending rows.

<!-- S10_QUEUE_RESULTS_END -->
