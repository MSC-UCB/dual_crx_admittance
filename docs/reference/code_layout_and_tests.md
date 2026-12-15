# Code layout and tests

## Layout

| Path | Content |
| --- | --- |
| `src/dual_crx_admittance/frames.py` | SE(3) exp/log, wrench transform, twist composition (no ROS) |
| `src/dual_crx_admittance/law.py` | Gains, filter, deadband, spring saturation, both integrators (no ROS) |
| `src/dual_crx_admittance/arm.py` | One arm: law, enable (tare), modes, references, IK / joint offset, q̇, joint-limit wall, oscillation check, faults (no ROS) |
| `src/dual_crx_admittance/reference.py` | Pose and joint reference messages: parse and build |
| `src/dual_crx_admittance/cycle_clock.py` | Per-arm cycle times locked to the controller's force updates (no ROS) |
| `src/dual_crx_admittance/node.py` | ROS node: topics, services, parameters, wrench-triggered cycles, chain checks |
| `src/dual_crx_admittance/gui.py` | Tk client (separate process) |
| `src/dual_crx_admittance/sim.py` | Offline contact-stability simulation (one axis) |
| `src/dual_crx_admittance/sim_joint.py` | Offline 6-DOF comparison of the two laws on the URDF |
| `src/dual_crx_admittance/recording.py`, `runs.py` | CSV recording, `runs/<time>_<label>/` folders |
| `scripts/` | `admittance_node.py`, `admittance_gui.py`, `admittance_sim.py`, `admittance_sim_joint.py` |
| `launch/`, `config/` | `admittance.launch.py`, `admittance.yaml` |

From `dual_crx_control` it uses only: `robot.joint_config`, `robot.kinematics`,
`robot.ik_solver`, `interpolation.client`, `interpolation.gate`
(`check_target_limits`, `check_stopping_limits`), `interpolation.ruckig`
(`planning_limits`), `_ruckig.stopping_envelope` and `runs.new_run_dir`.

## Tests

```bash
colcon build --symlink-install --packages-select dual_crx_admittance
colcon test --packages-select dual_crx_admittance && colcon test-result --verbose
```

| File | Covers |
| --- | --- |
| `test_frames.py` | exp/log, wrench transform, twist composition vs finite differences |
| `test_law.py` | Both laws: deadband, steady speed, limits, gain and ε validation, spring return and saturation; joint law vs cartesian with J = I, rank-deficient J |
| `test_reference.py` | Pose and joint reference contracts |
| `test_arm.py` | Real URDF, both laws: modes, axes, references, q̇ vs q steps, wall, faults, wrist singularity, tare, joint-space oscillation check |
| `test_sim.py` | Stability boundary vs damping and delay; joint law bound not below the cartesian |
| `test_cycle_clock.py` | Cycle grid under 2 ms arrival jitter, missed updates, phase jumps, free-running, rate mismatch |
| `test_node.py` | Services, parameters (law read-only, ε), per-arm wrench-triggered cycles, watchdog, chain checks, references, recording |
| `test_gui.py` | GUI client against a real node; window test opt-in |
| `test_node_mock.py` | Opt-in: full `dual_crx_control` mock stack (`input_rate_hz` 125) with a synthetic wrench published every 2 ms and updated every 8 ms, both laws |

Opt-in tests, from the package folder:

```bash
ADMITTANCE_ROS_MOCK=1 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST python3 -m pytest -q test/test_node_mock.py
ADMITTANCE_GUI_TEST=1 python3 -m pytest -q test/test_gui.py      # needs a display
```

None of the tests start a FANUC driver or move a robot.

## Offline simulation

```bash
ros2 run dual_crx_admittance admittance_sim.py [--delays 0.14 0.18] [--masses 5 20] [--dampings 50 100 200]
# -> runs/<time>_admittance_sim/: summary.md, boundary.csv, boundary.png
```

One translational axis pushed by a constant hand force into a one-sided spring wall;
the arm is a pure delay. Reports the wall stiffness at which the loop starts to
oscillate, next to the linear prediction.

```bash
ros2 run dual_crx_admittance admittance_sim_joint.py [--regularizations 0.01 0.02 0.05] [--dampings 100 300]
# -> runs/<time>_joint_admittance_sim/: summary.md, report.json, joint_law.png
```

Both laws inside `ArmAdmittance` on the URDF (kinematic arm, optional delay): free push
vs ε, contact bound, pushes near the wrist singularity, time per cycle.
