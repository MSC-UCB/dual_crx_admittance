# Code layout and tests

## Layout

The Python package is `src/dual_crx_admittance/`. Data flows top to bottom through the
first four rows. Only `node.py`, `gui.py` and the message builders in `reference.py`
use ROS; the rest can be run and tested without it.

| Module | Content |
| --- | --- |
| `frames.py` | SE(3) exp/log, wrench transform, twist composition |
| `law.py` | Gains, limits, filter, deadband, oscillation detector, both integrators |
| `arm.py` | One arm: law, enable (tare), modes, references, IK / joint offset, q̇, joint-limit wall, oscillation check, faults |
| `node.py` | ROS node: topics, services, parameters, wrench-triggered cycles, chain checks |
| `cycle_clock.py` | Per-arm cycle times locked to the controller's force updates |
| `reference.py` | Pose and joint reference messages: parse and build |
| `recording.py`, `runs.py` | CSV recording, `runs/<time>_<label>/` folders |
| `gui.py` | Tk client (separate process; uses only the state topic, enable services and parameters) |
| `sim.py` | Offline contact-stability simulation (one axis) |
| `sim_joint.py` | Offline 6-DOF comparison of the two laws on the URDF |

Around it:

| Path | Content |
| --- | --- |
| `scripts/` | Entry points: `admittance_node.py`, `admittance_gui.py`, `admittance_sim.py`, `admittance_sim_joint.py` |
| `launch/admittance.launch.py` | Node and GUI |
| `config/admittance.yaml` | Parameter defaults |
| `test/` | pytest files, see below |
| `runs/` | Recordings and simulation output (git-ignored) |

From `dual_crx_control` the package uses only: `robot.joint_config`, `robot.kinematics`,
`robot.ik_solver`, `interpolation.client`, `interpolation.gate`
(`check_target_limits`, `check_stopping_limits`), `interpolation.ruckig`
(`planning_limits`), `_ruckig.stopping_envelope`, `runs.new_run_dir` and the URDF
(`urdf/dual_crx.urdf.xacro`, simulations and tests).

## Tests

```bash
colcon build --symlink-install --packages-select dual_crx_admittance
colcon test --packages-select dual_crx_admittance && colcon test-result --verbose
```

Or directly, from the package folder (faster while developing):

```bash
ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST python3 -m pytest -q test
```

| File | Covers |
| --- | --- |
| `test_frames.py` | exp/log, wrench transform, twist composition vs finite differences |
| `test_law.py` | Both laws: deadband, steady speed, limits, gain and ε validation, spring return and saturation; joint law vs cartesian with J = I, rank-deficient J |
| `test_reference.py` | Pose and joint reference contracts |
| `test_cycle_clock.py` | Cycle grid under 2 ms arrival jitter, missed updates, phase jumps, free-running, rate mismatch |
| `test_arm.py` | Real URDF, both laws: modes, axes, references, q̇ vs q steps, wall, faults, wrist singularity, tare, joint-space oscillation check |
| `test_sim.py` | Stability boundary vs damping and delay; joint law bound not below the cartesian |
| `test_node.py` | Services, parameters (law read-only, ε), per-arm wrench-triggered cycles, watchdog, chain checks, references, recording |
| `test_gui.py` | GUI client against a real node; window test opt-in |
| `test_node_mock.py` | Opt-in: full `dual_crx_control` mock stack (`input_rate_hz` 125) with a synthetic wrench published every 2 ms and updated every 8 ms, both laws |

Opt-in tests, from the package folder:

```bash
ADMITTANCE_ROS_MOCK=1 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST python3 -m pytest -q test/test_node_mock.py
ADMITTANCE_GUI_TEST=1 python3 -m pytest -q test/test_gui.py      # needs a display
```

None of the tests start a FANUC driver or move a robot.

## Offline simulations

Both write a folder under `runs/` and need no robot. They step the control law every
10 ms; the real node runs once per force update (8 ms).

### Contact stability, one axis

```bash
ros2 run dual_crx_admittance admittance_sim.py [--delays 0.14 0.18] [--masses 5 20] [--dampings 50 100 200]
# -> runs/<time>_admittance_sim/: summary.md, boundary.csv, boundary.png
```

One translational axis pushed by a constant hand force into a one-sided spring wall;
the arm is a pure delay. Reports the wall stiffness at which the loop starts to
oscillate, next to the linear prediction.

### Cartesian law vs joint law, 6-DOF

```bash
ros2 run dual_crx_admittance admittance_sim_joint.py [--regularizations 0.01 0.02 0.05] [--dampings 100 300]
# -> runs/<time>_joint_admittance_sim/: summary.md, report.json, joint_law.png
```

Both laws inside `ArmAdmittance` on the URDF (kinematic arm, optional delay): free push
vs ε, contact bound, pushes near the wrist singularity, time per cycle.
