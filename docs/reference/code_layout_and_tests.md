# Code layout and tests

## Layout

| Path | Content |
| --- | --- |
| `src/dual_crx_admittance/frames.py` | SE(3) exp/log, wrench transform, twist composition (no ROS) |
| `src/dual_crx_admittance/law.py` | Gains, filter, deadband, spring saturation, bounded integrator (no ROS) |
| `src/dual_crx_admittance/arm.py` | One arm: enable, modes, reference, IK, q̇, joint-limit wall, faults (no ROS) |
| `src/dual_crx_admittance/reference.py` | Pose reference message: parse and build |
| `src/dual_crx_admittance/node.py` | ROS node: topics, services, parameters, chain checks |
| `src/dual_crx_admittance/gui.py` | Tk client (separate process) |
| `src/dual_crx_admittance/sim.py` | Offline contact-stability simulation |
| `src/dual_crx_admittance/recording.py`, `runs.py` | CSV recording, `runs/<time>_<label>/` folders |
| `scripts/` | `admittance_node.py`, `admittance_gui.py`, `admittance_sim.py` |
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
| `test_law.py` | Deadband, steady speed, limits, gain validation, spring return and saturation |
| `test_reference.py` | Reference message contract |
| `test_arm.py` | Real URDF: modes, axes, reference tracking, q̇ vs q steps, wall, faults |
| `test_sim.py` | Stability boundary vs damping and delay |
| `test_node.py` | Services, parameters, output grouping, chain checks, recording |
| `test_gui.py` | GUI client against a real node; window test opt-in |
| `test_node_mock.py` | Opt-in: full `dual_crx_control` mock stack with synthetic wrench |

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
