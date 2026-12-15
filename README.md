# dual_crx_admittance

Cartesian admittance control for the two CRX arms. Push a control point (default
`left_tcp` / `right_tcp`) and it moves like a mass–damper–spring. With an upstream
reference it follows the reference and yields to contact. Two laws with the same
Cartesian M, D, K: `cartesian` (pose reference, IK) and `joint` (joint reference, no IK,
works near singularities); chosen at launch with `law:=`.

```text
upstream (teleoperation, policy)
   │  /crx5ia/admittance/pose_reference or joint_reference   optional; without it: hand guiding
   ▼
admittance node (125 Hz)  ◄── flange wrench, joint states   one cycle per controller force update
   │  /crx5ia/joint_targets
   ▼
dual_crx_control (interpolator, motion gate, limits) → arms
```

This package only produces joint targets. Limits, the motion gate and the force stops
belong to `dual_crx_control` and the controller.

## Safety

- **Not a safety function.** Protection stays with the E-stop, the controller's DCS
  contact stop and `dual_crx_control`'s motion gate and 20 N collision limiter.
- **Tested on the left arm only** (hand guiding: `cartesian` 2026-12-13, `joint` 2026-12-14,
  including through the wrist singularity). Start a new setup with one arm and large
  damping (translation 300–500 N·s/m).
- **Hands off when enabling.** Each enable takes the resting wrench as the force bias and
  refuses above 5 N / 1 N·m. Disable and enable again to clear a bias that builds up.
- **Let go before disabling.** A disabled arm holds its position; a hand still pushing
  then trips the controller's contact stop, which needs a stack relaunch.
- Too little virtual mass or inertia makes the tool buzz at about 10 Hz. The node faults
  on it, but let go and disable if it happens.
- The force is the controller's **estimate** from joint torques, not a sensor. Fast free
  motion reads as force. Measured on both arms: flange axes, torque about the flange
  origin, positive = applied to the robot (what the law expects). The magnitude has
  not been calibrated against a known load.
- Pushing hard (tens of N) makes the controller's own contact stop and push-to-escape
  move the arm, even with no ROS command.
- The collision limiter stops **both** arms at 20 N on any flange axis and needs a
  relaunch. The GUI warns at 15 N.
- Only one joint-target sender at a time: the node refuses to enable while another one
  publishes. Stop other motion scripts first.

## Quick start

```bash
# Terminal 1: control stack (defaults: Ruckig, input_rate_hz 100, limiter on)
ros2 launch dual_crx_control dual_arm.launch.py mock:=false rviz:=false

# Terminal 2: admittance node and GUI, left arm only
ros2 launch dual_crx_admittance admittance.launch.py active_arms:="[left]"
```

In the GUI, wait until the arm shows `Disabled` with no error, then click **Enable**.
Push gently; click **Disable** to stop.

Plain mock has no force data, so the limiter never arms and the node cannot enable.
The mock end-to-end test publishes a synthetic wrench instead
([code_layout_and_tests.md](docs/reference/code_layout_and_tests.md)).

Build: `colcon build --symlink-install --packages-select dual_crx_admittance`
(symlink install keeps `runs/` in the source tree).

## Documentation

| Doc | Content |
| --- | --- |
| [docs/usage/admittance_control.md](docs/usage/admittance_control.md) | Choosing the law, enabling, tuning, axes, references, faults, recording, stability limits |
| [docs/reference/control_law.md](docs/reference/control_law.md) | Both laws and their formulas |
| [docs/reference/code_layout_and_tests.md](docs/reference/code_layout_and_tests.md) | Modules, tests, offline simulation |
