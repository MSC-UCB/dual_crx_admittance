# dual_crx_admittance

Admittance control for the two CRX-5iA arms. Push the tool by hand and the arm gives way
like a mass on a damper (plus a spring, if you set one). Give it a reference from
teleoperation or a policy and it follows the reference but still yields to contact.

The package is one ROS 2 node and a small GUI. The node reads the controller's force
estimate and sends joint targets to `dual_crx_control`, which interpolates them and owns
the limits, the motion gate and the force stops.

```text
upstream (teleoperation, policy)                      optional; without it: hand guiding
   │  /crx5ia/admittance/pose_reference  or  joint_reference
   ▼
admittance node  ◄── flange wrench, joint states      one cycle per force update (125 Hz)
   │  /crx5ia/joint_targets
   ▼
dual_crx_control (interpolator, motion gate, limits) → arms
```

The virtual mass M, damping D and stiffness K are set at a control point (default
`left_tcp` / `right_tcp`). Two control laws use the same M, D, K; pick one at launch:

| `law:=` | Follows | Use it when |
| --- | --- | --- |
| `cartesian` (default) | A pose reference | Upstream gives poses, or single axes must be locked |
| `joint` | A joint reference | Upstream gives joints, or the arm works near singularities (no IK) |

## Safety

Read this before enabling an arm.

**This is not a safety function.** Protection stays with the E-stop, the controller's DCS
contact stop, and `dual_crx_control`'s motion gate and 20 N collision limiter.

Enabling and disabling:

- **Hands off when enabling.** Each enable takes the resting wrench as the force bias and
  refuses above 5 N / 1 N·m. Disable and enable again to clear a bias that builds up.
- **Let go before disabling.** A disabled arm holds its position; a hand still pushing
  then trips the controller's contact stop, which needs a stack relaunch.
- **One joint-target sender at a time.** The node refuses to enable while another one
  publishes. Stop other motion scripts first.

While guiding:

- Too little virtual mass or inertia makes the tool buzz at about 10 Hz. The node faults
  on it, but let go and disable if it happens.
- Pushing hard (tens of N) makes the controller's own contact stop and push-to-escape
  move the arm, even with no ROS command.
- The collision limiter stops **both** arms at 20 N on any flange axis and needs a
  relaunch. The GUI warns at 15 N.

What has and has not been checked:

- **Tested on the left arm only** (hand guiding: `cartesian` 2026-12-13, `joint`
  2026-12-14, including through the wrist singularity). Start a new setup with one arm
  and large damping (translation 300–500 N·s/m).
- The force is the controller's **estimate** from joint torques, not a sensor. Fast free
  motion reads as force. Measured on both arms: flange axes, torque about the flange
  origin, positive = applied to the robot (what the law expects). The magnitude has not
  been calibrated against a known load.

## Quick start

Build (symlink install keeps `runs/` in the source tree):

```bash
colcon build --symlink-install --packages-select dual_crx_admittance
```

Run:

```bash
# Terminal 1: control stack. input_rate_hz must be 125 (its default is 100).
ros2 launch dual_crx_control dual_arm.launch.py mock:=false rviz:=false input_rate_hz:=125.0

# Terminal 2: admittance node and GUI, left arm only
ros2 launch dual_crx_admittance admittance.launch.py active_arms:="[left]"
```

In the GUI, wait until the arm shows `Disabled` with no error, then click **Enable**.
Push gently; let go and click **Disable** to stop.

Plain mock (`mock:=true`) has no force data, so the limiter never arms and the node
cannot enable. The mock end-to-end test publishes a synthetic wrench instead
([code_layout_and_tests.md](docs/reference/code_layout_and_tests.md)).

## Documentation

| Doc | Read it for |
| --- | --- |
| [docs/usage/admittance_control.md](docs/usage/admittance_control.md) | Starting, enabling, choosing the law, tuning, sending references, what stops an arm, recording |
| [docs/reference/control_law.md](docs/reference/control_law.md) | The two laws and their formulas, the stability bound |
| [docs/reference/code_layout_and_tests.md](docs/reference/code_layout_and_tests.md) | Modules, tests, offline simulations |
