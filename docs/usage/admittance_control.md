# Admittance control

How to run, tune and feed the admittance node. Formulas:
[control_law.md](../reference/control_law.md).

## Starting

```bash
ros2 launch dual_crx_admittance admittance.launch.py [active_arms:="[left]"] [gui:=false] [record:=true]
```

The control launch must run with `method:=ruckig`, `input_rate_hz:=100.0` (its defaults)
and the collision limiter on. Until then the node reports why it cannot enable.

Without the GUI:

```bash
ros2 service call /crx5ia/admittance/left/enable std_srvs/srv/SetBool "{data: true}"
ros2 param set /crx5ia/admittance left.damping "[300.0, 300.0, 300.0, 10.0, 10.0, 10.0]"
ros2 topic echo /crx5ia/admittance/state        # JSON: state, mode, errors, warnings, gains
```

## Enabling

Both arms start `Disabled`. Enable needs fresh wrench and joint data, joints at rest,
the interpolator `ACTIVE`, the limiter `ARMED` and no other joint-target sender.

The mode is decided at enable:

| Mode | When | Behaviour |
| --- | --- | --- |
| `free` | No fresh reference | The reference is the pose at enable: hand guiding |
| `reference` | A reference newer than 50 ms, within 5 mm and 3° of the measured pose | Follows the reference; the force pushes it off the reference |

A reference that starts after a `free` enable is ignored (with a warning) until the
next enable. After `Fault` or `Disabled`, enable starts again from the measured joints.

The force acts gradually over the first 0.5 s (`Enabling`, then `Enabled`).

## Tuning

Per arm and axis `[x, y, z, rx, ry, rz]`, in the control point's own axes. Change them
while running (GUI or `ros2 param set`); they blend in with a 0.3 s time constant.

| Parameter | Unit (translation / rotation) | Effect |
| --- | --- | --- |
| `mass` M | kg / kg·m² | How fast it speeds up and slows down |
| `damping` D | N·s/m / N·m·s/rad | Speed per force: `v = F / D`. Larger = stiffer to push |
| `stiffness` K | N/m / N·m/rad | Pull back to the reference: offset `F / K`. 0 = no spring |
| `spring_force_limit` F_sat | N / N·m | Most force the spring applies; beyond it the arm yields |

| Default | Translation | Rotation |
| --- | --- | --- |
| M | 20 kg | 3 kg·m² |
| D | 100 N·s/m | 30 N·m·s/rad |
| K | 0 | 0 |
| F_sat | 12 N | 1 N·m |
| Deadband | 1.5 N | 0.06 N·m |
| Speed limit | 0.1 m/s | 0.5 rad/s |
| Acceleration limit | 0.25 m/s² | 1 rad/s² |

Rules:

- M and D must be positive, K ≥ 0. D/M and √(K/M) must stay ≤ 100 s⁻¹.
- With K > 0, `D = 2·√(K·M)` returns to the reference without overshoot.
- F_sat (translation) must stay below the collision limiter threshold.
- A 10 N push gives about 0.085 m/s with the defaults.
- On hardware (left arm, 2026-12-13) translation D = 300–500 N·s/m felt right; D = 1500
  was too heavy. Smaller D is untested.
- Deadband, filter (second order, 6 Hz), control rate and the speed/acceleration limits need a
  restart (`config/admittance.yaml`) or a code change.

## Stability against stiff contact

Offline estimate (`admittance_sim.py`), not yet measured on hardware. The command
reaches the arm about T = 0.14 s later (0.18 s with a positions-only reference).
Pressing against something of stiffness K_e oscillates once K_e exceeds roughly
`(π/2)·D/T`, i.e. about 11 × D at 0.14 s; mass lowers it further.

| M [kg] | D [N·s/m] | T [s] | Critical K_e [N/m] |
| --- | --- | --- | --- |
| 20 | 100 (default) | 0.14 | ≈ 770 |
| 20 | 100 (default) | 0.18 | ≈ 630 |
| 20 | 300 | 0.14 | ≈ 2700 |
| 20 | 1600 | 0.14 | ≈ 16500 |

- Defaults: a firm hand grip can be stiffer than this; if it shakes, raise D or relax
  the grip.
- Rigid contact (~10⁴ N/m) needs D ≈ 1000 N·s/m or more: then 10 N moves it only
  about 9 mm/s.
- Raising M does not help.

## Fast oscillation (about 10 Hz)

The arm has a lightly damped structural mode at 6–14 Hz that shows in the force
estimate. With too little virtual mass or inertia the admittance feeds it back: the
tool buzzes at about 10 Hz while the force reading swings by ±10 N (seen on hardware
with rotation inertia 1 kg·m² and an 8 Hz first-order filter).

- The loop gain at 10 Hz is roughly proportional to 1/M: keep rotation inertia ≥ 3 kg·m²
  and translation mass ≥ 20 kg. D and K hardly matter at 10 Hz.
- The 6 Hz second-order filter passes 36 % at 9.6 Hz. A lower `filter_hz` suppresses
  more but adds delay (38 ms at 6 Hz, 57 ms at 4 Hz).
- Backstop: the node faults an arm when the 3–15 Hz part of the raw flange wrench swings
  beyond ±3 N or ±0.375 N·m 24 times within 2 s (`force oscillation: ...`).

## Axes and control point

- Untick an axis in the GUI or set `<side>.axes` to lock it. The arm is disabled; enable
  again. In `reference` mode a locked axis follows the reference rigidly.
- `<side>.control_frame` (restart needed) is any URDF link rigidly attached to the
  flange. The force is moved there from the flange (`τ_C = Rᵀ(τ − r × f)`); rotation is
  about it. The default `*_tcp` is 35 mm from the hand mount, not the fingertips.

## Pose reference

`/crx5ia/admittance/pose_reference`, `trajectory_msgs/MultiDOFJointTrajectory`:

- `header.frame_id = 'world'`, `header.stamp` = send time;
- `joint_names`: the control points (`left_tcp`, `right_tcp`), one arm or both;
- exactly one point: `transforms` (pose in `world`), optional `velocities` (linear
  velocity of the control-point origin and angular velocity, world axes),
  `accelerations` empty.

Send at 100 Hz. Velocities must be exact derivatives of your trajectory, never
differences of poses. With velocities the node sends q + q̇ (less lag); without, it
sends positions only. A stale reference (> 50 ms) holds its last pose; a jump of more
than 10 mm or 0.05 rad between messages faults the arm.

```python
from dual_crx_admittance.reference import make_pose_reference
publisher.publish(make_pose_reference({'left': pose_4x4}, {'left': 'left_tcp'}, {'left': twist_world}))
```

Joint-space senders must convert to the control-point pose (FK) first.

## What stops an arm

| Cause | Result |
| --- | --- |
| Disable, axis change | `Disabled` |
| Limiter not `ARMED`, interpolator not `ACTIVE`, another sender | `Fault` (enabled arms) or enable refused |
| Wrench or joint data older than 0.1 s, wrong wrench frame, invalid data | `Fault` |
| IK failure (e.g. singularity), joint step or speed above limits | `Fault` |
| Force oscillation (3–15 Hz, ±3 N or ±0.375 N·m, 24 swings in 2 s) | `Fault` |
| Reference jump | `Fault` |
| Interpolator not following the targets (> 2° + 0.2 s × speed for 0.1 s) | `Fault` |
| Joint within 1° of its limit (or its brake distance) | No fault: holds, pushing away releases it |

Every stop only ends new targets; the interpolator brakes the last one. Faults need
an explicit enable.

## Recording

`record:=true` writes `runs/<time>_admittance/admittance.csv` (one row per arm and
cycle: raw and filtered wrench, offset, command/reference/measured pose, q, q̇) and
`run.json`. Live topics: `/crx5ia/admittance/<side>/wrench_filtered` and `offset_twist`.
