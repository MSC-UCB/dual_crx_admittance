# Using the admittance node

How to start, enable, tune and feed the admittance node, and what makes it stop.
Safety rules are in the [README](../../README.md#safety); formulas in
[control_law.md](../reference/control_law.md).

1. [Start](#1-start)
2. [Enable and disable](#2-enable-and-disable)
3. [Choose the law](#3-choose-the-law)
4. [Tune](#4-tune)
5. [Axes and control point](#5-axes-and-control-point)
6. [Send a reference](#6-send-a-reference)
7. [What stops an arm](#7-what-stops-an-arm)
8. [Limits you will run into](#8-limits-you-will-run-into)
9. [Timing](#9-timing)
10. [Recording](#10-recording)

## 1. Start

Start the control stack first. It must run with `input_rate_hz:=125.0` (its default is
100), `method:=ruckig` (default) and the collision limiter on:

```bash
ros2 launch dual_crx_control dual_arm.launch.py mock:=false rviz:=false input_rate_hz:=125.0
```

Then the admittance node:

```bash
ros2 launch dual_crx_admittance admittance.launch.py [active_arms:="[left]"] [law:=cartesian] [gui:=false] [record:=true]
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `active_arms` | `[left, right]` | Arms to control |
| `law` | `joint` | Control law of both arms ([section 3](#3-choose-the-law)) |
| `gui` | `true` | Start the GUI |
| `record` | `false` | Write a recording ([section 10](#10-recording)) |

Both arms start `Disabled`. Until the control stack is ready, the state (and the GUI)
says why the node cannot enable.

Without the GUI:

```bash
ros2 service call /crx5ia/admittance/left/enable std_srvs/srv/SetBool "{data: true}"
ros2 param set /crx5ia/admittance left.damping "[300.0, 300.0, 300.0, 10.0, 10.0, 10.0]"
ros2 topic echo /crx5ia/admittance/state        # JSON: state, mode, errors, warnings, gains
```

Closing the GUI does not disable the arms.

## 2. Enable and disable

Enable needs all of:

- fresh wrench and joint data, joints at rest;
- the interpolator `ACTIVE` and the collision limiter `ARMED`;
- no other joint-target sender;
- hands off the arm (see [Tare](#tare-at-enable)).

The force acts gradually over the first 0.5 s (`Enabling`, then `Enabled`).

Disable holds the arm where it is. Let go first: a hand still pushing a disabled arm
trips the controller's contact stop.

### Modes

The mode is decided at enable and stays until the next enable:

| Mode | When | Behaviour |
| --- | --- | --- |
| `free` | No fresh reference at enable | Hand guiding. The reference is the pose (joints) at enable |
| `reference` | A reference of the law's kind, newer than 50 ms and close to the arm: within 5 mm and 3° of the measured pose (joint law: 0.5° per joint) | Follows the reference; the force pushes it off the reference |

- A reference that starts after a `free` enable is ignored (with a warning) until the
  next enable.
- A reference of the other law's kind is ignored with a warning.
- After `Fault` or `Disabled`, enable starts again from the measured joints.

### Tare at enable

The controller's force estimate carries a bias that grows after hand use (up to about
3 N / 0.7 N·m on hardware) and only clears when the control stack restarts. Above the
deadband it makes a free arm drift. With `tare_on_enable: true` (default) every enable
takes the mean wrench of the last 0.5 s as bias and removes it until the next enable.

- Hands off the arm when enabling. Enable is refused if the wrench is not steady, or the
  bias exceeds 5 N / 1 N·m on any axis at the control point (someone is holding it).
- A bias that builds up during a session stays until the next enable: disable and enable
  (at rest, hands off) to tare again.
- The bias is kept as joint torques, so it stays valid when the arm moves to other poses.
- Near a singularity (`sigma_min` < 0.05 with the default gains, about J5 < 6–8°) enable
  keeps the previous tare and warns: the hand check is unreliable there.
- The ROS collision limiter still sees the untared wrench.

## 3. Choose the law

`law:=joint` (default) or `law:=cartesian`, for both arms, fixed until restart
(parameter `<side>.law`, read-only). Both use the same M, D, K, limits and contact
bound. Formulas and differences: [control_law.md](../reference/control_law.md).

| | `joint` (default) | `cartesian` |
| --- | --- | --- |
| Use when | Upstream gives joints; working near singularities | Upstream gives poses; axis locking needed |
| Reference | `joint_reference` | `pose_reference` |
| Axes | All six (enable refused otherwise) | Any subset |
| Singularity | Keeps working; that direction gets stiffer | Faults (IK, joint speed) |

With the default `joint` law a pose reference is ignored (with a warning) and the axis
checkboxes in the GUI must all stay ticked.

## 4. Tune

Gains are per arm and per axis `[x, y, z, rx, ry, rz]`, in the control point's own axes.
Defaults are in `config/admittance.yaml`. Change them while running with
`ros2 param set` (the GUI has the gains): gains blend in with a 0.3 s time constant,
limits apply from the next cycle.

| Parameter | Unit (translation / rotation) | Default | Effect |
| --- | --- | --- | --- |
| `mass` M | kg / kg·m² | 20 / 3 | How fast it speeds up and slows down |
| `damping` D | N·s/m / N·m·s/rad | 100 / 30 | Speed per force: `v = F / D`. Larger = stiffer to push |
| `stiffness` K | N/m / N·m/rad | 0 / 0 | Pull back to the reference: offset `F / K`. 0 = no spring |
| `spring_force_limit` F_sat | N / N·m | 12 / 1 | Most force the spring applies; beyond it the arm yields |
| `velocity_limit` | m/s / rad/s | 0.25 / 0.5 | Speed cap of the offset per axis; \|v\| and \|ω\| are capped at the largest of their three. 0.25 m/s is the hand-guiding reduced speed (ISO 10218) |
| `acceleration_limit` | m/s² / rad/s² | 0.5 / 1 | Acceleration cap of the offset per axis |
| `joint_regularization` ε | – (one value) | 0.02 | Joint law only. Larger: steadier near singularities, less exact elsewhere |
| `joint_velocity_limit` | rad/s (one value) | 0.5 | Joint law only: per-joint offset speed, at most 1.0 (the arm faults above) |
| `joint_acceleration_limit` | rad/s² (one value) | 2 | Joint law only: per-joint offset acceleration |

Not changeable while running (restart needed): `deadband` (1.5 N / 0.06 N·m),
`filter_hz` (second order, 6 Hz), `control_rate_hz`, `tare_on_enable`, `control_frame`.

Rules:

- M and D must be positive, K ≥ 0. D/M and √(K/M) must stay ≤ 100 s⁻¹.
- With K > 0, `D = 2·√(K·M)` returns to the reference without overshoot.
- F_sat (translation) must stay below the collision limiter threshold.
- Lowering a speed limit while the arm moves faster brakes it at the acceleration limit.

What to expect:

- A 10 N push gives about 0.085 m/s with the defaults.
- On hardware (left arm, 2026-12-13) translation D = 300–500 N·s/m felt right; D = 1500
  was too heavy. Smaller D is untested.
- Keep translation mass ≥ 20 kg and rotation inertia ≥ 3 kg·m²
  ([10 Hz buzz](#10-hz-buzz)).

## 5. Axes and control point

- Cartesian law: untick an axis in the GUI or set `<side>.axes` to lock it. This
  disables the arm; enable again. In `reference` mode a locked axis follows the
  reference rigidly. The joint law has no axis locking.
- `<side>.control_frame` (restart needed) is any URDF link rigidly attached to the
  flange. The force is moved there from the flange (`τ_C = Rᵀ(τ − r × f)`); rotation is
  about it. The default `*_tcp` is 35 mm from the hand mount, not the fingertips.

## 6. Send a reference

Send one message per control period, at 100–125 Hz, both arms in one message when both
move. Start sending before you enable, with the reference at the arm's current pose:
enable is refused when it is too far away ([Modes](#modes)).

Common to both kinds:

- Exactly one point per message.
- Velocities are optional but must be exact derivatives of your trajectory, never
  differences of positions. With velocities the node sends q + q̇ (less lag); without,
  positions only.
- A stale reference (> 50 ms) holds its last value.
- A jump between consecutive messages faults the arm.

### Pose reference (cartesian law)

`/crx5ia/admittance/pose_reference`, `trajectory_msgs/MultiDOFJointTrajectory`:

- `header.frame_id = 'world'`, `header.stamp` = send time;
- `joint_names`: the control points (`left_tcp`, `right_tcp`), one arm or both;
- `transforms`: pose in `world`; optional `velocities`: linear velocity of the
  control-point origin and angular velocity, world axes; `accelerations` empty.

Jump limit: 10 mm or 0.05 rad between messages.

```python
from dual_crx_admittance.reference import make_pose_reference
publisher.publish(make_pose_reference({'left': pose_4x4}, {'left': 'left_tcp'}, {'left': twist_world}))
```

A joint-space sender must convert to the control-point pose (FK) first, or use the joint
law.

### Joint reference (joint law)

`/crx5ia/admittance/joint_reference`, `trajectory_msgs/JointTrajectory`, the same
contract as `/crx5ia/joint_targets` (an upstream only changes the topic):

- `joint_names`: complete J1..J6 of one or both arms, any order;
- `positions`; optional `velocities`; `accelerations` and `effort` empty.

Jump limit: 0.03 rad on any joint between messages.

```python
from dual_crx_admittance.reference import make_joint_reference
publisher.publish(make_joint_reference({'left': q}, {'left': qdot}))
```

## 7. What stops an arm

| Cause | Result |
| --- | --- |
| Disable, axis change | `Disabled` |
| Limiter not `ARMED`, interpolator not `ACTIVE` (checked every cycle), another sender | `Fault` (enabled arms) or enable refused |
| Wrench or joint data older than 0.1 s, wrong wrench frame, invalid data | `Fault` |
| Cartesian law: IK failure (e.g. singularity); either law: joint step or speed above limits | `Fault` |
| Joint law with an axis locked | Enable refused |
| Wrench not steady or above 5 N / 1 N·m at enable (tare) | Enable refused |
| Force oscillation (3–15 Hz, 24 swings in 2 s; flange wrench ±3 N / ±0.375 N·m, joint law: joint torques) | `Fault` |
| Reference jump (pose or joint) | `Fault` |
| Interpolator not following the targets (> 2° + 0.2 s × speed for 0.1 s) | `Fault` |
| Joint within 1° of its limit (or its brake distance) | No fault: holds, pushing away releases it |

Every stop only ends new targets; the interpolator brakes the last one. Faults need an
explicit enable.

## 8. Limits you will run into

### Stiff contact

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
- Rigid contact (~10⁴ N/m) needs D ≈ 1000 N·s/m or more: then 10 N moves it only about
  9 mm/s.
- Raising M does not help.

### 10 Hz buzz

The arm has a lightly damped structural mode at 6–14 Hz that shows in the force
estimate. With too little virtual mass or inertia the admittance feeds it back: the tool
buzzes at about 10 Hz while the force reading swings by ±10 N (seen on hardware with
rotation inertia 1 kg·m² and an 8 Hz first-order filter).

- The loop gain at 10 Hz is roughly proportional to 1/M: keep rotation inertia
  ≥ 3 kg·m² and translation mass ≥ 20 kg. D and K hardly matter at 10 Hz.
- The 6 Hz second-order filter passes 36 % at 9.6 Hz. A lower `filter_hz` suppresses
  more but adds delay (38 ms at 6 Hz, 57 ms at 4 Hz).
- Backstop: the node faults an arm when the 3–15 Hz part of the raw flange wrench swings
  beyond ±3 N or ±0.375 N·m 24 times within 2 s (`force oscillation: ...`). The joint
  law watches the joint torques Jᵀ·W instead, with the same thresholds mapped to the
  joints at the current pose (per joint max_i |∂τ_j/∂W_i|·threshold_i; about 1.7 N·m for
  J1/J2 and 0.4 N·m for the wrist at the default pose).

### Joint law near singularities

`sigma_min` in the state (and GUI) is the weakest direction's transmission: about 0.35
in ordinary poses, 0 at a singularity (e.g. J5 = 0, the wrist).

- Below `√ε` (0.14 by default) the state warns: pushing along that direction feels
  stiffer and moves the arm less, and the joints move at most 0.5 rad/s.
- Pushing through the singularity can leave a different joint configuration with the
  same pose; with K > 0 it does not return. Disable and enable again to restart from the
  measured joints.

The flange wrench is FANUC's estimate from the joint torques (W = J⁻ᵀ·τ), so near a
singularity its noise and bias grow ∝ 1/σ (×24 at J5 = 2° on hardware). Jᵀ·W in the
joint law cancels this, and its oscillation check works on joint torques. What still
sees the amplified wrench:

- The ROS collision limiter in `dual_crx_control` can trip near a singularity without a
  real force.
- The force bias is amplified too; the tare at enable removes it
  ([Tare](#tare-at-enable)).

## 9. Timing

The controller updates its force estimate every 8 ms. Each arm runs one control cycle
per update, right when the new value arrives (1–2 ms later, mock), and sends its own
target. Targets are stamped on a grid locked to the updates, so the 2 ms arrival jitter
does not reach the interpolator. Without a new value (identical values, a dropped
update) the cycle runs 4 ms late with the last value.

- `control_rate_hz` (default 125) must equal the force update rate and the control
  launch's `input_rate_hz`. A mismatch with the force rate shows as a warning in the
  state; one with `input_rate_hz` blocks enable.
- State per arm: `force_update_ms` (median interval of new force values) and
  `cycle_realigned` (phase jumps; one at startup is normal).

## 10. Recording

`record:=true` writes `runs/<time>_admittance/`:

| File | Content |
| --- | --- |
| `admittance.csv` | One row per arm and cycle: cycle time, trigger (`wrench`, or `free` when no new value arrived), wrench age (new value arrived → target sent), law, raw wrench, tare, filtered wrench, offset, command/reference/measured pose, q, q̇; joint law also q_ref, Δq, Δq̇, sigma_min |
| `run.json` | All node parameters at start |
| `params.jsonl` | Each accepted parameter change; `time` matches the CSV's time column |

`runs/` is git-ignored; `DUAL_CRX_ADMITTANCE_RUNS_DIR` moves it elsewhere.

Live topics: `/crx5ia/admittance/<side>/wrench_filtered` and `offset_twist`.
