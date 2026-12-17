# Control law

The arm takes positions only, so the law turns force into motion (admittance): the
measured force moves an *offset* from the reference, and the reference plus the offset
is sent to the arm.

Code: [law.py](../../src/dual_crx_admittance/law.py) (the laws),
[arm.py](../../src/dual_crx_admittance/arm.py) (one arm around a law),
[frames.py](../../src/dual_crx_admittance/frames.py) (SE(3) helpers).

Notation: six-vectors are `[x, y, z, rx, ry, rz]` in the control point's own axes.
M, D, K (mass, damping, stiffness) are diagonal. `h` is the integration substep.

## The two laws

Both share the force input, M, D, K, the limits and the stability bound. Each arm uses
one, fixed at start (`law`):

| | `cartesian` | `joint` (default) |
| --- | --- | --- |
| State | SE(3) offset `T_Δ`, `Δv` | Joint offset `Δq`, `Δq̇` |
| Command | `IK(x_ref · T_Δ)` | `q_ref + Δq` (no IK) |
| Reference | Pose (`pose_reference`) | Joints (`joint_reference`) |
| Near a singularity | IK or joint-speed fault | Keeps working; weak directions get stiffer |
| Compliance in normal poses | Exact | Within about 6 % at `ε = 0.02` ([comparison](#comparison-with-the-cartesian-law)) |
| Axis locking | Yes | No: all six axes |

## Force input

Both laws. From the flange wrench (f, τ) to the admittance input `F_ext`, in order:

1. Low-pass, second-order Butterworth, 6 Hz (`ÿ + √2·ω·ẏ + ω²·y = ω²·u`), stepped
   exactly over the actual sample interval with the sample held. It passes 36 % at
   9.6 Hz, where the arm's structural mode shows in the force estimate.
2. Move to the control point (R, r: its orientation and origin in the flange frame):
   `f_C = Rᵀ f`, `τ_C = Rᵀ (τ − r × f)`.
3. Deadband per component: `F_ext = sign(y)·max(|y| − d, 0)`.

## Cartesian law

### Model

```text
x_cmd = x_ref · T_Δ                        x_ref: reference (or pose at enable)
e     = log(T_Δ)                           T_Δ:   offset from the reference, SE(3)
M·Δv̇ + D·Δv + sat(K·e, F_sat) = F_ext      Δv:    offset velocity (body twist)
T_Δ  ← T_Δ · exp(Δv·h)
```

| Case | Behaviour |
| --- | --- |
| K = 0 | Constant force → constant speed `F/D`, time constant `M/D`; stays where released |
| K > 0 | Constant force → offset `F/K`; returns to the reference; `ζ = D / (2√(KM))` |

`sat` clips each spring component to ±F_sat, so the reference never presses harder than
F_sat. The command is integrated, not the measured pose: feeding back the measured pose
would put the ~0.1 s servo lag inside the loop.

### Integration

Every control cycle (8 ms; dt = the time between cycle times), in n substeps with
`h·max(D/M, √(K/M)) ≤ 0.25`:

```text
a   = clip((g·(F_ext − sat(K·e, F_sat)) − D·Δv) / M, ±a_max)
Δv ← clip(Δv + a·h, ±v_max), then |Δv_lin| ≤ max v_max,lin, |Δv_rot| ≤ max v_max,rot
T_Δ ← T_Δ · exp(Δv·h)
```

- `a_max`, `v_max`: `acceleration_limit`, `velocity_limit` (defaults 0.5 m/s², 1 rad/s²;
  0.25 m/s, 0.5 rad/s), changeable while running.
- `g` ramps 0 → 1 over 0.5 s after enable (smoothstep).
- Locked axes get no force, no spring force and no velocity.
- `exp`: `R = Exp(φ)`, `p = (I + a[φ]× + b[φ]×²)ρ`, `a = (1 − cos θ)/θ²`,
  `b = (θ − sin θ)/θ³`.

### Joint targets

- Position: damped least-squares IK of x_cmd to 1e-8 m / 1e-8 rad, seeded with the last
  solution (keeps the arm configuration of the enable pose).
- Velocity (not a difference of positions):

  ```text
  V_ref,body = R_refᵀ · V_ref,world
  ω_b = R_Δᵀ ω_r + Δω,   v_b = R_Δᵀ (v_r + ω_r × p_Δ) + Δv_lin
  q̇   = Jᵀ (J Jᵀ + λ² I)⁻¹ · [R_cmd v_b; R_cmd ω_b],   λ = 1e-3
  ```

- q + q̇ is sent unless the reference carries positions only (then q alone, so the
  interpolator never extrapolates a velocity the positions do not follow).
- Joint-limit wall: if the target is within 1° of a URDF limit, or its brake distance
  (with the interpolator's own limits and timeout) would cross that margin, the last
  target is held, Δv = 0 and the offset absorbs the reference motion.

## Joint law

### Model

Same M, D, K (Cartesian, control-point axes), mapped to the joints with the
control-point Jacobian J (control-point axes, at the command at the start of each
cycle):

```text
q_cmd = q_ref + Δq,   q̇_cmd = q̇_ref + Δq̇
e     = log(FK(q_ref)⁻¹ · FK(q_cmd))                      same e as the cartesian law
M_q   = JᵀMJ + M_0,   D_q = JᵀDJ + D_0
M_q·Δq̈ + D_q·Δq̇ + Jᵀ·sat(K·e, F_sat) + ε·sat(k_r·Δq, τ_r) = Jᵀ·F_ext
M_0 = ε·m_r·I,  D_0 = ε·d_r·I    m_r, d_r, k_r, τ_r: mean rotation M, D, K, F_sat
```

- ε (`joint_regularization`, default 0.02, range 0.005–0.5) keeps M_q, D_q positive
  definite where J loses rank. Its share in a direction with transmission σ is `ε/σ²`.
  M_0 : D_0 : K_0 follows the rotation gains, so time constants and damping ratios
  barely change; the regularization only adds mass, damping and stiffness, so the
  contact bound below is not lowered.
- With K = 0 the joint spring is 0 too: the arm stays where it is released.
- `sigma_min = √(λ_min(JᵀDJ) / d_r)` measures the weakest direction. It is about 0.35 at
  `[0, 10, −20, 0, −60, 0]°` and goes to 0 at singularities, e.g. J5 = 0 (wrist). Below
  `√ε` the state reports a warning.

### Integration and joint targets

- Every substep is linearly implicit, stable for any positive gains:
  `(M_q + h·D_q + h²·g·K_t)·Δq̇⁺ = M_q·Δq̇ + h·g·(Jᵀ(F_ext − sat(K·e)) − ε·sat(k_r·Δq))`,
  K_t = the unsaturated spring components; then `Δq ← Δq + h·Δq̇`, `e ← e + J·h·Δq̇`.
- Limits: the cartesian law's speed and acceleration limits on `J·Δq̇`, plus
  `joint_velocity_limit` / `joint_acceleration_limit` per joint (0.5 rad/s, 2 rad/s²).
  Exceeding one scales the whole velocity (or its change), keeping the direction.
- `q̇_cmd` and the steps of `q_cmd` agree exactly.
- Joint-limit wall: as for the cartesian law; `Δq` absorbs the reference motion.
- J is held for the cycle; `J̇` terms are neglected: an inertial error of about M·v²/r
  (r: radius of the motion), 0.2–0.4 N at 0.1 m/s and 1.3–2.5 N at 0.25 m/s with
  M = 20 kg, r = 1–0.5 m; comparable to the deadband only in fast curved motion.
- The law is a local approximation: large motions are not passivity- or
  globally-stability-guaranteed.

### Comparison with the cartesian law

Offline (`admittance_sim_joint.py`, default gains, ε = 0.02):

| Case | Result |
| --- | --- |
| 3 s push at the pose above, K = 0 / 1000 | Path within 6 % / 3 % of the cartesian law |
| Contact bound, D = 100 / 300, T = 0.14 s | 765 / 2600 N/m (cartesian 727 / 2620) |
| J5 = −2° or exactly singular, push along the weakest direction | Keeps working, peak q̇ ≤ 0.08 rad/s; the cartesian law faults (IK) |
| Time per cycle | 0.24 ms (cartesian 0.34 ms) |

Hardware (left arm, 2026-12-14):

- Hand guiding feels like the cartesian law.
- Pushed through J5 = 0 without a fault once the oscillation check moved to joint
  torques (the flange wrench is FANUC's J⁻ᵀ·τ estimate and grows ∝ 1/σ near a
  singularity, Jᵀ·W does not).
- Rotation inertia 2 kg·m² works with K > 0 (80 N·m/rad, D 20); without K it shakes
  about twice as much as 3 kg·m² / D 60, below the oscillation check.

## Stability against contact

With the arm as a pure delay T against a contact of stiffness K_e, the loop is

```text
L(s) = K_e · e^(−sT) / (s·(M·s + D))
```

It loses stability where `atan(Mω/D) + ωT = π/2` at the crossover, i.e.
`K_e,crit = ω·√(M²ω² + D²)`, about `(π/2)·D/T` for small M. Mass only adds phase lag.
The simulation with filter, sampling, deadband and limits lands within about 15 % of
this. Numbers for the default gains:
[Stiff contact](../usage/admittance_control.md#stiff-contact).
