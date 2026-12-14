# Control law

Six-vectors are `[x, y, z, rx, ry, rz]` in the control point's own axes; M, D, K are
diagonal. Code: [law.py](../../src/dual_crx_admittance/law.py),
[arm.py](../../src/dual_crx_admittance/arm.py), [frames.py](../../src/dual_crx_admittance/frames.py).

## Model

The arm takes positions only, so the law turns force into motion (admittance):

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

## Force input

From the flange wrench (f, τ) to the admittance input, in order:

1. Low-pass, second-order Butterworth, 6 Hz (`ÿ + √2·ω·ẏ + ω²·y = ω²·u`), stepped exactly
   over the actual sample interval with the sample held. It passes 36 % at 9.6 Hz, where
   the arm's structural mode shows in the force estimate.
2. Move to the control point (R, r: its orientation and origin in the flange frame):
   `f_C = Rᵀ f`, `τ_C = Rᵀ (τ − r × f)`.
3. Deadband per component: `F_ext = sign(y)·max(|y| − d, 0)`.

## Integration

Every 10 ms, in n substeps with `h·max(D/M, √(K/M)) ≤ 0.25`:

```text
a   = clip((g·(F_ext − sat(K·e, F_sat)) − D·Δv) / M, ±a_max)
Δv ← clip(Δv + a·h, ±v_max), then |Δv_lin| ≤ 0.1 m/s, |Δv_rot| ≤ 0.5 rad/s
T_Δ ← T_Δ · exp(Δv·h)
```

- `g` ramps 0 → 1 over 0.5 s after enable (smoothstep).
- Locked axes get no force, no spring force and no velocity.
- `exp`: `R = Exp(φ)`, `p = (I + a[φ]× + b[φ]×²)ρ`, `a = (1 − cos θ)/θ²`, `b = (θ − sin θ)/θ³`.

## Joint targets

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

## Stability

With the arm as a pure delay T against a contact of stiffness K_e, the loop is

```text
L(s) = K_e · e^(−sT) / (s·(M·s + D))
```

It loses stability where `atan(Mω/D) + ωT = π/2` at the crossover, i.e.
`K_e,crit = ω·√(M²ω² + D²)`, about `(π/2)·D/T` for small M. Mass only adds phase lag.
The simulation with filter, sampling, deadband and limits lands within about 15 % of
this.
