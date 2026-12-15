"""One arm's admittance state machine (no ROS).

States: Disabled -> Enabling (force ramp) -> Enabled; any error -> Fault. Fault and
Disabled both need an explicit enable, which restarts from the measured joints.

Law, fixed at construction:
- cartesian: state T_Δ, Δv on SE(3); x_cmd = x_ref · T_Δ; joint targets by IK. Follows
  a pose reference.
- joint: state Δq, Δq̇; q_cmd = q_ref + Δq, no IK. M, D, K stay Cartesian (mapped with
  the control-point Jacobian). Follows a joint reference. All six axes must be active.

Modes, decided at enable:
- free: no fresh reference at enable. The reference is the pose (joints) at enable:
  hand guiding.
- reference: a fresh reference of the law's own kind exists and is close to the
  measured state. The command follows it; the force pushes it off.

Tare (tare_on_enable, default on): at enable the mean flange wrench of the last 0.5 s
is taken as bias. It is kept as joint torques τ_b = Jᵀ·W̄ (the controller estimates the
wrench from joint torques, and their offsets after hand use are what drifts), and every
later sample becomes W − J⁻ᵀ(q)·τ_b. Enable is refused when the arm is not steady or the
bias exceeds 5 N / 1 N·m at the control point: someone is holding it. Near a singularity
(σ_min < 0.05 with the default gains, about J5 < 6-8°) that check is unreliable, so enable
keeps the previous tare instead (τ_b holds at any pose).

Output per cycle: joint positions and, unless the reference carries positions only,
joint velocities from the offset velocity (never differences). These checks are
functional, not safety functions; dual_crx_control's motion gate, limiter and the
controller's DCS remain the protection.
"""
from dataclasses import dataclass
import math
import time

from collections import deque

import numpy as np

from dual_crx_control._ruckig import stopping_envelope
from dual_crx_control.interpolation.gate import check_stopping_limits, check_target_limits
from dual_crx_control.interpolation.ruckig import planning_limits
from dual_crx_control.robot.ik_solver import DampedLeastSquaresIK
from dual_crx_control.robot.joint_config import JOINT_NAMES
from dual_crx_control.robot.kinematics import CRXKinematics

from dual_crx_admittance.frames import (
    body_twist, command_body_twist, inverse, pose_difference, se3_log, wrench_at, world_twist)
from dual_crx_admittance.law import (
    DEFAULT_DEADBAND, DEFAULT_FILTER_HZ, DEFAULT_LIMITS, DT_MAX_SEC, JOINT_VELOCITY_CEILING, LowPass,
    OscillationDetector, deadband, integrate, integrate_joint, singular_value, smoothstep, validate_gains)

DISABLED, ENABLING, ENABLED, FAULT = 'Disabled', 'Enabling', 'Enabled', 'Fault'
FREE, REFERENCE = 'free', 'reference'
CARTESIAN, JOINT = 'cartesian', 'joint'
LAWS = (CARTESIAN, JOINT)

WRENCH_TIMEOUT_SEC = POSE_TIMEOUT_SEC = .1
REFERENCE_TIMEOUT_SEC = .05
DT_MIN_SEC = .002
ENABLE_RAMP_SEC, GAIN_SMOOTHING_SEC = .5, .3
IK_ITERATIONS, IK_BUDGET_SEC, IK_DAMPING = 12, .008, .01
IK_TOLERANCE = 1e-8             # m, rad: below this the sent q is smooth enough to match q̇
VELOCITY_DAMPING = 1e-3        # DLS damping of q̇ = J⁺·V: small, so q̇ matches the q steps
MAX_JOINT_STEP, MAX_JOINT_VELOCITY = .06, JOINT_VELOCITY_CEILING   # rad per cycle, rad/s
ENABLE_JOINT_SPEED = .02                                # rad/s: joints must be at rest to enable
ENABLE_REFERENCE_TOLERANCE = (.005, math.radians(3.))   # m, rad between reference and measured pose
REFERENCE_MAX_STEP = (.01, .05)                         # m, rad between consecutive references
ENABLE_JOINT_REFERENCE_TOLERANCE = math.radians(.5)     # rad per joint, joint law
JOINT_REFERENCE_MAX_STEP = .03                          # rad per joint between consecutive references
DEVIATION_BASE_RAD, DEVIATION_LAG_SEC, DEVIATION_HOLD_SEC = math.radians(2.), .2, .1
FORCE_WARNING_FRACTION = .75
RIGID_TOLERANCE = 1e-6
# Raw flange wrench swinging beyond ±threshold (after a 3 Hz high-pass) 12 times within 1 s:
# the arm's ~10 Hz structural mode fed back through the admittance. Hardware 2026-12-13:
# normal guiding stayed at <= 8 swings/s, the two unstable runs reached 19-24.
OSCILLATION_THRESHOLD = (3., 3., 3., .375, .375, .375)  # N, N·m, in the 3-15 Hz band of the raw flange wrench
OSCILLATION_BAND_HZ, OSCILLATION_WINDOW_SEC, OSCILLATION_SWINGS = (3., 15.), 2., 24
# Joint law: the detector watches τ = J_flangeᵀ·W instead. The flange wrench is FANUC's J⁻ᵀ map of
# joint torques, so near a singularity it grows ∝ 1/σ while τ does not (hardware 2026-12-14).
# Thresholds follow the pose: OSCILLATION_THRESHOLD mapped to the joints at the current joints,
# per joint max_i |∂τ_j/∂W_i|·threshold_i, so it is never stricter than the flange check for a
# one-component swing (fixed thresholds from the default pose were too strict elsewhere).
TARE_WINDOW_SEC, TARE_MIN_SAMPLES = .5, 20
TARE_LIMIT = (5., 5., 5., 1., 1., 1.)        # N, N·m at the control point, per component; hardware
                                             # bias after hand use reached 3.1 N / 0.74 N·m (2026-12-14)
TARE_MIN_SIGMA = .05                         # σ_min (default gains) below which enable keeps the last tare
TARE_STEADY = (.5, .5, .5, .08, .08, .08)    # std over the window (mapped to the joints); rest noise ≤ 0.1 N / 0.04 N·m
TARE_DAMPING = .02   # the limit check maps τ_b back with a damped inverse, so the 1/σ blow-up near a
                     # singularity does not refuse enable; above σ ≈ 0.1 it is the plain wrench
WRENCH_LABELS = ('Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz')
JOINT_LABELS = ('J1', 'J2', 'J3', 'J4', 'J5', 'J6')


@dataclass
class Candidate:
    """One cycle's proposal; the node commits it only after it was published."""
    q: np.ndarray
    qdot: np.ndarray            # None: send positions only
    pose: np.ndarray
    offset: np.ndarray
    velocity: np.ndarray
    gains: object
    at: float
    wall: str = ''
    reference_pose: np.ndarray = None   # x_ref of this cycle (world)
    q_reference: np.ndarray = None      # joint law: q_ref of this cycle
    delta_q: np.ndarray = None          # joint law: Δq, Δq̇
    delta_qdot: np.ndarray = None
    sigma_min: float = None             # joint law: weakest transmission, law.singular_value


def _dls(jacobian, twist, damping=VELOCITY_DAMPING):
    return jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping**2 * np.eye(6), twist)


def control_jacobian(world_jacobian, pose):
    """Geometric Jacobian (world axes) -> the control point's own axes."""
    rotation = pose[:3, :3].T
    return np.vstack((rotation @ world_jacobian[:3], rotation @ world_jacobian[3:]))


class ArmAdmittance:
    def __init__(self, side, control_frame=None, deadband_width=DEFAULT_DEADBAND,
                 filter_hz=DEFAULT_FILTER_HZ, control_period=.01, law=CARTESIAN, tare=True):
        if law not in LAWS:
            raise ValueError(f'law must be one of {LAWS}, got {law!r}')
        self.law = law
        self.side = side
        self.flange_frame = f'{side}_fanuc_flange'
        self.control_frame = control_frame or f'{side}_tcp'
        self.deadband = np.asarray(deadband_width, dtype=float)
        if self.deadband.shape != (6,) or not np.isfinite(self.deadband).all() or np.any(self.deadband < 0):
            raise ValueError('deadband must contain six finite values >= 0')
        if not 0 < control_period <= DT_MAX_SEC:
            raise ValueError('control period out of range')
        self.control_period = control_period
        self.filter = LowPass(filter_hz, WRENCH_TIMEOUT_SEC)
        self.oscillation = OscillationDetector(OSCILLATION_THRESHOLD, *OSCILLATION_BAND_HZ, OSCILLATION_WINDOW_SEC,
                                               OSCILLATION_SWINGS, WRENCH_TIMEOUT_SEC)
        self.model = self.solver = None
        self.flange_rotation, self.flange_offset = np.eye(3), np.zeros(3)
        self.flange_to_control = np.eye(6)     # W_control = flange_to_control · W_flange
        self.wrench_to_torque = None           # τ = wrench_to_torque · W_flange at the last joints
        self.tare_on_enable = bool(tare)
        self.recent = deque()                  # (time, raw flange wrench) of the last TARE_WINDOW_SEC
        self.tare_torque = None                # τ_b [N·m] from the last enable
        self.tare_flange = np.zeros(6)         # J⁻ᵀ(q)·τ_b: the bias removed from the flange wrench now
        self.tare_note = ''                    # why the last enable did not tare
        self.limits = None
        self.planning = planning_limits()
        self.target_timeout = 3. * control_period
        self.force_threshold = None
        self.gains = self.target_gains = validate_gains()
        self.motion_limits = DEFAULT_LIMITS     # offset speed / acceleration limits (law.Limits)
        self.axes = np.ones(6, dtype=bool)
        self.state, self.error, self.mode = DISABLED, '', None
        self.received_frame = None
        self.raw = None
        self.wrench_at = self.pose_at = self.reference_at = self.wrench_changed_at = -math.inf
        self.wrench_error = self.pose_error = 'waiting for data'
        self.q = self.actual_pose = self.joint_velocity = None
        self.reference_pose = self.reference_twist = None       # cartesian law
        self.reference_q = self.reference_qdot = None           # joint law
        self.ignored_reference_at = -math.inf                   # a reference of the other law's kind
        self.anchor = self.anchor_q = None
        self.command_q = self.command_pose = None
        self.offset, self.velocity = np.eye(4), np.zeros(6)
        self.delta_q, self.delta_qdot, self.sigma_min = np.zeros(6), np.zeros(6), None
        self.last_step = self.enabled_at = None
        self.initial_pending = False
        self.sent = None                 # (q, monotonic time, joint speed) of the last published target
        self.deviation_since = None
        self.wall = ''
        self.control_wrench = self.effective = None

    # ----- configuration ---------------------------------------------------
    @property
    def active(self):
        return self.state in (ENABLING, ENABLED)

    def configure(self, description):
        model = CRXKinematics(description, self.control_frame)
        flange = CRXKinematics(description, self.flange_frame)
        if model.joint_names != JOINT_NAMES[self.side] or flange.joint_names != JOINT_NAMES[self.side]:
            raise ValueError(f'{self.control_frame} must hang below {self.side}_J1..J6 in order')
        transforms = []
        for q in (np.zeros(6), np.clip(np.full(6, .3), model.lower, model.upper)):
            transforms.append(inverse(flange.fk(q)) @ model.fk(q))
        if not np.allclose(transforms[0], transforms[1], atol=RIGID_TOLERANCE):
            raise ValueError(f'{self.control_frame} is not rigidly attached to {self.flange_frame}')
        self.model, self.flange_rotation, self.flange_offset = model, transforms[0][:3, :3], transforms[0][:3, 3]
        self.flange_to_control = np.column_stack([wrench_at(unit, self.flange_rotation, self.flange_offset)
                                                  for unit in np.eye(6)])
        self.wrench_to_torque = None
        self.solver = DampedLeastSquaresIK(model, damping=IK_DAMPING, max_iterations=IK_ITERATIONS,
                                           position_tolerance=IK_TOLERANCE, orientation_tolerance=IK_TOLERANCE)
        self.limits = {self.side: (model.lower, model.upper)}

    def set_interpolator(self, acceleration_fraction, jerk_fraction, target_timeout):
        """Mirror the interpolator's limits so the joint-limit wall matches its brake check."""
        self.planning = planning_limits(acceleration_fraction, jerk_fraction)
        self.target_timeout = float(target_timeout)

    def apply_gains(self, gains):
        self.target_gains = gains
        if not self.active:
            self.gains = gains

    def select_axes(self, axes):
        mask = np.asarray(axes)
        if mask.shape != (6,) or mask.dtype != np.bool_:
            raise ValueError('expected six boolean axis selections')
        # Restart from measured rest on the next explicit enable.
        self.stop('axis selection changed; enable again')
        self.axes = mask.copy()

    def stop(self, reason='', fault=False):
        self.state, self.error = (FAULT if fault else DISABLED), reason
        self.mode = None
        self.velocity = np.zeros(6)
        self.delta_q, self.delta_qdot, self.sigma_min = np.zeros(6), np.zeros(6), None
        self.command_q = self.command_pose = self.anchor = self.anchor_q = None
        self.initial_pending = False
        self.sent = self.deviation_since = None
        self.wall = ''

    # ----- inputs ----------------------------------------------------------
    def wrench(self, values, frame_id, now):
        """Take one flange wrench sample; True when its value differs from the last one.

        The controller updates the value every 8 ms and the broadcaster republishes it
        every 2 ms: a new value marks a controller cycle (see cycle_clock).
        """
        self.received_frame = frame_id
        raw = np.asarray(values, dtype=float)
        error = (f'wrench frame must be {self.flange_frame}' if frame_id != self.flange_frame else
                 'nonfinite wrench' if not np.isfinite(raw).all() else '')
        if self.active and (error or now - self.wrench_at > WRENCH_TIMEOUT_SEC):
            self.stop(error or 'wrench timeout', fault=True)
        if error:
            self.wrench_error, self.wrench_at = error, -math.inf
            return False
        changed = self.raw is None or not np.array_equal(raw, self.raw)
        if changed:
            self.wrench_changed_at = now
        self.recent.append((now, raw))
        while self.recent and now - self.recent[0][0] > TARE_WINDOW_SEC:
            self.recent.popleft()
        self.filter(raw - self.tare_flange, now)
        self.raw, self.wrench_at, self.wrench_error = raw, now, ''
        if self.law == JOINT:
            if self.wrench_to_torque is None:     # no joints yet: nothing to watch
                return changed
            swinging = self.oscillation(self.wrench_to_torque @ raw, now)
            where = f'{JOINT_LABELS[swinging[0]]} torque' if swinging else ''
        else:
            swinging = self.oscillation(raw, now)
            where = f'flange {WRENCH_LABELS[swinging[0]]}' if swinging else ''
        if swinging and self.active:
            self.stop(f'force oscillation: {where} at about {swinging[1]:.0f} Hz. '
                      'Raise mass/inertia or lower filter_hz', fault=True)
        return changed

    def feedback(self, q, velocity, now):
        if self.model is None:
            return
        if (velocity is not None and self.q is not None and self.joint_velocity is not None and not self.pose_error
                and np.array_equal(q, self.q) and np.array_equal(velocity, self.joint_velocity)):
            # Repeated sample (republished between controller updates): only refresh its age.
            if self.active and now - self.pose_at > POSE_TIMEOUT_SEC:
                self.stop('joint feedback timeout', fault=True)
            self.pose_at = now
            return
        try:
            q = np.asarray(q, dtype=float)
            if not self.model.valid_joints(q):
                raise ValueError('invalid joints / joint limits')
            pose = self.model.fk(q)
            wrench_to_torque = control_jacobian(self.model.jacobian(q), pose).T @ self.flange_to_control
            if velocity is None and self.q is not None and now > self.pose_at:
                velocity = (q - self.q) / (now - self.pose_at)
            if velocity is not None:
                velocity = np.asarray(velocity, dtype=float)
                if velocity.shape != (6,) or not np.isfinite(velocity).all():
                    raise ValueError('invalid joint velocity')
        except (ValueError, TypeError, RuntimeError) as exc:
            self.feedback_failed(str(exc))
            return
        if self.active and now - self.pose_at > POSE_TIMEOUT_SEC:
            self.stop('joint feedback timeout', fault=True)
        self.q, self.actual_pose, self.joint_velocity = q, pose, velocity
        self.wrench_to_torque = wrench_to_torque
        if self.tare_torque is not None:
            self.tare_flange = np.linalg.lstsq(wrench_to_torque, self.tare_torque, rcond=1e-9)[0]
        if self.law == JOINT:
            self.oscillation.threshold = np.max(np.abs(wrench_to_torque) * np.asarray(OSCILLATION_THRESHOLD), axis=1)
        self.pose_at, self.pose_error = now, ''

    def feedback_failed(self, reason):
        self.pose_at, self.pose_error = -math.inf, reason
        if self.active:
            self.stop(reason, fault=True)

    def measure(self):
        """Filtered wrench at the control point and after the deadband (None before data)."""
        if self.filter.value is None:
            self.control_wrench = self.effective = None
        else:
            self.control_wrench = wrench_at(self.filter.value, self.flange_rotation, self.flange_offset)
            self.effective = deadband(self.control_wrench, self.deadband)
        return self.control_wrench, self.effective

    def reference(self, pose, twist, now):
        """Store a pose reference (world) with an optional world twist. Cartesian law only."""
        if self.law != CARTESIAN:
            self.ignored_reference_at = now
            return
        if self.active and self.mode == REFERENCE and self.reference_pose is not None:
            distance, angle = pose_difference(self.reference_pose, pose)
            if distance > REFERENCE_MAX_STEP[0] or angle > REFERENCE_MAX_STEP[1]:
                self.stop(f'reference jumped {1e3 * distance:.1f} mm / {math.degrees(angle):.1f} deg '
                          f'(limit {1e3 * REFERENCE_MAX_STEP[0]:g} mm / '
                          f'{math.degrees(REFERENCE_MAX_STEP[1]):.1f} deg per message)', fault=True)
        self.reference_pose = np.array(pose, dtype=float)
        self.reference_twist = None if twist is None else np.array(twist, dtype=float)
        self.reference_at = now

    def joint_reference(self, q, qdot, now):
        """Store a joint reference with optional joint velocities. Joint law only."""
        if self.law != JOINT:
            self.ignored_reference_at = now
            return
        q = np.array(q, dtype=float)
        if self.active and self.mode == REFERENCE and self.reference_q is not None:
            jump = np.abs(q - self.reference_q)
            if np.any(jump > JOINT_REFERENCE_MAX_STEP):
                j = int(np.argmax(jump))
                self.stop(f'joint reference jumped {math.degrees(jump[j]):.2f} deg on {self.side}_J{j + 1} '
                          f'(limit {math.degrees(JOINT_REFERENCE_MAX_STEP):.2f} deg per message)', fault=True)
        self.reference_q = q
        self.reference_qdot = None if qdot is None else np.array(qdot, dtype=float)
        self.reference_at = now

    def interpolator_command(self, q, now):
        """Fault when the interpolator's reference stops following our targets (e.g. rejected)."""
        if not self.active or self.sent is None:
            return
        sent_q, sent_at, speed = self.sent
        error = np.abs(np.asarray(q, dtype=float) - sent_q)
        allowed = DEVIATION_BASE_RAD + DEVIATION_LAG_SEC * speed
        if not np.any(error > allowed):
            self.deviation_since = None
            return
        if self.deviation_since is None:
            self.deviation_since = now
        elif now - self.deviation_since >= DEVIATION_HOLD_SEC:
            j = int(np.argmax(error - allowed))
            self.stop(f'interpolator does not follow the targets ({self.side}_J{j + 1} off by '
                      f'{math.degrees(error[j]):.1f} deg; target rejected?)', fault=True)

    # ----- status ----------------------------------------------------------
    def readiness(self, now):
        if self.model is None:
            return 'waiting for robot description'
        if self.wrench_error or now - self.wrench_at > WRENCH_TIMEOUT_SEC:
            return self.wrench_error or 'wrench timeout'
        if self.pose_error or now - self.pose_at > POSE_TIMEOUT_SEC:
            return self.pose_error or 'joint feedback timeout'
        return ''

    def has_reference(self):
        return (self.reference_q if self.law == JOINT else self.reference_pose) is not None

    def reference_fresh(self, now):
        return self.has_reference() and now - self.reference_at <= REFERENCE_TIMEOUT_SEC

    def warnings(self, now):
        notes = []
        if self.wall:
            notes.append(f'joint-limit wall: {self.wall}')
        if self.active and self.mode == REFERENCE and not self.reference_fresh(now):
            notes.append('reference stale: holding the last ' + ('joints' if self.law == JOINT else 'pose'))
        if self.active and self.mode == FREE and self.reference_fresh(now):
            notes.append('reference ignored: enabled without one (disable and enable to follow it)')
        if now - self.ignored_reference_at <= REFERENCE_TIMEOUT_SEC:
            kind = 'pose' if self.law == JOINT else 'joint'
            notes.append(f'{kind} reference ignored: the {self.law} law follows '
                         f'{"joint_reference" if self.law == JOINT else "pose_reference"}')
        if self.active and self.tare_note:
            notes.append(self.tare_note)
        if (self.law == JOINT and self.active and self.sigma_min is not None
                and self.sigma_min**2 < self.gains.regularization):
            notes.append(f'near a singularity (sigma_min {self.sigma_min:.2f}): the weakest direction is '
                         'held mostly by the joint regularization')
        if self.force_threshold and self.filter.value is not None:
            force = float(np.max(np.abs(self.filter.value[:3] + self.tare_flange[:3])))   # as the limiter sees it
            if force >= FORCE_WARNING_FRACTION * self.force_threshold:
                notes.append(f'flange force {force:.1f} N near the collision limiter '
                             f'({self.force_threshold:g} N)')
        return notes

    # ----- control ---------------------------------------------------------
    def enable(self, now):
        if not self.axes.any():
            raise ValueError('select at least one axis before enable')
        if self.law == JOINT and not self.axes.all():
            raise ValueError('the joint law needs all six axes; set axes to all true')
        reason = self.readiness(now)
        if reason:
            raise ValueError(reason)
        if self.joint_velocity is None or np.max(np.abs(self.joint_velocity)) > ENABLE_JOINT_SPEED:
            raise ValueError('wait for stationary joint feedback before enable')
        tare = self.measure_tare(now) if self.tare_on_enable else None
        actual = self.actual_pose.copy()
        self.delta_q, self.delta_qdot, self.sigma_min = np.zeros(6), np.zeros(6), None
        if self.law == JOINT:
            if self.reference_fresh(now):
                gap = np.abs(self.reference_q - self.q)
                if np.max(gap) > ENABLE_JOINT_REFERENCE_TOLERANCE:
                    j = int(np.argmax(gap))
                    raise ValueError(
                        f'joint reference is {math.degrees(gap[j]):.2f} deg from the measured {self.side}_J{j + 1}; '
                        f'allowed {math.degrees(ENABLE_JOINT_REFERENCE_TOLERANCE):g} deg. '
                        'Move the reference to the arm first')
                self.mode, self.anchor_q = REFERENCE, None
                self.delta_q = self.q - self.reference_q
                q_ref = self.reference_q
            else:
                self.mode, self.anchor_q, q_ref = FREE, self.q.copy(), self.q.copy()
            self.offset = inverse(self.model.fk(q_ref)) @ actual
        elif self.reference_fresh(now):
            distance, angle = pose_difference(self.reference_pose, actual)
            if distance > ENABLE_REFERENCE_TOLERANCE[0] or angle > ENABLE_REFERENCE_TOLERANCE[1]:
                raise ValueError(
                    f'reference is {1e3 * distance:.1f} mm / {math.degrees(angle):.1f} deg from the '
                    f'measured {self.control_frame}; allowed {1e3 * ENABLE_REFERENCE_TOLERANCE[0]:g} mm / '
                    f'{math.degrees(ENABLE_REFERENCE_TOLERANCE[1]):g} deg. Move the reference to the arm first')
            self.mode, self.anchor = REFERENCE, None
            self.offset = inverse(self.reference_pose) @ actual
        else:
            self.mode, self.anchor, self.offset = FREE, actual.copy(), np.eye(4)
        self.command_q, self.command_pose = self.q.copy(), actual
        self.velocity = np.zeros(6)
        self.gains = self.target_gains
        if tare is not None:
            self.tare_torque, self.tare_flange = tare
        self.filter.reset(self.raw - self.tare_flange, self.wrench_at)
        self.oscillation.reset()
        self.last_step = self.enabled_at = now
        self.state, self.error, self.initial_pending = ENABLING, '', True
        self.sent = self.deviation_since = None
        self.wall = ''

    def measure_tare(self, now):
        """(τ_b, flange bias) from the last TARE_WINDOW_SEC at rest; ValueError when it cannot be trusted;
        None near a singularity (keep the previous tare)."""
        jacobian = control_jacobian(self.model.jacobian(self.q), self.actual_pose)
        sigma = singular_value(jacobian, validate_gains())
        if sigma < TARE_MIN_SIGMA:
            self.tare_note = (f'near a singularity at enable (sigma_min {sigma:.3f}): '
                              + ('kept the previous tare' if self.tare_torque is not None else 'no tare yet'))
            return None
        self.tare_note = ''
        samples = np.array([w for t, w in self.recent if now - t <= TARE_WINDOW_SEC])
        if len(samples) < TARE_MIN_SAMPLES:
            raise ValueError('not enough wrench samples to tare; wait and enable again')
        to_torque = self.wrench_to_torque
        torques = samples @ to_torque.T
        # Limits per joint: the control-point limits mapped at this pose, as for the oscillation check.
        control_to_torque = to_torque @ np.linalg.inv(self.flange_to_control)      # Jᵀ, control point
        steady = np.max(np.abs(control_to_torque) * np.asarray(TARE_STEADY), axis=1)
        if np.any(torques.std(axis=0) > steady):
            raise ValueError('wrench not steady at enable (hands off, arm at rest); enable again')
        tare_torque = torques.mean(axis=0)
        damped = np.linalg.solve(control_to_torque.T @ control_to_torque + TARE_DAMPING**2 * np.eye(6),
                                 control_to_torque.T @ tare_torque)
        if np.any(np.abs(damped) > np.asarray(TARE_LIMIT)):
            raise ValueError(
                f'wrench at enable {np.linalg.norm(damped[:3]):.1f} N / {np.linalg.norm(damped[3:]):.2f} N·m '
                f'(tare limit {TARE_LIMIT[0]:g} N / {TARE_LIMIT[3]:g} N·m per axis): '
                'hands off the arm and enable again')
        return tare_torque, samples.mean(axis=0)

    def sends_velocity(self):
        rate = self.reference_qdot if self.law == JOINT else self.reference_twist
        return self.mode == FREE or rate is not None

    def current_reference(self, now):
        """(x_ref, world twist) used this cycle. A stale reference holds its last pose. Cartesian law."""
        if self.mode == FREE:
            return self.anchor, np.zeros(6)
        if not self.reference_fresh(now) or self.reference_twist is None:
            return self.reference_pose, np.zeros(6)
        return self.reference_pose, self.reference_twist

    def current_joint_reference(self, now):
        """(q_ref, q̇_ref) used this cycle. A stale reference holds its last joints. Joint law."""
        if self.mode == FREE:
            return self.anchor_q, np.zeros(6)
        if not self.reference_fresh(now) or self.reference_qdot is None:
            return self.reference_q, np.zeros(6)
        return self.reference_q, self.reference_qdot

    def wall_reason(self, q, qdot):
        try:
            check_target_limits({self.side: q}, self.limits)
            if qdot is not None and np.any(qdot):
                low, high = stopping_envelope(q.tolist(), qdot.tolist(), [0.] * 6,
                                              self.target_timeout, *self.planning)
                check_stopping_limits({self.side: (np.asarray(low), np.asarray(high))}, self.limits)
        except (ValueError, RuntimeError) as exc:
            return str(exc)
        return ''

    def candidate(self, now):
        """Return this cycle's proposal (None if called too early). Raises ValueError -> fault."""
        reason = self.readiness(now)
        if reason:
            raise ValueError(reason)
        if self.initial_pending:
            candidate = Candidate(self.command_q.copy(), np.zeros(6) if self.sends_velocity() else None,
                                  self.command_pose.copy(), self.offset.copy(), self.velocity.copy(),
                                  self.gains, now)
            if self.law == JOINT:
                candidate.q_reference = self.current_joint_reference(now)[0].copy()
                candidate.reference_pose = self.model.fk(candidate.q_reference)
                candidate.delta_q, candidate.delta_qdot = self.delta_q.copy(), self.delta_qdot.copy()
            else:
                candidate.reference_pose = self.current_reference(now)[0].copy()
            return candidate
        dt = now - self.last_step
        if not math.isfinite(dt) or dt <= 0 or dt > DT_MAX_SEC:
            raise ValueError(f'control dt out of range: {dt:.4g} s')
        if dt < DT_MIN_SEC:
            return None
        gains = self.gains.blend(self.target_gains, -math.expm1(-dt / GAIN_SMOOTHING_SEC))
        ramp = smoothstep((now - self.enabled_at) / ENABLE_RAMP_SEC)
        self.measure()
        if self.law == JOINT:
            return self.joint_candidate(now, dt, gains, ramp)
        reference_pose, reference_world = self.current_reference(now)
        offset, velocity = integrate(self.offset, self.velocity, self.effective, gains, dt, ramp, self.axes,
                                     self.motion_limits)
        pose = reference_pose @ offset
        started = time.monotonic()
        result = self.solver.solve(pose, self.command_q)
        if time.monotonic() - started > IK_BUDGET_SEC:
            raise ValueError('IK time budget exceeded')
        if not result.success or not self.model.valid_joints(result.q):
            raise ValueError(f'IK rejected: {result.reason}')
        q = result.q.copy()
        self.check_joint_step(q, dt)
        twist = world_twist(pose, command_body_twist(offset, body_twist(reference_pose, reference_world), velocity))
        qdot = _dls(self.model.jacobian(q), twist) if self.sends_velocity() else None
        if qdot is not None and np.any(np.abs(qdot) > np.minimum(self.model.velocity, MAX_JOINT_VELOCITY)):
            raise ValueError('joint velocity limit (near a singularity?)')
        wall = self.wall_reason(q, qdot)
        if wall:
            # Hold the last accepted command; the offset absorbs any reference motion.
            q, pose = self.command_q.copy(), self.command_pose.copy()
            offset, velocity = inverse(reference_pose) @ pose, np.zeros(6)
            qdot = None if qdot is None else np.zeros(6)
        return Candidate(q, qdot, pose, offset, velocity, gains, now, wall, reference_pose=reference_pose)

    def check_joint_step(self, q, dt):
        delta = np.abs(q - self.command_q)
        if np.any(delta > MAX_JOINT_STEP) or np.any(delta / dt > np.minimum(self.model.velocity, MAX_JOINT_VELOCITY)):
            raise ValueError('joint target step/velocity limit')

    def joint_candidate(self, now, dt, gains, ramp):
        """One cycle of the joint law: q_cmd = q_ref + Δq, no IK."""
        q_ref, qdot_ref = self.current_joint_reference(now)
        reference_pose = self.model.fk(q_ref)
        start_q = q_ref + self.delta_q
        start_pose = self.model.fk(start_q)
        jacobian = control_jacobian(self.model.jacobian(start_q), start_pose)
        error = se3_log(inverse(reference_pose) @ start_pose)
        delta_q, delta_qdot = integrate_joint(self.delta_q, self.delta_qdot, self.effective, gains,
                                              jacobian, error, dt, ramp, self.motion_limits)
        q = q_ref + delta_q
        self.check_joint_step(q, dt)
        qdot = qdot_ref + delta_qdot if self.sends_velocity() else None
        if qdot is not None and np.any(np.abs(qdot) > np.minimum(self.model.velocity, MAX_JOINT_VELOCITY)):
            raise ValueError('joint velocity limit (reference too fast?)')
        pose, velocity = self.model.fk(q), jacobian @ delta_qdot
        wall = self.wall_reason(q, qdot)
        if wall:
            # Hold the last accepted command; Δq absorbs any reference motion.
            q, pose = self.command_q.copy(), self.command_pose.copy()
            delta_q, delta_qdot, velocity = q - q_ref, np.zeros(6), np.zeros(6)
            qdot = None if qdot is None else np.zeros(6)
        return Candidate(q, qdot, pose, inverse(reference_pose) @ pose, velocity, gains, now, wall,
                         reference_pose=reference_pose, q_reference=q_ref.copy(), delta_q=delta_q,
                         delta_qdot=delta_qdot, sigma_min=singular_value(jacobian, gains))

    def commit(self, candidate):
        previous = self.command_q
        self.command_q, self.command_pose = candidate.q, candidate.pose
        self.offset, self.velocity = candidate.offset, candidate.velocity
        self.gains, self.wall = candidate.gains, candidate.wall
        if candidate.delta_q is not None:
            self.delta_q, self.delta_qdot = candidate.delta_q, candidate.delta_qdot
        if candidate.sigma_min is not None:
            self.sigma_min = candidate.sigma_min
        dt = candidate.at - self.last_step
        self.last_step = candidate.at
        if candidate.qdot is not None:
            speed = np.abs(candidate.qdot)
        elif previous is not None and dt > 0:
            speed = np.abs(candidate.q - previous) / dt
        else:
            speed = np.zeros(6)
        self.sent = (candidate.q.copy(), candidate.at, speed)
        self.initial_pending = False
        if self.last_step - self.enabled_at >= ENABLE_RAMP_SEC:
            self.state = ENABLED

    def tare_control(self):
        """Bias removed now, as a control-point wrench (None before the first tare)."""
        return None if self.tare_torque is None else self.flange_to_control @ self.tare_flange

    def snapshot(self, now):
        row = lambda v: None if v is None else [round(float(x), 6) for x in v]
        joint = self.law == JOINT
        return dict(
            state=self.state, mode=self.mode, law=self.law, control_frame=self.control_frame,
            joint_regularization=round(self.gains.regularization, 6),
            target_joint_regularization=round(self.target_gains.regularization, 6),
            delta_q=row(self.delta_q) if joint and self.active else None,
            sigma_min=round(self.sigma_min, 4) if joint and self.active and self.sigma_min is not None else None,
            error=self.error or self.readiness(now), warnings=self.warnings(now),
            axes=[bool(v) for v in self.axes],
            mass=row(self.gains.mass), damping=row(self.gains.damping),
            stiffness=row(self.gains.stiffness), spring_force_limit=row(self.gains.spring_force_limit),
            target_mass=row(self.target_gains.mass), target_damping=row(self.target_gains.damping),
            target_stiffness=row(self.target_gains.stiffness),
            target_spring_force_limit=row(self.target_gains.spring_force_limit),
            velocity_limit=row(self.motion_limits.velocity), acceleration_limit=row(self.motion_limits.acceleration),
            joint_velocity_limit=self.motion_limits.joint_velocity,
            joint_acceleration_limit=self.motion_limits.joint_acceleration,
            wrench=row(self.control_wrench), effective=row(self.effective),
            tare=row(self.tare_control()), tare_on_enable=self.tare_on_enable,
            velocity=row(self.velocity), offset=row(se3_log(self.offset)) if self.active else None,
            wrench_age=round(now - self.wrench_at, 4) if math.isfinite(self.wrench_at) else None,
            pose_age=round(now - self.pose_at, 4) if math.isfinite(self.pose_at) else None,
            reference_age=round(now - self.reference_at, 4) if math.isfinite(self.reference_at) else None)
