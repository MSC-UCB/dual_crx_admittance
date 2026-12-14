"""One arm's admittance state machine (no ROS).

States: Disabled -> Enabling (force ramp) -> Enabled; any error -> Fault. Fault and
Disabled both need an explicit enable, which restarts from the measured joints.

Modes, decided at enable:
- free: no fresh reference at enable. The reference is the pose at enable (hand guiding).
- reference: a fresh pose reference exists and is close to the measured pose. The
  command is x_cmd = x_ref · T_Δ and follows the reference.

Output per cycle: joint positions from IK of x_cmd and, unless the reference carries
positions only, joint velocities from the Cartesian command twist (never differences).
These checks are functional, not safety functions; dual_crx_control's motion gate,
limiter and the controller's DCS remain the protection.
"""
from dataclasses import dataclass
import math
import time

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
    DEFAULT_DEADBAND, DEFAULT_FILTER_HZ, DT_MAX_SEC, LowPass, OscillationDetector, deadband, integrate,
    smoothstep, validate_gains)

DISABLED, ENABLING, ENABLED, FAULT = 'Disabled', 'Enabling', 'Enabled', 'Fault'
FREE, REFERENCE = 'free', 'reference'

WRENCH_TIMEOUT_SEC = POSE_TIMEOUT_SEC = .1
REFERENCE_TIMEOUT_SEC = .05
DT_MIN_SEC = .002
ENABLE_RAMP_SEC, GAIN_SMOOTHING_SEC = .5, .3
IK_ITERATIONS, IK_BUDGET_SEC, IK_DAMPING = 12, .008, .01
IK_TOLERANCE = 1e-8             # m, rad: below this the sent q is smooth enough to match q̇
VELOCITY_DAMPING = 1e-3        # DLS damping of q̇ = J⁺·V: small, so q̇ matches the q steps
MAX_JOINT_STEP, MAX_JOINT_VELOCITY = .06, 1.0          # rad per cycle, rad/s
ENABLE_JOINT_SPEED = .02                                # rad/s: joints must be at rest to enable
ENABLE_REFERENCE_TOLERANCE = (.005, math.radians(3.))   # m, rad between reference and measured pose
REFERENCE_MAX_STEP = (.01, .05)                         # m, rad between consecutive references
DEVIATION_BASE_RAD, DEVIATION_LAG_SEC, DEVIATION_HOLD_SEC = math.radians(2.), .2, .1
FORCE_WARNING_FRACTION = .75
RIGID_TOLERANCE = 1e-6
# Raw flange wrench swinging beyond ±threshold (after a 3 Hz high-pass) 12 times within 1 s:
# the arm's ~10 Hz structural mode fed back through the admittance. Hardware 2026-12-13:
# normal guiding stayed at <= 8 swings/s, the two unstable runs reached 19-24.
OSCILLATION_THRESHOLD = (3., 3., 3., .375, .375, .375)  # N, N·m, in the 3-15 Hz band of the raw flange wrench
OSCILLATION_BAND_HZ, OSCILLATION_WINDOW_SEC, OSCILLATION_SWINGS = (3., 15.), 2., 24
WRENCH_LABELS = ('Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz')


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


def _dls(jacobian, twist, damping=VELOCITY_DAMPING):
    return jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping**2 * np.eye(6), twist)


class ArmAdmittance:
    def __init__(self, side, control_frame=None, deadband_width=DEFAULT_DEADBAND,
                 filter_hz=DEFAULT_FILTER_HZ, control_period=.01):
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
        self.limits = None
        self.planning = planning_limits()
        self.target_timeout = 3. * control_period
        self.force_threshold = None
        self.gains = self.target_gains = validate_gains()
        self.axes = np.ones(6, dtype=bool)
        self.state, self.error, self.mode = DISABLED, '', None
        self.received_frame = None
        self.raw = None
        self.wrench_at = self.pose_at = self.reference_at = -math.inf
        self.wrench_error = self.pose_error = 'waiting for data'
        self.q = self.actual_pose = self.joint_velocity = None
        self.reference_pose = self.reference_twist = None
        self.anchor = None
        self.command_q = self.command_pose = None
        self.offset, self.velocity = np.eye(4), np.zeros(6)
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
        self.command_q = self.command_pose = self.anchor = None
        self.initial_pending = False
        self.sent = self.deviation_since = None
        self.wall = ''

    # ----- inputs ----------------------------------------------------------
    def wrench(self, values, frame_id, now):
        self.received_frame = frame_id
        raw = np.asarray(values, dtype=float)
        error = (f'wrench frame must be {self.flange_frame}' if frame_id != self.flange_frame else
                 'nonfinite wrench' if not np.isfinite(raw).all() else '')
        if self.active and (error or now - self.wrench_at > WRENCH_TIMEOUT_SEC):
            self.stop(error or 'wrench timeout', fault=True)
        if error:
            self.wrench_error, self.wrench_at = error, -math.inf
            return
        self.filter(raw, now)
        self.raw, self.wrench_at, self.wrench_error = raw, now, ''
        swinging = self.oscillation(raw, now)
        if swinging and self.active:
            self.stop(f'force oscillation: flange {WRENCH_LABELS[swinging[0]]} at about {swinging[1]:.0f} Hz. '
                      'Raise mass/inertia or lower filter_hz', fault=True)

    def feedback(self, q, velocity, now):
        if self.model is None:
            return
        try:
            q = np.asarray(q, dtype=float)
            if not self.model.valid_joints(q):
                raise ValueError('invalid joints / joint limits')
            pose = self.model.fk(q)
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
        """Store a pose reference (world) with an optional world twist."""
        if self.active and self.mode == REFERENCE and self.reference_pose is not None:
            distance, angle = pose_difference(self.reference_pose, pose)
            if distance > REFERENCE_MAX_STEP[0] or angle > REFERENCE_MAX_STEP[1]:
                self.stop(f'reference jumped {1e3 * distance:.1f} mm / {math.degrees(angle):.1f} deg '
                          f'(limit {1e3 * REFERENCE_MAX_STEP[0]:g} mm / '
                          f'{math.degrees(REFERENCE_MAX_STEP[1]):.1f} deg per message)', fault=True)
        self.reference_pose = np.array(pose, dtype=float)
        self.reference_twist = None if twist is None else np.array(twist, dtype=float)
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

    def reference_fresh(self, now):
        return self.reference_pose is not None and now - self.reference_at <= REFERENCE_TIMEOUT_SEC

    def warnings(self, now):
        notes = []
        if self.wall:
            notes.append(f'joint-limit wall: {self.wall}')
        if self.active and self.mode == REFERENCE and not self.reference_fresh(now):
            notes.append('reference stale: holding the last pose')
        if self.active and self.mode == FREE and self.reference_fresh(now):
            notes.append('reference ignored: enabled without one (disable and enable to follow it)')
        if self.force_threshold and self.filter.value is not None:
            force = float(np.max(np.abs(self.filter.value[:3])))
            if force >= FORCE_WARNING_FRACTION * self.force_threshold:
                notes.append(f'flange force {force:.1f} N near the collision limiter '
                             f'({self.force_threshold:g} N)')
        return notes

    # ----- control ---------------------------------------------------------
    def enable(self, now):
        if not self.axes.any():
            raise ValueError('select at least one axis before enable')
        reason = self.readiness(now)
        if reason:
            raise ValueError(reason)
        if self.joint_velocity is None or np.max(np.abs(self.joint_velocity)) > ENABLE_JOINT_SPEED:
            raise ValueError('wait for stationary joint feedback before enable')
        actual = self.actual_pose.copy()
        if self.reference_fresh(now):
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
        self.filter.reset(self.raw, self.wrench_at)
        self.oscillation.reset()
        self.last_step = self.enabled_at = now
        self.state, self.error, self.initial_pending = ENABLING, '', True
        self.sent = self.deviation_since = None
        self.wall = ''

    def sends_velocity(self):
        return self.mode == FREE or self.reference_twist is not None

    def current_reference(self, now):
        """(x_ref, world twist) used this cycle. A stale reference holds its last pose."""
        if self.mode == FREE:
            return self.anchor, np.zeros(6)
        if not self.reference_fresh(now) or self.reference_twist is None:
            return self.reference_pose, np.zeros(6)
        return self.reference_pose, self.reference_twist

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
            return Candidate(self.command_q.copy(), np.zeros(6) if self.sends_velocity() else None,
                             self.command_pose.copy(), self.offset.copy(), self.velocity.copy(),
                             self.gains, now)
        dt = now - self.last_step
        if not math.isfinite(dt) or dt <= 0 or dt > DT_MAX_SEC:
            raise ValueError(f'control dt out of range: {dt:.4g} s')
        if dt < DT_MIN_SEC:
            return None
        gains = self.gains.blend(self.target_gains, -math.expm1(-dt / GAIN_SMOOTHING_SEC))
        ramp = smoothstep((now - self.enabled_at) / ENABLE_RAMP_SEC)
        reference_pose, reference_world = self.current_reference(now)
        self.measure()
        offset, velocity = integrate(self.offset, self.velocity, self.effective, gains, dt, ramp, self.axes)
        pose = reference_pose @ offset
        started = time.monotonic()
        result = self.solver.solve(pose, self.command_q)
        if time.monotonic() - started > IK_BUDGET_SEC:
            raise ValueError('IK time budget exceeded')
        if not result.success or not self.model.valid_joints(result.q):
            raise ValueError(f'IK rejected: {result.reason}')
        q = result.q.copy()
        delta = np.abs(q - self.command_q)
        if np.any(delta > MAX_JOINT_STEP) or np.any(delta / dt > np.minimum(self.model.velocity, MAX_JOINT_VELOCITY)):
            raise ValueError('joint target step/velocity limit')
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
        return Candidate(q, qdot, pose, offset, velocity, gains, now, wall)

    def commit(self, candidate):
        previous = self.command_q
        self.command_q, self.command_pose = candidate.q, candidate.pose
        self.offset, self.velocity = candidate.offset, candidate.velocity
        self.gains, self.wall = candidate.gains, candidate.wall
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

    def snapshot(self, now):
        row = lambda v: None if v is None else [round(float(x), 6) for x in v]
        return dict(
            state=self.state, mode=self.mode, control_frame=self.control_frame,
            error=self.error or self.readiness(now), warnings=self.warnings(now),
            axes=[bool(v) for v in self.axes],
            mass=row(self.gains.mass), damping=row(self.gains.damping),
            stiffness=row(self.gains.stiffness), spring_force_limit=row(self.gains.spring_force_limit),
            target_mass=row(self.target_gains.mass), target_damping=row(self.target_gains.damping),
            target_stiffness=row(self.target_gains.stiffness),
            target_spring_force_limit=row(self.target_gains.spring_force_limit),
            wrench=row(self.control_wrench), effective=row(self.effective),
            velocity=row(self.velocity), offset=row(se3_log(self.offset)) if self.active else None,
            wrench_age=round(now - self.wrench_at, 4) if math.isfinite(self.wrench_at) else None,
            pose_age=round(now - self.pose_at, 4) if math.isfinite(self.pose_at) else None,
            reference_age=round(now - self.reference_at, 4) if math.isfinite(self.reference_at) else None)
